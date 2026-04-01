from fastapi import FastAPI
import json
import numpy as np
import faiss
import os
import traceback
from google.cloud import storage
import vertexai
from vertexai.language_models import TextEmbeddingModel
from vertexai.generative_models import GenerativeModel
#from dotenv import load_dotenv
from config import *
from utils import authenticate
import time
from pydantic import BaseModel


# =====================================================
# LOAD ENV VARIABLES
# =====================================================
#load_dotenv()
print("🔥 MAIN.PY STARTED")
try:
    credentials, PROJECT_ID = authenticate()  #google.auth.default()
except Exception as e:
    print("Auth failed:", e)
    PROJECT_ID = None
REGION = os.getenv("REGION")
# =====================================================
# GLOBAL VARIABLES (LOADED ON STARTUP)
# =====================================================
index = None
documents = None
embed_model = None
llm = None

# =====================================================
# LOAD VECTOR STORE FROM GCS
# =====================================================
def load_vector_store():
    global index, documents
    BUCKET = os.getenv("BUCKET_NAME")

    if not BUCKET:
        raise ValueError("BUCKET_NAME is not set")
    
    print("BUCKET:", BUCKET)
    print("Loading vector store from GCS...")

    storage_client = storage.Client(
        project=PROJECT_ID
    )
    bucket = storage_client.bucket(BUCKET)

    
    os.makedirs("vector_store", exist_ok=True)

    try:
        # Debug: list files in GCS
        print("Available files in GCS:")
        blobs = storage_client.list_blobs(BUCKET, prefix="vector_store/")
        for b in blobs:
            print(" -", b.name)

       # Read latest version
        latest_blob = bucket.blob("vector_store/latest.txt")
        latest_version = latest_blob.download_as_text().strip()

        print(f"Loading version: {latest_version}")

        index_path_local = f"vector_store/{latest_version}_index.faiss"
        docs_path_local = f"vector_store/{latest_version}_docs.json"

        index_blob = bucket.blob(f"vector_store/{latest_version}/index.faiss")
        docs_blob = bucket.blob(f"vector_store/{latest_version}/documents.json")
        index_blob.download_to_filename(index_path_local)
        docs_blob.download_to_filename(docs_path_local)

        
        index = faiss.read_index(index_path_local)

        with open(docs_path_local, "r") as f:
            documents = json.load(f)

        print(f"Loaded {len(documents)} documents from version {latest_version}")

    except Exception as e:
        print(" Failed to load vector store:", str(e))
        traceback.print_exc()


# =====================================================
# LOAD MODELS
# =====================================================
def load_models():
    global embed_model, llm

    print("Loading models...")

    embed_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
    llm = GenerativeModel("gemini-2.5-pro")

    print("Models loaded")


# =====================================================
# STARTUP EVENT
# =====================================================


from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting up...")
    print("🔥 LIFESPAN STARTED")
    try:
        vertexai.init(project=PROJECT_ID, location=REGION)
        #load_vector_store()
        #load_models()
        print("Startup completed")
    except Exception as e:
        print("Startup failed:", e)

    yield

    print("Shutting down...")

app = FastAPI(lifespan=lifespan)
# =====================================================
# HEALTH CHECK
# =====================================================
@app.get("/")
def health():
    return {"status": "running"}

@app.get("/health")
def health_check():
    return {"status": "ok"}


# =====================================================
# RELOAD VECTOR STORE
# =====================================================
@app.post("/reload")
def reload():

    load_vector_store()

    return {"status": "reloaded"}

# =====================================================
# DEBUG ENDPOINT
# =====================================================
@app.get("/debug")
def debug():
    return {
        "index_loaded": index is not None,
        "documents_count": len(documents) if documents else 0,
        "models_loaded": embed_model is not None and llm is not None
    }


# =====================================================
# MAIN RAG ENDPOINT
# =====================================================

class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
def ask(request: QueryRequest):
    
    query = request.query

    global index, documents, embed_model, llm

    # LOAD ONLY WHEN NEEDED
    if index is None or documents is None:
        print("Loading vector store...")
        load_vector_store()

    if embed_model is None or llm is None:
        print("Loading models...")
        load_models()

    # -------------------------------------------------
    # STEP 1 — EMBEDDING
    # -------------------------------------------------
    query_emb = embed_model.get_embeddings([query])[0].values
    query_vector = np.array([query_emb]).astype("float32")

    # -------------------------------------------------
    # STEP 2 — FAISS SEARCH
    # -------------------------------------------------
    D, I = index.search(query_vector, 15)
    top_k = I[0]

    selected_docs = [documents[i] for i in top_k if i != -1]

    # -------------------------------------------------
    # STEP 3 — RERANKING
    # -------------------------------------------------
    def rerank_score(q, text):
        q_words = set(q.lower().split())
        t_words = set(text.lower().split())
        return len(q_words & t_words)

    scored_docs = [(rerank_score(query, d["chunk"]), d) for d in selected_docs]
    scored_docs = sorted(scored_docs, key=lambda x: x[0], reverse=True)

    selected_docs = [doc for score, doc in scored_docs[:8]]

    # Debug logs
    print("\n=== TOP RETRIEVED CHUNKS ===")
    for i, doc in enumerate(selected_docs):
        print(f"Rank {i+1}")
        print("Title:", doc["title"])
        print("Chunk:", doc["chunk"][:500])
        print("-" * 50)

    # -------------------------------------------------
    # STEP 4 — BUILD CONTEXT
    # -------------------------------------------------
    context = ""
    for doc in selected_docs:
        context += f"Title: {doc['title']}\nChunk: {doc['chunk']}\n---\n"

    context = context[:3000]

    # -------------------------------------------------
    # STEP 5 — GENERATE ANSWER
    # -------------------------------------------------
    prompt = f"""
    You are a helpful assistant.

    Use the provided context to answer the question.

    If the context is insufficient, you may use general knowledge,
    but clearly say when you are doing so.".

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    try:
        response = llm.generate_content(prompt)
        return {"answer": response.text}

    except Exception as e:
        return {"error": str(e)}