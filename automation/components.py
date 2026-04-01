from kfp.dsl import component


# =====================================================
# STEP 1 — DATA PREPARATION
# =====================================================
@component(
    base_image="python:3.11",
    packages_to_install=[
    "google-cloud-bigquery",
    "google-cloud-storage",
    "pandas",
    "scikit-learn",
    "pyarrow"  ,
    "db-dtypes" 
    ]
)
def data_prep_component() -> str:

    import os
    import datetime
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from google.cloud import bigquery, storage

    PROJECT_ID = "mlops-stackoverflow-project"
    BUCKET = "mlops-stackoverflow-data"

    # BigQuery client
    client = bigquery.Client(project=PROJECT_ID)

    # Query StackOverflow dataset
    query = """
    SELECT
        q.title as title,
        q.body as body,
        q.id as question_id,
        a.body AS output_text
    FROM
        `bigquery-public-data.stackoverflow.posts_questions` q
    JOIN
        `bigquery-public-data.stackoverflow.posts_answers` a
    ON
        q.accepted_answer_id = a.id
    WHERE
        q.accepted_answer_id IS NOT NULL
        AND LOWER(q.title) LIKE '%python%'
        LIMIT 5000
    """

    df = client.query(query).to_dataframe()
    if df.empty:
        print("⚠️ No data found, using fallback query...")

        fallback_query = """
        SELECT
            q.title,
            q.body,
            q.id as question_id
        FROM
            `bigquery-public-data.stackoverflow.posts_questions` q
        WHERE LOWER(q.title) LIKE '%python%'
        LIMIT 5000
        """

        df = client.query(fallback_query).to_dataframe()

    # Create instruction format
    df["input_text_instruct"] = (
    "Question Title:\n" + df["title"] + "\n\nDetails:\n" + df["body"]
)
    # df["input_text_instruct"] = (
    #     "Please answer the following StackOverflow question:\n"
    #     + df["input_text"]
    # )

    # Train split (eval not used yet)
    if len(df) < 5:
        train_df = df
    else:
        train_df, _ = train_test_split(df, test_size=0.2)

    # Save locally inside container
    file_path = f"/tmp/train_{datetime.datetime.now().timestamp()}.jsonl"

    #train_df[["input_text_instruct", "output_text"]].to_json(
     #   file_path,
      #  orient="records",
       # lines=True
    #)
    train_df[["title", "body", "question_id"]].to_json(
            file_path,
            orient="records",
            lines=True
    )

    # Upload to GCS
    storage_client = storage.Client()
    bucket = storage_client.bucket(BUCKET)

    blob_name = f"train/{os.path.basename(file_path)}"
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(file_path)

    return f"gs://{BUCKET}/{blob_name}"


# =====================================================
# STEP 2 — EMBEDDINGS + VECTOR STORE
# =====================================================
@component(
    base_image="python:3.11",
    packages_to_install=[
        "google-cloud-storage",
        "vertexai",
        "numpy",
        "faiss-cpu"

    ]
)
def embedding_component(gcs_path: str) -> str:

    import json
    import tempfile
    from google.cloud import storage
    import vertexai
    from vertexai.generative_models import EmbeddingModel
    import re
    import faiss
    import numpy as np
    import datetime

    PROJECT_ID = "mlops-stackoverflow-project"
    REGION = "europe-west1"

    vertexai.init(project=PROJECT_ID, location=REGION)

    storage_client = storage.Client()

    # Extract bucket + file path
    bucket_name = gcs_path.split("/")[2]
    blob_path = "/".join(gcs_path.split("/")[3:])

    blob = storage_client.bucket(bucket_name).blob(blob_path)

    # Download dataset
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        blob.download_to_filename(tmp.name)
        local_path = tmp.name

    model = EmbeddingModel.from_pretrained("text-embedding-004")

    texts = []
    embeddings = []
    documents = []  
    
    # Generate embeddings
    with open(local_path, "r") as f:
        for line in f:
            obj = json.loads(line)

            title = obj.get("title", "")
            body = obj.get("body", "")
            qid = obj.get("question_id", "unknown")

            # Clean
            
            title_clean = re.sub('<.*?>', '', title)
            body_clean = re.sub('<.*?>', '', body)

            title_clean = re.sub(r'\s+', ' ', title_clean)[:300]
            body_clean = re.sub(r'\s+', ' ', body_clean)[:700]


            if not title_clean.strip():
                continue

            # Embed 
            def chunk_text(text, size=300):
                words = text.split()
                return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]


            #chunks = chunk_text(body_clean)
            chunks = chunk_text(body_clean) if body_clean else [title_clean]

            for chunk in chunks:
                if not chunk.strip():
                    continue

                #embedding = model.get_embeddings([chunk])[0].values
                text_for_embedding = title_clean + " " + chunk
                embedding = model.get_embeddings([text_for_embedding])[0].values

                documents.append({
                    "title": title_clean,
                    "chunk": chunk,
                    "id": qid,
                    "source": "stackoverflow",
                    "embedding": embedding
                })

    # Convert embeddings to numpy
    vectors = np.array([doc["embedding"] for doc in documents]).astype("float32")

    # Create FAISS index
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    # Save index locally
    faiss.write_index(index, "/tmp/index.faiss")

    # Save metadata separately
    with open("/tmp/documents.json", "w") as f:
        json.dump(documents, f)

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    bucket = storage_client.bucket(bucket_name)

    bucket.blob(f"vector_store/{timestamp}/index.faiss").upload_from_filename("/tmp/index.faiss")
    bucket.blob(f"vector_store/{timestamp}/documents.json").upload_from_filename("/tmp/documents.json")

    
    bucket.blob("vector_store/latest.txt").upload_from_string(timestamp)

    return f"gs://{bucket_name}/vector_store/"


# =====================================================
# STEP 3 — RETRIEVAL
# =====================================================
@component(
    base_image="python:3.11",
    packages_to_install=[
        "google-cloud-storage",
        "vertexai",
        "numpy",
        "faiss-cpu"
    ]
)
def retrieval_component(vector_path: str, query: str) -> str:

    import json
    import numpy as np
    from google.cloud import storage
    import vertexai
    from vertexai.generative_models import EmbeddingModel
    import re
    import faiss
    import tempfile

    PROJECT_ID = "mlops-stackoverflow-project"
    REGION = "europe-west1"

    vertexai.init(project=PROJECT_ID, location=REGION)

    storage_client = storage.Client()

    # Extract path
    bucket_name = vector_path.split("/")[2]
    blob_path = "/".join(vector_path.split("/")[3:])

    blob = storage_client.bucket(bucket_name).blob(blob_path)

    

    # Download index + documents
    bucket = storage_client.bucket(bucket_name)

    latest_version = bucket.blob("vector_store/latest.txt").download_as_text().strip()

    index_blob = bucket.blob(f"vector_store/{latest_version}/index.faiss")
    doc_blob = bucket.blob(f"vector_store/{latest_version}/documents.json")

    with tempfile.NamedTemporaryFile(delete=False) as f:
        index_blob.download_to_filename(f.name)
        index_path = f.name

    with tempfile.NamedTemporaryFile(delete=False) as f:
        doc_blob.download_to_filename(f.name)
        doc_path = f.name

    # Load FAISS index
    index = faiss.read_index(index_path)

    # Load documents
    with open(doc_path, "r") as f:
        documents = json.load(f)
    #texts = data["texts"]
    #embeddings = data["embeddings"]

    model = EmbeddingModel.from_pretrained("text-embedding-004")
    query_emb = model.get_embeddings([query])[0].values

    # Cosine similarity
    def cosine(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    query_vector = np.array([query_emb]).astype("float32")

    D, I = index.search(query_vector, 15)  # top 8

    top_k = I[0]
    
    selected_docs = [documents[i] for i in top_k if i != -1]

    # --- RERANKING ---
    def rerank_score(query, text):
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        return len(query_words & text_words)  # overlap score

    scored_docs = []

    for doc in selected_docs:
        score = rerank_score(query, doc["chunk"])
        scored_docs.append((score, doc))

    # Sort by score (descending)
    scored_docs = sorted(scored_docs, key=lambda x: x[0], reverse=True)

    # Take best 3 (higher quality)
    selected_docs = [doc for score, doc in scored_docs[:3]]

    print("\n=== TOP RETRIEVED CHUNKS ===\n")
    for i, doc in enumerate(selected_docs):
        print(f"Rank {i+1}")
        print("Title:", doc["title"])
        print("Chunk:", doc["chunk"][:200])
        print("-" * 50)

    print("\n=== AFTER RERANKING ===\n")

    for i, (score, doc) in enumerate(scored_docs[:3]):
        print(f"Rank {i+1} | Score: {score}")
        print("Chunk:", doc["chunk"][:200])
        print("-" * 50)

    context = ""

    for doc in selected_docs:
        context += f"""
            Title: {doc['title']}
            Chunk: {doc['chunk']}
        ---
        """
    clean_text=context
    #context = " ".join([texts[i] for i in top_k])
   
   # best_idx = int(np.argmax(scores))
    #clean_text = texts[best_idx][:3000]  # truncate

    # optional: remove HTML

    #clean_text = texts[best_idx]

    # remove HTML tags
    clean_text = re.sub('<.*?>', '', clean_text)

    # remove excessive whitespace
    clean_text = re.sub(r'\s+', ' ', clean_text)
    # remove problematic code-like structures
    clean_text = re.sub(r'\{.*?\}', '', clean_text)   # remove dicts

    # HARD truncate
    clean_text = clean_text[:2500]

    return clean_text



# =====================================================
# STEP 4 — GEMINI PREDICTION
# =====================================================
@component(
    base_image="python:3.11",
    packages_to_install=[
        "vertexai"
    ]
)
def prediction_component(context: str, query: str) -> str:

    import vertexai
    from vertexai.generative_models import GenerativeModel

    PROJECT_ID = "mlops-stackoverflow-project"
    REGION = "europe-west1"

    vertexai.init(project=PROJECT_ID, location=REGION)

    model = GenerativeModel("gemini-2.5-pro")

    #context = context[:3000]  # HARD LIMIT
    context = context[:3000] 

    print("Context length:", len(context))
    print("Query:", query)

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
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Model failed: {str(e)}"