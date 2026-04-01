import json
import numpy as np
from google.cloud import storage
from vertexai.generative_models import GenerativeModel
from utils import authenticate


def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve_context(query, vector_store_path):
    credentials, PROJECT_ID = authenticate()

    storage_client = storage.Client(project=PROJECT_ID, credentials=credentials)

    bucket_name = vector_store_path.split("/")[2]
    blob_path = "/".join(vector_store_path.split("/")[3:])

    blob = storage_client.bucket(bucket_name).blob(blob_path)

    content = blob.download_as_text()
    data = json.loads(content)

    texts = data["texts"]
    embeddings = data["embeddings"]

    model = GenerativeModel("text-embedding-004")
    query_emb = model.embed_content(query).embedding

    scores = [cosine_sim(query_emb, e) for e in embeddings]
    idx = int(np.argmax(scores))

    return texts[idx]