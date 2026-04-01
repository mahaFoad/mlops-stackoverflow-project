import json
import tempfile
from google.cloud import storage
from utils import authenticate


def save_embeddings(texts, embeddings):
    credentials, PROJECT_ID = authenticate()

    storage_client = storage.Client(project=PROJECT_ID, credentials=credentials)

    data = {
        "texts": texts,
        "embeddings": embeddings
    }

    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
        json.dump(data, open(tmp.name, "w"))
        local_path = tmp.name

    bucket = storage_client.bucket("mlops-stackoverflow-data")
    blob = bucket.blob("vector_store/embeddings.json")

    blob.upload_from_filename(local_path)

    return "gs://mlops-stackoverflow-data/vector_store/embeddings.json"