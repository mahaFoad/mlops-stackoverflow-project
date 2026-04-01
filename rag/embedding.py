import json
import tempfile
from google.cloud import storage
from vertexai.generative_models import GenerativeModel
from utils import authenticate


def generate_embeddings(gcs_path):
    credentials, PROJECT_ID = authenticate()

    storage_client = storage.Client(project=PROJECT_ID, credentials=credentials)

    bucket_name = gcs_path.split("/")[2]
    blob_path = "/".join(gcs_path.split("/")[3:])

    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_path)

    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        blob.download_to_filename(tmp.name)
        local_path = tmp.name

    model = GenerativeModel("text-embedding-004")

    texts = []
    embeddings = []

    with open(local_path, "r") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["input_text_instruct"]
            texts.append(text)

            emb = model.embed_content(text).embedding
            embeddings.append(emb)

    return texts, embeddings