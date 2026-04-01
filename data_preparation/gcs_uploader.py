from google.cloud import storage
from config import BUCKET_NAME, TRAIN_FOLDER, EVAL_FOLDER
import os


def upload_files_to_gcs(credentials, project_id, train_file, eval_file):

    storage_client = storage.Client(
        project=project_id,
        credentials=credentials
    )

    bucket = storage_client.bucket(BUCKET_NAME)

    # get filenames only
    train_filename = os.path.basename(train_file)
    eval_filename = os.path.basename(eval_file)
    # upload training data
    train_blob = bucket.blob(f"{TRAIN_FOLDER}/{train_filename}")
    train_blob.upload_from_filename(train_file)

    # upload evaluation data
    eval_blob = bucket.blob(f"{EVAL_FOLDER}/{eval_filename}")
    eval_blob.upload_from_filename(eval_file)

    print("Files uploaded successfully to GCS")