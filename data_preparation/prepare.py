from utils import authenticate
from config import *
from .gcs_uploader import upload_files_to_gcs
import vertexai
from google.cloud import bigquery
import pandas as pd
from sklearn.model_selection import train_test_split
import datetime
from kfp import component

@component(
    base_image="python:3.11",
    packages_to_install=[
        "google-cloud-storage",
        "google-cloud-bigquery",
        "pandas",
        "scikit-learn",
        "vertexai"
    ]
)
def run_data_preparation() -> str:
    # authenticate
    credentials, PROJECT_ID = authenticate()

    # initialize Vertex AI
    vertexai.init(project=PROJECT_ID, location=REGION, credentials=credentials)

    # create BigQuery client
    bq_client = bigquery.Client(project=PROJECT_ID, credentials=credentials)

    # generate query
    query = TRAINING_DATA_QUERY.format(
        questions_table=QUESTIONS_TABLE,
        answers_table=ANSWERS_TABLE,
        tag=TARGET_TAG,
        min_date=MIN_DATE,
        limit=TRAINING_DATA_LIMIT
    )

    # run query
    df = bq_client.query(query).result().to_arrow().to_pandas()

    # create instruction dataset
    df["input_text_instruct"] = INSTRUCTION_TEMPLATE + " " + df["input_text"]

    # split dataset
    train, evaluation = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # generate JSONL
    # create timestamp
    date = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    cols = ["input_text_instruct", "output_text"]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # training file
    train_jsonl = train[cols].to_json(orient="records", lines=True)
    train_file = f"{OUTPUT_DIR}/{TRAIN_FILE_PREFIX}-{date}.jsonl"

    with open(train_file, "w") as f:
        f.write(train_jsonl)

    # evaluation file
    eval_jsonl = evaluation[cols].to_json(orient="records", lines=True)
    eval_file = f"{OUTPUT_DIR}/{EVAL_FILE_PREFIX}-{date}.jsonl"

    with open(eval_file, "w") as f:
        f.write(eval_jsonl)

    # upload files
    upload_files_to_gcs(credentials, PROJECT_ID, train_file, eval_file)
    train_gcs_path = f"gs://{BUCKET_NAME}/{TRAIN_FOLDER}/{os.path.basename(train_file)}"
    return train_gcs_path