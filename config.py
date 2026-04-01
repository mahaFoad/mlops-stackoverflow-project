"""
Configuration file for the MLOps StackOverflow project.
Centralizes all project configuration and constants.
"""

import os
#from dotenv import load_dotenv

# Load environment variables
#load_dotenv()


# =====================================================
# Infrastructure Configuration (from .env)
# =====================================================

PROJECT_ID = os.getenv("PROJECT_ID")
BUCKET_NAME = os.getenv("BUCKET_NAME")

# Region used by services like Vertex AI
REGION = os.getenv("REGION")


# =====================================================
# BigQuery Dataset Configuration
# =====================================================

DATASET_ID = "bigquery-public-data"
DATASET_NAME = "stackoverflow"

QUESTIONS_TABLE = f"`{DATASET_ID}.{DATASET_NAME}.posts_questions`"
ANSWERS_TABLE = f"`{DATASET_ID}.{DATASET_NAME}.posts_answers`"


# =====================================================
# Query Parameters
# =====================================================

TARGET_TAG = "python"
MIN_DATE = "2020-01-01"

TRAINING_DATA_LIMIT = 10000
INSPECTION_LIMIT = 5


# =====================================================
# Train / Test Split Configuration
# =====================================================

TEST_SIZE = 0.2
RANDOM_STATE = 42


# =====================================================
# Storage Structure
# =====================================================

TRAIN_FOLDER = "train"
EVAL_FOLDER = "eval"


# =====================================================
# SQL Queries
# =====================================================

QUERY_TABLES = """
SELECT
  table_name
FROM
  `bigquery-public-data.stackoverflow.INFORMATION_SCHEMA.TABLES`
"""

INSPECT_QUERY = f"""
SELECT *
FROM {QUESTIONS_TABLE}
LIMIT {INSPECTION_LIMIT}
"""

TRAINING_DATA_QUERY = """
SELECT
    CONCAT(q.title, q.body) as input_text,
    a.body AS output_text
FROM
    {questions_table} q
JOIN
    {answers_table} a
ON
    q.accepted_answer_id = a.id
WHERE
    q.accepted_answer_id IS NOT NULL
    AND REGEXP_CONTAINS(q.tags, "{tag}")
    AND a.creation_date >= "{min_date}"
LIMIT {limit}
"""


# =====================================================
# Prompt Template
# =====================================================

INSTRUCTION_TEMPLATE = """\
Please answer the following Stackoverflow question on Python.
Answer it like you are a developer answering Stackoverflow questions.

Stackoverflow question:
"""


# =====================================================
# Output File Configuration
# =====================================================

OUTPUT_DIR = "output"

TRAIN_FILE_PREFIX = "tune_data_stack_overflow_python_qa"
EVAL_FILE_PREFIX = "eval_data_stack_overflow_python_qa"
# =========================
# PIPELINE CONFIG
# =========================

TEMPLATE_PATH = "https://us-kfp.pkg.dev/ml-pipeline/large-language-model-pipelines/tune-large-model/v2.0.0"

TRAINING_STEPS = 200
EVALUATION_INTERVAL = 20

# =========================
# DATA CONFIG
# =========================

TUNING_PREFIX = "train/"
EVALUATION_PREFIX = "eval/"

PIPELINE_ROOT_FOLDER = "pipeline-root"