from google.cloud import aiplatform
from kfp import compiler
from automation.pipeline import rag_pipeline
from config import *
#from utils import authenticate

def run_pipeline():
    compiler.Compiler().compile(
        pipeline_func=rag_pipeline,
        package_path="pipeline.json"
    )

    #credentials, PROJECT_ID = authenticate()

    aiplatform.init(
        project=PROJECT_ID,
        location=REGION
    )

    job = aiplatform.PipelineJob(
        display_name="rag-pipeline",
        template_path="pipeline.json",
        pipeline_root=f"gs://{BUCKET_NAME}/{PIPELINE_ROOT_FOLDER}",
        parameter_values={
            "query": "what are valid datatypes in Python?"
        },
        project=PROJECT_ID,
        location=REGION,
        enable_caching=False
        
    )

    job.submit()