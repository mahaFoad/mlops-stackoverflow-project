from kfp.dsl import pipeline
from automation.components import (
    data_prep_component,
    embedding_component,
    retrieval_component,
    prediction_component
)


@pipeline(name="stackoverflow-rag-pipeline")
def rag_pipeline(query: str = "How to fix Python import error?"):

    data_task = data_prep_component()

    embed_task = embedding_component(
        gcs_path=data_task.output
    )

    retrieve_task = retrieval_component(
        vector_path=embed_task.output,
        query=query
    )

    prediction_task = prediction_component(
        context=retrieve_task.output,
        query=query
    )