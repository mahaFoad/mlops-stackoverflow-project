# LLMOps StackOverflow AI Assistant

## Overview

This project demonstrates an end-to-end LLMOps pipeline for building an AI-powered assistant that answers StackOverflow questions using Retrieval-Augmented Generation (RAG).


---

## Architecture

![It integrates data ingestion, preprocessing, embedding generation, vector storage, model inference, API deployment, and a user interface.](images/MLOPS.jpg)
---

## Tech Stack

* Python
* FastAPI
* Streamlit
* FAISS (Vector Store)
* Docker
* Google Cloud (Vertex AI, Cloud Build)
* Kubeflow Pipelines (KFP)

---

## Project Structure

* `app/` → API endpoints
* `ui/` → Frontend interface
* `rag/` → Retrieval + generation logic
* `vector_store/` → embeddings storage
* `data_preparation/` → data ingestion
* `automation/` → ML pipelines (KFP)
* `pipelines/` → pipeline definitions

---

## Run Locally

```bash
git clone https://github.com/yourusername/mlops-stackoverflow-project.git
cd mlops-stackoverflow-project

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

uvicorn app.main:app --reload
streamlit run ui/app.py
```

---

## Pipeline Workflow

1. Data ingestion from StackOverflow
2. Data preprocessing
3. Embedding generation
4. Vector storage
5. Query processing (RAG)
6. API response
7. UI interaction

---

##  Docker

```bash
docker build -t mlops-app .
docker run -p 8000:8000 mlops-app
```

---

## Cloud Integration

* Vertex AI pipelines
* Cloud Build CI/CD
* Containerized deployment

---

## Features

* AI-powered Q&A system
* End-to-end LLMOps pipeline
* Modular architecture
* Cloud-ready deployment
---

## Piplines

![Model Components](images/Data-Pipline.png)

---


## Inferastructure and components

![Model Components](<images/Infrastructur&running jobs.png>)

---

## API 

![FastAPI Response](images/FastAPI.png)

---


## Demo
![UI](images/UI.png)


---


## Now Avaliable on GC 
[Try it out](https://rag-ui-806278517927.europe-west1.run.app/)


---

##  Future Improvements

* Add MLflow tracking
* Add evaluation metrics
* Improve retrieval accuracy
* Full GCP deployment

---

## 👨‍💻 Author

Maha Ezzat
