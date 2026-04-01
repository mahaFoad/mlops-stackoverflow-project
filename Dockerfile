FROM python:3.11

WORKDIR /app

COPY . .

# Upgrade pip first
RUN pip install --upgrade pip

# Install ONLY stable compatible versions
RUN pip install --no-cache-dir \
    google-cloud-aiplatform\
    google-cloud-storage \
    vertexai\
    kfp

CMD ["python", "job.py"]