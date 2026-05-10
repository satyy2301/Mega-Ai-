FROM python:3.11-slim

WORKDIR /worker

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev && rm -rf /var/lib/apt/lists/*

# Copy requirements from backend (shared)
COPY backend/requirements.txt /worker/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download embedding model so containers start instantly
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy source
COPY backend/ /worker/
COPY worker/ /worker/worker/

ENV PYTHONPATH=/worker
CMD ["celery", "-A", "worker.celery_app", "worker", "--loglevel=info", "--concurrency=2"]
