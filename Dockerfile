FROM python:3.11-slim

# Hugging Face Spaces Docker requires a non-root user (uid 1000) listening on port 7860
RUN useradd -m -u 1000 user
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    HOST=0.0.0.0 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-hf.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-hf.txt

# Copy only the lightweight runtime package + processed caches (~57 MB total!)
COPY --chown=user:user same_proto /app/same_proto
COPY --chown=user:user scripts/run_demo_app.py /app/scripts/run_demo_app.py
COPY --chown=user:user data/processed/csg /app/data/processed/csg
COPY --chown=user:user data/processed/ari_totalseg /app/data/processed/ari_totalseg

RUN mkdir -p /home/user/.cache/huggingface /home/user/.cache/fastembed && chown -R user:user /home/user/.cache

USER user

# Pre-download tiny BGE-small ONNX embedder at build time for fast cold-start wakes on HF Spaces
RUN python -c "from fastembed import TextEmbedding; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warmup']))"

EXPOSE 7860
CMD ["python", "scripts/run_demo_app.py"]
