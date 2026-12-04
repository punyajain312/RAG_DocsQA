FROM python:3.11-slim

# Models are downloaded at build time into a directory any user can read:
# Hugging Face Spaces runs the container as uid 1000, not root.
ENV HF_HOME=/opt/hf-cache \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .

# CPU-only PyTorch: the default wheel bundles CUDA, which this server does not
# use and which adds 2-3 GB. Fall back to the default index if the CPU index
# has no wheel for this platform.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    || pip install torch

RUN pip install -r requirements.txt

# Bake both models into the image so a start-up needs no download.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')" \
 && python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-base')" \
 && chmod -R a+rwX /opt/hf-cache

# The models are already present, so never contact the Hub at run time.
ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 8000

# PORT lets a host choose the port; 8000 is the default everywhere else.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
