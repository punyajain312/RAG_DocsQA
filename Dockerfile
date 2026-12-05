FROM python:3.11-slim

# The models run on ONNX Runtime (fastembed), so there is no PyTorch here:
# the image is far smaller and the server fits in 512 MB of memory.
# MALLOC_ARENA_MAX stops glibc giving every thread its own memory pool,
# which otherwise adds tens of megabytes in a threaded server.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    FASTEMBED_CACHE_PATH=/opt/models \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    PRELOAD_MODELS=true

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Bake the models named in app/config.py and the chunker's tokenizer into
# the image, so a start-up downloads nothing. The directories are made
# readable by any user, since some hosts do not run containers as root.
RUN python -c "from app.config import settings; from app.ingestion.embedder import get_model; from app.query.reranker import get_reranker; get_model(settings.embedding_model); get_reranker(settings.reranker_model)" \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
 && chmod -R a+rwX /opt/models /opt/tiktoken

# Embed the sample PDFs now, with the build machine's CPU, so a start-up on
# a small host loads their vectors instead of computing them again.
RUN python scripts/save_sample_vectors.py

# The models are already present, so never contact the Hub at run time.
ENV HF_HUB_OFFLINE=1

EXPOSE 8000

# PORT lets a host choose the port; 8000 is the default everywhere else.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
