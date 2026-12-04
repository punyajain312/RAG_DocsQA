FROM python:3.11-slim

# The models run on ONNX Runtime (fastembed), so there is no PyTorch here:
# the image is far smaller and the server fits in 512 MB of memory.
# Models and the tokenizer table are downloaded at build time into
# directories any user can read, since some hosts run the container as a
# non-root user.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model, the reranker and the chunker's tokenizer into the
# image, so a start-up downloads nothing. The names match app/config.py.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-12-v2')" \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
 && chmod -R a+rwX /opt/models /opt/tiktoken

# The models are already present, so never contact the Hub at run time.
ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 8000

# PORT lets a host choose the port; 8000 is the default everywhere else.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
