"""FastAPI application: /ingest, /query, /health endpoints."""

import hashlib
import hmac
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, Header, HTTPException, UploadFile

from app.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import embed_texts
from app.ingestion.parser import parse_pdf_bytes
from app.llm.anthropic_client import AnthropicClient
from app.llm.base import LLMClient
from app.llm.groq_client import GroqClient
from app.llm.ollama_client import OllamaClient
from app.models import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from app.query.pipeline import run_query
from app.store.qdrant_store import ensure_collection, get_client, is_healthy, upsert_chunks

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

_llm_client: LLMClient | None = None


def _get_llm() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        if settings.llm_provider == "groq":
            if not settings.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not set (get one free at console.groq.com)")
            _llm_client = GroqClient(settings.groq_api_key, settings.groq_model)
        elif settings.llm_provider == "ollama":
            _llm_client = OllamaClient(settings.ollama_base_url, settings.ollama_model)
        else:
            if not settings.anthropic_api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            _llm_client = AnthropicClient(settings.anthropic_api_key, settings.anthropic_model)
    return _llm_client


def _get_qdrant():
    return get_client(
        settings.qdrant_host, settings.qdrant_port,
        url=settings.qdrant_url, api_key=settings.qdrant_api_key,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    qdrant = _get_qdrant()
    ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    logger.info("Service started | provider=%s reranker=%s", settings.llm_provider, settings.use_reranker)
    yield


app = FastAPI(title="RAG DocQA", version="1.1.0", lifespan=lifespan)

# The endpoints below are plain `def`, not `async def`, on purpose. Embedding,
# reranking and the LLM call are blocking work that takes seconds. FastAPI runs
# a `def` endpoint in a worker thread, so other requests keep being served; the
# same code in an `async def` would freeze the whole server until it returned.


@app.get("/health", response_model=HealthResponse)
def health():
    qdrant = _get_qdrant()
    return HealthResponse(
        status="ok",
        qdrant="ok" if is_healthy(qdrant) else "unavailable",
        llm_provider=settings.llm_provider,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(file: UploadFile = File(...), x_api_key: str | None = Header(default=None)):
    if settings.ingest_api_key and not hmac.compare_digest(x_api_key or "", settings.ingest_api_key):
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required to add documents")

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Read one byte more than the limit: enough to know the file is too big
    # without holding an arbitrarily large upload in memory.
    limit = settings.max_upload_mb * 1024 * 1024
    content = file.file.read(limit + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"PDF is larger than {settings.max_upload_mb} MB")

    try:
        pages = parse_pdf_bytes(content, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    chunks = chunk_pages(pages, settings.chunk_tokens, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=422, detail="No text could be extracted from the PDF")

    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts, settings.embedding_model)

    # The id is the hash of the file's bytes: the same file always gets the
    # same id, and an edited file gets a new one.
    document_id = hashlib.sha256(content).hexdigest()[:16]
    count = upsert_chunks(_get_qdrant(), settings.qdrant_collection, chunks, vectors, document_id)

    logger.info("Ingested '%s' -> %d chunks | doc_id=%s", file.filename, count, document_id)
    return IngestResponse(document_id=document_id, chunks_indexed=count, filename=file.filename)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        return run_query(req.question, _get_llm(), top_k=req.top_k)
    except RuntimeError as exc:
        # Misconfiguration on our side, such as a missing API key.
        raise HTTPException(status_code=503, detail=str(exc))
    except httpx.HTTPError as exc:
        # The LLM provider failed or timed out. Say so, without echoing its
        # response, which can contain request details.
        logger.error("LLM request failed: %s", exc)
        raise HTTPException(status_code=502, detail="The language model did not respond. Try again.")
