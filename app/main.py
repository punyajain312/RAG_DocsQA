"""FastAPI application: /ingest, /query, /health endpoints.

Every endpoint is served twice: at the root (/query) and under /api
(/api/query). The bundled web page calls the /api paths, so the one process
can serve both the page and the API without a proxy in front of it.
"""

import hashlib
import hmac
import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import APIRouter, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import embed_texts
from app.ingestion.parser import parse_pdf_bytes
from app.llm.base import LLMClient
from app.llm.factory import make_llm
from app.models import (
    DocumentsResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.query.pipeline import remember_retrieval, retrieve_chunks, run_query
from app.store.qdrant_store import (
    client_from_settings,
    count_points,
    ensure_collection,
    is_healthy,
    list_documents,
    upsert_chunks,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

_llm_client: LLMClient | None = None


def _get_llm() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = make_llm(settings)
    return _llm_client


def _get_qdrant():
    return client_from_settings()


ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = ROOT / "data"
WEB_PAGE = ROOT / "frontend" / "index.html"


def _document_id(content: bytes) -> str:
    # The hash of the file's bytes: the same file always gets the same id,
    # and an edited file gets a new one.
    return hashlib.sha256(content).hexdigest()[:16]


def _chunks_and_vectors(content: bytes, filename: str) -> tuple[list[dict], list[list[float]]]:
    """Parse, chunk and embed one PDF.

    Raises ValueError when the bytes are not a PDF with readable text.
    """
    pages = parse_pdf_bytes(content, filename)
    chunks = chunk_pages(pages, settings.chunk_tokens, settings.chunk_overlap)
    if not chunks:
        raise ValueError("No text could be extracted from the PDF")
    return chunks, embed_texts([c["text"] for c in chunks], settings.embedding_model)


def _index_pdf(content: bytes, filename: str) -> tuple[str, int]:
    """Parse, chunk, embed and store one PDF. Returns (document id, chunks)."""
    chunks, vectors = _chunks_and_vectors(content, filename)
    document_id = _document_id(content)
    count = upsert_chunks(_get_qdrant(), settings.qdrant_collection, chunks, vectors, document_id)
    return document_id, count


# Vectors of the sample PDFs, saved when the Docker image is built
# (scripts/save_sample_vectors.py). On a 0.1 CPU host, embedding every page
# again at each start-up was most of the wait after the demo had slept;
# loading the saved vectors takes about a second.
def _saved_vectors_path(document_id: str) -> Path:
    return SAMPLE_DOCS_DIR / ".vectors" / f"{document_id}.json"


# Offered on the page when the sample documents are loaded. Their search
# results are saved at build time too, so a click on one only waits for the
# LLM, not for seconds of reranking on a small CPU.
EXAMPLE_QUESTIONS = [
    "How many days a week can I work from home?",
    "Who signs off on buying a $60,000 machine?",
    "How often do I have to change my password?",
    "What is the capital of France?",
]


def _saved_examples_path() -> Path:
    return SAMPLE_DOCS_DIR / ".vectors" / "examples.json"


def _retrieval_settings() -> dict:
    """What a saved search result depends on, beyond the indexed content."""
    return {
        **_index_settings(),
        "retrieval_top_k": settings.retrieval_top_k,
        "rerank_top_n": settings.rerank_top_n,
        "use_reranker": settings.use_reranker,
        "reranker_model": settings.reranker_model if settings.use_reranker else "",
    }


def save_example_retrievals() -> int:
    """Run the example questions against the indexed sample documents and
    save the results. Call after _seed_sample_docs. Returns how many."""
    results = {}
    for question in EXAMPLE_QUESTIONS:
        chunks, retrieved = retrieve_chunks(question)
        results[question] = {"chunks": chunks, "retrieved_count": retrieved}
    path = _saved_examples_path()
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"settings": _retrieval_settings(), "results": results}))
    return len(results)


def _load_example_retrievals() -> None:
    path = _saved_examples_path()
    if not path.is_file():
        return
    saved = json.loads(path.read_text())
    if saved.get("settings") != _retrieval_settings():
        logger.info("Saved example searches are for other settings; not used")
        return
    for question, result in saved["results"].items():
        remember_retrieval(question, result["chunks"], result["retrieved_count"])
    logger.info("Loaded saved searches for %d example questions", len(saved["results"]))


def _index_settings() -> dict:
    """What the saved vectors depend on: change any of it and they are stale."""
    return {
        "embedding_model": settings.embedding_model,
        "chunk_tokens": settings.chunk_tokens,
        "chunk_overlap": settings.chunk_overlap,
    }


def save_sample_vectors() -> int:
    """Embed the sample PDFs and save the result. Returns the files saved."""
    saved = 0
    for pdf in sorted(SAMPLE_DOCS_DIR.glob("*.pdf")):
        content = pdf.read_bytes()
        chunks, vectors = _chunks_and_vectors(content, pdf.name)
        path = _saved_vectors_path(_document_id(content))
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"settings": _index_settings(), "chunks": chunks, "vectors": vectors}))
        saved += 1
    return saved


def _seed_sample_docs() -> None:
    """Index the bundled sample PDFs when the collection is empty."""
    qdrant = _get_qdrant()
    if count_points(qdrant, settings.qdrant_collection) > 0:
        return
    for pdf in sorted(SAMPLE_DOCS_DIR.glob("*.pdf")):
        content = pdf.read_bytes()
        document_id = _document_id(content)
        path = _saved_vectors_path(document_id)
        saved = json.loads(path.read_text()) if path.is_file() else None
        if saved and saved.get("settings") == _index_settings():
            count = upsert_chunks(
                qdrant, settings.qdrant_collection, saved["chunks"], saved["vectors"], document_id
            )
            how = "saved vectors"
        else:
            _, count = _index_pdf(content, pdf.name)
            how = "embedded now"
        logger.info("Seeded '%s' -> %d chunks (%s)", pdf.name, count, how)
    # Only valid for exactly the sample documents, so loaded right after them.
    _load_example_retrievals()


# Set once the models are loaded and the sample documents indexed. That work
# runs in the background, so the server answers as soon as it starts: a host
# waking it from sleep shows the page right away instead of a holding screen,
# and the page says it is getting ready. Questions wait for this.
_ready = threading.Event()


def _warm_up() -> None:
    try:
        if settings.preload_models:
            from app.ingestion.embedder import get_model
            from app.query.reranker import get_reranker

            get_model(settings.embedding_model)
            if settings.use_reranker:
                get_reranker(settings.reranker_model)
        if settings.seed_sample_docs:
            _seed_sample_docs()
        logger.info("Ready to answer questions")
    except Exception:
        # Questions still work: they load what they need on first use.
        logger.exception("Warm-up failed")
    finally:
        _ready.set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    qdrant = _get_qdrant()
    ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    _ready.clear()
    threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    logger.info("Service started | provider=%s reranker=%s", settings.llm_provider, settings.use_reranker)
    yield


app = FastAPI(title="RAG DocQA", version="1.2.0", lifespan=lifespan)
api = APIRouter()

# The endpoints below are plain `def`, not `async def`, on purpose. Embedding,
# reranking and the LLM call are blocking work that takes seconds. FastAPI runs
# a `def` endpoint in a worker thread, so other requests keep being served; the
# same code in an `async def` would freeze the whole server until it returned.


@api.get("/health", response_model=HealthResponse)
def health():
    qdrant = _get_qdrant()
    return HealthResponse(
        status="ok",
        qdrant="ok" if is_healthy(qdrant) else "unavailable",
        llm_provider=settings.llm_provider,
        ready=_ready.is_set(),
    )


@api.get("/documents", response_model=DocumentsResponse)
def documents():
    docs = list_documents(_get_qdrant(), settings.qdrant_collection)
    samples = {p.name for p in SAMPLE_DOCS_DIR.glob("*.pdf")}
    loaded = {d["filename"] for d in docs}
    return DocumentsResponse(
        documents=docs,
        uploads_open=not settings.ingest_api_key,
        ready=_ready.is_set(),
        examples=EXAMPLE_QUESTIONS if samples and samples <= loaded else [],
    )


@api.post("/ingest", response_model=IngestResponse)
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
        document_id, count = _index_pdf(content, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    logger.info("Ingested '%s' -> %d chunks | doc_id=%s", file.filename, count, document_id)
    return IngestResponse(document_id=document_id, chunks_indexed=count, filename=file.filename)


@api.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    # Just after a start, the sample documents may still be loading: wait
    # for them rather than answer from an empty index.
    if not _ready.wait(timeout=180):
        raise HTTPException(status_code=503, detail="Still starting up. Try again in a minute.")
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


app.include_router(api)
app.include_router(api, prefix="/api")


@app.get("/", include_in_schema=False)
def web_page():
    """The single-page UI, when it is shipped alongside the API."""
    if not WEB_PAGE.is_file():
        raise HTTPException(status_code=404, detail="No web page is bundled; see /docs for the API")
    return FileResponse(WEB_PAGE)
