import hmac
import logging

from fastapi import APIRouter, File, Header, HTTPException, UploadFile

from app import deps, indexing, samples
from app.config import settings
from app.models import DocumentsResponse, IngestResponse
from app.store.qdrant_store import list_documents

logger = logging.getLogger(__name__)
router = APIRouter(tags=["documents"])


@router.get("/documents", response_model=DocumentsResponse)
def documents():
    docs = list_documents(deps.get_qdrant(), settings.qdrant_collection)
    sample_files = samples.sample_filenames()
    loaded = {d["filename"] for d in docs}
    return DocumentsResponse(
        documents=docs,
        uploads_open=not settings.ingest_api_key,
        ready=deps.ready.is_set(),
        examples=samples.EXAMPLE_QUESTIONS if sample_files and sample_files <= loaded else [],
    )


@router.post("/ingest", response_model=IngestResponse)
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
        document_id, count = indexing.index_pdf(content, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    logger.info("Ingested '%s' -> %d chunks | doc_id=%s", file.filename, count, document_id)
    return IngestResponse(document_id=document_id, chunks_indexed=count, filename=file.filename)
