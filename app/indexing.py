"""PDF -> chunks -> vectors -> Qdrant. Used by the upload route and start-up."""

import hashlib

from app import deps
from app.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import embed_texts
from app.ingestion.parser import parse_pdf_bytes
from app.store.qdrant_store import upsert_chunks


def document_id(content: bytes) -> str:
    """The hash of the file's bytes: the same file always gets the same id,
    and an edited file gets a new one."""
    return hashlib.sha256(content).hexdigest()[:16]


def chunks_and_vectors(content: bytes, filename: str) -> tuple[list[dict], list[list[float]]]:
    """Parse, chunk and embed one PDF.

    Raises ValueError when the bytes are not a PDF with readable text.
    """
    pages = parse_pdf_bytes(content, filename)
    chunks = chunk_pages(pages, settings.chunk_tokens, settings.chunk_overlap)
    if not chunks:
        raise ValueError("No text could be extracted from the PDF")
    return chunks, embed_texts([c["text"] for c in chunks], settings.embedding_model)


def index_pdf(content: bytes, filename: str) -> tuple[str, int]:
    """Parse, chunk, embed and store one PDF. Returns (document id, chunks)."""
    chunks, vectors = chunks_and_vectors(content, filename)
    doc_id = document_id(content)
    count = upsert_chunks(deps.get_qdrant(), settings.qdrant_collection, chunks, vectors, doc_id)
    return doc_id, count


def index_settings() -> dict:
    """What stored vectors depend on: change any of it and they are stale."""
    return {
        "embedding_model": settings.embedding_model,
        "chunk_tokens": settings.chunk_tokens,
        "chunk_overlap": settings.chunk_overlap,
    }
