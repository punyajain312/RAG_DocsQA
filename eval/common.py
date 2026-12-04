"""What the evaluation scripts and tests share."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.jsonl"


def load_golden_set(sample: int | None = None) -> list[dict]:
    """The golden questions. `sample` keeps only the first N."""
    with open(GOLDEN_SET_PATH) as f:
        items = [json.loads(line) for line in f if line.strip()]
    return items[:sample] if sample else items


def index_sample_docs() -> int:
    """Index data/*.pdf into the configured Qdrant. Returns the chunk count."""
    from app.config import settings
    from app.ingestion.chunker import chunk_pages
    from app.ingestion.embedder import embed_texts
    from app.ingestion.parser import parse_pdf_bytes
    from app.store.qdrant_store import client_from_settings, ensure_collection, upsert_chunks

    qdrant = client_from_settings()
    ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    total = 0
    for pdf in sorted((ROOT / "data").glob("*.pdf")):
        pages = parse_pdf_bytes(pdf.read_bytes(), pdf.name)
        chunks = chunk_pages(pages, settings.chunk_tokens, settings.chunk_overlap)
        vectors = embed_texts([c["text"] for c in chunks], settings.embedding_model)
        total += upsert_chunks(qdrant, settings.qdrant_collection, chunks, vectors)
    return total
