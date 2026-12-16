"""The bundled sample documents: indexing them at start-up, the vectors and
example searches saved at build time, and the background warm-up."""

import json
import logging
from pathlib import Path

from app import deps, indexing
from app.config import settings
from app.query.pipeline import remember_retrieval, retrieve_chunks
from app.store.qdrant_store import count_points, upsert_chunks

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = ROOT / "data"

# Offered on the page when the sample documents are loaded. Their search
# results are saved at build time too, so a click on one only waits for the
# LLM, not for seconds of reranking on a small CPU.
EXAMPLE_QUESTIONS = [
    "How many days a week can I work from home?",
    "Who signs off on buying a $60,000 machine?",
    "How often do I have to change my password?",
    "What is the capital of France?",
]


# Vectors of the sample PDFs, saved when the Docker image is built
# (scripts/save_sample_vectors.py). On a 0.1 CPU host, embedding every page
# again at each start-up was most of the wait after the demo had slept;
# loading the saved vectors takes about a second.
def _saved_vectors_path(document_id: str) -> Path:
    return SAMPLE_DOCS_DIR / ".vectors" / f"{document_id}.json"


def _saved_examples_path() -> Path:
    return SAMPLE_DOCS_DIR / ".vectors" / "examples.json"


def sample_filenames() -> set[str]:
    return {p.name for p in SAMPLE_DOCS_DIR.glob("*.pdf")}


def _retrieval_settings() -> dict:
    """What a saved search result depends on, beyond the indexed content."""
    return {
        **indexing.index_settings(),
        "retrieval_top_k": settings.retrieval_top_k,
        "rerank_top_n": settings.rerank_top_n,
        "use_reranker": settings.use_reranker,
        "reranker_model": settings.reranker_model if settings.use_reranker else "",
    }


def save_sample_vectors() -> int:
    """Embed the sample PDFs and save the result. Returns the files saved."""
    saved = 0
    for pdf in sorted(SAMPLE_DOCS_DIR.glob("*.pdf")):
        content = pdf.read_bytes()
        chunks, vectors = indexing.chunks_and_vectors(content, pdf.name)
        path = _saved_vectors_path(indexing.document_id(content))
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"settings": indexing.index_settings(), "chunks": chunks, "vectors": vectors}))
        saved += 1
    return saved


def save_example_retrievals() -> int:
    """Run the example questions against the indexed sample documents and
    save the results. Call after seed_sample_docs. Returns how many."""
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


def seed_sample_docs() -> None:
    """Index the bundled sample PDFs when the collection is empty."""
    qdrant = deps.get_qdrant()
    if count_points(qdrant, settings.qdrant_collection) > 0:
        return
    for pdf in sorted(SAMPLE_DOCS_DIR.glob("*.pdf")):
        content = pdf.read_bytes()
        doc_id = indexing.document_id(content)
        path = _saved_vectors_path(doc_id)
        saved = json.loads(path.read_text()) if path.is_file() else None
        if saved and saved.get("settings") == indexing.index_settings():
            count = upsert_chunks(qdrant, settings.qdrant_collection, saved["chunks"], saved["vectors"], doc_id)
            how = "saved vectors"
        else:
            _, count = indexing.index_pdf(content, pdf.name)
            how = "embedded now"
        logger.info("Seeded '%s' -> %d chunks (%s)", pdf.name, count, how)
    # Only valid for exactly the sample documents, so loaded right after them.
    _load_example_retrievals()


def warm_up() -> None:
    """Load models and seed the samples in the background, then mark ready."""
    try:
        if settings.preload_models:
            from app.ingestion.embedder import get_model
            from app.query.reranker import get_reranker

            get_model(settings.embedding_model)
            if settings.use_reranker:
                get_reranker(settings.reranker_model)
        if settings.seed_sample_docs:
            seed_sample_docs()
        logger.info("Ready to answer questions")
    except Exception:
        # Questions still work: they load what they need on first use.
        logger.exception("Warm-up failed")
    finally:
        deps.ready.set()
