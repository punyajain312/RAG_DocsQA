"""Cross-encoder reranker: rescore (query, chunk) pairs and take top-N.

Runs on ONNX Runtime through fastembed, like the embedder.
"""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # imported for type hints only; see get_reranker
    from fastembed.rerank.cross_encoder import TextCrossEncoder

logger = logging.getLogger(__name__)

_RERANKER: "TextCrossEncoder | None" = None
_RERANKER_NAME: str = ""


def get_reranker(model_name: str) -> "TextCrossEncoder":
    global _RERANKER, _RERANKER_NAME
    if _RERANKER is None or _RERANKER_NAME != model_name:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # lazy, see embedder

        from app.config import settings
        from app.ingestion.embedder import runtime_options

        logger.info("Loading reranker model '%s'", model_name)
        _RERANKER = TextCrossEncoder(model_name, **runtime_options(settings.model_threads))
        _RERANKER_NAME = model_name
    return _RERANKER


def rerank(
    query: str,
    chunks: list[dict],
    model_name: str,
    top_n: int = 5,
) -> list[dict]:
    """Score each (query, chunk_text) pair, return top-n sorted by score."""
    if not chunks:
        return []

    from app.config import settings

    reranker = get_reranker(model_name)
    texts = [chunk["text"] for chunk in chunks]
    scores = list(reranker.rerank(query, texts, batch_size=settings.rerank_batch_size))

    scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    top = [chunk for _, chunk in scored[:top_n]]
    logger.info(
        "Reranked %d chunks -> kept top %d (best score=%.3f)",
        len(chunks),
        len(top),
        float(scored[0][0]) if scored else 0.0,
    )
    return top
