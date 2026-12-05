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

# 8-bit copies of rerankers that fastembed only lists at full precision:
# the same repository, a quarter of the size. On a 512 MB server the full
# precision MiniLM-L-12 does not fit next to everything else.
# name -> (Hugging Face repository, file in it, size in GB)
QUANTIZED_RERANKERS = {
    "Xenova/ms-marco-MiniLM-L-12-v2-int8": (
        "Xenova/ms-marco-MiniLM-L-12-v2",
        "onnx/model_quantized.onnx",
        0.034,
    ),
}


def _register_quantized(model_name: str) -> None:
    from fastembed.common.model_description import ModelSource
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    if model_name not in QUANTIZED_RERANKERS:
        return
    if any(m["model"] == model_name for m in TextCrossEncoder.list_supported_models()):
        return
    repo, model_file, size = QUANTIZED_RERANKERS[model_name]
    TextCrossEncoder.add_custom_model(
        model_name, sources=ModelSource(hf=repo), model_file=model_file, size_in_gb=size
    )


def get_reranker(model_name: str) -> "TextCrossEncoder":
    global _RERANKER, _RERANKER_NAME
    if _RERANKER is None or _RERANKER_NAME != model_name:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # lazy, see embedder

        from app.config import settings
        from app.ingestion.embedder import runtime_options

        _register_quantized(model_name)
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
    # Copies, with the reranker's score attached: it says how relevant the
    # best passage is, which decides whether the question is worth an LLM call.
    top = [{**chunk, "rerank_score": float(score)} for score, chunk in scored[:top_n]]
    logger.info(
        "Reranked %d chunks -> kept top %d (best score=%.3f)",
        len(chunks),
        len(top),
        float(scored[0][0]) if scored else 0.0,
    )
    return top
