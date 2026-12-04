"""Chunk text -> dense vectors, using ONNX Runtime through fastembed.

fastembed runs the same BGE model as sentence-transformers, exported to ONNX,
so without PyTorch. The vectors match: retrieval scores are identical with
either library. What changes is the footprint: a smaller image, and a server
that fits in the 512 MB of a free instance.
"""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # imported for type hints only; see get_model
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

# BGE models are trained to see this instruction in front of a search query,
# and nothing in front of the passages being searched.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_MODEL: "TextEmbedding | None" = None
_MODEL_NAME: str = ""


def get_model(model_name: str) -> "TextEmbedding":
    global _MODEL, _MODEL_NAME
    if _MODEL is None or _MODEL_NAME != model_name:
        # Imported here, not at the top of the file, so the API can start and
        # be tested without the model library installed.
        from fastembed import TextEmbedding

        from app.config import settings

        logger.info("Loading embedding model '%s'", model_name)
        _MODEL = TextEmbedding(model_name, **runtime_options(settings.model_threads))
        _MODEL_NAME = model_name
    return _MODEL


def runtime_options(threads: int) -> dict:
    """ONNX Runtime options shared by the embedder and the reranker."""
    # ONNX Runtime normally keeps the memory of its largest batch for reuse.
    # Here that would be over 100 MB held for a moment's work, so it is off.
    options: dict = {"enable_cpu_mem_arena": False}
    if threads:
        options["threads"] = threads
    return options


def _normalised(vector) -> list[float]:
    norm = float((vector * vector).sum()) ** 0.5
    return (vector / norm).tolist() if norm else vector.tolist()


def embed_texts(texts: list[str], model_name: str) -> list[list[float]]:
    """Return a list of float vectors, one per input text."""
    if not texts:
        return []
    from app.config import settings

    model = get_model(model_name)
    return [_normalised(v) for v in model.embed(texts, batch_size=settings.embed_batch_size)]


def embed_query(query: str, model_name: str) -> list[float]:
    """Embed a single search query, with the instruction BGE expects."""
    model = get_model(model_name)
    vector = next(iter(model.embed([QUERY_PREFIX + query])))
    return _normalised(vector)
