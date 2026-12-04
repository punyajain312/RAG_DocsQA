"""Retrieval gate: fails the build when the right page stops reaching the model.

Needs the embedding and reranker models but no LLM and no API key, so it can
run on every push. Run it with:

    QDRANT_PATH=:memory: pytest eval -m retrieval
"""

import pytest

from eval.common import index_sample_docs, load_golden_set
from eval.retrieval_eval import measure, split_by_difficulty

pytestmark = pytest.mark.retrieval


@pytest.fixture(scope="module")
def groups():
    from app.config import settings
    from app.store.qdrant_store import client_from_settings, count_points, ensure_collection

    qdrant = client_from_settings()
    ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    if count_points(qdrant, settings.qdrant_collection) == 0:
        index_sample_docs()
    return split_by_difficulty(load_golden_set())


@pytest.fixture(scope="module")
def hard_vector(groups):
    return measure(groups["hard"], use_reranker=False)


@pytest.fixture(scope="module")
def hard_reranked(groups):
    return measure(groups["hard"], use_reranker=True)


def test_standard_questions_find_their_page_first(groups):
    result = measure(groups["standard"], use_reranker=True)
    assert result["hit_at_1"] >= 0.95, result["misses"]


def test_hard_questions_reach_the_model_after_reranking(hard_reranked):
    # Every paraphrased question must have its page among the chunks the
    # model is given; otherwise it cannot answer however good the LLM is.
    assert hard_reranked["hit_at_5"] >= 0.90, hard_reranked["misses"]
    assert hard_reranked["hit_at_1"] >= 0.75


def test_reranker_does_not_make_hard_questions_worse(hard_vector, hard_reranked):
    # The reranker costs a model call per chunk. If it stops improving the
    # ranking on the questions that need it, it should not be in the pipeline.
    assert hard_reranked["mrr"] >= hard_vector["mrr"]
