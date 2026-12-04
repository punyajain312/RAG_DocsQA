"""Answer gate: checks what the configured LLM does with retrieved context.

Needs an LLM (LLM_PROVIDER plus its key, or a local Ollama), so CI runs it
only when a key is configured. Run it with:

    QDRANT_PATH=:memory: pytest eval -m eval

EVAL_SAMPLE_SIZE limits how many answerable questions are asked (default 10).
Every unanswerable question is always asked: there are only a few, and
refusing them is the behaviour most worth protecting.
"""

import os

import pytest

from eval.common import index_sample_docs, load_golden_set
from eval.run_eval import answer_all, score_answers

pytestmark = pytest.mark.eval

SAMPLE_SIZE = int(os.environ.get("EVAL_SAMPLE_SIZE", "10"))


@pytest.fixture(scope="module")
def scores():
    from app.config import settings
    from app.store.qdrant_store import client_from_settings, count_points, ensure_collection

    qdrant = client_from_settings()
    ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    if count_points(qdrant, settings.qdrant_collection) == 0:
        index_sample_docs()

    items = load_golden_set()
    unanswerable = [i for i in items if not i.get("expected_source")]
    answerable = [i for i in items if i.get("expected_source")]
    # Take hard questions first: they are the ones a weaker setup gets wrong.
    answerable.sort(key=lambda i: i.get("difficulty") != "hard")
    return score_answers(answer_all(unanswerable + answerable[:SAMPLE_SIZE]))


def test_unanswerable_questions_are_refused(scores):
    rate = scores["refused_correctly"] / scores["unanswerable"]
    assert rate >= 0.80, f"Answered instead of refusing: {scores['wrongly_answered']}"


def test_answerable_questions_are_answered(scores):
    rate = scores["answered"] / scores["answerable"]
    assert rate >= 0.90, f"Refused instead of answering: {scores['wrongly_refused']}"


def test_answers_cite_the_page_the_answer_is_on(scores):
    rate = scores["right_page_among_sources"] / max(scores["answered"], 1)
    assert rate >= 0.90
