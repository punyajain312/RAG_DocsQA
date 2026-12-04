"""Measure retrieval alone: does the right page reach the model?

No LLM is involved, so the numbers are exact, repeatable and free to compute.
For every golden question that has an answer, the page the answer is on is
known. This checks where that page lands among the chunks the model would be
given, once with the reranker and once with vector search alone.

Usage:
    QDRANT_PATH=:memory: python -m eval.retrieval_eval
"""

from eval.common import index_sample_docs, load_golden_set


def _rank_of_expected(chunks: list[dict], source: str, page: int) -> int | None:
    """1-based position of the first chunk from the expected page, or None."""
    for position, chunk in enumerate(chunks, 1):
        if chunk["source_filename"] == source and chunk["page_number"] == page:
            return position
    return None


def split_by_difficulty(items: list[dict]) -> dict[str, list[dict]]:
    """The golden set as {"standard": [...], "hard": [...]}.

    Standard questions reuse the wording of the documents. Hard ones are
    paraphrased, so they share few words with the page that answers them.
    """
    groups: dict[str, list[dict]] = {"standard": [], "hard": []}
    for item in items:
        groups[item.get("difficulty", "standard")].append(item)
    return groups


def measure(items: list[dict], use_reranker: bool) -> dict:
    """Retrieval metrics over the answerable questions in `items`."""
    from app.config import settings
    from app.query.pipeline import retrieve_chunks

    answerable = [i for i in items if i.get("expected_source")]
    ranks: list[int | None] = []
    misses: list[str] = []
    for item in answerable:
        chunks, _ = retrieve_chunks(item["question"], use_reranker=use_reranker)
        rank = _rank_of_expected(chunks, item["expected_source"], item["expected_page"])
        ranks.append(rank)
        if rank is None:
            misses.append(item["question"])

    n = len(answerable)
    top_n = settings.rerank_top_n
    return {
        "questions": n,
        "hit_at_1": round(sum(1 for r in ranks if r == 1) / n, 4),
        f"hit_at_{top_n}": round(sum(1 for r in ranks if r is not None) / n, 4),
        "mrr": round(sum(1 / r for r in ranks if r is not None) / n, 4),
        "misses": misses,
    }


def main() -> None:
    from app.config import settings
    from app.store.qdrant_store import client_from_settings, count_points, ensure_collection

    qdrant = client_from_settings()
    ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    if count_points(qdrant, settings.qdrant_collection) == 0:
        print(f"Indexed {index_sample_docs()} chunks from data/")

    for name, items in split_by_difficulty(load_golden_set()).items():
        for label, use_reranker in (("vector search only", False), ("with reranker", True)):
            result = measure(items, use_reranker)
            print(f"\n{name} questions, {label}:")
            for key, value in result.items():
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
