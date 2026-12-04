"""Evaluate the pipeline on the golden set and write eval/results.md.

Three parts, each cheaper than the next:

1. Retrieval (no LLM): where the page holding the answer lands, with and
   without the reranker. Exact and repeatable.
2. Answers (the configured LLM): whether unanswerable questions are refused
   and answerable ones are answered and cite the right page.
3. RAGAS (the configured LLM as judge), only with --ragas N: faithfulness,
   answer relevancy and context recall on the first N answerable questions.

Usage:
    python -m eval.run_eval                # parts 1 and 2
    python -m eval.run_eval --no-llm       # part 1 only
    python -m eval.run_eval --ragas 10     # all three
"""

import argparse
from datetime import date
from pathlib import Path

from eval.common import index_sample_docs, load_golden_set
from eval.retrieval_eval import measure, split_by_difficulty

RESULTS_PATH = Path(__file__).parent / "results.md"

RAGAS_THRESHOLDS = {"faithfulness": 0.85, "answer_relevancy": 0.80, "context_recall": 0.80}


def answer_all(items: list[dict]) -> list[dict]:
    """Run every question through the full pipeline with the configured LLM."""
    from app.config import settings
    from app.llm.factory import make_llm
    from app.query.pipeline import answer_with_context, is_refusal

    llm = make_llm(settings)
    rows = []
    for i, item in enumerate(items, 1):
        print(f"  [{i}/{len(items)}] {item['question'][:70]}")
        response, chunks = answer_with_context(item["question"], llm)
        rows.append(
            {
                **item,
                "answer": response.answer,
                "refused": is_refusal(response.answer),
                "contexts": [c["text"] for c in chunks],
                "cited": [(c.source, c.page) for c in response.citations],
            }
        )
    return rows


def score_answers(rows: list[dict]) -> dict:
    """Refusal and citation rates. Needs no judge: both are exact checks."""
    unanswerable = [r for r in rows if not r.get("expected_source")]
    answerable = [r for r in rows if r.get("expected_source")]
    answered = [r for r in answerable if not r["refused"]]
    cited_right = [
        r for r in answered if (r["expected_source"], r["expected_page"]) in r["cited"]
    ]
    return {
        "unanswerable": len(unanswerable),
        "refused_correctly": sum(1 for r in unanswerable if r["refused"]),
        "answerable": len(answerable),
        "answered": len(answered),
        "wrongly_refused": [r["question"] for r in answerable if r["refused"]],
        "wrongly_answered": [r["question"] for r in unanswerable if not r["refused"]],
        "right_page_among_sources": len(cited_right),
    }


def judge_models():
    """The LLM and embedding model RAGAS should judge with.

    RAGAS defaults to OpenAI. This points it at the provider the app itself
    is configured for, so no extra account is needed.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    from app.config import settings

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        chat = ChatAnthropic(
            model=settings.anthropic_model, api_key=settings.anthropic_api_key, temperature=0
        )
    else:
        # Groq and Ollama both speak the OpenAI chat API.
        from langchain_openai import ChatOpenAI

        if settings.llm_provider == "groq":
            base_url, key, model = (
                "https://api.groq.com/openai/v1", settings.groq_api_key, settings.groq_model
            )
        else:
            base_url, key, model = (
                f"{settings.ollama_base_url.rstrip('/')}/v1", "ollama", settings.ollama_model
            )
        chat = ChatOpenAI(base_url=base_url, api_key=key, model=model, temperature=0)

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(embeddings)


def compute_ragas(rows: list[dict]) -> dict:
    """RAGAS scores for answered questions. Slow: several judge calls each."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_recall, faithfulness

    llm, embeddings = judge_models()
    dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in rows],
            "answer": [r["answer"] for r in rows],
            "contexts": [r["contexts"] for r in rows],
            "ground_truth": [r["ground_truth"] for r in rows],
        }
    )
    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
        llm=llm,
        embeddings=embeddings,
    ).to_pandas()
    return {
        name: round(float(scores[name].mean()), 4)
        for name in ("faithfulness", "answer_relevancy", "context_recall")
    }


def llm_label() -> str:
    from app.config import settings

    model = {
        "groq": settings.groq_model,
        "ollama": settings.ollama_model,
        "anthropic": settings.anthropic_model,
    }.get(settings.llm_provider, "?")
    return f"{settings.llm_provider} / {model}"


def write_results(retrieval: dict, answers: dict | None, ragas: dict | None, ragas_n: int) -> str:
    from app.config import settings

    top_n = settings.rerank_top_n
    lines = [
        "# Evaluation results",
        "",
        f"Run on {date.today().isoformat()} over `data/*.pdf` with `eval/golden_set.jsonl`.",
        "Reproduce with `python -m eval.run_eval` (see the README).",
        "",
        "## Retrieval",
        "",
        "Does the page that holds the answer reach the model? No LLM is involved,",
        "so these numbers are exact and the same on every run.",
        f"Embeddings: `{settings.embedding_model}`. Reranker: `{settings.reranker_model}`.",
        "",
        f"| Questions | Retrieval | Hit@1 | Hit@{top_n} | MRR |",
        "|---|---|---|---|---|",
    ]
    for group, by_mode in retrieval.items():
        for mode, m in by_mode.items():
            lines.append(
                f"| {group} ({m['questions']}) | {mode} | {m['hit_at_1']:.2f} "
                f"| {m[f'hit_at_{top_n}']:.2f} | {m['mrr']:.2f} |"
            )
    lines += [
        "",
        "Standard questions reuse the documents' wording. Hard questions are",
        "paraphrased so they share few words with the page that answers them.",
        f"Hit@1: the right page is ranked first. Hit@{top_n}: it is among the",
        f"{top_n} chunks given to the model. MRR: mean of 1/rank.",
    ]

    if answers:
        lines += [
            "",
            "## Answers",
            "",
            f"Model: `{llm_label()}`, with the reranker on.",
            "",
            "| Check | Result |",
            "|---|---|",
            f"| Unanswerable questions refused | {answers['refused_correctly']} of {answers['unanswerable']} |",
            f"| Answerable questions answered | {answers['answered']} of {answers['answerable']} |",
            f"| Answers whose sources include the right page | {answers['right_page_among_sources']} of {answers['answered']} |",
        ]
        for title, key in (("Wrongly refused", "wrongly_refused"), ("Answered but should have refused", "wrongly_answered")):
            if answers[key]:
                lines += ["", f"{title}:", ""] + [f"- {q}" for q in answers[key]]

    if ragas:
        lines += [
            "",
            "## RAGAS",
            "",
            f"First {ragas_n} answerable questions, judged by `{llm_label()}`.",
            "A different judge model gives different scores.",
            "",
            "| Metric | Score | Threshold |",
            "|---|---|---|",
        ]
        lines += [f"| {k} | {v:.2f} | {RAGAS_THRESHOLDS[k]} |" for k, v in ragas.items()]

    text = "\n".join(lines) + "\n"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-llm", action="store_true", help="retrieval metrics only")
    parser.add_argument("--ragas", type=int, default=0, metavar="N", help="also run RAGAS on N questions")
    parser.add_argument("--output", default=str(RESULTS_PATH))
    args = parser.parse_args()

    from app.config import settings
    from app.store.qdrant_store import client_from_settings, count_points, ensure_collection

    qdrant = client_from_settings()
    ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    if count_points(qdrant, settings.qdrant_collection) == 0:
        print(f"Indexed {index_sample_docs()} chunks from data/")

    items = load_golden_set()

    print("\nRetrieval...")
    retrieval = {
        group: {
            "vector search only": measure(group_items, use_reranker=False),
            "with reranker": measure(group_items, use_reranker=True),
        }
        for group, group_items in split_by_difficulty(items).items()
    }

    answers = ragas = None
    if not args.no_llm:
        print(f"\nAnswers with {llm_label()}...")
        rows = answer_all(items)
        answers = score_answers(rows)
        if args.ragas:
            answered = [r for r in rows if r.get("expected_source") and not r["refused"]]
            print(f"\nRAGAS on {min(args.ragas, len(answered))} answers...")
            ragas = compute_ragas(answered[: args.ragas])

    text = write_results(retrieval, answers, ragas, args.ragas)
    Path(args.output).write_text(text)
    print("\n" + text)
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
