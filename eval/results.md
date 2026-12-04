# Evaluation results

Run on 2026-12-04 over `data/*.pdf` with `eval/golden_set.jsonl`.
Reproduce with `python -m eval.run_eval` (see the README).

## Retrieval

Does the page that holds the answer reach the model? No LLM is involved,
so these numbers are exact and the same on every run.
Embeddings: `BAAI/bge-small-en-v1.5`. Reranker: `Xenova/ms-marco-MiniLM-L-12-v2-int8` (8-bit; the full-precision model scores the same).

| Questions | Retrieval | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| standard (27) | vector search only | 1.00 | 1.00 | 1.00 |
| standard (27) | with reranker | 1.00 | 1.00 | 1.00 |
| hard (18) | vector search only | 0.67 | 0.83 | 0.73 |
| hard (18) | with reranker | 0.94 | 1.00 | 0.97 |

Standard questions reuse the documents' wording. Hard questions are
paraphrased so they share few words with the page that answers them.
Hit@1: the right page is ranked first. Hit@5: it is among the
5 chunks given to the model. MRR: mean of 1/rank.

## Answers

Model: `groq / openai/gpt-oss-120b`, with the reranker on.

| Check | Result |
|---|---|
| Unanswerable questions refused | 8 of 8 |
| Answerable questions answered | 44 of 45 |
| Answers whose sources include the right page | 44 of 44 |

Wrongly refused:

- What auditing standards does the company follow?
