# RAG DocQA — Enterprise Document Q&A with Grounded Citations

Upload PDFs, ask questions in plain English, and get answers that are drawn only from those documents, with the page each one came from. When the documents don't contain the answer, it says so instead of guessing.

[![CI](https://img.shields.io/github/actions/workflow/status/punyajain312/RAG_DocsQA/ci.yml?label=CI)](https://github.com/punyajain312/RAG_DocsQA/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-red)](https://qdrant.tech/)

---

## What it does

| Step | Detail |
|---|---|
| Upload a PDF | Text is extracted, split into 500-token chunks, embedded with `BAAI/bge-small-en-v1.5` and stored in Qdrant |
| Ask a question | Question is embedded → top-20 chunks retrieved → reranked by `BAAI/bge-reranker-base` → top-5 sent to the LLM |
| Get an answer | The LLM (Groq, Claude or a local Ollama model) answers **only from the retrieved context**; if the answer isn't in the docs it says so |
| Citations | Every response includes filename, page number, and text snippet for each source used |

---

## Architecture

```
                         INGESTION PIPELINE
  ┌──────────┐   pages   ┌─────────┐  chunks  ┌──────────┐  vectors  ┌────────┐
  │  PDF     │ ────────► │ chunker │ ────────► │ embedder │ ────────► │Qdrant  │
  │ (upload) │           │tiktoken │           │ BGE-small│           │(cosine)│
  └──────────┘           └─────────┘           └──────────┘           └────────┘

                         QUERY PIPELINE
  ┌──────────┐  vector   ┌──────────┐  top-20  ┌──────────┐  top-5   ┌───────┐
  │ Question │ ────────► │ Qdrant   │ ────────► │ BGE      │ ───────► │ LLM   │
  │          │           │ search   │           │reranker  │          │Claude │
  └──────────┘           └──────────┘           └──────────┘          └───────┘
                                                                           │
                                                                    answer + citations

                         EVALUATION LAYER
  ┌────────────────────────────────────────────────┐
  │  golden_set.jsonl (53 questions, 8 unanswerable)│
  │  ├── retrieval_eval.py → Hit@1, Hit@5, MRR      │
  │  ├── run_eval.py       → eval/results.md        │
  │  └── test_*.py         → pytest gates in CI     │
  └──────────────────────────────────────────────┘
```

---

## Quickstart (local, Docker)

### Prerequisites
- Docker + Docker Compose
- A free [Groq API key](https://console.groq.com/), an [Anthropic API key](https://console.anthropic.com/), **or** [Ollama](https://ollama.ai/) running locally

```bash
# 1. Clone and configure
git clone https://github.com/punyajain312/RAG_DocsQA.git
cd RAG_DocsQA
cp .env.example .env
# Open .env and set GROQ_API_KEY (or another provider)

# 2. Start all services (Qdrant + API + UI)
docker compose up --build

# 3. Open the UI
open http://localhost:8501

# 4. Or use the API directly
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/employee_handbook.pdf"

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the notice period for resignation?"}'
```

### Without Docker

Qdrant can run embedded in the API process, so one command starts everything, with the sample documents already indexed:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
QDRANT_PATH=:memory: SEED_SAMPLE_DOCS=true uvicorn app.main:app
# The web page is at http://localhost:8000 and the API docs at /docs
```

**Sample `/query` response:**
```json
{
  "answer": "Employees must provide at least two weeks written notice before resigning.",
  "citations": [
    {
      "source": "employee_handbook.pdf",
      "page": 5,
      "chunk_id": "a3f2b1c0",
      "text_snippet": "...provide at least two weeks written notice before resigning..."
    }
  ],
  "retrieved_count": 20,
  "reranked_count": 5
}
```

---

## Evaluation

The golden set has 53 questions over the three sample documents. Each one records the page its answer is on, or that it has no answer:

- **27 standard** questions, which reuse the documents' wording.
- **18 hard** questions, paraphrased so they share few words with the page that answers them ("How long do I have to challenge a warning I was given?" for a page about appealing disciplinary decisions).
- **8 unanswerable** questions, which the system must refuse.

### Results

Full output is in [`eval/results.md`](eval/results.md).

**Retrieval** (no LLM involved, so exact and the same on every run):

| Questions | Retrieval | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| standard (27) | vector search only | 1.00 | 1.00 | 1.00 |
| standard (27) | with reranker | 1.00 | 1.00 | 1.00 |
| hard (18) | vector search only | 0.67 | 0.83 | 0.73 |
| hard (18) | with reranker | 0.83 | 1.00 | 0.90 |

Hit@1 means the right page is ranked first; Hit@5 means it is among the five chunks the model is given.

What this shows: when a question repeats the document's words, vector search alone is enough. When it is paraphrased, vector search loses the right page entirely for 3 of 18 questions, and the reranker brings all of them back into the model's context. The corpus is small (69 chunks) and 18 questions is a small sample, so read the hard-set numbers as a direction, not a precise figure.

**Answers** (reranker on, local `qwen3:14b` through Ollama):

| Check | Result |
|---|---|
| Unanswerable questions refused | 8 of 8 |
| Answerable questions answered | 45 of 45 |

### Run it yourself

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Retrieval only: no LLM, no key, no Qdrant server
QDRANT_PATH=:memory: python -m eval.run_eval --no-llm

# Retrieval and answers, with whichever LLM .env configures
QDRANT_PATH=:memory: python -m eval.run_eval

# Also RAGAS faithfulness, answer relevancy and context recall on 10 questions
pip install -r requirements-eval.txt
QDRANT_PATH=:memory: python -m eval.run_eval --ragas 10
```

`QDRANT_PATH=:memory:` runs Qdrant embedded in the Python process and indexes `data/*.pdf` first. Leave it out to use a running Qdrant server instead.

RAGAS uses the configured LLM as its judge, and each question costs several judge calls, so it is opt-in and not part of CI. No RAGAS scores are published here yet.

---

## Running Tests

```bash
# Unit and API tests. No PyTorch, no LLM key, no running Qdrant: about a second.
pip install -r requirements-test.txt
pytest tests/ -v

# Retrieval gate: needs the models (full requirements), no LLM
QDRANT_PATH=:memory: pytest eval -m retrieval -v

# Answer gate: needs an LLM (a key in .env, or a local Ollama)
QDRANT_PATH=:memory: pytest eval -m eval -v
```

The API tests run the real FastAPI app against a real in-memory Qdrant and parse real PDFs. Only two things are faked, because they need a model download or an API key: the embedding model (a bag-of-words stand-in, so matching text still ranks first) and the LLM. They cover:

- ingesting the same file twice does not duplicate it, and a new version replaces the old one
- the page that answers a question is retrieved and cited
- no sources are cited when the model says the documents don't answer the question
- non-PDFs, unreadable PDFs, oversized files and a missing ingest key are refused
- an LLM outage is reported as `502` without leaking the provider's error
- a rate-limited Groq call waits and retries

CI runs three jobs on every push:

1. **Lint** with ruff.
2. **Tests**: the unit and API tests above.
3. **Evaluation gate**: the retrieval gate always runs, and fails the build if a hard question's page stops reaching the model or the reranker stops helping. The answer gate (refusals, answers, cited pages) runs on `main` when a `GROQ_API_KEY` or `ANTHROPIC_API_KEY` repository secret is set, and is skipped when neither is.

## Behaviour worth knowing

- **Re-uploading replaces.** Each chunk's id in Qdrant is derived from the file name and the chunk, not random, and a file's old chunks are removed before its new ones are written. Uploading a file again, edited or not, never leaves duplicates or stale pages behind.
- **Endpoints do not block each other.** Embedding, reranking and the LLM call are blocking work that takes seconds. The endpoints are plain `def`, so FastAPI runs each request in a worker thread and the server keeps answering others.
- **Limits.** PDFs over `MAX_UPLOAD_MB` (20 by default) are refused with `413`. If `INGEST_API_KEY` is set, `POST /ingest` requires it in an `X-API-Key` header. Set it on any public deployment; asking questions stays open.
- **Heavy imports are lazy.** PyTorch is imported when the first document is embedded, not when the app starts.

---

## Deployment

The demo runs as one container on a free Hugging Face Space. FastAPI serves both the API and the web page, Qdrant runs embedded and in memory inside the same process, and the three sample PDFs are indexed at start-up. The only outside service is the LLM (Groq's free tier).

```bash
pip install huggingface_hub
HF_TOKEN=hf_... GROQ_API_KEY=gsk_... python scripts/deploy_hf_space.py
```

The script creates the Space, sets its variables (`LLM_PROVIDER=groq`, `QDRANT_PATH=:memory:`, `SEED_SAMPLE_DOCS=true`) and secrets, uploads the code and prints the URL. The first build takes about 10 minutes because both models are baked into the image.

On the public demo, uploads need the key the script prints (`X-API-Key` header), so visitors can ask questions but cannot add documents. The index lives in memory: a restart rebuilds it from the sample PDFs and drops anything uploaded since.

For real use, run Qdrant as a server (`docker compose up`, or Qdrant Cloud through `QDRANT_URL` and `QDRANT_API_KEY`) so the index survives restarts and can be shared by more than one API process.

---

## Design Decisions

### Two-stage retrieval: bi-encoder speed vs cross-encoder accuracy
Dense vector search (bi-encoder) is fast but approximate — it ranks by semantic similarity in embedding space, not true relevance. The cross-encoder reranker (`BAAI/bge-reranker-base`) reads each `(query, chunk)` pair jointly, capturing fine-grained interaction. The two-stage approach, vector search for 20 candidates and then the reranker for the top 5, keeps the expensive model to 20 pairs per question. Whether it earns its cost is measured, not assumed: see the hard-question rows under [Evaluation](#evaluation).

### RAG vs fine-tuning
Fine-tuning bakes knowledge into weights, making it stale the moment documents change and providing no citation trail. RAG keeps knowledge in the vector store, so ingest a new PDF and it's immediately queryable with full provenance.

### Chunk size rationale
500-token chunks balance context richness (too-small chunks miss cross-sentence context) against retrieval noise (too-large chunks dilute relevance scores). The 50-token overlap prevents information loss at boundaries.

### How refusal works
The system prompt instructs the LLM to answer **only from the provided context excerpts** and to respond verbatim with `"I don't have that in the provided documents."` when evidence is absent. This is enforced at prompt level, and the code treats that exact sentence as a refusal: no sources are returned with it. The evaluation checks it on the 8 unanswerable golden-set questions.

### Provider abstraction
`app/llm/base.py` defines a `LLMClient` interface with one method. `AnthropicClient`, `GroqClient` and `OllamaClient` implement it, and `app/llm/factory.py` picks one from `LLM_PROVIDER`. The same code runs against a hosted API or a fully local model.

---

## Project Structure

```
app/
├── ingestion/    # PDF parsing (PyMuPDF), chunking (tiktoken), embedding (BGE)
├── query/        # Retriever, cross-encoder reranker, query pipeline
├── store/        # Qdrant client: server, cloud or embedded
├── llm/          # LLMClient interface; Anthropic, Groq and Ollama clients; factory
├── ui/           # Optional Streamlit frontend
├── models.py     # Pydantic request/response models
├── config.py     # All settings via environment variables
└── main.py       # FastAPI app: /ingest, /query, /health, and the web page at /

eval/
├── golden_set.jsonl    # 53 questions: 27 standard, 18 hard, 8 unanswerable
├── retrieval_eval.py   # Hit@1, Hit@5 and MRR with and without the reranker
├── run_eval.py         # Retrieval, answer checks and optional RAGAS; writes results.md
├── results.md          # The latest committed results
├── test_retrieval.py   # CI gate on retrieval (no LLM)
└── test_eval.py        # CI gate on answers (needs an LLM)

scripts/
├── create_sample_docs.py   # Generates the 3 sample PDFs
├── ingest_docs.py          # Indexes data/*.pdf without the API
└── deploy_hf_space.py      # Deploys the demo to a Hugging Face Space

tests/
├── test_unit.py   # Chunker and parser
└── test_api.py    # The API end to end, with a fake embedding model and LLM

frontend/
└── index.html     # Single-page UI, served by the API at /
```
