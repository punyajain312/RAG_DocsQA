"""Orchestrates retrieve -> rerank -> prompt -> LLM for a single query."""

import logging
import time

from app.config import settings
from app.ingestion.embedder import embed_query
from app.llm.base import LLMClient
from app.models import Citation, QueryResponse
from app.query.reranker import rerank
from app.query.retriever import retrieve
from app.store.qdrant_store import client_from_settings

logger = logging.getLogger(__name__)

# What the model is told to say when the documents do not answer the question.
REFUSAL = "I don't have that in the provided documents."

SYSTEM_PROMPT = f"""You are a precise document assistant. Answer questions using ONLY the document excerpts provided below.

Rules:
1. Ground every claim in the provided context. Do not use outside knowledge.
2. If the context does not contain sufficient information to answer the question, respond with exactly: "{REFUSAL}"
3. After your answer, list the sources you used in the format: [Source: <filename>, Page <page>].
4. Be concise and factual."""


def _build_user_prompt(question: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Excerpt {i} | {chunk['source_filename']}, Page {chunk['page_number']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)
    return f"Context:\n{context}\n\nQuestion: {question}"


def is_refusal(answer: str) -> bool:
    """True when the answer is the fixed "not in the documents" sentence."""
    return answer.strip().strip('"').startswith(REFUSAL.rstrip("."))


def retrieve_chunks(
    question: str,
    top_k: int | None = None,
    use_reranker: bool | None = None,
) -> tuple[list[dict], int]:
    """The retrieval half of a query: embed, search, then rerank.

    Returns the chunks that would be given to the model, best first, and how
    many the vector search found before reranking. It is separate from
    run_query so retrieval can be measured without calling an LLM.
    """
    if use_reranker is None:
        use_reranker = settings.use_reranker

    query_vector = embed_query(question, settings.embedding_model)
    hits = retrieve(
        client_from_settings(),
        settings.qdrant_collection,
        query_vector,
        top_k=top_k or settings.retrieval_top_k,
    )
    if use_reranker and hits:
        final_chunks = rerank(question, hits, settings.reranker_model, top_n=settings.rerank_top_n)
    else:
        final_chunks = hits[: settings.rerank_top_n]
    return final_chunks, len(hits)


def run_query(
    question: str,
    llm_client: LLMClient,
    top_k: int | None = None,
) -> QueryResponse:
    """End-to-end query: embed -> retrieve -> rerank -> generate."""
    response, _ = answer_with_context(question, llm_client, top_k=top_k)
    return response


def answer_with_context(
    question: str,
    llm_client: LLMClient,
    top_k: int | None = None,
    use_reranker: bool | None = None,
) -> tuple[QueryResponse, list[dict]]:
    """run_query, plus the full chunks the model was shown.

    The API returns only a short snippet of each source. Evaluation needs the
    whole text the answer was written from, so it calls this instead.
    """
    t0 = time.time()

    final_chunks, retrieved_count = retrieve_chunks(question, top_k=top_k, use_reranker=use_reranker)
    reranked_count = len(final_chunks)

    # Generate
    user_prompt = _build_user_prompt(question, final_chunks)
    answer = llm_client.complete(SYSTEM_PROMPT, user_prompt)

    # The excerpts the model was given. When it said the documents do not
    # answer the question, none of them supported an answer, so none is cited.
    refused = is_refusal(answer)
    citations = [] if refused else [
        Citation(
            source=c["source_filename"],
            page=c["page_number"],
            chunk_id=c["chunk_id"],
            text_snippet=c["text"][:200].replace("\n", " "),
            text=c["text"],
        )
        for c in final_chunks
    ]

    elapsed = time.time() - t0
    logger.info(
        "Query done in %.2fs | retrieved=%d reranked=%d",
        elapsed, retrieved_count, reranked_count,
    )

    response = QueryResponse(
        answer=answer,
        citations=citations,
        retrieved_count=retrieved_count,
        reranked_count=reranked_count,
    )
    return response, final_chunks
