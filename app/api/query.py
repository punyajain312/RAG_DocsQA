import logging

import httpx
from fastapi import APIRouter, HTTPException

from app import deps
from app.models import QueryRequest, QueryResponse
from app.query.pipeline import run_query

logger = logging.getLogger(__name__)
router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    # Just after a start, the sample documents may still be loading: wait
    # for them rather than answer from an empty index.
    if not deps.ready.wait(timeout=180):
        raise HTTPException(status_code=503, detail="Still starting up. Try again in a minute.")
    try:
        return run_query(req.question, deps.get_llm(), top_k=req.top_k)
    except RuntimeError as exc:
        # Misconfiguration on our side, such as a missing API key.
        raise HTTPException(status_code=503, detail=str(exc))
    except httpx.HTTPError as exc:
        # The LLM provider failed or timed out. Say so, without echoing its
        # response, which can contain request details.
        logger.error("LLM request failed: %s", exc)
        raise HTTPException(status_code=502, detail="The language model did not respond. Try again.")
