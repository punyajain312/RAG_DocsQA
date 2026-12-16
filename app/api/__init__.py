"""All API routes, combined into one router (mounted at / and /api in main.py).

The endpoints are plain `def`, not `async def`, on purpose. Embedding,
reranking and the LLM call are blocking work that takes seconds. FastAPI runs
a `def` endpoint in a worker thread, so other requests keep being served; the
same code in an `async def` would freeze the whole server until it returned.
"""

from fastapi import APIRouter

from app.api import documents, health, query

router = APIRouter()
router.include_router(health.router)
router.include_router(documents.router)
router.include_router(query.router)
