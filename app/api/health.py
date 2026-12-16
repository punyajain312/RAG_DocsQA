from fastapi import APIRouter

from app import deps
from app.config import settings
from app.models import HealthResponse
from app.store.qdrant_store import is_healthy

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        qdrant="ok" if is_healthy(deps.get_qdrant()) else "unavailable",
        llm_provider=settings.llm_provider,
        ready=deps.ready.is_set(),
    )
