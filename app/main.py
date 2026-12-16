"""RAG DocQA: create the app and run it.

    uvicorn app.main:app

Routes live in app/api/, the shared clients in app/deps.py, document indexing
in app/indexing.py and sample-document start-up work in app/samples.py.

Every endpoint is served twice: at the root (/query) and under /api
(/api/query). The bundled web page calls the /api paths, so one process can
serve both the page and the API without a proxy in front of it.
"""

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app import deps, samples
from app.api import router
from app.config import settings
from app.store.qdrant_store import ensure_collection

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

WEB_PAGE = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_collection(deps.get_qdrant(), settings.qdrant_collection, settings.embedding_dim)
    deps.ready.clear()
    threading.Thread(target=samples.warm_up, name="warm-up", daemon=True).start()
    logger.info("Service started | provider=%s reranker=%s", settings.llm_provider, settings.use_reranker)
    yield


app = FastAPI(title="RAG DocQA", version="1.2.0", lifespan=lifespan)
app.include_router(router)
app.include_router(router, prefix="/api")


@app.get("/", include_in_schema=False)
def web_page():
    """The single-page UI, when it is shipped alongside the API."""
    if not WEB_PAGE.is_file():
        raise HTTPException(status_code=404, detail="No web page is bundled; see /docs for the API")
    return FileResponse(WEB_PAGE)
