"""Shared pieces the routes depend on: the LLM client, the Qdrant client and
the "ready" flag set once start-up work is done.

Routes call these through the module (`deps.get_llm()`), so tests can swap
them with monkeypatch.
"""

import threading

from app.config import settings
from app.llm.base import LLMClient
from app.llm.factory import make_llm
from app.store.qdrant_store import client_from_settings

_llm_client: LLMClient | None = None


def get_llm() -> LLMClient:
    """The configured LLM client, created on first use."""
    global _llm_client
    if _llm_client is None:
        _llm_client = make_llm(settings)
    return _llm_client


def get_qdrant():
    return client_from_settings()


# Set once the models are loaded and the sample documents indexed. That work
# runs in the background, so the server answers as soon as it starts: a host
# waking it from sleep shows the page right away instead of a holding screen,
# and the page says it is getting ready. Questions wait for this.
ready = threading.Event()
