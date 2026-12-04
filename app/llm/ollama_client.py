"""Ollama local LLM client: runs on your own machine, no API key."""

import logging
import re

import httpx

from .base import LLMClient

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class OllamaClient(LLMClient):
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        think: bool | None = None,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._think = think

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        logger.debug("Calling Ollama model '%s'", self._model)
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0},
        }
        if self._think is not None:
            payload["think"] = self._think
        response = httpx.post(
            f"{self._base_url}/api/chat",
            json=payload,
            timeout=300.0,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        # Some models write their reasoning inline; it is not part of the answer.
        return _THINK_BLOCK.sub("", content).strip()
