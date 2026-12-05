"""Groq LLM client — free-tier cloud inference, OpenAI-compatible API.

Get a free API key at console.groq.com (no credit card needed).
Default model: openai/gpt-oss-120b. Groq retires models over time; the
live list is at GET https://api.groq.com/openai/v1/models.
"""

import logging
import time

import httpx

from .base import LLMClient

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ATTEMPTS = 6
MAX_WAIT_SECONDS = 30.0


class GroqClient(LLMClient):
    def __init__(self, api_key: str, model: str = "openai/gpt-oss-120b", reasoning_effort: str = ""):
        self._api_key = api_key
        self._model = model
        # Only the gpt-oss models take low/medium/high; others reject it.
        self._reasoning_effort = reasoning_effort if "gpt-oss" in model else ""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        logger.debug("Calling Groq model '%s'", self._model)
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
        }
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        # The free tier allows only a few thousand tokens a minute. A 429 says
        # how long to wait, so wait and try again instead of failing the query.
        for attempt in range(MAX_ATTEMPTS):
            response = httpx.post(
                GROQ_API_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=body,
                timeout=60.0,
            )
            if response.status_code != 429 or attempt == MAX_ATTEMPTS - 1:
                break
            wait = _retry_after_seconds(response)
            logger.warning("Groq rate limit reached; retrying in %.0fs", wait)
            time.sleep(wait)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def _retry_after_seconds(response: httpx.Response) -> float:
    """How long a 429 asks us to wait, capped so a request cannot hang."""
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        wait = 5.0
    return min(max(wait, 1.0), MAX_WAIT_SECONDS)
