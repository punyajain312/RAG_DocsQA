"""Build the LLM client the settings ask for."""

from .base import LLMClient


def make_llm(settings) -> LLMClient:
    """Return the client for settings.llm_provider.

    Raises RuntimeError when the provider needs an API key that is not set.
    The provider SDKs are imported here, so only the one in use is loaded.
    """
    provider = settings.llm_provider
    if provider == "groq":
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set (get one free at console.groq.com)")
        from .groq_client import GroqClient

        return GroqClient(settings.groq_api_key, settings.groq_model, settings.groq_reasoning_effort)
    if provider == "ollama":
        from .ollama_client import OllamaClient

        think = {"true": True, "false": False}.get(settings.ollama_think.strip().lower())
        return OllamaClient(settings.ollama_base_url, settings.ollama_model, think=think)
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    from .anthropic_client import AnthropicClient

    return AnthropicClient(settings.anthropic_api_key, settings.anthropic_model)
