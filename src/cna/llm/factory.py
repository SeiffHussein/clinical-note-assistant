"""Pick the LLM client from settings (LLM_PROVIDER in .env)."""

from cna.config import Settings, get_settings
from cna.llm.base import LLMClient
from cna.llm.cache import CachedLLM


def get_llm(settings: Settings | None = None, use_cache: bool = True) -> LLMClient:
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()

    if provider == "gemini":
        if settings.gemini_api_key is None:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add it.")
        from cna.llm.gemini import GeminiClient  # import the SDK only when it's used

        client: LLMClient = GeminiClient(
            settings.gemini_api_key.get_secret_value(), settings.gemini_model
        )
    elif provider == "ollama":
        from cna.llm.ollama_client import OllamaClient

        client = OllamaClient(settings.ollama_host, settings.ollama_model)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}. Supported: gemini, ollama")

    if use_cache:
        client = CachedLLM(client, settings.data_dir / "cache" / "llm")
    return client
