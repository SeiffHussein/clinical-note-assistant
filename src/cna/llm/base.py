"""The one interface every LLM provider implements.

Code that needs an LLM (extraction, RAG) depends only on this Protocol, never on a
specific SDK. Swapping Gemini for another provider = one new class + one line in
factory.py. `Protocol` means "anything with these methods" (structural typing): the
providers don't need to inherit from it.
"""

from typing import Protocol


class LLMClient(Protocol):
    model_name: str

    def generate(self, prompt: str, system: str, json_schema: dict | None = None) -> str:
        """Return the model's text reply.

        If json_schema is given, the provider must ask the model for JSON matching it.
        The caller still validates the result: providers can return invalid JSON.
        """
        ...
