"""Local LLM through Ollama (https://ollama.com): free, unlimited, and note text never
leaves the machine. Implements the same LLMClient interface as GeminiClient.

Named ollama_client.py (not ollama.py) so it doesn't shadow the `ollama` package.
"""

import ollama

# Ollama's default context window is small and silently drops the start of long
# prompts. System prompt + schema + our longest notes (~4k tokens) fit in 16k.
CONTEXT_TOKENS = 16384


class OllamaClient:
    def __init__(self, host: str, model: str):
        self.client = ollama.Client(host=host)
        self.model = model
        self.model_name = f"ollama/{model}"  # also part of the cache key

    def generate(self, prompt: str, system: str, json_schema: dict | None = None) -> str:
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            format=json_schema,  # constrained decoding: output must match the schema
            think=False,  # skip qwen3's reasoning trace: faster, and we only want the JSON
            options={"temperature": 0, "seed": 42, "num_ctx": CONTEXT_TOKENS},
        )
        return response.message.content or ""
