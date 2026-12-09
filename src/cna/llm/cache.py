"""Disk cache around any LLMClient.

Same (model, system, prompt, schema) -> same reply, read from disk instead of the API.
Why: re-running an evaluation costs nothing and gives identical numbers, and we stay
under free-tier rate limits. Change the prompt (or its version) and the key changes,
so stale answers are never reused.
"""

import hashlib
import json
from pathlib import Path

from cna.llm.base import LLMClient


class CachedLLM:
    def __init__(self, inner: LLMClient, cache_dir: Path):
        self.inner = inner
        self.model_name = inner.model_name
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, prompt: str, system: str, json_schema: dict | None) -> str:
        payload = json.dumps([self.model_name, system, prompt, json_schema], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def generate(self, prompt: str, system: str, json_schema: dict | None = None) -> str:
        path = self.cache_dir / f"{self._key(prompt, system, json_schema)}.json"
        if path.exists():
            return json.loads(path.read_text())["reply"]
        reply = self.inner.generate(prompt, system, json_schema)
        path.write_text(json.dumps({"model": self.model_name, "reply": reply}))
        return reply
