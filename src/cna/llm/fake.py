"""A fake LLM for tests: no network, no key, fully predictable.

It returns queued responses in order (or one fixed response forever), and records
every prompt so tests can check what was sent.
"""


class FakeLLM:
    model_name = "fake"

    def __init__(self, responses: list[str] | str):
        self.responses = [responses] if isinstance(responses, str) else list(responses)
        self.repeat_last = isinstance(responses, str)
        self.calls: list[dict] = []

    def generate(self, prompt: str, system: str, json_schema: dict | None = None) -> str:
        self.calls.append({"prompt": prompt, "system": system, "json_schema": json_schema})
        if self.repeat_last:
            return self.responses[0]
        if not self.responses:
            raise RuntimeError("FakeLLM ran out of responses")
        return self.responses.pop(0)
