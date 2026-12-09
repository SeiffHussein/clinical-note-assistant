"""Google Gemini implementation of LLMClient (google-genai SDK)."""

import time

from google import genai
from google.genai import errors, types

MAX_ATTEMPTS = 5


class GeminiClient:
    def __init__(self, api_key: str, model_name: str):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate(self, prompt: str, system: str, json_schema: dict | None = None) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,  # as deterministic as the API allows, for reproducible evals
            response_mime_type="application/json" if json_schema else "text/plain",
            response_json_schema=json_schema,
        )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name, contents=prompt, config=config
                )
                return response.text or ""
            except errors.APIError as exc:
                # 429 = rate limit (common on the free tier), 5xx = temporary server error.
                retryable = exc.code == 429 or exc.code >= 500
                if not retryable or attempt == MAX_ATTEMPTS:
                    raise
                wait = 2**attempt * 5  # 10s, 20s, 40s, 80s
                print(f"Gemini error {exc.code}, retrying in {wait}s ({attempt}/{MAX_ATTEMPTS})")
                time.sleep(wait)
        raise RuntimeError("unreachable")
