"""Google Gemini implementation of LLMClient (google-genai SDK)."""

import time

from google import genai
from google.genai import errors, types

MAX_ATTEMPTS = 5
MAX_WAIT_SECONDS = 120  # if the API asks us to wait longer than this, give up immediately


class QuotaExhaustedError(RuntimeError):
    """The API says to come back much later (e.g. the free tier's daily request cap)."""


def retry_delay_seconds(exc: errors.APIError) -> float | None:
    """The server's suggested wait from a 429 response ('retryDelay': '70319s'), if any."""
    details = (exc.details or {}).get("error", {}).get("details", [])
    for detail in details:
        if isinstance(detail, dict) and "retryDelay" in detail:
            return float(str(detail["retryDelay"]).rstrip("s"))
    return None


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
                # 429 = rate limit / quota, 5xx = temporary server error (e.g. 503 overloaded).
                server_wait = retry_delay_seconds(exc) if exc.code == 429 else None
                if server_wait is not None and server_wait > MAX_WAIT_SECONDS:
                    raise QuotaExhaustedError(
                        f"Gemini quota exhausted for {self.model_name}; the API says retry in "
                        f"~{server_wait / 3600:.1f} h. Free tier = 20 requests/day/model."
                    ) from exc
                retryable = exc.code == 429 or exc.code >= 500
                if not retryable or attempt == MAX_ATTEMPTS:
                    raise
                wait = server_wait or 2**attempt * 5  # server's hint, else 10s, 20s, 40s, 80s
                print(f"Gemini error {exc.code}, retrying in {wait}s ({attempt}/{MAX_ATTEMPTS})")
                time.sleep(wait)
        raise RuntimeError("unreachable")
