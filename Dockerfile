# One image for both services (API and UI); docker-compose.yml picks the command.
# Models are NOT baked in: models/ is mounted read-only at runtime, so the image holds
# only code and dependencies, and retraining doesn't need a rebuild.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.4 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf-cache

# Dependencies first (cached layer), from the lockfile only. Linux gets CPU-only torch.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Then the code.
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

# Run as a non-root user.
RUN useradd --create-home app && mkdir -p /app/logs /hf-cache && chown -R app /app/logs /hf-cache
USER app

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "cna.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
