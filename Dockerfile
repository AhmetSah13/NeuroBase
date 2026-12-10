# syntax=docker/dockerfile:1
# Two images: `backend` runs the API, the Celery worker and migrations; `frontend` runs Streamlit.

FROM python:3.12-slim-trixie AS python
ENV PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN useradd --create-home --uid 1000 app

FROM python AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/
ENV UV_PYTHON_DOWNLOADS=0 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock README.md ./

FROM builder AS backend-builder
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable

FROM builder AS frontend-builder
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group frontend

FROM python AS frontend
COPY --from=frontend-builder /app/.venv .venv
COPY .streamlit .streamlit
COPY frontend frontend
COPY results results
USER app
# The container must listen on all its interfaces; Docker Compose publishes it on loopback only.
# Naming the browser address stops Streamlit from looking up the public IP address at startup.
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0 STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_SERVER_ADDRESS=localhost STREAMLIT_SERVER_FILE_WATCHER_TYPE=none
EXPOSE 8510
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --start-interval=2s CMD \
    python -c "import urllib.request as r; r.urlopen('http://127.0.0.1:8510/_stcore/health')"
CMD ["streamlit", "run", "frontend/app.py"]

# Last, so that it is the default target.
FROM python AS backend
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-tur \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /cache/huggingface && chown app:app /cache/huggingface
ENV HF_HOME=/cache/huggingface
COPY --from=backend-builder /app/.venv .venv
COPY alembic.ini ./
COPY migrations migrations
USER app
EXPOSE 8010
CMD ["uvicorn", "neurobase.api:app", "--host", "0.0.0.0", "--port", "8010"]
