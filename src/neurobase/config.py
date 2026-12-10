from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed by the database column type: changing it requires a migration and re-embedding.
EMBEDDING_DIMENSIONS = 384


class Settings(BaseSettings):
    """Runtime configuration. Override any field with a NEUROBASE_<FIELD> environment variable."""

    model_config = SettingsConfigDict(env_prefix="NEUROBASE_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://neurobase:neurobase@127.0.0.1:55432/neurobase"

    # The broker for background ingestion.
    redis_url: str = "redis://127.0.0.1:56379/0"
    # Host headers the API accepts. Docker Compose adds the name the frontend container uses.
    allowed_hosts: list[str] = ["127.0.0.1", "localhost"]

    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_device: str = "cpu"

    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:4b"
    llm_context_tokens: int = 4096
    # Includes reasoning tokens for thinking models.
    llm_max_output_tokens: int = 1400
    llm_timeout_seconds: float = 180

    # Optional hosted providers for agent mode. They send document text to a third party, need
    # `uv sync --extra cloud`, and have not been verified against the real services.
    llm_provider: Literal["ollama", "openai", "gemini"] = "ollama"
    cloud_model: str = ""
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    # The agent reaches its document tools through this API's own MCP endpoint.
    mcp_url: str = "http://127.0.0.1:8010/mcp"
    # Includes reasoning. Together with the prompt it must fit in llm_context_tokens.
    agent_max_output_tokens: int = 2000
    agent_max_source_chars: int = 4000
    agent_max_tool_rounds: int = 4
    agent_max_tool_calls: int = 6
    agent_max_revisions: int = 1
    # Both limits allow for a cold model load of about a minute.
    agent_call_timeout_seconds: float = 75
    chat_timeout_seconds: float = 180

    # Reranking cost grows with every candidate, and this runs on the CPU.
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rerank_candidates: int = 10

    # Optional retrieval experiments, started with a Docker Compose profile.
    elasticsearch_url: str = "http://127.0.0.1:9200"
    qdrant_url: str = "http://127.0.0.1:6333"

    # A name on PATH or a full path. Empty disables OCR.
    tesseract_command: str = "tesseract"
    ocr_languages: str = "tur+eng"
    ocr_max_pages: int = 50

    # Written by scripts/train_classifier.py. Without it documents get no category suggestion.
    classifier_path: str = "models/document_classifier.joblib"
    classifier_min_confidence: float = 0.4

    # Optional tracing; off without both keys. Traces contain document text.
    langfuse_url: str = "http://127.0.0.1:3010"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None

    max_upload_bytes: int = 10 * 1024 * 1024
    chunk_size_chars: int = 1000
    chunk_overlap_chars: int = 150

    default_top_k: int = 5
    # E5 scores are compressed into roughly 0.7-0.9, so this only drops clearly unrelated text.
    # Kept low because cross-lingual matches score below same-language ones.
    # The final sufficiency decision is made by the LLM.
    default_min_similarity: float = 0.75
    # Ollama silently truncates over-long prompts, so the context is bounded before sending.
    # Assuming about 2.3 characters per Turkish token, 5500 chars is roughly 2400 tokens.
    max_context_chars: int = 5500


@lru_cache
def get_settings() -> Settings:
    return Settings()
