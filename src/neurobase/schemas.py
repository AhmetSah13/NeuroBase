import uuid
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from neurobase.config import get_settings

_settings = get_settings()


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    size_bytes: int
    status: str
    error: str | None
    page_count: int | None
    chunk_count: int
    suggested_category: str | None
    category_confidence: float | None
    created_at: datetime


class RetrievalStrategy(StrEnum):
    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"
    # Experiments: these need an optional service and a separately built index.
    ELASTICSEARCH = "elasticsearch"
    QDRANT = "qdrant"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=_settings.default_top_k, ge=1, le=10)
    # Applies to vector matches only; a keyword match is kept whatever its similarity.
    min_similarity: float = Field(default=_settings.default_min_similarity, ge=0, le=1)
    strategy: RetrievalStrategy = RetrievalStrategy.VECTOR


class AskRequest(SearchRequest):
    model: str | None = Field(default=None, max_length=100)
    temperature: float = Field(default=0.0, ge=0, le=1)


class Passage(BaseModel):
    number: int = Field(description="Source number used by [n] markers in the answer")
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int | None
    text: str
    similarity: float


class AskResponse(BaseModel):
    answer: str
    sufficient_evidence: bool
    citations: list[Passage]
    passages: list[Passage]
    model: str
    retrieval_ms: int
    generation_ms: int
    prompt_tokens: int = 0
    output_tokens: int = 0
    tokens_per_second: float | None = None


class AppConfig(BaseModel):
    llm_model: str
    installed_models: list[str]
    embedding_model: str
    default_top_k: int
    default_min_similarity: float
    max_upload_bytes: int
    retrieval_strategies: list[RetrievalStrategy]


class Health(BaseModel):
    database: bool
    ollama: bool
