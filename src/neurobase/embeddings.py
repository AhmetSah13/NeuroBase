import asyncio
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING

from neurobase.config import EMBEDDING_DIMENSIONS, get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

# E5 models are trained with these prefixes; omitting them degrades retrieval.
_QUERY_PREFIX = "query: "
_PASSAGE_PREFIX = "passage: "

_lock = Lock()


@lru_cache(maxsize=1)
def _load_model() -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer  # slow import, so deferred

    settings = get_settings()
    model = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
    # The E5 prefixes are already part of the text, so any prompt saved with the model is disabled.
    model.default_prompt_name = None
    return model


def _encode(texts: list[str], prefix: str) -> list[list[float]]:
    # One encode at a time: avoids loading the model twice and CPU oversubscription.
    with _lock:
        vectors = _load_model().encode(
            [prefix + text for text in texts],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    if vectors.shape[1] != EMBEDDING_DIMENSIONS:
        raise RuntimeError(f"Expected {EMBEDDING_DIMENSIONS}-d embeddings, got {vectors.shape[1]}.")
    return vectors.tolist()


async def embed_query(text: str) -> list[float]:
    return (await asyncio.to_thread(_encode, [text], _QUERY_PREFIX))[0]


async def embed_passages(texts: list[str]) -> list[list[float]]:
    return await asyncio.to_thread(_encode, texts, _PASSAGE_PREFIX)
