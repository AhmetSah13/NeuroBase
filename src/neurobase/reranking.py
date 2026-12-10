"""Cross-encoder reranking on the CPU."""

import asyncio
from functools import lru_cache
from threading import Lock
from typing import Any

from neurobase.config import get_settings

# The model's own limit. Longer passages are truncated.
MAX_TOKENS = 512
# All cores at full load overheat a laptop for little gain on such a small model.
CPU_THREADS = 4

_lock = Lock()


@lru_cache(maxsize=1)
def _load_model() -> tuple[Any, Any]:
    import torch  # slow imports, so deferred
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(CPU_THREADS)  # process-wide: embedding is limited too
    name = get_settings().reranker_model
    model = AutoModelForSequenceClassification.from_pretrained(name)
    return AutoTokenizer.from_pretrained(name), model.eval()


def _score(query: str, texts: list[str]) -> list[float]:
    import torch

    with _lock, torch.inference_mode():
        tokenizer, model = _load_model()
        # Unlike an embedding model, a cross-encoder reads the question and passage together.
        inputs = tokenizer(
            [query] * len(texts),
            texts,
            padding=True,
            truncation="only_second",
            max_length=MAX_TOKENS,
            return_tensors="pt",
        )
        return model(**inputs).logits.squeeze(-1).tolist()


async def rerank(query: str, texts: list[str]) -> list[int]:
    """Return the positions of texts, most relevant first."""
    scores = await asyncio.to_thread(_score, query, texts)
    return sorted(range(len(texts)), key=scores.__getitem__, reverse=True)
