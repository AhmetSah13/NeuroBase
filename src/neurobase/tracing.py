"""Optional Langfuse tracing. Without API keys every function here does nothing.

Traces contain questions, answers and document text, so only point this at a trusted server.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from neurobase.config import get_settings

if TYPE_CHECKING:
    from langfuse import Langfuse


@lru_cache(maxsize=1)
def client() -> "Langfuse | None":
    settings = get_settings()
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_url,
    )


def callbacks() -> list[Any]:
    """Return the LangChain callbacks for a model call or a graph run."""
    if client() is None:
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


@contextmanager
def observe(name: str, as_type: str = "span", **fields: Any) -> Iterator[Any]:
    """Record a block of work. Yields the observation, or None when tracing is off."""
    langfuse = client()
    if langfuse is None:
        yield None
        return
    with langfuse.start_as_current_observation(name=name, as_type=as_type, **fields) as observation:
        yield observation


def shutdown() -> None:
    """Send what is still queued."""
    if langfuse := client():
        langfuse.shutdown()
