"""Shared pieces of the optional Elasticsearch and Qdrant experiments.

Both services are called over their REST APIs with httpx. A few requests do not justify two more
client libraries.
"""

from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from neurobase.models import Chunk, Document, DocumentStatus

INDEX_NAME = "neurobase-chunks"
BATCH_SIZE = 200
TIMEOUT_SECONDS = 30


class SearchServiceError(RuntimeError):
    """An optional search service cannot serve the request. The message is safe to show."""


@dataclass(frozen=True)
class SearchService:
    name: str  # also the Docker Compose profile
    url: str

    async def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(base_url=self.url, timeout=TIMEOUT_SECONDS) as client:
                response = await client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise SearchServiceError(
                f"{self.name} is not reachable. "
                f"Start it with `docker compose --profile {self.name} up -d {self.name}`."
            ) from exc
        if response.status_code == httpx.codes.NOT_FOUND:
            raise SearchServiceError(
                f"The {self.name} index does not exist. "
                f"Build it with `uv run python scripts/build_index.py {self.name}`."
            )
        if response.is_error:
            raise SearchServiceError(f"{self.name} returned HTTP {response.status_code}.")
        return response.json()


async def ready_chunks(session: AsyncSession) -> list[Chunk]:
    rows = await session.scalars(
        select(Chunk).join(Document).where(Document.status == DocumentStatus.READY)
    )
    return list(rows)
