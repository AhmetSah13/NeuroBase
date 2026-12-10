"""Optional vector search with Qdrant, reusing the embeddings stored in PostgreSQL."""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from neurobase.config import EMBEDDING_DIMENSIONS, get_settings
from neurobase.search_service import BATCH_SIZE, INDEX_NAME, SearchService, ready_chunks

_PATH = f"/collections/{INDEX_NAME}"


def _service() -> SearchService:
    return SearchService("qdrant", get_settings().qdrant_url)


async def rebuild(session: AsyncSession) -> int:
    """Replace the collection with the current chunks from PostgreSQL and return their number."""
    service = _service()
    await service.request("DELETE", _PATH)  # succeeds even when it does not exist
    await service.request(
        "PUT", _PATH, json={"vectors": {"size": EMBEDDING_DIMENSIONS, "distance": "Cosine"}}
    )
    chunks = await ready_chunks(session)
    for start in range(0, len(chunks), BATCH_SIZE):
        points = [
            {"id": str(chunk.id), "vector": [float(x) for x in chunk.embedding]}
            for chunk in chunks[start : start + BATCH_SIZE]
        ]
        await service.request(
            "PUT", f"{_PATH}/points", params={"wait": "true"}, json={"points": points}
        )
    return len(chunks)


async def search_ids(vector: list[float], limit: int, min_similarity: float) -> list[uuid.UUID]:
    result = await _service().request(
        "POST",
        f"{_PATH}/points/query",
        json={"query": vector, "limit": limit, "score_threshold": min_similarity},
    )
    return [uuid.UUID(point["id"]) for point in result["result"]["points"]]
