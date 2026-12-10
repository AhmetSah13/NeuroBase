"""Optional keyword search with Elasticsearch (BM25)."""

import json
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from neurobase.config import get_settings
from neurobase.search_service import (
    BATCH_SIZE,
    INDEX_NAME,
    SearchService,
    SearchServiceError,
    ready_chunks,
)

# Like the PostgreSQL index, the text is analysed in both languages.
_MAPPINGS = {
    "properties": {
        "text": {
            "type": "text",
            "analyzer": "english",
            "fields": {"turkish": {"type": "text", "analyzer": "turkish"}},
        }
    }
}
_SETTINGS = {"number_of_shards": 1, "number_of_replicas": 0}


def _service() -> SearchService:
    return SearchService("elasticsearch", get_settings().elasticsearch_url)


async def rebuild(session: AsyncSession) -> int:
    """Replace the index with the current chunks from PostgreSQL and return their number."""
    service = _service()
    await service.request("DELETE", f"/{INDEX_NAME}", params={"ignore_unavailable": "true"})
    await service.request(
        "PUT", f"/{INDEX_NAME}", json={"settings": _SETTINGS, "mappings": _MAPPINGS}
    )
    chunks = await ready_chunks(session)
    for start in range(0, len(chunks), BATCH_SIZE):
        lines = []
        for chunk in chunks[start : start + BATCH_SIZE]:
            lines += [{"index": {"_id": str(chunk.id)}}, {"text": chunk.text}]
        result = await service.request(
            "POST",
            f"/{INDEX_NAME}/_bulk",
            params={"refresh": "true"},
            content="".join(json.dumps(line) + "\n" for line in lines),
            headers={"Content-Type": "application/x-ndjson"},
        )
        if result["errors"]:  # a bulk request succeeds even when single documents fail
            raise SearchServiceError("elasticsearch rejected some chunks.")
    return len(chunks)


async def search_ids(query: str, limit: int) -> list[uuid.UUID]:
    result = await _service().request(
        "POST",
        f"/{INDEX_NAME}/_search",
        json={
            "size": limit,
            "_source": False,
            "query": {
                "multi_match": {
                    "query": query,
                    "type": "most_fields",
                    "fields": ["text", "text.turkish"],
                }
            },
        },
    )
    return [uuid.UUID(hit["_id"]) for hit in result["hits"]["hits"]]
