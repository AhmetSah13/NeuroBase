import asyncio
import uuid

import httpx
import pytest

from neurobase import qdrant, search_service
from neurobase.retrieval import reciprocal_rank_fusion
from neurobase.search_service import SearchServiceError

A, B, C, D = (uuid.UUID(int=n) for n in range(1, 5))


def test_fusion_prefers_chunks_found_by_both_searches():
    assert reciprocal_rank_fusion([A, B, C], [D, B])[0] == B


def test_fusion_keeps_the_order_of_a_single_ranking():
    assert reciprocal_rank_fusion([C, A, B], []) == [C, A, B]
    assert reciprocal_rank_fusion([], []) == []


@pytest.mark.parametrize(
    ("status", "message"), [(404, "Build it with"), (500, "HTTP 500"), (None, "not reachable")]
)
def test_search_service_failures_are_explained(monkeypatch, status, message):
    def respond(request: httpx.Request) -> httpx.Response:
        if status is None:
            raise httpx.ConnectError("refused")
        return httpx.Response(status)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        search_service.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    with pytest.raises(SearchServiceError, match=message):
        asyncio.run(qdrant.search_ids([0.0], 5, 0.75))
