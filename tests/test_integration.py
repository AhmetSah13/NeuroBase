"""The API, database and ingestion together. Only the model and the broker are replaced."""

import uuid

import httpx
import pytest
from alembic import command
from alembic.config import Config
from conftest import TEST_DATABASE_URL
from kombu.exceptions import OperationalError
from sqlalchemy import delete, func, select

from neurobase import api, ingestion, worker
from neurobase.config import EMBEDDING_DIMENSIONS
from neurobase.db import engine, session_factory
from neurobase.models import Chunk, Document, DocumentUpload

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not TEST_DATABASE_URL, reason="NEUROBASE_TEST_DATABASE_URL is not set"),
]
TEXT = "Yıllık izin 24 gündür.".encode()


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module", autouse=True)
def schema():
    if TEST_DATABASE_URL:
        command.upgrade(Config("alembic.ini"), "head")


@pytest.fixture(autouse=True)
async def clean_database(schema):
    if not TEST_DATABASE_URL:
        yield
        return
    async with session_factory() as session, session.begin():
        await session.execute(delete(Document))
    yield
    await engine.dispose()  # connections belong to one event loop


@pytest.fixture
def queued(monkeypatch):
    """Replace the broker and the embedding model. Return the ids that were queued."""
    messages = []

    async def embed(texts):
        return [[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1) for _ in texts]

    monkeypatch.setattr(worker.ingest_document, "delay", messages.append)
    monkeypatch.setattr(ingestion, "embed_passages", embed)
    return messages


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
        yield http


async def upload(client, name="izin.txt", data=TEXT) -> dict:
    response = await client.post("/documents", files={"file": (name, data)})
    assert response.status_code == 202
    return response.json()


async def count(model) -> int:
    async with session_factory() as session:
        return await session.scalar(select(func.count()).select_from(model))


async def test_document_lifecycle(client, queued):
    document = await upload(client)
    path = f"/documents/{document['id']}"
    assert document["status"] == "pending"
    assert queued == [document["id"]]
    assert (await client.post("/documents", files={"file": ("b.txt", TEXT)})).status_code == 409

    await ingestion.process_document(uuid.UUID(document["id"]))
    await ingestion.process_document(uuid.UUID(document["id"]))  # a repeated message
    ready = (await client.get(path)).json()
    assert (ready["status"], ready["chunk_count"]) == ("ready", 1)
    assert (await count(Chunk), await count(DocumentUpload)) == (1, 0)

    assert (await client.delete(path)).status_code == 204
    assert (await client.get(path)).status_code == 404
    assert await count(Chunk) == 0


async def test_unreadable_document_fails_without_retry(client, queued):
    document = await upload(client, "bozuk.pdf", b"%PDF-1.7 garbage")
    await ingestion.process_document(uuid.UUID(document["id"]))
    failed = (await client.get(f"/documents/{document['id']}")).json()
    assert failed["status"] == "failed"
    assert "corrupt" in failed["error"]
    assert await count(DocumentUpload) == 0


async def test_unexpected_error_is_retried_a_limited_number_of_times(client, queued, monkeypatch):
    async def broken(_):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(ingestion, "embed_passages", broken)
    document = await upload(client)
    key = uuid.UUID(document["id"])
    for _ in range(ingestion.MAX_ATTEMPTS - 1):
        with pytest.raises(RuntimeError):
            await ingestion.process_document(key)
        assert await ingestion.unfinished_document_ids() == [key]
    await ingestion.process_document(key)
    failed = (await client.get(f"/documents/{key}")).json()
    assert (failed["status"], failed["error"]) == ("failed", "Internal processing error.")


async def test_upload_without_broker_stores_nothing(client, monkeypatch):
    def unreachable(_):
        raise OperationalError("no broker")

    monkeypatch.setattr(worker.ingest_document, "delay", unreachable)
    response = await client.post("/documents", files={"file": ("izin.txt", TEXT)})
    assert response.status_code == 503
    assert await count(Document) == 0


async def test_foreign_host_header_is_rejected(client):
    response = await client.get("/documents", headers={"Host": "evil.example"})
    assert response.status_code == 400
