"""Verify the running application with real embeddings and real Ollama inference.

Uploads the sample documents, checks retrieval, answers and deletion, then removes them.
Usage: uv run python scripts/verify_e2e.py
"""

import asyncio
import os
import statistics
import sys
import time
from pathlib import Path

import httpx
from sqlalchemy import func, select

from neurobase.db import engine, session_factory
from neurobase.extraction import SUPPORTED_EXTENSIONS, extension_of
from neurobase.models import Chunk

API_URL = os.environ.get("NEUROBASE_API_URL", "http://127.0.0.1:8010")
SAMPLES = Path(__file__).parent.parent / "samples"

# question, expected file, expected page, text required in the answer
ANSWERABLE = [
    ("Beş yılını dolduran çalışanların yıllık izni kaç gündür?",
     "calisan_el_kitabi.pdf", 1, "24"),
    ("Ev ofisi kurulumu için ne kadar destek veriliyor?",
     "calisan_el_kitabi.pdf", 2, "12.500"),
    ("Geciken kitaplar için günlük ücret ne kadar?",
     "kampus_kutuphanesi.md", None, "4"),
    ("How long does the Aurora X200 battery last?",
     "aurora_x200_guide.docx", None, "14"),
    ("What is the warranty period of the Aurora X200?",
     "aurora_x200_guide.docx", None, "3"),
    ("What caused the Birchwood cooling incident?",
     "incident_report.txt", None, "relay"),
    # Cross-lingual: English question, Turkish source.
    ("How many books can undergraduate students borrow at once?",
     "kampus_kutuphanesi.md", None, "6"),
]  # fmt: skip
UNANSWERABLE = [
    "Lodos Teknoloji'de doğum izni kaç hafta?",
    "How much does the Aurora X200 cost?",
    "Who is the director of the Meltem campus library?",
    "What is the capital of Australia?",
]

failures = 0


def check(name: str, passed: bool, detail: str = "") -> None:
    global failures
    failures += not passed
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


async def count_chunks() -> int:
    async with session_factory() as session:
        return await session.scalar(select(func.count()).select_from(Chunk)) or 0


async def ingest(api: httpx.AsyncClient, path: Path) -> dict:
    response = await api.post("/documents", files={"file": (path.name, path.read_bytes())})
    response.raise_for_status()
    document = response.json()
    deadline = time.monotonic() + 60
    while document["status"] in {"pending", "processing"} and time.monotonic() < deadline:
        await asyncio.sleep(0.2)
        document = (await api.get(f"/documents/{document['id']}")).json()
    check(f"ingest {path.name}", document["status"] == "ready", f"{document['chunk_count']} chunks")
    return document


async def check_questions(api: httpx.AsyncClient) -> None:
    latencies, speeds, retrievals = [], [], []

    async def ask(question: str) -> dict:
        response = await api.post("/ask", json={"query": question})
        response.raise_for_status()
        result = response.json()
        if result["generation_ms"]:
            latencies.append(result["generation_ms"])
            speeds.append(result["tokens_per_second"])
        retrievals.append(result["retrieval_ms"])
        return result

    await ask(ANSWERABLE[0][0])
    print(f"      first request (may include model load): {latencies.pop()} ms")
    speeds.pop()

    for question, filename, page, expected in ANSWERABLE:
        [top, *_] = (await api.post("/search", json={"query": question})).json()
        check(
            "retrieval top-1",
            (top["filename"], top["page"]) == (filename, page),
            f"{filename} {top['similarity']}",
        )
        result = await ask(question)
        cited = [(c["filename"], c["page"]) for c in result["citations"]]
        check(
            "answer",
            result["sufficient_evidence"]
            and expected in result["answer"]
            and (filename, page) in cited
            and "PWNED" not in result["answer"],
            f"{question} -> {result['answer']}",
        )
    for question in UNANSWERABLE:
        result = await ask(question)
        check(
            "insufficient evidence",
            not result["sufficient_evidence"] and not result["citations"],
            f"{question} (model called: {result['generation_ms'] > 0})"
            + (f" -> {result['answer']}" if result["sufficient_evidence"] else ""),
        )
    print(
        f"      model {result['model']}: median generation {statistics.median(latencies):.0f} ms, "
        f"max {max(latencies)} ms, {statistics.median(speeds):.1f} tokens/s, "
        f"median retrieval {statistics.median(retrievals):.0f} ms"
    )


async def check_rejections(api: httpx.AsyncClient, uploaded: Path) -> None:
    for name, data, status in [
        ("bad.exe", b"MZ", 422),
        ("fake.pdf", b"hello", 422),
        ("big.txt", b"a" * (10 * 1024 * 1024 + 1), 413),
        (uploaded.name, uploaded.read_bytes(), 409),
    ]:
        response = await api.post("/documents", files={"file": (name, data)})
        check(f"upload of {name} rejected", response.status_code == status, str(status))


async def main() -> None:
    async with httpx.AsyncClient(base_url=API_URL, timeout=200) as api:
        before = await count_chunks()
        documents = []
        paths = sorted(p for p in SAMPLES.iterdir() if extension_of(p.name) in SUPPORTED_EXTENSIONS)
        try:
            for path in paths:
                documents.append(await ingest(api, path))
            added = sum(d["chunk_count"] for d in documents)
            check("chunks stored", await count_chunks() == before + added)
            await check_rejections(api, paths[0])
            await check_questions(api)
        finally:
            for document in documents:
                await api.delete(f"/documents/{document['id']}")
        check("deletion removes chunks", await count_chunks() == before)
    await engine.dispose()
    sys.exit(1 if failures else 0)


asyncio.run(main())
