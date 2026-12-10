"""Compare retrieval strategies on the synthetic dataset in samples/retrieval_eval.json.

    uv run python scripts/compare_retrieval.py [strategy ...]

The passages are added in a transaction that is always rolled back. The documents table must be
empty. The Elasticsearch and Qdrant indexes are replaced by the dataset, so rebuild them after.
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from neurobase import elasticsearch, qdrant
from neurobase.db import engine, session_factory
from neurobase.embeddings import embed_passages
from neurobase.models import Chunk, Document, DocumentStatus
from neurobase.retrieval import search
from neurobase.schemas import RetrievalStrategy, SearchRequest

DATASET = Path(__file__).parent.parent / "samples" / "retrieval_eval.json"
DEFAULT = [RetrievalStrategy.VECTOR, RetrievalStrategy.HYBRID, RetrievalStrategy.HYBRID_RERANK]
REBUILD = {
    RetrievalStrategy.ELASTICSEARCH: elasticsearch.rebuild,
    RetrievalStrategy.QDRANT: qdrant.rebuild,
}
RECALL_AT = (1, 3, 5)


async def add_passages(session: AsyncSession, passages: dict[str, str]) -> None:
    vectors = await embed_passages(list(passages.values()))
    for (key, text), vector in zip(passages.items(), vectors, strict=True):
        document = Document(filename=key, size_bytes=0, sha256=key, status=DocumentStatus.READY)
        session.add(document)
        await session.flush()
        session.add(Chunk(document_id=document.id, ordinal=0, text=text, embedding=vector))
    await session.flush()


async def evaluate(
    session: AsyncSession, strategy: RetrievalStrategy, questions: list[dict[str, str]]
) -> None:
    async def names(question: str) -> list[str]:
        request = SearchRequest(query=question, top_k=max(RECALL_AT), strategy=strategy)
        return [passage.filename for passage in await search(session, request)]

    await names("warm up")  # loads the models
    ranks, latencies = [], []
    for question in questions:
        started = time.perf_counter()
        found = await names(question["text"])
        latencies.append((time.perf_counter() - started) * 1000)
        relevant = question["relevant"]
        ranks.append(found.index(relevant) + 1 if relevant in found else None)
        if ranks[-1] != 1:
            print(f"  {strategy}: rank {ranks[-1]} for {question['text']!r}, first was {found[:1]}")
    recalls = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in RECALL_AT]
    print(
        f"{strategy}: "
        + ", ".join(f"Recall@{k} {r:.2f}" for k, r in zip(RECALL_AT, recalls, strict=True))
        + f", latency median {statistics.median(latencies):.0f} ms, max {max(latencies):.0f} ms"
    )


async def main(strategies: list[RetrievalStrategy]) -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    async with session_factory() as session:
        if await session.scalar(select(func.count()).select_from(Document)):
            raise SystemExit("The documents table is not empty, so results would be mixed.")
        await add_passages(session, dataset["passages"])
        for strategy in strategies:
            if rebuild := REBUILD.get(strategy):
                await rebuild(session)
            await evaluate(session, strategy, dataset["questions"])
        await session.rollback()
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("strategies", nargs="*", type=RetrievalStrategy, default=DEFAULT)
    asyncio.run(main(parser.parse_args().strategies))
