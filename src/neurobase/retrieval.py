"""Passage retrieval. Every strategy ranks chunk ids; the content always comes from PostgreSQL."""

import uuid
from collections import defaultdict

from sqlalchemy import ColumnElement, Select, Text, cast, func, select
from sqlalchemy.dialects.postgresql import REGCONFIG, TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from neurobase import elasticsearch, qdrant
from neurobase.config import get_settings
from neurobase.embeddings import embed_query
from neurobase.models import Chunk, Document, DocumentStatus
from neurobase.reranking import rerank
from neurobase.schemas import Passage, RetrievalStrategy, SearchRequest

# How many results each search contributes to the fusion.
CANDIDATES = 20
# The constant from the original Reciprocal Rank Fusion paper.
RRF_K = 60


async def search(
    session: AsyncSession, request: SearchRequest, filename: str | None = None
) -> list[Passage]:
    vector = await embed_query(request.query)
    ids = await _rank(session, request, vector, filename)
    passages = await _load(session, ids, vector, filename)
    if request.strategy == RetrievalStrategy.HYBRID_RERANK and passages:
        candidates = passages[: get_settings().rerank_candidates]
        order = await rerank(request.query, [p.text for p in candidates])
        passages = [candidates[i] for i in order]
    return [
        passage.model_copy(update={"number": number})
        for number, passage in enumerate(passages[: request.top_k], start=1)
    ]


async def _rank(
    session: AsyncSession, request: SearchRequest, vector: list[float], filename: str | None
) -> list[uuid.UUID]:
    match request.strategy:
        case RetrievalStrategy.VECTOR:
            return await _vector_ids(session, request, vector, filename, request.top_k)
        case RetrievalStrategy.ELASTICSEARCH:
            return await elasticsearch.search_ids(request.query, request.top_k)
        case RetrievalStrategy.QDRANT:
            return await qdrant.search_ids(vector, request.top_k, request.min_similarity)
        case _:
            return reciprocal_rank_fusion(
                await _vector_ids(session, request, vector, filename, CANDIDATES),
                await _keyword_ids(session, request.query, filename, CANDIDATES),
            )


def reciprocal_rank_fusion(*rankings: list[uuid.UUID]) -> list[uuid.UUID]:
    """Merge rankings by position only, because cosine and text scores are not comparable."""
    scores: defaultdict[uuid.UUID, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (RRF_K + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


async def _vector_ids(
    session: AsyncSession,
    request: SearchRequest,
    vector: list[float],
    filename: str | None,
    limit: int,
) -> list[uuid.UUID]:
    # HNSW filters after the index scan. Iterating keeps scanning until enough rows pass.
    await session.execute(select(func.set_config("hnsw.iterative_scan", "strict_order", True)))
    distance = Chunk.embedding.cosine_distance(vector)
    statement = (
        _searchable(select(Chunk.id), filename)
        .where(distance <= 1 - request.min_similarity)
        .order_by(distance)
        .limit(limit)
    )
    return list(await session.scalars(statement))


async def _keyword_ids(
    session: AsyncSession, query: str, filename: str | None, limit: int
) -> list[uuid.UUID]:
    tsquery = _any_word(query, "neurobase_english").op("||")(_any_word(query, "neurobase_turkish"))
    statement = (
        _searchable(select(Chunk.id), filename)
        .where(Chunk.search_vector.op("@@")(tsquery))
        .order_by(func.ts_rank(Chunk.search_vector, tsquery).desc(), Chunk.id)
        .limit(limit)
    )
    return list(await session.scalars(statement))


def _any_word(query: str, config: str) -> ColumnElement:
    # plainto_tsquery joins the words with AND, which a full question rarely satisfies.
    every_word = func.plainto_tsquery(cast(config, REGCONFIG), query.replace("\x00", ""))
    return cast(func.replace(cast(every_word, Text), "&", "|"), TSQUERY)


async def _load(
    session: AsyncSession, ids: list[uuid.UUID], vector: list[float], filename: str | None
) -> list[Passage]:
    """Fetch chunks in ranked order. Ids deleted since an external index was built are skipped."""
    similarity = 1 - Chunk.embedding.cosine_distance(vector)
    rows = await session.execute(
        _searchable(select(Chunk, Document.filename, similarity), filename).where(Chunk.id.in_(ids))
    )
    found = {
        chunk.id: Passage(
            number=0,  # assigned after the final ordering
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=name,
            page=chunk.page,
            text=chunk.text,
            similarity=round(score, 4),
        )
        for chunk, name, score in rows
    }
    return [found[chunk_id] for chunk_id in ids if chunk_id in found]


def _searchable(statement: Select, filename: str | None) -> Select:
    statement = statement.join(Document, Document.id == Chunk.document_id).where(
        Document.status == DocumentStatus.READY
    )
    return statement.where(Document.filename == filename) if filename else statement
