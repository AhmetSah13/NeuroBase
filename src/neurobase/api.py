import hashlib
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.middleware.trustedhost import TrustedHostMiddleware

from neurobase import chat, llm, tracing
from neurobase.answering import answer_question
from neurobase.config import get_settings
from neurobase.db import engine, get_session
from neurobase.embeddings import embed_query
from neurobase.extraction import InvalidDocumentError, safe_filename, validate
from neurobase.ingestion import unfinished_document_ids
from neurobase.mcp_server import mcp
from neurobase.models import Document, DocumentUpload
from neurobase.retrieval import search
from neurobase.schemas import (
    AppConfig,
    AskRequest,
    AskResponse,
    DocumentOut,
    Health,
    Passage,
    RetrievalStrategy,
    SearchRequest,
)
from neurobase.search_service import SearchServiceError
from neurobase.worker import QueueUnavailableError, enqueue

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

Session = Annotated[AsyncSession, Depends(get_session)]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await requeue_unfinished_documents()
    await embed_query("warm up")  # load the embedding model before the first request
    async with mcp.session_manager.run():
        yield
    tracing.shutdown()
    await engine.dispose()


async def requeue_unfinished_documents() -> None:
    """Recover documents whose queue message was lost. A repeated message does nothing."""
    try:
        for document_id in await unfinished_document_ids():
            await enqueue(document_id)
    except QueueUnavailableError:
        logger.warning("Redis is not reachable: unfinished documents were not queued again.")


app = FastAPI(title="NeuroBase", version="0.1.0", lifespan=lifespan)
# No authentication yet: accepting only local Host headers blocks DNS rebinding from a browser.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=get_settings().allowed_hosts)
app.include_router(chat.router)


@app.exception_handler(SearchServiceError)
@app.exception_handler(llm.LLMUnavailableError)
async def service_unavailable(_: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.get("/health")
async def health(session: Session) -> Health:
    try:
        await session.execute(text("SELECT 1"))
        database = True
    except (SQLAlchemyError, OSError):
        database = False
    return Health(database=database, ollama=await llm.installed_models() is not None)


@app.get("/config")
async def config() -> AppConfig:
    settings = get_settings()
    return AppConfig(
        llm_model=settings.llm_model,
        installed_models=await llm.installed_models() or [],
        embedding_model=settings.embedding_model,
        default_top_k=settings.default_top_k,
        default_min_similarity=settings.default_min_similarity,
        max_upload_bytes=settings.max_upload_bytes,
        retrieval_strategies=list(RetrievalStrategy),
    )


@app.post("/documents", status_code=202, response_model=DocumentOut)
async def upload_document(file: UploadFile, session: Session) -> Document:
    limit = get_settings().max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file exceeds the {limit // 1024**2} MB limit.")
    try:
        filename = safe_filename(file.filename)
        validate(filename, data)
    except InvalidDocumentError as exc:
        raise HTTPException(422, str(exc)) from exc

    document = Document(
        filename=filename, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
    )
    session.add(document)
    try:
        await session.flush()
    except IntegrityError as exc:
        raise HTTPException(409, "This file has already been uploaded.") from exc
    session.add(DocumentUpload(document_id=document.id, data=data))
    await session.commit()
    await session.refresh(document)

    try:
        await enqueue(document.id)
    except QueueUnavailableError as exc:
        await session.delete(document)
        await session.commit()
        raise HTTPException(503, "The processing queue is not available.") from exc
    return document


@app.get("/documents", response_model=list[DocumentOut])
async def list_documents(session: Session) -> list[Document]:
    return list(await session.scalars(select(Document).order_by(Document.created_at.desc())))


@app.get("/documents/{document_id}", response_model=DocumentOut)
async def get_document(document_id: uuid.UUID, session: Session) -> Document:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    return document


@app.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: uuid.UUID, session: Session) -> None:
    # Chunks are removed by the ON DELETE CASCADE foreign key.
    result = await session.execute(delete(Document).where(Document.id == document_id))
    await session.commit()
    if result.rowcount == 0:
        raise HTTPException(404, "Document not found.")


@app.post("/search")
async def search_passages(request: SearchRequest, session: Session) -> list[Passage]:
    return await search(session, request)


@app.post("/ask")
async def ask(request: AskRequest, session: Session) -> AskResponse:
    return await answer_question(session, request)


# Serves /mcp. A root mount matches every path, so it must come after all other routes.
app.mount("/", mcp.streamable_http_app())
