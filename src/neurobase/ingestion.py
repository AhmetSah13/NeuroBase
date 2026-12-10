import asyncio
import logging
import uuid

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from neurobase.chunking import split_pages
from neurobase.classification import suggest_category
from neurobase.config import get_settings
from neurobase.db import session_factory
from neurobase.embeddings import embed_passages
from neurobase.extraction import InvalidDocumentError, extract
from neurobase.models import Chunk, Document, DocumentStatus, DocumentUpload

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
UNFINISHED = (DocumentStatus.PENDING, DocumentStatus.PROCESSING)


async def process_document(document_id: uuid.UUID) -> None:
    """Extract, chunk and embed one document, recording the outcome in its status.

    Safe to run twice for the same document. An unexpected error is raised for the worker to
    retry, until the attempts run out.
    """
    claimed = await _claim(document_id)
    if claimed is None:
        return
    filename, data, attempt = claimed
    try:
        await _ingest(document_id, filename, data)
    except InvalidDocumentError as exc:
        await fail_document(document_id, str(exc))
    except Exception:
        if attempt < MAX_ATTEMPTS:
            raise
        logger.exception("Processing failed for document %s", document_id)
        await fail_document(document_id, "Internal processing error.")


async def _claim(document_id: uuid.UUID) -> tuple[str, bytes, int] | None:
    """Mark a document as processing. Return its filename, content and attempt number."""
    async with session_factory() as session, session.begin():
        document = await session.get(Document, document_id, with_for_update=True)
        if document is None or document.status not in UNFINISHED:
            return None  # deleted, or finished by an earlier delivery of the same message
        upload = await session.get(DocumentUpload, document_id)
        if upload is not None and upload.attempts < MAX_ATTEMPTS:
            upload.attempts += 1
            document.status = DocumentStatus.PROCESSING
            return document.filename, upload.data, upload.attempts
    await fail_document(
        document_id, "Processing was interrupted. Delete the document and upload it again."
    )
    return None


async def _ingest(document_id: uuid.UUID, filename: str, data: bytes) -> None:
    settings = get_settings()
    pages = await asyncio.to_thread(extract, filename, data)
    chunks = split_pages(pages, settings.chunk_size_chars, settings.chunk_overlap_chars)
    suggestion = await asyncio.to_thread(suggest_category, "\n".join(page.text for page in pages))
    vectors = await embed_passages([chunk.text for chunk in chunks])

    async with session_factory() as session, session.begin():
        # The row lock makes a concurrent delete or a second delivery wait for this one.
        document = await session.get(Document, document_id, with_for_update=True)
        if document is None or document.status not in UNFINISHED:
            return
        session.add_all(
            Chunk(
                document_id=document_id,
                ordinal=chunk.ordinal,
                page=chunk.page,
                text=chunk.text,
                embedding=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        )
        document.status = DocumentStatus.READY
        document.chunk_count = len(chunks)
        if suggestion:
            document.suggested_category = suggestion.category
            document.category_confidence = suggestion.confidence
        document.page_count = len(pages) if pages[0].page is not None else None
        await _discard_upload(session, document_id)


async def fail_document(document_id: uuid.UUID, error: str) -> None:
    async with session_factory() as session, session.begin():
        await session.execute(
            update(Document)
            .where(Document.id == document_id, Document.status.in_(UNFINISHED))
            .values(status=DocumentStatus.FAILED, error=error)
        )
        await _discard_upload(session, document_id)


async def _discard_upload(session: AsyncSession, document_id: uuid.UUID) -> None:
    await session.execute(delete(DocumentUpload).where(DocumentUpload.document_id == document_id))


async def unfinished_document_ids() -> list[uuid.UUID]:
    async with session_factory() as session:
        query = select(Document.id).where(Document.status.in_(UNFINISHED))
        return list(await session.scalars(query.order_by(Document.created_at)))
