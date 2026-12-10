"""MCP server with read-only document tools.

Served over HTTP at /mcp by the API, or over stdio with `python -m neurobase.mcp_server`.
"""

from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from neurobase.db import session_factory
from neurobase.models import Document
from neurobase.retrieval import search
from neurobase.schemas import SearchRequest

MAX_LISTED = 50
MAX_PASSAGES = 5

mcp = MCPServer("NeuroBase documents")
_READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


@mcp.tool(annotations=_READ_ONLY)
async def list_documents() -> list[dict[str, Any]]:
    """List the uploaded documents with their metadata. Use it to find out which files exist."""
    async with session_factory() as session:
        rows = await session.scalars(
            select(Document).order_by(Document.created_at.desc()).limit(MAX_LISTED)
        )
        return [_metadata(document) for document in rows]


@mcp.tool(annotations=_READ_ONLY)
async def get_document_metadata(filename: str) -> dict[str, Any]:
    """Get the page count, size, status and upload time of one document by its exact filename."""
    async with session_factory() as session:
        return _metadata(await _find(session, filename))


@mcp.tool(annotations=_READ_ONLY)
async def search_documents(
    query: str, filename: str | None = None, top_k: int = 3
) -> list[dict[str, Any]]:
    """Search document contents by meaning and return the best matching passages.

    Give filename to search inside one document only, for example once per file when comparing.
    """
    request = SearchRequest(query=query[:1000], top_k=min(max(top_k, 1), MAX_PASSAGES))
    async with session_factory() as session:
        if filename:
            await _find(session, filename)
        passages = await search(session, request, filename)
    return [passage.model_dump(mode="json") for passage in passages]


async def _find(session: AsyncSession, filename: str) -> Document:
    document = await session.scalar(select(Document).where(Document.filename == filename).limit(1))
    if document is None:
        raise ToolError("No document has that filename. Call list_documents to see the names.")
    return document


def _metadata(document: Document) -> dict[str, Any]:
    return {
        "filename": document.filename,
        "status": document.status,
        "pages": document.page_count,
        "chunks": document.chunk_count,
        "size_bytes": document.size_bytes,
        "uploaded_at": document.created_at.isoformat(timespec="minutes"),
    }


if __name__ == "__main__":
    mcp.run()
