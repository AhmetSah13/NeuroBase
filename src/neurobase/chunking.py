from dataclasses import dataclass

from neurobase.extraction import PageText

# Preferred break points, from strongest to weakest.
_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", " ")


@dataclass(frozen=True)
class TextChunk:
    ordinal: int
    page: int | None
    text: str


def split_pages(pages: list[PageText], size: int, overlap: int) -> list[TextChunk]:
    """Split each page separately so that every chunk maps to exactly one page."""
    chunks: list[TextChunk] = []
    for page in pages:
        for text in split_text(page.text, size, overlap):
            chunks.append(TextChunk(len(chunks), page.page, text))
    return chunks


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be non-negative and less than half of size")

    text = text.replace("\r\n", "\n").strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = len(text) if len(text) - start <= size else _break_point(text, start, size)
        if chunk := text[start:end].strip():
            chunks.append(chunk)
        if end >= len(text):
            break
        start = _overlap_start(text, end, overlap)
    return chunks


def _break_point(text: str, start: int, size: int) -> int:
    """Find the best natural break in the second half of the window."""
    earliest = start + size // 2
    for separator in _SEPARATORS:
        position = text.rfind(separator, earliest, start + size)
        if position != -1:
            return position + len(separator)
    return start + size


def _overlap_start(text: str, end: int, overlap: int) -> int:
    """Step back by the overlap, then forward to a word boundary."""
    space = text.find(" ", end - overlap, end)
    return space + 1 if space != -1 else end - overlap
