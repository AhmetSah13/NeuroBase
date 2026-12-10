"""Validate uploaded bytes and extract plain text with page numbers."""

import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

import docx
from docx.table import Table
from pypdf import PdfReader

from neurobase import ocr

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGES = 500


class InvalidDocumentError(ValueError):
    """The file cannot be processed. The message is safe to show to the user."""


@dataclass(frozen=True)
class PageText:
    text: str
    page: int | None  # 1-based; only PDF has reliable page numbers


def safe_filename(raw: str | None) -> str:
    name = PurePosixPath((raw or "").replace("\\", "/")).name
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if not name or len(name) > 255:
        raise InvalidDocumentError("Invalid file name.")
    return name


def extension_of(filename: str) -> str:
    return PurePosixPath(filename).suffix.lower()


def validate(filename: str, data: bytes) -> None:
    """Check that the content matches the extension. Does not trust the client's MIME type."""
    extension = extension_of(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        raise InvalidDocumentError(
            f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    if not data:
        raise InvalidDocumentError("The file is empty.")
    if extension == ".pdf" and not data.startswith(b"%PDF-"):
        raise InvalidDocumentError("The file is not a valid PDF.")
    if extension == ".docx":
        _validate_docx(data)
    if extension in {".txt", ".md"}:
        _decode_text(data)


def extract(filename: str, data: bytes) -> list[PageText]:
    extension = extension_of(filename)
    try:
        if extension == ".pdf":
            pages = _extract_pdf(data)
        elif extension == ".docx":
            pages = [PageText(_extract_docx(data), None)]
        else:
            pages = [PageText(_decode_text(data), None)]
    except InvalidDocumentError:
        raise
    except Exception as exc:  # parsers raise many unrelated types on malformed files
        raise InvalidDocumentError("The file is corrupt or cannot be parsed.") from exc

    # PostgreSQL text columns reject NUL characters, which some PDFs contain.
    pages = [PageText(p.text.replace("\x00", ""), p.page) for p in pages]
    if not any(p.text.strip() for p in pages):
        raise InvalidDocumentError("The document contains no readable text.")
    return pages


def _decode_text(data: bytes) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidDocumentError("Text files must be UTF-8 encoded.") from exc
    if "\x00" in text:
        raise InvalidDocumentError("The file contains binary data.")
    return text


def _validate_docx(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise InvalidDocumentError("The file is not a valid DOCX.") from exc
    if "word/document.xml" not in {e.filename for e in entries}:
        raise InvalidDocumentError("The file is not a valid DOCX.")
    if sum(e.file_size for e in entries) > MAX_DOCX_UNCOMPRESSED_BYTES:
        raise InvalidDocumentError("The DOCX expands to too much data.")


def _extract_pdf(data: bytes) -> list[PageText]:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise InvalidDocumentError("The PDF is password protected.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise InvalidDocumentError(f"The PDF has more than {MAX_PDF_PAGES} pages.")
    texts = [page.extract_text() or "" for page in reader.pages]
    if scanned := [i for i, text in enumerate(texts) if not text.strip()]:
        try:
            recognised = ocr.read_pages(data, scanned)
        except ocr.OcrError as exc:
            if len(scanned) == len(texts):
                raise InvalidDocumentError(str(exc)) from exc
            # Keep the pages that do have text: the others may simply be blank.
            logger.warning("%d PDF pages without text were skipped: %s", len(scanned), exc)
        else:
            for i, text in recognised.items():
                texts[i] = text
    return [PageText(text, i) for i, text in enumerate(texts, start=1)]


def _extract_docx(data: bytes) -> str:
    parts: list[str] = []
    for block in docx.Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            parts.append(
                "\n".join(" | ".join(cell.text for cell in row.cells) for row in block.rows)
            )
        else:
            parts.append(block.text)
    return "\n\n".join(part for part in parts if part.strip())
