"""Text recognition for scanned PDF pages with the Tesseract command-line program."""

import io
import logging
import os
import shutil
import subprocess
from pathlib import Path
from threading import Lock

import pypdfium2

from neurobase.config import get_settings

logger = logging.getLogger(__name__)

RENDER_DPI = 300  # the resolution Tesseract recommends
MAX_IMAGE_SIDE_PIXELS = 5000  # bounds memory for PDFs with huge page sizes
PAGE_TIMEOUT_SECONDS = 120
# The Windows installer does not add its folder to PATH.
WINDOWS_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# PDFium is not thread-safe, and one page at a time also limits CPU load.
_lock = Lock()


class OcrError(RuntimeError):
    """The message is safe to show to the user."""


def find_tesseract() -> str | None:
    command = get_settings().tesseract_command
    if not command:
        return None
    return shutil.which(command) or (str(WINDOWS_PATH) if WINDOWS_PATH.exists() else None)


def read_pages(data: bytes, page_indexes: list[int]) -> dict[int, str]:
    """Recognise the given zero-based PDF pages and return their text by index."""
    executable = find_tesseract()
    if executable is None:
        raise OcrError("This scanned document needs OCR, but Tesseract is not installed.")
    limit = get_settings().ocr_max_pages
    if len(page_indexes) > limit:
        raise OcrError(f"The PDF has more than {limit} pages that need OCR.")
    with _lock, pypdfium2.PdfDocument(data) as pdf:
        return {i: _recognise(executable, _render(pdf, i)) for i in page_indexes}


def _render(pdf: pypdfium2.PdfDocument, index: int) -> bytes:
    page = pdf[index]
    scale = min(RENDER_DPI / 72, MAX_IMAGE_SIDE_PIXELS / max(page.get_size()))
    buffer = io.BytesIO()
    page.render(scale=scale, grayscale=True).to_pil().save(buffer, "PNG")
    return buffer.getvalue()


def _recognise(executable: str, image: bytes) -> str:
    try:
        result = subprocess.run(
            [executable, "stdin", "stdout", "-l", get_settings().ocr_languages],
            input=image,
            capture_output=True,
            check=True,
            timeout=PAGE_TIMEOUT_SECONDS,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except subprocess.TimeoutExpired as exc:
        raise OcrError("OCR took too long.") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error("Tesseract failed: %s", getattr(exc, "stderr", None) or exc)
        raise OcrError(
            "OCR failed. Check that Tesseract has Turkish and English language data."
        ) from exc
    return result.stdout.decode("utf-8", errors="replace")
