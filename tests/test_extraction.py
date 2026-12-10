import io

import docx
import pytest
from reportlab.pdfgen import canvas

from neurobase import ocr
from neurobase.extraction import InvalidDocumentError, extract, safe_filename, validate


def make_pdf(*pages: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(50, 800, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_pdf_keeps_page_numbers():
    pages = extract("a.pdf", make_pdf("first page", "second page"))
    assert [(p.page, p.text.strip()) for p in pages] == [(1, "first page"), (2, "second page")]


def test_docx_includes_tables():
    document = docx.Document()
    document.add_paragraph("Çalışma saatleri")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Pazartesi", "09:00"
    buffer = io.BytesIO()
    document.save(buffer)
    validate("a.docx", buffer.getvalue())
    [page] = extract("a.docx", buffer.getvalue())
    assert "Çalışma saatleri" in page.text
    assert "Pazartesi | 09:00" in page.text


@pytest.mark.parametrize(
    ("filename", "data"),
    [
        ("a.exe", b"MZ"),
        ("a.pdf", b"not a pdf"),
        ("a.docx", b"not a zip"),
        ("a.txt", b"\xff\xfe\x00"),
        ("a.md", b""),
    ],
)
def test_invalid_uploads_are_rejected(filename, data):
    with pytest.raises(InvalidDocumentError):
        validate(filename, data)


def test_corrupt_pdf_is_rejected():
    with pytest.raises(InvalidDocumentError):
        extract("a.pdf", b"%PDF-1.7 garbage")


def test_filename_path_is_removed():
    assert safe_filename("..\\..\\etc/passwd.txt") == "passwd.txt"


def test_only_pages_without_text_go_to_ocr_and_keep_their_number(monkeypatch):
    requested = []

    def read_pages(_: bytes, indexes: list[int]) -> dict[int, str]:
        requested.extend(indexes)
        return dict.fromkeys(indexes, "scanned text")

    monkeypatch.setattr(ocr, "read_pages", read_pages)
    pages = extract("a.pdf", make_pdf("digital text", ""))
    assert requested == [1]
    assert [(p.page, p.text.strip()) for p in pages] == [(1, "digital text"), (2, "scanned text")]


def test_missing_ocr_only_fails_a_fully_scanned_pdf(monkeypatch):
    monkeypatch.setattr(ocr, "find_tesseract", lambda: None)
    assert extract("a.pdf", make_pdf("digital text", ""))[0].text.strip() == "digital text"
    with pytest.raises(InvalidDocumentError, match="Tesseract"):
        extract("a.pdf", make_pdf(""))
