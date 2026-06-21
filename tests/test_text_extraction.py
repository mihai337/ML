import base64
import os

os.environ.setdefault("ML_USE_STUB_MODELS", "true")

from app import text_extraction  # noqa: E402
from app.config import settings  # noqa: E402


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")


def test_plain_text_extraction():
    text, engine, scanned = text_extraction.extract_text(_b64(b"hello world"), "text/plain")
    assert text == "hello world"
    assert engine == "utf-8"
    assert scanned is False


def test_image_without_ocr_is_marked_scanned(monkeypatch):
    monkeypatch.setattr(settings, "ocr_enabled", False)
    text, engine, scanned = text_extraction.extract_text(_b64(b"\x89PNG..."), "image/png")
    assert text == ""
    assert engine == "ocr-disabled"
    assert scanned is True


def test_image_with_ocr(monkeypatch):
    monkeypatch.setattr(settings, "ocr_enabled", True)
    monkeypatch.setattr(
        text_extraction,
        "_extract_image_text",
        lambda data: ("scanned invoice text", "tesseract", True),
    )
    text, engine, scanned = text_extraction.extract_text(_b64(b"img"), "image/jpeg")
    assert text == "scanned invoice text"
    assert engine == "tesseract"
    assert scanned is True


def test_pdf_ocr_fallback_for_scanned_pages(monkeypatch):
    """A scanned page (no digital text) is filled in by the OCR engine."""
    monkeypatch.setattr(settings, "ocr_enabled", True)

    class _FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class _FakePdf:
        pages = [_FakePage("Page one digital text."), _FakePage("")]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_pdfplumber = type("M", (), {"open": staticmethod(lambda _stream: _FakePdf())})
    monkeypatch.setitem(__import__("sys").modules, "pdfplumber", fake_pdfplumber)
    monkeypatch.setattr(
        text_extraction,
        "_ocr_pdf_pages",
        lambda data, indices: ({i: "OCR-RECOVERED" for i in indices}, "tesseract"),
    )

    text, engine, scanned = text_extraction.extract_text(_b64(b"%PDF-1.4"), "application/pdf")
    assert "Page one digital text." in text
    assert "OCR-RECOVERED" in text
    assert engine == "pdfplumber+tesseract"
    assert scanned is True
