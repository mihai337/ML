import base64
from typing import List, Optional, Tuple
import io

from app.config import settings


def _decode_base64(base64_content: str) -> bytes:
    return base64.b64decode(base64_content.encode("utf-8"))


def extract_text(base64_content: str, mime_type: str) -> Tuple[str, str, bool]:
    data = _decode_base64(base64_content)
    if mime_type == "application/pdf":
        return _extract_pdf_text(data)
    if mime_type.startswith("image/"):
        return _extract_image_text(data)
    try:
        return data.decode("utf-8"), "utf-8", False
    except UnicodeDecodeError:
        return "", "unknown", False


def _extract_pdf_text(data: bytes) -> Tuple[str, str, bool]:
    try:
        import pdfplumber
    except ImportError:
        return "", "pdfplumber-missing", False

    page_texts: List[str] = []
    scanned_indices: List[int] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for index, page in enumerate(pdf.pages):
            page_text = (page.extract_text() or "").strip()
            page_texts.append(page_text)
            if len(page_text) < settings.ocr_min_page_chars:
                scanned_indices.append(index)

    contains_scanned_pages = bool(scanned_indices)

    if contains_scanned_pages and settings.ocr_enabled:
        ocr_texts, ocr_engine = _ocr_pdf_pages(data, scanned_indices)
        if ocr_engine == "tesseract":
            for index, ocr_text in ocr_texts.items():
                if ocr_text:
                    page_texts[index] = ocr_text
            text = "\n".join(page_texts).strip()
            return text, "pdfplumber+tesseract", contains_scanned_pages
        # OCR was requested but unavailable; fall through with the digital text.
        text = "\n".join(page_texts).strip()
        return text, ocr_engine, contains_scanned_pages

    text = "\n".join(page_texts).strip()
    return text, "pdfplumber", contains_scanned_pages


def _ocr_pdf_pages(data: bytes, page_indices: List[int]) -> Tuple[dict, str]:
    """OCR the given (zero-based) pages of a PDF. Returns {index: text} and an engine tag."""
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
    except ImportError:
        return {}, "ocr-missing"

    results: dict = {}
    for index in page_indices:
        # pdf2image is 1-based for first_page/last_page.
        images = convert_from_bytes(
            data,
            dpi=settings.ocr_dpi,
            first_page=index + 1,
            last_page=index + 1,
        )
        if not images:
            continue
        results[index] = pytesseract.image_to_string(
            images[0], lang=settings.ocr_language
        ).strip()
    return results, "tesseract"


def _extract_image_text(data: bytes) -> Tuple[str, str, bool]:
    if not settings.ocr_enabled:
        return "", "ocr-disabled", True

    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", "ocr-missing", True

    image = Image.open(io.BytesIO(data))
    text = pytesseract.image_to_string(image, lang=settings.ocr_language).strip()
    return text, "tesseract", True
