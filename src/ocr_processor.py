"""OCR and text extraction pipeline for Tamil Nadu RDPR 2026 Government Order PDFs.

Handles both native text PDFs and scanned image-only PDFs using PyMuPDF (fitz)
rendered at 300 DPI + Tesseract OCR (eng+tam), followed by domain-specific OCR
artifact cleaning and G.O. metadata extraction.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_OCR_DPI = 300
DEFAULT_OCR_LANG = "eng+tam"
MIN_NATIVE_TEXT_CHARS = 80
DEFAULT_DEPARTMENT = "Rural Development and Panchayat Raj (RDPR)"


@dataclass
class PageContent:
    """Extracted and cleaned text for a single PDF page."""

    page_number: int
    text: str
    extraction_method: str  # "ocr_300dpi" or "pymupdf_text"


@dataclass
class GOMetadata:
    """Structured metadata extracted from a Tamil Nadu Government Order PDF."""

    file_name: str
    go_number: str
    department: str = DEFAULT_DEPARTMENT
    go_date: str = "2026"
    subject: str = ""
    page_count: int = 0


@dataclass
class ProcessedDocument:
    """Complete OCR/text output and metadata for one Government Order PDF."""

    metadata: GOMetadata
    pages: List[PageContent] = field(default_factory=list)
    processed_text_path: Optional[Path] = None


def clean_ocr_text(text: str) -> str:
    """Normalize Unicode and repair common Tesseract OCR artifacts in TN G.O. PDFs."""
    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable control characters while keeping newlines and tabs.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Fix common OCR substitutions in Tamil Nadu Government Orders.
    replacements = [
        (r"\bG\s*\.\s*[0O]\s*[.,]\s*", "G.O. "),
        (r"\bG\s*[0O]\s*\.\s*", "G.O. "),
        (r"\bN\s*[0o]\s*[.,]\s*", "No. "),
        (r"\(\s*M\s*\.?\s*[sS]\s*[.,]?\s*\)", "(Ms.)"),
        (r"\(\s*R\s*\.?\s*[tT]\s*[.,]?\s*\)", "(Rt.)"),
        (r"\(\s*D\s*\.?\s*\)", "(D.)"),
        (r"\bDated\s*[;:]\s*", "Dated: "),
        (r"\bSub\s*[;:]\s*", "Sub: "),
        (r"\bRef\s*[;:]\s*", "Ref: "),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)

    # Collapse accidental double spaces introduced around G.O. tokens.
    text = re.sub(r"G\.O\.\s+\(", "G.O. (", text)
    text = re.sub(r"No\.\s+(\d)", r"No. \1", text)

    # Rejoin hyphenated English words broken across lines.
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)

    # Clean horizontal whitespace per line and collapse excessive blank lines.
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_chunk_prefix(go_number: str, page_number: int) -> str:
    """Format the mandatory chunk header `[G.O. (Ms.) No. X | Page Y]`."""
    clean_go = (go_number or "").strip()
    if not clean_go:
        clean_go = "G.O. (Ms.) No. Unknown"
    elif not clean_go.upper().startswith("G.O."):
        clean_go = f"G.O. (Ms.) No. {clean_go}"
    return f"[{clean_go} | Page {page_number}]"


def _extract_go_number(combined_text: str, file_name: str) -> str:
    """Extract canonical G.O. number from text, falling back to filename."""
    text_patterns = [
        r"G\.O\.\s*\((?:Ms\.|Rt\.|D\.|2D)\)\s*No\.\s*[A-Za-z0-9/\-]+",
        r"G\.O\.\s*(?:Ms\.|Rt\.)\s*No\.\s*[A-Za-z0-9/\-]+",
        r"G\.O\.\s*No\.\s*[A-Za-z0-9/\-]+",
    ]
    for pattern in text_patterns:
        match = re.search(pattern, combined_text, flags=re.IGNORECASE)
        if match:
            normalized = re.sub(r"\s+", " ", match.group(0)).strip()
            # Ensure standard casing for G.O. and No.
            normalized = re.sub(r"^g\.o\.", "G.O.", normalized, flags=re.IGNORECASE)
            normalized = re.sub(r"\bno\.", "No.", normalized, flags=re.IGNORECASE)
            normalized = re.sub(r"\(ms\.\)", "(Ms.)", normalized, flags=re.IGNORECASE)
            normalized = re.sub(r"\(rt\.\)", "(Rt.)", normalized, flags=re.IGNORECASE)
            return normalized

    stem = Path(file_name).stem
    file_match = re.search(
        r"(?:go|g\.o\.?)[_\-\s]*(ms|rt)?[_\-\s]*(?:no)?[_\-\s]*(\d+[a-zA-Z]?)",
        stem,
        flags=re.IGNORECASE,
    )
    if file_match:
        kind = (file_match.group(1) or "Ms").capitalize()
        num = file_match.group(2)
        return f"G.O. ({kind}.) No. {num}"

    num_match = re.search(r"\b(\d{1,4})\b", stem)
    if num_match:
        return f"G.O. (Ms.) No. {num_match.group(1)}"

    return f"G.O. ({stem})"


def _extract_go_date(combined_text: str, file_name: str) -> str:
    """Extract G.O. date string if present."""
    date_patterns = [
        r"(?:Dated|Date)\s*[:\-]?\s*(\d{1,2}[./\-]\d{1,2}[./\-]\d{4})",
        r"(?:Dated|Date)\s*[:\-]?\s*(\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s+\d{4})",
        r"\b(\d{1,2}[./\-]\d{1,2}[./\-]202\d)\b",
    ]
    for pattern in date_patterns:
        match = re.search(pattern, combined_text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

    year_match = re.search(r"(202\d)", file_name)
    return year_match.group(1) if year_match else "2026"


def _extract_department(combined_text: str) -> str:
    """Extract RDPR department/wing label from G.O. text."""
    dept_match = re.search(
        r"Rural\s+Development\s+(?:and|&)\s+Panchayat\s+Raj\s*(?:[\(\[][A-Za-z0-9.\-()]+[\)\]])?\s*Department",
        combined_text,
        flags=re.IGNORECASE,
    )
    if dept_match:
        dept = re.sub(r"\s+", " ", dept_match.group(0)).strip()
        return dept
    return DEFAULT_DEPARTMENT


def _extract_subject(first_page_text: str) -> str:
    """Extract a concise G.O. subject line from the first page."""
    sub_match = re.search(
        r"(?:Sub|Subject)\s*:\s*(.+?)(?=\n\s*(?:Ref|Read|ORDER|G\.O\.|\Z))",
        first_page_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if sub_match:
        subject = re.sub(r"\s+", " ", sub_match.group(1)).strip()
        return subject[:260]

    lines = [ln.strip() for ln in first_page_text.splitlines() if len(ln.strip()) > 20]
    if lines:
        return " ".join(lines[:2])[:260]
    return ""


def _ocr_page_with_pymupdf(
    page: fitz.Page,
    dpi: int = DEFAULT_OCR_DPI,
    lang: str = DEFAULT_OCR_LANG,
) -> str:
    """Render a PyMuPDF page at 300 DPI and run Tesseract OCR."""
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)

    try:
        return pytesseract.image_to_string(image, lang=lang)
    except pytesseract.TesseractError as exc:
        if lang != "eng":
            logger.warning(
                "Tesseract language '%s' unavailable (%s); falling back to 'eng'.",
                lang,
                exc,
            )
            return pytesseract.image_to_string(image, lang="eng")
        raise


def extract_pdf_pages(
    pdf_path: Path,
    dpi: int = DEFAULT_OCR_DPI,
    lang: str = DEFAULT_OCR_LANG,
    force_ocr: bool = False,
    min_native_chars: int = MIN_NATIVE_TEXT_CHARS,
) -> ProcessedDocument:
    """Extract and clean page text from a PDF using native text or 300 DPI OCR."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: List[PageContent] = []
    with fitz.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            native_text = "" if force_ocr else clean_ocr_text(page.get_text("text") or "")
            if not force_ocr and len(re.sub(r"\s+", "", native_text)) >= min_native_chars:
                page_text = native_text
                method = "pymupdf_text"
            else:
                raw_ocr = _ocr_page_with_pymupdf(page, dpi=dpi, lang=lang)
                page_text = clean_ocr_text(raw_ocr)
                method = "ocr_300dpi"

            pages.append(
                PageContent(
                    page_number=idx,
                    text=page_text,
                    extraction_method=method,
                )
            )

    header_sample = "\n".join(p.text for p in pages[:2])
    first_page_text = pages[0].text if pages else ""

    metadata = GOMetadata(
        file_name=pdf_path.name,
        go_number=_extract_go_number(header_sample, pdf_path.name),
        department=_extract_department(header_sample),
        go_date=_extract_go_date(header_sample, pdf_path.name),
        subject=_extract_subject(first_page_text),
        page_count=len(pages),
    )

    return ProcessedDocument(metadata=metadata, pages=pages)


def save_processed_text(document: ProcessedDocument, processed_dir: Path) -> Path:
    """Persist cleaned page-by-page extracted text to `data/processed/<stem>.txt`."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(document.metadata.file_name).stem
    out_path = processed_dir / f"{stem}.txt"

    sections = [
        f"File: {document.metadata.file_name}",
        f"G.O. Number: {document.metadata.go_number}",
        f"Department: {document.metadata.department}",
        f"Date: {document.metadata.go_date}",
        f"Subject: {document.metadata.subject}",
        "",
    ]
    for page in document.pages:
        sections.append(f"=== Page {page.page_number} ({page.extraction_method}) ===")
        sections.append(page.text)
        sections.append("")

    out_path.write_text("\n".join(sections), encoding="utf-8")
    document.processed_text_path = out_path
    return out_path
