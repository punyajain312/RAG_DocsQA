"""PDF -> raw text with page numbers using PyMuPDF.

One parser (`parse_pdf_bytes`) with a convenience wrapper for files on disk
(`parse_pdf`), so the parsing rules live in a single place.
"""

import logging
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)


def parse_pdf_bytes(content: bytes, filename: str) -> list[dict]:
    """Parse a PDF held in memory (e.g. an uploaded file).

    Returns one {text, page_number, source_filename} dict per page that has
    text. `filename` is used for citations and error messages.
    """
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Cannot parse PDF '{filename}': {exc}") from exc

    with doc:
        if doc.page_count == 0:
            raise ValueError(f"PDF '{filename}' has no pages")
        pages = [
            {"text": text, "page_number": page_num + 1, "source_filename": filename}
            for page_num in range(doc.page_count)
            if (text := doc.load_page(page_num).get_text("text")).strip()
        ]

    logger.info("Parsed %d pages from '%s'", len(pages), filename)
    return pages


def parse_pdf(file_path: str | Path) -> list[dict]:
    """Parse a PDF file on disk. Same output as `parse_pdf_bytes`."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    return parse_pdf_bytes(path.read_bytes(), path.name)
