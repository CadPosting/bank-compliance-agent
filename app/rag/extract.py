"""Text extraction from source documents (M1 spec: ``app/rag/extract.py``).

PDF gives one ``(page_number, text)`` pair per page, pages starting at 1.
HTML gives a single page 1 with the visible text (scripts and styles
removed). Empty pages are skipped; a document with no text at all is an
error, because ingesting it silently would hide a broken download.
"""

from __future__ import annotations

from pathlib import Path

import pypdf
from bs4 import BeautifulSoup, Tag
from pypdf.errors import PdfReadError

_HTML_SUFFIXES = frozenset({".html", ".htm"})
_PDF_SUFFIXES = frozenset({".pdf"})

# Not visible text on the page, so never extracted.
_HIDDEN_TAGS = frozenset({"script", "style"})


class ExtractionError(ValueError):
    """Raised when a source file cannot be read or has no text."""


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Extract ``(page_number, text)`` pairs from a PDF or HTML file."""
    suffix = path.suffix.lower()
    if suffix in _PDF_SUFFIXES:
        return _pdf_pages(path)
    if suffix in _HTML_SUFFIXES:
        return [(1, _html_text(path))]
    raise ExtractionError(f"unsupported source file type: {path.suffix!r}")


def _pdf_pages(path: Path) -> list[tuple[int, str]]:
    try:
        reader = pypdf.PdfReader(path)
        pages = [
            (number, text)
            for number, page in enumerate(reader.pages, start=1)
            if (text := page.extract_text() or "").strip()
        ]
    except (PdfReadError, OSError) as exc:
        raise ExtractionError(f"cannot read PDF: {path.name}") from exc
    if not pages:
        raise ExtractionError(f"PDF has no extractable text: {path.name}")
    return pages


def _is_hidden(tag: Tag) -> bool:
    """True when a tag is hidden: the ``hidden`` attribute or a hiding style."""
    if tag.has_attr("hidden"):
        return True
    style = tag.get("style")
    if not isinstance(style, str):
        return False
    compact = "".join(style.split()).lower()
    return "display:none" in compact or "visibility:hidden" in compact


def _html_text(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExtractionError(f"cannot read HTML: {path.name}") from exc
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(list(_HIDDEN_TAGS)):
        tag.decompose()
    # Hidden elements are not visible text, and hidden instructions would
    # otherwise reach retrieval.
    for tag in soup.find_all(_is_hidden):
        tag.decompose()
    # Keep one line per text node so article headings stay at line start
    # (chunking splits on heading lines), but collapse whitespace within
    # each line.
    lines = [" ".join(line.split()) for line in soup.get_text("\n").splitlines()]
    text = "\n".join(line for line in lines if line)
    if not text:
        raise ExtractionError(f"HTML has no visible text: {path.name}")
    return text
