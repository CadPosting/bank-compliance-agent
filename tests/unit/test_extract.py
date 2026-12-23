"""M1 unit tests for app.rag.extract (spec: M1-ingestion.md, Tests).

The PDF fixture is a minimal PDF the test builds itself, so there are no
real documents and no network.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.extract import ExtractionError, extract_pages

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF, one page per text string."""
    objects: list[bytes] = []
    n_pages = len(pages)
    # 1: catalog, 2: pages, then per page: page dict + content stream, last: font.
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    font_obj = 3 + 2 * n_pages
    for i, page_text in enumerate(pages):
        page_obj = 3 + 2 * i
        content_obj = page_obj + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_obj} 0 R >> >> "
                f"/Contents {content_obj} 0 R >>"
            ).encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({page_text}) Tj ET".encode("latin-1")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


def test_pdf_pages_start_at_one(tmp_path: Path) -> None:
    path = tmp_path / "sample.pdf"
    path.write_bytes(_make_pdf(["Birinci sayfa metni", "Ikinci sayfa metni"]))
    pages = extract_pages(path)
    assert [number for number, _ in pages] == [1, 2]
    assert "Birinci" in pages[0][1]
    assert "Ikinci" in pages[1][1]


def test_pdf_without_text_fails(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    path.write_bytes(_make_pdf([""]))
    with pytest.raises(ExtractionError, match="no extractable text"):
        extract_pages(path)


def test_html_fixture_gives_single_page_one() -> None:
    pages = extract_pages(FIXTURES / "sample_tr.html")
    assert len(pages) == 1
    number, text = pages[0]
    assert number == 1
    assert "Madde 5" in text
    # Script and style content is not visible text.
    assert "gizliDegisken" not in text
    assert "display: none" not in text


def test_html_en_fixture_visible_text() -> None:
    pages = extract_pages(FIXTURES / "sample_en.html")
    assert len(pages) == 1
    assert "Article 3" in pages[0][1]
    assert "secret" not in pages[0][1]


def test_html_hidden_elements_are_not_extracted() -> None:
    pages = extract_pages(FIXTURES / "sample_hidden.html")
    text = pages[0][1]
    assert "Madde 5" in text
    assert "görünür metnidir" in text
    assert "Madde 103" in text
    # hidden attribute, display:none and visibility:hidden content is dropped.
    assert "gizli attribute" not in text
    assert "gizli stil" not in text
    assert "gizli görünürlük" not in text
    assert "bölüm altındaki metin" not in text


def test_unsupported_extension_fails(tmp_path: Path) -> None:
    path = tmp_path / "notes.docx"
    path.write_bytes(b"x")
    with pytest.raises(ExtractionError, match="unsupported"):
        extract_pages(path)


def test_missing_html_file_fails(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError, match="cannot read"):
        extract_pages(tmp_path / "missing.html")
