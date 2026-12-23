"""M1 unit tests for app.rag.chunking (spec: M1-ingestion.md, Tests)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.rag.chunking import ManifestEntry, chunk_pages, split_articles
from app.rag.manifest import DOC_ID_MAX_LENGTH, LOG_ID_MAX_LENGTH

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _entry(**overrides: object) -> ManifestEntry:
    data: dict[str, object] = {
        "doc_id": "sample-tr",
        "title": "Örnek Yönetmelik",
        "language": "tr",
        "file": "sample-tr.txt",
        "source_url": "https://example.gov.tr/sample",
        "downloaded": date(2026, 12, 19),
        "terms_note": "Official text, public",
    }
    return ManifestEntry.model_validate({**data, **overrides})


def test_article_split_tr() -> None:
    text = (FIXTURES / "sample_tr.txt").read_text(encoding="utf-8")
    sections = split_articles(text)
    headings = [heading for heading, _ in sections]
    assert headings[0] is None  # intro text before the first heading
    assert any("Madde 5" in (h or "") for h in headings)
    assert any("Madde 12" in (h or "") for h in headings)


def test_article_split_en() -> None:
    text = (FIXTURES / "sample_en.txt").read_text(encoding="utf-8")
    headings = [heading for heading, _ in split_articles(text)]
    assert headings[0] is None
    assert any("Article 3" in (h or "") for h in headings)
    assert any("Article 8" in (h or "") for h in headings)


def test_heading_case_does_not_matter() -> None:
    sections = split_articles("Giriş.\nMADDE 7 - Silme\nMetin.\narticle 2 - İşlem\nMetin.\n")
    assert [heading for heading, _ in sections] == [None, "MADDE 7 - Silme", "article 2 - İşlem"]


def test_text_without_headings_has_none_heading() -> None:
    sections = split_articles("Sadece düz metin, başlık yok.")
    assert sections == [(None, "Sadece düz metin, başlık yok.\n")]


def test_ids_stable_across_two_runs() -> None:
    entry = _entry()
    pages = [(1, (FIXTURES / "sample_tr.txt").read_text(encoding="utf-8"))]
    first = [chunk.chunk_id for chunk in chunk_pages(entry, pages)]
    second = [chunk.chunk_id for chunk in chunk_pages(entry, pages)]
    assert first == second
    assert first


def test_every_metadata_field_is_filled() -> None:
    entry = _entry()
    pages = [(1, (FIXTURES / "sample_tr.txt").read_text(encoding="utf-8"))]
    for chunk in chunk_pages(entry, pages):
        assert chunk.chunk_id
        assert chunk.doc_id == "sample-tr"
        assert chunk.title
        assert chunk.language == "tr"
        assert chunk.page == 1
        assert chunk.heading is None or chunk.heading
        assert chunk.source_url
        assert chunk.ingested_at
        assert chunk.text


def test_index_counts_within_page() -> None:
    entry = _entry(doc_id="doc-x")
    pages = [
        (1, "Madde 1 - Bir\nMetin bir.\nMadde 2 - İki\nMetin iki.\n"),
        (2, "Madde 3 - Üç\nMetin üç.\n"),
    ]
    ids = [chunk.chunk_id for chunk in chunk_pages(entry, pages)]
    assert ids[:2] == ["doc-x:p1:c0", "doc-x:p1:c1"]
    assert "doc-x:p2:c0" in ids  # the index restarts on the second page


def test_chunk_size_is_respected() -> None:
    entry = _entry()
    long_text = ("Uzun paragraf cümlesi. " * 200 + "\n") * 3
    pages = [(1, "Madde 1 - Uzun\n" + long_text)]
    chunks = chunk_pages(entry, pages)
    assert chunks
    assert all(len(chunk.text) <= 1000 for chunk in chunks)


def test_empty_pages_give_no_chunks() -> None:
    assert chunk_pages(_entry(), []) == []


def test_chunk_id_format() -> None:
    entry = _entry(doc_id="kvkk-6698-tr")
    pages = [(7, "Madde 7 - Silme\nMetin.\n")]
    (chunk,) = chunk_pages(entry, pages)
    assert chunk.chunk_id == "kvkk-6698-tr:p7:c0"
    assert chunk.heading == "Madde 7 - Silme"


@pytest.mark.parametrize("language", ["tr", "en"])
def test_language_is_carried_into_metadata(language: str) -> None:
    entry = _entry(language=language)
    (chunk,) = chunk_pages(entry, [(1, "Madde 1 - X\nMetin.\n")])
    assert chunk.language == language


def test_chunk_id_stays_within_the_log_limit() -> None:
    # MINOR: a long doc_id plus the ":pN:cN" suffix must still fit the 64-char
    # log field, otherwise the scan log emits it as invalid.
    doc_id = "a" * DOC_ID_MAX_LENGTH
    entry = _entry(doc_id=doc_id)
    chunks = chunk_pages(entry, [(999, "Madde 1 - X\nMetin.\n")])
    assert chunks
    assert all(len(chunk.chunk_id) <= LOG_ID_MAX_LENGTH for chunk in chunks)
