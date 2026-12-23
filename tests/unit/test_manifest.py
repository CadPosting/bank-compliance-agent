"""M1 unit tests for app.rag.manifest (spec: M1-ingestion.md, Tests)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.manifest import (
    CHUNK_ID_SUFFIX_RESERVE,
    DOC_ID_MAX_LENGTH,
    LOG_ID_MAX_LENGTH,
    ManifestEntry,
    ManifestError,
    load_manifest,
)

VALID_ENTRY = {
    "doc_id": "sample-tr",
    "title": "Örnek Yönetmelik",
    "language": "tr",
    "file": "sample-tr.html",
    "source_url": "https://example.gov.tr/sample",
    "downloaded": "2026-12-19",
    "terms_note": "Official legislation text, public",
}


def _write_manifest(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    import yaml

    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(entries, allow_unicode=True), encoding="utf-8")
    # Only create the source file when it stays inside tmp_path (traversal
    # tests point outside on purpose).
    target = (tmp_path / str(entries[0]["file"])).resolve()
    if target.is_relative_to(tmp_path.resolve()):
        target.write_text("x", encoding="utf-8")
    return path


def test_valid_manifest_loads(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, [VALID_ENTRY])
    entries = load_manifest(path)
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, ManifestEntry)
    assert entry.doc_id == "sample-tr"
    assert entry.language == "tr"
    assert entry.downloaded.isoformat() == "2026-12-19"


def test_missing_terms_note_fails(tmp_path: Path) -> None:
    entry = {key: value for key, value in VALID_ENTRY.items() if key != "terms_note"}
    path = _write_manifest(tmp_path, [entry])
    with pytest.raises(ManifestError, match="terms_note"):
        load_manifest(path)


def test_empty_terms_note_fails_in4(tmp_path: Path) -> None:
    entry = dict(VALID_ENTRY, terms_note="   ")
    path = _write_manifest(tmp_path, [entry])
    with pytest.raises(ManifestError, match="terms_note"):
        load_manifest(path)


@pytest.mark.parametrize("bad_file", ["../../etc/passwd", "sub/../../../secret.pdf", "/etc/passwd"])
def test_path_traversal_fails(tmp_path: Path, bad_file: str) -> None:
    entry = dict(VALID_ENTRY, file=bad_file)
    path = _write_manifest(tmp_path, [entry])
    with pytest.raises(ManifestError, match="escapes"):
        load_manifest(path)


def test_duplicate_doc_id_fails(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, [VALID_ENTRY, dict(VALID_ENTRY)])
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(path)


def test_invalid_language_fails(tmp_path: Path) -> None:
    entry = dict(VALID_ENTRY, language="de")
    path = _write_manifest(tmp_path, [entry])
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_missing_manifest_file_fails(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "manifest.yaml")


def test_not_a_list_fails(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text("doc_id: x\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="list"):
        load_manifest(path)


@pytest.mark.parametrize("doc_id", ["sample tr", "örnek", "a" * (DOC_ID_MAX_LENGTH + 1)])
def test_doc_id_must_be_log_safe(tmp_path: Path, doc_id: str) -> None:
    # MINOR: the scan log emits doc_id only when it is identifier-shaped and
    # fits in 64 characters, leaving room for the chunk id suffix.
    path = _write_manifest(tmp_path, [dict(VALID_ENTRY, doc_id=doc_id)])
    with pytest.raises(ManifestError, match="doc_id"):
        load_manifest(path)


def test_doc_id_at_the_length_boundary_is_accepted(tmp_path: Path) -> None:
    doc_id = "a" * DOC_ID_MAX_LENGTH
    path = _write_manifest(tmp_path, [dict(VALID_ENTRY, doc_id=doc_id)])
    (entry,) = load_manifest(path)
    assert entry.doc_id == doc_id
    assert len(doc_id) == DOC_ID_MAX_LENGTH == LOG_ID_MAX_LENGTH - CHUNK_ID_SUFFIX_RESERVE


@pytest.mark.parametrize("note", ["UNVERIFIED: official text", "  unverified: check terms"])
def test_unverified_terms_note_fails_in4(tmp_path: Path, note: str) -> None:
    entry = dict(VALID_ENTRY, terms_note=note)
    path = _write_manifest(tmp_path, [entry])
    with pytest.raises(ManifestError, match="UNVERIFIED"):
        load_manifest(path)
