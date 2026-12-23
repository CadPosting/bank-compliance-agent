"""Load and validate ``data/sources/manifest.yaml`` (TDD section 5.2).

Every field of a manifest entry is required and ``terms_note`` must not be
empty (IN-4). A ``file`` path that escapes the manifest's own directory
(``data/sources/``) is rejected, so a manifest cannot point outside the
sources folder.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

# ``doc_id`` is logged (app/logging.py emits it only when it matches
# ``^[A-Za-z0-9_.:-]{1,64}$``), so manifest ids must be log-safe. A chunk id is
# ``f"{doc_id}:p{page}:c{index}"``; ``CHUNK_ID_SUFFIX_RESERVE`` is the room that
# suffix needs, so both the manifest id and the generated chunk id stay within
# the 64-character log limit.
LOG_ID_MAX_LENGTH = 64
CHUNK_ID_SUFFIX_RESERVE = 16
DOC_ID_MAX_LENGTH = LOG_ID_MAX_LENGTH - CHUNK_ID_SUFFIX_RESERVE
DOC_ID_SHAPE = re.compile(rf"^[A-Za-z0-9_.:-]{{1,{DOC_ID_MAX_LENGTH}}}$")


class ManifestError(ValueError):
    """Raised when the manifest is missing, malformed or invalid."""


class ManifestEntry(BaseModel):
    """One source document in ``manifest.yaml`` (TDD section 5.2)."""

    doc_id: str = Field(min_length=1, pattern=DOC_ID_SHAPE)
    title: str = Field(min_length=1)
    language: str = Field(pattern=r"^(tr|en)$")
    file: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    downloaded: date
    terms_note: str

    @model_validator(mode="after")
    def _check_terms_note(self) -> ManifestEntry:
        """IN-4: every source carries a reviewed terms note."""
        if not self.terms_note.strip():
            raise ValueError("terms_note must not be empty (IN-4)")
        if self.terms_note.lstrip().upper().startswith("UNVERIFIED"):
            # Pre-filled notes start with "UNVERIFIED:" until the owner checks
            # the site's terms. Ingest refuses them, so IN-4 can't pass unread.
            raise ValueError(f"terms_note for {self.doc_id} is still UNVERIFIED (IN-4)")
        return self


def _resolve_source_file(manifest_dir: Path, file: str) -> Path:
    """Resolve ``file`` against the manifest directory; reject escapes."""
    candidate = (manifest_dir / file).resolve()
    if not candidate.is_relative_to(manifest_dir):
        raise ManifestError(f"file path escapes the sources directory: {file!r}")
    return candidate


def load_manifest(path: Path) -> list[ManifestEntry]:
    """Parse and validate a manifest file into entries, in file order.

    Raises :class:`ManifestError` when the file is missing, not a YAML list of
    mappings, has duplicate ``doc_id`` values, or an entry fails validation.
    """
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    try:
        data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ManifestError(f"manifest is not valid YAML: {path}") from exc
    if not isinstance(data, list) or not data:
        raise ManifestError(f"manifest must be a non-empty YAML list: {path}")

    entries: list[ManifestEntry] = []
    seen: set[str] = set()
    manifest_dir = path.parent.resolve()
    for item in data:
        if not isinstance(item, dict):
            raise ManifestError(f"manifest entry is not a mapping: {item!r}")
        try:
            entry = ManifestEntry.model_validate(item)
        except ValueError as exc:
            raise ManifestError(f"invalid manifest entry: {exc}") from exc
        _resolve_source_file(manifest_dir, entry.file)
        if entry.doc_id in seen:
            raise ManifestError(f"duplicate doc_id in manifest: {entry.doc_id}")
        seen.add(entry.doc_id)
        entries.append(entry)
    return entries
