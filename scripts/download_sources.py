"""Download the source documents listed in data/sources/manifest.yaml.

The files are not in the repository (only short quotes from them are used, see
the README). This fetches each missing file from its ``source_url`` into
``data/sources/``. Existing files are left alone. HTTPS only; the manifest is
the only list of URLs, so nothing else is ever fetched.

Usage: python scripts/download_sources.py [--manifest data/sources/manifest.yaml]
"""

from __future__ import annotations

import argparse
import ssl
import sys
from pathlib import Path

import httpx
import truststore

from app.rag.manifest import load_manifest

_UA = "bank-compliance-agent source downloader"


def _looks_right(name: str, kind: str, body: bytes) -> bool:
    """Reject empty bodies and error pages saved under a document's name."""
    if len(body) < 1024:
        return False
    if name.endswith(".pdf"):
        return "pdf" in kind and body.startswith(b"%PDF")
    if name.endswith(".html"):
        return "html" in kind and b"<html" in body[:4096].lower()
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="data/sources/manifest.yaml")
    args = parser.parse_args(argv)
    manifest = Path(args.manifest)
    sources_dir = manifest.parent
    failures = 0
    # The OS trust store, not certifi: kvkk.gov.tr serves an incomplete chain
    # that macOS/Windows complete on their own and OpenSSL alone rejects.
    tls = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with httpx.Client(
        timeout=60, verify=tls, follow_redirects=False, headers={"User-Agent": _UA}
    ) as client:
        for entry in load_manifest(manifest):
            target = (sources_dir / entry.file).resolve()
            if not target.is_relative_to(sources_dir.resolve()):
                print(f"skip {entry.doc_id}: path escapes {sources_dir}", file=sys.stderr)
                failures += 1
                continue
            if target.exists():
                print(f"have  {entry.file}")
                continue
            if not entry.source_url.startswith("https://"):
                print(f"skip {entry.doc_id}: not an https URL", file=sys.stderr)
                failures += 1
                continue
            try:
                response = client.get(entry.source_url)
            except httpx.HTTPError as exc:
                print(f"fail  {entry.file}: {type(exc).__name__}", file=sys.stderr)
                failures += 1
                continue
            kind = response.headers.get("content-type", "")
            body = response.content
            if response.status_code != 200 or not _looks_right(entry.file, kind, body):
                print(f"fail  {entry.file}: HTTP {response.status_code} {kind}", file=sys.stderr)
                failures += 1
                continue
            try:
                # "xb": exclusive create, so a file that appeared meanwhile (or a
                # symlink planted at the path) is never written through.
                with open(target, "xb") as handle:
                    handle.write(body)
            except FileExistsError:
                print(f"have  {entry.file}")
                continue
            print(f"got   {entry.file} ({len(response.content) // 1024} KB)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
