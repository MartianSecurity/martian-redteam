"""Registry sources: fetch an add-on by name, the way its installer would (MartianSecurity/martian-notes#482).

The backend never fetches (decision A1). It hands the worker a source in the scan's claim, and the
worker fetches it through the resolver session (:class:`martian.scanner.resolvers.Session`): every
request goes through the checked transport (public addresses only, no redirect followed, size and time
caps), credentials go only to the host they are for, and every question that decided *what* was fetched
is kept as a receipt.

- ``skill``: a folder of a GitHub repository (:mod:`.github`). Without a ref, the head of the default
  branch, which is what the skills installer takes. The commit is recorded; each file is checked against
  the git blob id the tree names.
- ``npm`` and ``pypi``: a package (:mod:`.packages`). Without a version, the one the installer picks:
  npm's ``latest`` tag; on PyPI the latest release's pure-Python wheel when there is one, else its source
  archive. The archive's published digest is checked before it is unpacked, safely
  (:func:`martian.scanner.bundle.unpack`).
- ``mcp_registry``: an entry of the official MCP Registry (:mod:`.mcp`): its ``server.json`` as published,
  and the first npm or PyPI package it names, fetched as above. A remote server's URL is recorded; a
  remote server is not fetched.

Nothing fetched is run, imported or evaluated. A fetch that cannot be completed whole fails the scan with
a code (:class:`SourceError`); it is never scanned as if it were complete. What a package archive held and
was not unpacked (a link, a device) is named in ``resolved`` (``not_unpacked``).

:func:`pack` writes the fetched folder as the ZIP archive the backend checks and stores.
"""

from __future__ import annotations

import io
import os
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from martian.scanner.findings.model import Evidence
from martian.scanner.resolvers.model import FactValue
from martian.scanner.resolvers.session import Exchange, Session

MAX_FILE_BYTES = 10 * 1024 * 1024
"""The backend refuses a file larger than this, and the inventory would skip it."""
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_FILES = 2000
MAX_RECEIPTS = 12
RECEIPT_TEXT = 1000
"""What the backend keeps of a receipt's text."""
SOURCE_TYPES = ("skill", "mcp_registry", "npm", "pypi")


class SourceError(Exception):
    """The source could not be fetched whole: a stable code, a message for the customer, and whether
    another attempt may succeed."""

    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass(frozen=True)
class Fetched:
    root: Path
    """The folder the fetched files are in."""
    type: str
    resolved: Mapping[str, FactValue]
    receipts: tuple[Evidence, ...] = field(default_factory=tuple)

    def manifest(self, lease_token: str) -> dict[str, Any]:
        """The ``manifest`` part of ``POST /v1/scanner/worker/scans/{scan_id}/source``."""
        receipts = []
        for receipt in self.receipts[:MAX_RECEIPTS]:
            data = receipt.to_json()
            for key in ("summary", "query", "source", "answer"):
                if isinstance(data.get(key), str):
                    data[key] = data[key][:RECEIPT_TEXT]
            receipts.append(data)
        return {"lease_token": lease_token, "type": self.type, "resolved": dict(self.resolved), "receipts": receipts}


def _check_status(exchange: Exchange, what: str) -> None:
    """Raise the :class:`SourceError` an answer's status means; return for 200."""
    if exchange.error is not None:
        raise SourceError(
            "source_unavailable", f"{what} could not be asked: {exchange.error.reason.value}", retryable=True
        )
    status = exchange.status or 0
    if status in (404, 410):
        raise SourceError("source_not_found", f"{what} does not exist", retryable=False)
    if status in (401, 403, 407):
        raise SourceError("source_not_public", f"{what} answered {status}: it is not public", retryable=False)
    if status == 429 or status >= 500:
        raise SourceError("source_unavailable", f"{what} answered {status}", retryable=True)
    if status != 200:
        raise SourceError("source_unexpected", f"{what} answered {status}", retryable=False)


def answer_of(exchange: Exchange, what: str) -> Any:
    """The JSON answer of a registry, or the :class:`SourceError` its status means."""
    _check_status(exchange, what)
    try:
        return exchange.json()
    except ValueError as error:
        raise SourceError(
            "source_unexpected", f"{what} did not answer readable JSON: {error}", retryable=False
        ) from None


def body_of(exchange: Exchange, what: str, *, limit: int) -> bytes:
    """The whole body of a download, or the :class:`SourceError` its status or size means."""
    _check_status(exchange, what)
    assert exchange.response is not None
    if exchange.response.truncated or len(exchange.response.body) > limit:
        raise SourceError("source_too_large", f"{what} is larger than {limit} bytes", retryable=False)
    return exchange.response.body


def safe_relative(path: str) -> str:
    """A relative path from a hostile listing, or :class:`SourceError` when it could leave the folder."""
    parts = path.split("/")
    if (
        not path
        or path.startswith("/")
        or "\\" in path
        or "\0" in path
        or any(part in ("", ".", "..") for part in parts)
        or any(ord(ch) < 32 for ch in path)
    ):
        raise SourceError("source_unsafe_path", f"the source names an unsafe path: {path[:200]!r}", retryable=False)
    return path


def write_file(root: Path, relative: str, data: bytes) -> None:
    """Write one fetched file under ``root``, never through a link and never twice."""
    target = root / safe_relative(relative)
    folder = root
    for part in relative.split("/")[:-1]:
        folder = folder / part
        if folder.is_symlink():
            raise SourceError("source_unsafe_path", f"{relative} passes through a link", retryable=False)
        folder.mkdir(mode=0o700, exist_ok=True)
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    with os.fdopen(descriptor, "wb") as out:
        out.write(data)


def pack(root: Path) -> bytes:
    """The fetched folder as a ZIP archive: regular files only, in path order, with a fixed time, so the same
    files pack to the same bytes."""
    raw = io.BytesIO()
    files = sorted(path for path in root.rglob("*") if path.is_file() and not path.is_symlink())
    if not files:
        raise SourceError("source_empty", "The source holds no files", retryable=False)
    with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            name = path.relative_to(root).as_posix()
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return raw.getvalue()


def fetch_source(spec: Mapping[str, Any], session: Session, root: Path) -> Fetched:
    """Fetch the source ``spec`` (a claim's ``source``) into the empty folder ``root``."""
    from martian.scanner.sources import github, mcp, packages

    kind = spec.get("type")
    if kind == "skill":
        return github.fetch_skill(spec, session, root)
    if kind in ("npm", "pypi"):
        return packages.fetch_package(str(kind), str(spec["name"]), spec.get("version"), session, root)
    if kind == "mcp_registry":
        return mcp.fetch_entry(spec, session, root)
    raise SourceError("source_unsupported", f"no fetcher for a {kind!r} source", retryable=False)


__all__ = ["MAX_FILE_BYTES", "SOURCE_TYPES", "Fetched", "SourceError", "fetch_source", "pack"]
