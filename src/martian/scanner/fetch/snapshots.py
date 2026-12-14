"""Snapshots of fetched content for the backend to keep under the organisation's retention
(MartianSecurity/martian-notes#448).

A scan result names the SHA-256 of every fetch (the fetch receipts and the reference's ``content_sha256``
fact); a snapshot is the bytes behind that hash, so a reviewer can later see what the scan judged and
show that the page changed after it. The worker posts them to the backend's snapshot route while it holds
the scan's lease (``martian.scanner.worker``); the backend stores them for the organisation, serves them
as evidence and deletes them when their retention ends, on request and with the organisation.

:func:`snapshots` takes every fetch the fetch stage made that got an answer (the scanner's copy, the
agent's copy, a repository's archive and a plugin's files), one manifest item per fetch and one archive
member per distinct body, named by its SHA-256. The bytes are what was read, cut or not: the hash in the
result is of exactly these bytes. Bodies past :data:`MAX_SNAPSHOT_BYTES` or :data:`MAX_SNAPSHOTS` are
left out and listed in ``left_out``; the backend lists their hashes as not stored.

The fetched bytes are hostile: they are packed as data and never opened, decoded or run here.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from typing import Any

from martian.scanner.fetch.http import Fetched
from martian.scanner.fetch.stage import FetchReport

MAX_SNAPSHOT_BYTES = 48 * 1024 * 1024
"""The most fetched bytes one scan posts (the backend's archive limit is 50 MiB)."""
MAX_SNAPSHOTS = 128
"""The most fetches one scan posts; the backend refuses more."""


@dataclass(frozen=True)
class Snapshots:
    items: tuple[dict[str, Any], ...]
    """One per fetch kept: reference id, address, final address, identity, fetch state, status, content
    type, SHA-256 and size."""
    archive: bytes
    """A ZIP with one member per distinct body, named by its SHA-256."""
    left_out: tuple[str, ...] = ()
    """SHA-256 of the bodies not posted because the caps were reached."""

    def manifest(self, lease_token: str) -> dict[str, Any]:
        return {"lease_token": lease_token, "snapshots": list(self.items)}


def _fetches(report: FetchReport) -> list[tuple[str, Fetched]]:
    found: list[tuple[str, Fetched]] = []
    for resource in report.resources:
        fetches = [resource.scanner, resource.agent]
        if resource.repository is not None:
            fetches += list(resource.repository.fetches)
        seen: set[int] = set()
        for fetched in fetches:
            if fetched is None or id(fetched) in seen or fetched.status is None:
                continue
            seen.add(id(fetched))
            found.append((resource.reference_id, fetched))
    return found


def snapshots(report: FetchReport | None) -> Snapshots | None:
    """The snapshots of every fetch with an answer, or ``None`` when nothing was fetched."""
    if report is None:
        return None
    items: list[dict[str, Any]] = []
    bodies: dict[str, bytes] = {}
    left_out: list[str] = []
    total = 0
    for reference_id, fetched in _fetches(report):
        sha256 = fetched.sha256
        assert sha256 is not None
        if sha256 not in bodies:
            if len(items) >= MAX_SNAPSHOTS or total + len(fetched.body) > MAX_SNAPSHOT_BYTES:
                if sha256 not in left_out:
                    left_out.append(sha256)
                continue
            bodies[sha256] = fetched.body
            total += len(fetched.body)
        elif len(items) >= MAX_SNAPSHOTS:
            continue
        items.append(
            {
                "reference_id": reference_id,
                "url": fetched.url[:2048],
                "final_url": fetched.final_url[:2048] if fetched.final_url else None,
                "identity": fetched.identity.value,
                "fetch_state": fetched.state.value,
                "status": fetched.status,
                "content_type": (fetched.content_type or "")[:200] or None,
                "sha256": sha256,
                "size": len(fetched.body),
            }
        )
    if not items:
        return None
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for sha256, body in bodies.items():
            member = zipfile.ZipInfo(sha256, date_time=(1980, 1, 1, 0, 0, 0))
            member.external_attr = 0o100644 << 16  # a regular file, read-only to others, never executable
            archive.writestr(member, body, zipfile.ZIP_DEFLATED)
    return Snapshots(tuple(items), buffer.getvalue(), tuple(left_out))
