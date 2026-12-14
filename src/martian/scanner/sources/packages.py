"""A package from npm or PyPI, at the version its installer would pick, checked against its published digest.

- npm: ``GET registry.npmjs.org/{name}``; the given version, or the ``latest`` tag as ``npm install`` takes
  it. The tarball must be on the registry's own host and match the version's ``dist.integrity`` (SHA-512)
  or, without one, its ``dist.shasum`` (SHA-1).
- PyPI: ``GET pypi.org/pypi/{name}/json`` (or ``/{name}/{version}/json``); the release's pure-Python wheel
  (``py3-none-any`` or ``py2.py3-none-any``), which pip installs on any platform, else its source archive.
  The file must be on ``files.pythonhosted.org`` and match its published SHA-256.

The archive is unpacked by the scanner's safe unpacker into the scan's folder; a top folder every member
shares (npm's ``package/``, an sdist's ``name-version/``) is dropped so paths read as in the package.
"""

from __future__ import annotations

import base64
import hashlib
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from martian.scanner.bundle import BundleError, unpack
from martian.scanner.findings.model import Evidence
from martian.scanner.resolvers.session import Session
from martian.scanner.sources import MAX_TOTAL_BYTES, Fetched, SourceError, answer_of, body_of

NPM = "https://registry.npmjs.org"
PYPI = "https://pypi.org/pypi"
PURE_WHEELS = ("-py3-none-any.whl", "-py2.py3-none-any.whl")
_Choice = tuple[str, str, Callable[[bytes], None], dict[str, Any], list[Evidence]]
"""The version chosen, the archive's address, its digest check, what it resolved to and the receipts."""


def fetch_package(ecosystem: str, name: str, version: str | None, session: Session, root: Path) -> Fetched:
    if ecosystem == "npm":
        chosen, url, check, resolved, receipts = _npm(name, version, session)
    else:
        chosen, url, check, resolved, receipts = _pypi(name, version, session)
    archive = body_of(
        session.ask("web", url, headers={"Accept": "*/*"}, max_bytes=MAX_TOTAL_BYTES),
        f"{name} {chosen}",
        limit=MAX_TOTAL_BYTES,
    )
    check(archive)
    resolved |= unpack_into(archive, root)
    return Fetched(root, ecosystem, resolved, tuple(receipts))


def unpack_into(archive: bytes, root: Path) -> dict[str, Any]:
    """Unpack ``archive`` safely into ``root``, dropping a top folder every member shares."""
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        work = Path(scratch)
        source = work / "archive"
        source.write_bytes(archive)
        out = work / "out"
        out.mkdir()
        try:
            report = unpack(source, out)
        except BundleError as error:
            raise SourceError(
                "source_unreadable", f"The package archive could not be unpacked: {error}", retryable=False
            ) from None
        if not report.complete:
            raise SourceError("source_unreadable", "The package archive could not be unpacked whole", retryable=False)
        top = [path for path in out.iterdir()]
        base = top[0] if len(top) == 1 and top[0].is_dir() and not top[0].is_symlink() else out
        for path in base.iterdir():
            shutil.move(str(path), root / path.name)
    facts: dict[str, Any] = {"files": sum(1 for path in root.rglob("*") if path.is_file())}
    if report.skipped:
        facts["not_unpacked"] = len(report.skipped)
        facts["not_unpacked_first"] = f"{report.skipped[0].path} ({report.skipped[0].reason.value})"[:300]
    return facts


def _on_host(url: Any, host: str, what: str) -> str:
    if not isinstance(url, str) or urlsplit(url).scheme != "https" or (urlsplit(url).hostname or "") != host:
        raise SourceError("source_off_registry", f"{what} is not served from {host}", retryable=False)
    return url


def _npm(name: str, version: str | None, session: Session) -> _Choice:
    recheck = session.settings.recheck
    exchange = session.ask("npm", f"{NPM}/{quote(name, safe='@')}")
    data = answer_of(exchange, f"The npm package {name}")
    if not isinstance(data, dict) or not isinstance(data.get("versions"), dict):
        raise SourceError("source_unexpected", f"npm answered for {name} in an unexpected shape", retryable=False)
    chosen = version or (data.get("dist-tags") or {}).get("latest")
    manifest = data["versions"].get(chosen) if isinstance(chosen, str) else None
    if not isinstance(chosen, str) or not isinstance(manifest, dict):
        raise SourceError("source_not_found", f"npm has no version {chosen} of {name}", retryable=False)
    dist = manifest.get("dist") or {}
    url = _on_host(dist.get("tarball"), "registry.npmjs.org", f"The tarball of {name} {chosen}")
    integrity, shasum = dist.get("integrity"), dist.get("shasum")
    receipts = [
        session.receipt(
            exchange, f"npm {name}: version {chosen}" + ("" if version else " (the latest tag)"), recheck.mutable
        )
    ]

    def check(archive: bytes) -> None:
        if isinstance(integrity, str) and integrity.startswith("sha512-"):
            expected = base64.b64decode(integrity[len("sha512-") :])
            ok = hashlib.sha512(archive).digest() == expected
        elif isinstance(shasum, str):
            ok = hashlib.sha1(archive, usedforsecurity=False).hexdigest() == shasum.lower()
        else:
            raise SourceError("source_integrity", f"npm publishes no digest for {name} {chosen}", retryable=False)
        if not ok:
            raise SourceError(
                "source_integrity",
                f"The tarball of {name} {chosen} does not match its published digest",
                retryable=True,
            )

    resolved = {
        "name": name,
        "version": chosen,
        "tarball": url,
        "integrity": integrity if isinstance(integrity, str) else f"sha1-{shasum}",
    }
    return chosen, url, check, resolved, receipts


def _pypi(name: str, version: str | None, session: Session) -> _Choice:
    recheck = session.settings.recheck
    url = f"{PYPI}/{quote(name)}/{quote(version)}/json" if version else f"{PYPI}/{quote(name)}/json"
    exchange = session.ask("pypi", url)
    data = answer_of(exchange, f"The PyPI project {name}" + (f" {version}" if version else ""))
    info = data.get("info") if isinstance(data, dict) else None
    files = data.get("urls") if isinstance(data, dict) else None
    if not isinstance(info, dict) or not isinstance(files, list):
        raise SourceError("source_unexpected", f"PyPI answered for {name} in an unexpected shape", retryable=False)
    chosen = str(info.get("version") or version)
    usable = [item for item in files if isinstance(item, dict) and not item.get("yanked")]
    wheel = next((item for item in usable if str(item.get("filename", "")).endswith(PURE_WHEELS)), None)
    sdist = next(
        (
            item
            for item in usable
            if item.get("packagetype") == "sdist" and str(item.get("filename", "")).endswith((".tar.gz", ".zip"))
        ),
        None,
    )
    picked = wheel or sdist
    if picked is None:
        raise SourceError(
            "source_not_found", f"PyPI has no pure-Python wheel or source archive of {name} {chosen}", retryable=False
        )
    file_url = _on_host(picked.get("url"), "files.pythonhosted.org", f"The file of {name} {chosen}")
    expected = (picked.get("digests") or {}).get("sha256")
    if not isinstance(expected, str):
        raise SourceError(
            "source_integrity", f"PyPI publishes no SHA-256 for {picked.get('filename')}", retryable=False
        )
    receipts = [session.receipt(exchange, f"PyPI {name}: version {chosen}, {picked.get('filename')}", recheck.mutable)]

    def check(archive: bytes) -> None:
        if hashlib.sha256(archive).hexdigest() != expected.lower():
            raise SourceError(
                "source_integrity", f"{picked.get('filename')} does not match its published SHA-256", retryable=True
            )

    resolved = {"name": name, "version": chosen, "file": str(picked.get("filename")), "sha256": expected.lower()}
    return chosen, file_url, check, resolved, receipts
