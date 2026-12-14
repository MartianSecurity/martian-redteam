"""Structural checks on dependency lockfile records."""

from __future__ import annotations

import base64
import posixpath
from collections.abc import Iterator, Mapping
from urllib.parse import urlsplit

from martian.scanner.artifacts import PinState, SourceFile
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.parsers.tree import Node, load_json
from martian.scanner.references import manifests
from martian.scanner.references.located import Located
from martian.scanner.references.specs import npm_pin
from martian.scanner.rules.model import Match, Rule, RuleContext
from martian.scanner.rules.text import bounded, printable

_DIGEST_BYTES = {"sha1": 20, "sha256": 32, "sha384": 48, "sha512": 64}


def npm_lock_integrity(rule: Rule, context: RuleContext) -> Iterator[Match]:
    files = {item.path: item.data for item in context.all_files if item.opaque is None}
    for item in context.files():
        if posixpath.basename(item.path).lower() not in manifests.NPM_LOCKFILES:
            continue
        if not manifests.selected_node_lock(item.path, files):
            continue
        located = Located(SourceFile(item.path, item.data))
        try:
            entries = manifests.npm_lock_entries(located)
        except manifests.ManifestError:
            continue  # the references stage records the unparsed lockfile
        positions: dict[str, int] | None = None
        for path, entry in entries.items():
            if "node_modules/" not in path or not _registry_tarball(entry):
                continue
            digest = entry.get("integrity")
            if _valid_digest(digest):
                continue
            if positions is None:
                positions = _entry_positions(item.data)
            line, _ = located.position(positions.get(path, 0))
            detail = "The integrity field is missing." if digest is None else "The integrity field is malformed."
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                line.number,
                line.number,
                bounded(printable(line.text)),
                message=f"{rule.meta.message} {detail}",
            )


def _entry_positions(data: bytes) -> dict[str, int]:
    """Cite the package entry's key, including nested entries in npm's v1 layout."""
    root = load_json(data).root
    if root is None:
        return {}
    packages = root.get("packages")
    entries = packages.items() if packages is not None and packages.is_map else _legacy_entries(root)
    return {path: entry.key_start if entry.key_start is not None else entry.start for path, entry in entries}


def _legacy_entries(parent: Node, prefix: str = "") -> Iterator[tuple[str, Node]]:
    dependencies = parent.get("dependencies")
    if dependencies is None:
        return
    for name, entry in dependencies.items():
        path = f"{prefix}node_modules/{name}"
        yield path, entry
        yield from _legacy_entries(entry, f"{path}/")


def _registry_tarball(entry: object) -> bool:
    if not isinstance(entry, Mapping) or entry.get("link") or entry.get("inBundle"):
        return False
    version, resolved = entry.get("version"), entry.get("resolved")
    if not isinstance(version, str) or npm_pin(version) is not PinState.PINNED or not isinstance(resolved, str):
        return False
    try:
        url = urlsplit(resolved)
        if url.scheme and (url.scheme not in {"https", "http"} or not url.hostname):
            return False
    except ValueError:
        return False
    return "/-/" in url.path and url.path.endswith(".tgz")


def _valid_digest(value: object) -> bool:
    if not isinstance(value, str):
        return False
    usable: dict[int, bool] = {}
    for token in value.split():
        scheme, separator, digest = token.split("?", 1)[0].partition("-")
        if not separator or not digest or scheme not in _DIGEST_BYTES:
            continue
        size = _DIGEST_BYTES[scheme]
        usable[size] = usable.get(size, False) or _canonical_digest(digest, size)
    # npm checks the strongest supported algorithm and accepts any matching digest of that algorithm.
    return bool(usable) and usable[max(usable)]


def _canonical_digest(value: str, size: int) -> bool:
    if len(value) != ((size + 2) // 3) * 4:
        return False
    try:
        decoded = base64.b64decode(value, validate=True)
    except ValueError:
        return False
    return len(decoded) == size and base64.b64encode(decoded).decode("ascii") == value
