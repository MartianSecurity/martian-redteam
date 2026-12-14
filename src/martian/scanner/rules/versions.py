"""Rule pack versions, content hashes and the changelog (MartianSecurity/martian-notes#516).

Every pack has a version and a content hash, and ``versions.json`` beside this module is its
changelog: for each pack, the files besides the pack file its rules read (``inputs``) and every
version it has had, each with the content hash it was released with and what changed.

The **content hash** of a pack is a SHA-256 over what decides what its rules report:

- the pack file itself;
- the source of every module that defines a check a ``code`` rule of the pack names (a code
  rule's logic is in Python, so a pack file that did not change can still report differently);
- the data files the pack's checks read, listed under ``inputs`` (paths inside the package).

Each part enters the hash as its path inside the package and the SHA-256 of its bytes, in path
order. Loading the rule set refuses a pack whose content hash is not the one recorded for its
latest version: a change to a pack, its checks or its inputs needs a new version with a line in
the changelog (``scripts/rule_versions.py`` computes the hash and adds the entry). So two scans
that name the same pack version ran the same rules.

What the hash does not cover: the parsers, the reference extraction and the resolvers, which
decide what the rules are given and what the ``REF-...`` rules report. Those change with the
scanner version, which every scan records beside its rule pack versions.

A scan report names the version and hash of every pack the rules stage ran and the rules of it
that ran (``ScanReport.rule_packs``). The backend compares them with the newest versions a worker
reported, marks older scans stale and queues re-scans of their stored bundles.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from martian.scanner.rules.format import Pack
from martian.scanner.rules.model import Check, RuleKind

VERSIONS_PATH = Path(__file__).with_name("versions.json")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
"""The ``martian.scanner`` package folder: hashed paths are relative to it."""

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class VersionError(ValueError):
    """The changelog does not match the packs. The message names the pack."""


@dataclass(frozen=True)
class PackVersion:
    """A pack as released: its id, version and content hash."""

    pack: str
    version: int
    sha256: str

    def to_json(self) -> dict[str, Any]:
        return {"pack": self.pack, "version": self.version, "sha256": self.sha256}


@dataclass(frozen=True)
class Release:
    version: int
    sha256: str
    changes: str


@dataclass(frozen=True)
class PackHistory:
    pack: str
    inputs: tuple[str, ...]
    releases: tuple[Release, ...]

    @property
    def latest(self) -> Release:
        return self.releases[-1]


def load_versions(path: Path = VERSIONS_PATH) -> dict[str, PackHistory]:
    try:
        raw = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        raise VersionError(f"cannot read the rule pack changelog {path.name}: {error}") from None
    return parse_versions(raw)


def parse_versions(raw: Any) -> dict[str, PackHistory]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("packs"), Mapping):
        raise VersionError("the rule pack changelog is a JSON object with packs")
    unknown = sorted(set(raw) - {"$comment", "packs"})
    if unknown:
        raise VersionError(f"the rule pack changelog has an unknown field {unknown[0]!r}")
    histories: dict[str, PackHistory] = {}
    for pack, entry in raw["packs"].items():
        where = f"changelog of {pack}"
        if not isinstance(entry, Mapping) or set(entry) - {"inputs", "releases"} or "releases" not in entry:
            raise VersionError(f"{where}: an entry holds releases and, optionally, inputs")
        inputs = entry.get("inputs", [])
        if not isinstance(inputs, list) or not all(_package_path(item) for item in inputs):
            raise VersionError(f"{where}: inputs are relative paths inside the package")
        releases = entry["releases"]
        if not isinstance(releases, list) or not releases:
            raise VersionError(f"{where}: releases is a non-empty list")
        parsed: list[Release] = []
        for index, item in enumerate(releases):
            if not isinstance(item, Mapping) or set(item) != {"version", "sha256", "changes"}:
                raise VersionError(f"{where}, release {index + 1}: a release has version, sha256 and changes")
            version, sha256, changes = item["version"], item["sha256"], item["changes"]
            if not isinstance(version, int) or isinstance(version, bool) or version != index + 1:
                raise VersionError(f"{where}, release {index + 1}: versions count up from 1 without a gap")
            if not isinstance(sha256, str) or not _SHA256.match(sha256):
                raise VersionError(f"{where}, version {version}: sha256 is 64 lower-case hex characters")
            if not isinstance(changes, str) or not changes.strip():
                raise VersionError(f"{where}, version {version}: say what changed")
            parsed.append(Release(version, sha256, changes))
        histories[str(pack)] = PackHistory(str(pack), tuple(sorted(inputs)), tuple(parsed))
    return histories


def _package_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    pure = PurePosixPath(value)
    return not pure.is_absolute() and all(part not in ("", ".", "..") for part in pure.parts)


def content_parts(
    pack: Pack, checks: Mapping[str, Check], inputs: Iterable[str], package_root: Path = PACKAGE_ROOT
) -> dict[str, bytes]:
    """What a pack's content hash covers, by path: the pack file, its check modules and its inputs."""
    parts: dict[str, bytes] = {f"rules/packs/{pack.path.name}": pack.path.read_bytes()}
    named: set[str] = set()
    for rule in pack.rules:
        if rule.kind is not RuleKind.CODE:
            continue
        names = [name for name, check in checks.items() if check is rule.check]
        if not names:
            raise VersionError(f"{pack.pack_id}: rule {rule.rule_id} names a check this rule set does not hold")
        named.update(names)
    for name in sorted(named):
        source = inspect.getsourcefile(checks[name])
        if source is None:
            raise VersionError(f"{pack.pack_id}: the source of check {name} cannot be found to hash")
        module = Path(source).resolve()
        if not module.is_relative_to(package_root):
            raise VersionError(f"{pack.pack_id}: check {name} is defined outside the package")
        parts[module.relative_to(package_root).as_posix()] = module.read_bytes()
    for item in inputs:
        path = package_root.joinpath(*PurePosixPath(item).parts)
        if not path.is_file():
            raise VersionError(f"{pack.pack_id}: input {item} is not a file in the package")
        parts[item] = path.read_bytes()
    return parts


def content_sha256(parts: Mapping[str, bytes]) -> str:
    hasher = hashlib.sha256()
    for path in sorted(parts):
        hasher.update(f"{path}\0{hashlib.sha256(parts[path]).hexdigest()}\n".encode())
    return hasher.hexdigest()


def pack_versions(
    packs: Sequence[Pack],
    checks: Mapping[str, Check],
    histories: Mapping[str, PackHistory],
    package_root: Path = PACKAGE_ROOT,
) -> tuple[PackVersion, ...]:
    """Each pack's released version, once its content matches the hash recorded for that version.

    Refuses a pack with no changelog entry, an entry with no pack, and a pack whose content changed
    since its latest version was recorded.
    """
    ids = {pack.pack_id for pack in packs}
    for pack_id in sorted(set(histories) - ids):
        raise VersionError(f"the changelog names pack {pack_id}, which is not in packs/")
    found: list[PackVersion] = []
    for pack in packs:
        history = histories.get(pack.pack_id)
        if history is None:
            raise VersionError(
                f"{pack.path.name}: pack {pack.pack_id} has no changelog entry; add version 1 to rules/versions.json"
            )
        digest = content_sha256(content_parts(pack, checks, history.inputs, package_root))
        if digest != history.latest.sha256:
            raise VersionError(
                f"{pack.path.name}: its content (the pack file, its checks or its inputs) changed since version "
                f"{history.latest.version}, so it is now sha256 {digest}; record version {history.latest.version + 1} "
                "with what changed in rules/versions.json (scripts/rule_versions.py)"
            )
        found.append(PackVersion(pack.pack_id, history.latest.version, digest))
    return tuple(found)
