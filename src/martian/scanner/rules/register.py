"""The licence register for rule packs (MartianSecurity/martian-notes#422, decision A14).

``register.json`` lists every pack file the scanner ships, with where it came from:

- a **first-party** pack is written in this repository and carries its licence;
- an **imported** pack names its source repository and path, the commit it was taken from, its
  SPDX licence (which must be on the register's allowed list), the notice file shipped beside it
  in ``notices/``, what was changed, and the SHA-256 of the pack file as shipped.

It also names the sources that must not be imported, with the reason for each, so nobody imports
them later. Loading the rule set checks the register first and refuses to load when a pack file is
not registered, a registered file is missing, an imported pack's licence is not allowed, its
source is excluded, its notice is missing or its file changed without the register.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REGISTER_PATH = Path(__file__).with_name("register.json")
NOTICES_DIR = Path(__file__).with_name("notices")

FIRST_PARTY_LICENCE = "Apache-2.0"
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FILE = re.compile(r"^[a-z0-9][a-z0-9-]*\.yaml$")


class RegisterError(ValueError):
    """The licence register refuses the packs. The message names the pack file and the problem."""


@dataclass(frozen=True)
class PackEntry:
    pack: str
    file: str
    origin: str
    """``first_party`` or ``imported``."""
    licence: str
    source: str
    path: str | None = None
    commit: str | None = None
    notice: str | None = None
    changes: str | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class Excluded:
    source: str
    url: str
    licence: str
    reason: str
    paths: tuple[str, ...] = ()
    """Paths in the repository the exclusion covers; empty means the whole repository."""

    def covers(self, url: str, path: str | None) -> bool:
        if url.rstrip("/").lower() != self.url.rstrip("/").lower():
            return False
        if not self.paths:
            return True
        return path is not None and any(path == item or path.startswith(item.rstrip("/") + "/") for item in self.paths)


@dataclass(frozen=True)
class Register:
    allowed_licences: frozenset[str]
    packs: tuple[PackEntry, ...]
    excluded: tuple[Excluded, ...]

    def entry_for(self, file: str) -> PackEntry | None:
        return next((entry for entry in self.packs if entry.file == file), None)


def load_register(path: Path = REGISTER_PATH) -> Register:
    try:
        raw = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as error:
        raise RegisterError(f"cannot read the licence register {path.name}: {error}") from None
    return parse_register(raw)


def parse_register(raw: Any) -> Register:
    if not isinstance(raw, Mapping):
        raise RegisterError("the licence register is a JSON object")
    allowed = raw.get("allowed_licences")
    if not isinstance(allowed, list) or not allowed or not all(isinstance(item, str) for item in allowed):
        raise RegisterError("the licence register has no allowed_licences list")
    packs = raw.get("packs")
    excluded = raw.get("excluded")
    if not isinstance(packs, list) or not isinstance(excluded, list):
        raise RegisterError("the licence register needs packs and excluded lists")
    return Register(
        allowed_licences=frozenset(allowed),
        packs=tuple(_pack_entry(item, index) for index, item in enumerate(packs)),
        excluded=tuple(_excluded(item, index) for index, item in enumerate(excluded)),
    )


def check_register(register: Register, pack_files: Sequence[Path], notices_dir: Path = NOTICES_DIR) -> None:
    """Refuse the packs unless every one is registered and every imported one may be shipped."""
    present = {path.name: path for path in pack_files}
    for name in sorted(present):
        if register.entry_for(name) is None:
            raise RegisterError(f"{name} is not in the licence register; add an entry with its source and licence")
    seen: set[str] = set()
    for entry in register.packs:
        if entry.file in seen:
            raise RegisterError(f"{entry.file} is in the licence register twice")
        seen.add(entry.file)
        if entry.file not in present:
            raise RegisterError(f"{entry.file} is in the licence register but there is no such pack file")
        if entry.origin == "imported":
            _check_imported(register, entry, present[entry.file], notices_dir)
        elif entry.licence != FIRST_PARTY_LICENCE:
            raise RegisterError(f"{entry.file}: a first-party pack carries {FIRST_PARTY_LICENCE}")


def _check_imported(register: Register, entry: PackEntry, path: Path, notices_dir: Path) -> None:
    where = entry.file
    if entry.licence not in register.allowed_licences:
        raise RegisterError(f"{where}: licence {entry.licence} is not on the register's allowed list")
    for item in register.excluded:
        if item.covers(entry.source, entry.path):
            raise RegisterError(f"{where}: {entry.source} is an excluded source ({item.reason})")
    if entry.notice is None or not (notices_dir / entry.notice).is_file():
        raise RegisterError(f"{where}: its notice file is not in {notices_dir.name}/")
    if not (notices_dir / entry.notice).read_text("utf-8").strip():
        raise RegisterError(f"{where}: its notice file is empty")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry.sha256:
        raise RegisterError(f"{where}: the pack file changed since it was registered; update its sha256 and changes")


def _pack_entry(raw: Any, index: int) -> PackEntry:
    where = f"licence register pack {index + 1}"
    if not isinstance(raw, Mapping):
        raise RegisterError(f"{where} is not an object")
    for name in ("pack", "file", "origin", "licence", "source"):
        if not isinstance(raw.get(name), str) or not raw[name]:
            raise RegisterError(f"{where} is missing {name}")
    if not _FILE.match(raw["file"]):
        raise RegisterError(f"{where}: file must be a pack file name such as commands.yaml")
    origin = raw["origin"]
    if origin not in ("first_party", "imported"):
        raise RegisterError(f"{where}: origin must be first_party or imported")
    known = {"pack", "file", "origin", "licence", "source", "path", "commit", "notice", "changes", "sha256"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise RegisterError(f"{where} has an unknown field {unknown[0]!r}")
    if origin == "imported":
        for name in ("path", "commit", "notice", "changes", "sha256"):
            if not isinstance(raw.get(name), str) or not raw[name]:
                raise RegisterError(f"{where} ({raw['file']}) is imported and is missing {name}")
        if not _COMMIT.match(raw["commit"]):
            raise RegisterError(f"{where} ({raw['file']}): commit must be a full 40-character commit id")
        if not _SHA256.match(raw["sha256"]):
            raise RegisterError(f"{where} ({raw['file']}): sha256 must be 64 lower-case hex characters")
        if "/" in raw["notice"] or raw["notice"].startswith("."):
            raise RegisterError(f"{where} ({raw['file']}): notice must be a file name in notices/")
    return PackEntry(
        pack=raw["pack"],
        file=raw["file"],
        origin=origin,
        licence=raw["licence"],
        source=raw["source"],
        path=raw.get("path"),
        commit=raw.get("commit"),
        notice=raw.get("notice"),
        changes=raw.get("changes"),
        sha256=raw.get("sha256"),
    )


def _excluded(raw: Any, index: int) -> Excluded:
    where = f"licence register exclusion {index + 1}"
    if not isinstance(raw, Mapping):
        raise RegisterError(f"{where} is not an object")
    for name in ("source", "url", "licence", "reason"):
        if not isinstance(raw.get(name), str) or not raw[name]:
            raise RegisterError(f"{where} is missing {name}")
    paths = raw.get("paths", [])
    if not isinstance(paths, list) or not all(isinstance(item, str) and item for item in paths):
        raise RegisterError(f"{where}: paths must be a list of repository paths")
    return Excluded(raw["source"], raw["url"], raw["licence"], raw["reason"], tuple(paths))
