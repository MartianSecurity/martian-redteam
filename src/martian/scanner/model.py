"""The records a scan produces.

Every scan is of a content digest (decision A4): the digest names exactly the bytes that
were read, so an approval or a later comparison can say whether the content changed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from martian.scanner.artifacts import AgentFile, Artifact
from martian.scanner.secrets import Redactor

if TYPE_CHECKING:
    from martian.scanner.capabilities import ComponentCapabilities


class FileKind(StrEnum):
    """What a file is, judged from its name only. Parsers decide what it means."""

    SKILL_MANIFEST = "skill_manifest"
    MCP_CONFIG = "mcp_config"
    INSTRUCTIONS = "instructions"
    SCRIPT = "script"
    CONFIG = "config"
    OTHER = "other"


class SkipReason(StrEnum):
    """Why a file was not read, or was read but not inspected. Either is reported, never treated as clean."""

    SYMLINK = "symlink"
    TOO_LARGE = "too_large"
    NOT_REGULAR = "not_regular"
    UNREADABLE = "unreadable"
    # Refused while unpacking a bundle (martian.scanner.bundle).
    PATH_ESCAPE = "path_escape"
    ABSOLUTE_PATH = "absolute_path"
    UNSAFE_NAME = "unsafe_name"
    HARDLINK = "hardlink"
    DEVICE = "device"
    DUPLICATE_NAME = "duplicate_name"
    ENCRYPTED = "encrypted"
    UNSUPPORTED = "unsupported"
    RATIO_EXCEEDED = "ratio_exceeded"
    CORRUPT = "corrupt"
    LIMIT_REACHED = "limit_reached"
    # Read and hashed, but no stage can inspect the content.
    NESTED_ARCHIVE = "nested_archive"
    BYTECODE = "bytecode"
    BINARY = "binary"
    UNPARSED = "unparsed"
    """Read, but its format (JSON, TOML, a lockfile) did not parse: the references stage read it as
    plain text only, so the dependencies it declares were not extracted."""
    DOCUMENT = "document"
    DATA = "data"
    """A file of no recognised kind whose content is not text (an image, a font): no rule reads it."""


@dataclass(frozen=True)
class InventoryEntry:
    """One file that was read, by its path relative to the scanned root."""

    path: str
    size: int
    sha256: str
    kind: FileKind


@dataclass(frozen=True)
class SkippedFile:
    path: str
    reason: SkipReason


@dataclass(frozen=True)
class Coverage:
    """What the scan read and what it did not.

    ``skipped`` lists files that were not read. ``not_inspected`` lists files that were read and
    hashed but whose content no stage inspects: nested archives the pipeline could not open, bytecode,
    binaries, documents (PDF, legacy Office) and, once the rules stage has run, other binary data.
    ``complete`` is false when unpacking a bundle stopped early, so members after the one named
    with ``limit_reached``, ``ratio_exceeded`` or ``corrupt`` in ``skipped`` were never seen.
    """

    files_read: int
    bytes_read: int
    skipped: tuple[SkippedFile, ...] = field(default_factory=tuple)
    not_inspected: tuple[SkippedFile, ...] = field(default_factory=tuple)
    complete: bool = True


@dataclass(frozen=True)
class ScanResult:
    """The outcome of one scan of one folder."""

    digest: str
    entries: tuple[InventoryEntry, ...]
    coverage: Coverage
    artifacts: tuple[Artifact, ...] = ()
    """What the parsers made of the files read, one artifact per add-on component."""
    agent_files: tuple[AgentFile, ...] = ()
    """Every agent file found, with the parser family that read it and every client that loads it
    (MartianSecurity/martian-notes#416)."""
    capabilities: tuple[ComponentCapabilities, ...] = ()
    """What each artifact can do, typed by effect (``martian.scanner.capabilities``): level 0 facts."""
    redactions: tuple[str, ...] = field(default=(), repr=False, compare=False)
    """Secret values found in the files read (``martian.scanner.secrets``). Never serialised: the
    JSON form replaces each where an artifact quotes it."""

    def to_json(self) -> dict[str, Any]:
        data = asdict(replace(self, artifacts=(), agent_files=(), capabilities=(), redactions=()))
        del data["redactions"]
        redactor = Redactor(self.redactions)
        data["artifacts"] = redactor.json([artifact.to_json() for artifact in self.artifacts])
        data["agent_files"] = [item.to_json() for item in self.agent_files]
        data["capabilities"] = redactor.json([item.to_json() for item in self.capabilities])
        return data
