"""The interface every resolver implements, and what it is given and returns."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from martian.scanner.artifacts import Reference
from martian.scanner.findings.model import Finding
from martian.scanner.references.specs import PackageSpec
from martian.scanner.resolvers.allowed import AllowedSources
from martian.scanner.resolvers.model import FactValue, Resolution
from martian.scanner.resolvers.session import Session


@dataclass(frozen=True)
class PriorState:
    """What an earlier scan stored about a reference target, for comparison (decision A7).

    The backend keeps it (MartianSecurity/martian-notes#434); the scanner is given it. ``first_seen``
    is when the target was first seen in this subject, answered or not, so it is never the basis of a
    change finding. ``facts`` are the facts of the latest check that got an answer (resolved or does not
    exist), such as ``repo_id`` and ``owner_id``; a check without an answer never supplies them
    (MartianSecurity/martian-notes#569).
    """

    first_seen: datetime | None = None
    facts: Mapping[str, FactValue] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolveContext:
    files: Mapping[str, bytes] = field(default_factory=dict)
    """The scanned files' bytes, for quoting the line a finding is on."""
    prior: Mapping[str, PriorState] = field(default_factory=dict)
    """Earlier state by reference target (``github.com/owner/repo``, ``pypi:name``)."""
    references: tuple[Reference, ...] = ()
    """Every reference of the scan, so a resolver can see the URL a host was read from."""
    client_versions: Mapping[str, str] = field(default_factory=dict)
    """Client name to version, where the caller knows what loads the add-on (``claude-code``: ``2.1.150``)."""
    allowed: AllowedSources = field(default_factory=AllowedSources)
    """The organisation's allowed domains and registries (``martian.scanner.resolvers.allowed``)."""


@dataclass(frozen=True)
class Outcome:
    resolution: Resolution
    findings: tuple[Finding, ...] = ()
    version: str | None = None
    """For a package: the version the advisory lookup should use, when one could be determined."""
    version_note: str | None = None
    """How ``version`` was chosen, such as "the latest release; the range may select another"."""
    dependencies: tuple[PackageSpec, ...] = ()
    """For a package: what that version declares it needs, from registry metadata."""


class Resolver(Protocol):
    name: str

    def accepts(self, reference: Reference) -> bool: ...

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome: ...
