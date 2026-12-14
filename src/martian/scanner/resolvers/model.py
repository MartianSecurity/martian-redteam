"""What resolving a reference produces: its state, the reason when it has no answer, and receipts.

A reference ends in one of four states (MartianSecurity/martian-notes#443):

- ``resolved``: asked, and the answer says it exists.
- ``does_not_exist``: asked, and the answer says it does not. A hard fact, often the most serious.
- ``unresolved``: asked, and no usable answer: sign-in required, private address, timeout, size cap,
  rate limit, server error. Unknown, never clean.
- ``not_attempted``: not asked: offline mode, no resolver for the kind, the request budget ran out, or
  it was found in fetched content deeper than the scan follows.

Each answer stands on receipts (``Evidence`` of kind ``resolution``): what was asked, from where,
when, the answer and the next check time (decisions A7, A8). Facts worth comparing on a later
check, such as a repository and owner id, are kept in ``facts``.

A reference carries at most ``MAX_RECEIPTS`` receipts, the number the report contract states. Receipts
taken after its resolver's own, such as one for each advisory of a package version, are added with
:func:`add_receipts`, which keeps what fits and records how many it left out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import Any

from martian.scanner.artifacts import Reference
from martian.scanner.findings.model import MAX_RECEIPTS, Evidence
from martian.scanner.resolvers.http import Reason

FactValue = str | int | bool | None


class ResolutionState(StrEnum):
    RESOLVED = "resolved"
    DOES_NOT_EXIST = "does_not_exist"
    UNRESOLVED = "unresolved"
    NOT_ATTEMPTED = "not_attempted"


LOCKFILE_VIAS = frozenset({"package_lock", "pnpm_lock", "uv_lock", "poetry_lock"})
"""Where a package's version is pinned by a lockfile, with its chain."""


def pnpm_manifest_pins(references: Iterable[Reference]) -> set[tuple[str, str]]:
    """The project folders and dependencies whose installed versions come from pnpm."""
    return {
        (folder, reference.name)
        for reference in references
        if reference.via == "pnpm_lock" and reference.name is not None
        for folder in reference.lockfile_importers
    }


NOT_ATTEMPTED_REASONS = frozenset(
    {
        Reason.OFFLINE,
        Reason.NO_RESOLVER,
        Reason.BUDGET,
        Reason.POLICY,
        Reason.VERSION_NOT_DETERMINED,
        Reason.DEPTH_LIMIT,
    }
)


@dataclass(frozen=True)
class Resolution:
    """The outcome of resolving one reference."""

    reference_id: str
    state: ResolutionState
    resolver: str | None = None
    reason: Reason | None = None
    detail: str | None = None
    receipts: tuple[Evidence, ...] = ()
    facts: Mapping[str, FactValue] = field(default_factory=dict)
    checked_at: datetime | None = None
    next_check_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.state in {ResolutionState.UNRESOLVED, ResolutionState.NOT_ATTEMPTED} and self.reason is None:
            raise ValueError(f"a {self.state.value} reference states its reason")
        if self.state is ResolutionState.NOT_ATTEMPTED and (self.receipts or self.reason not in NOT_ATTEMPTED_REASONS):
            raise ValueError("a reference that was not attempted has no receipts and a not-attempted reason")
        if self.state is ResolutionState.UNRESOLVED and self.reason in NOT_ATTEMPTED_REASONS:
            raise ValueError("an unresolved reference was asked about; use not_attempted")
        if self.state in {ResolutionState.RESOLVED, ResolutionState.DOES_NOT_EXIST, ResolutionState.UNRESOLVED} and (
            not self.receipts
        ):
            raise ValueError(f"a {self.state.value} reference stands on at least one receipt")
        if len(self.receipts) > MAX_RECEIPTS:
            raise ValueError(f"a reference holds more than {MAX_RECEIPTS} receipts; add them with add_receipts")

    @property
    def answered(self) -> bool:
        return self.state in {ResolutionState.RESOLVED, ResolutionState.DOES_NOT_EXIST}

    def to_json(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "resolver": self.resolver,
            "reason": self.reason.value if self.reason is not None else None,
            "detail": self.detail,
            "checked_at": self.checked_at.isoformat() if self.checked_at is not None else None,
            "next_check_at": self.next_check_at.isoformat() if self.next_check_at is not None else None,
            "facts": dict(sorted(self.facts.items())),
            "receipts": [receipt.to_json() for receipt in self.receipts],
        }


RECEIPTS_LEFT_OUT = "receipts_left_out"
"""The fact that says how many receipts were taken for a reference and did not fit on it."""


def add_receipts(resolution: Resolution, receipts: Sequence[Evidence]) -> Resolution:
    """``resolution`` with ``receipts`` after its own, as many as fit.

    Its own receipts stay: its state stands on them. Of those added, the first that fit are kept, and the
    number that do not is the fact ``receipts_left_out``, so none is dropped silently. The next check is the
    earliest of the resolution's and of every receipt added, kept or not.
    """
    room = MAX_RECEIPTS - len(resolution.receipts)
    left_out = max(0, len(receipts) - room)
    due = [item for item in (resolution.next_check_at, *(r.next_check_at for r in receipts)) if item is not None]
    facts = dict(resolution.facts)
    if left_out:
        previous = facts.get(RECEIPTS_LEFT_OUT)
        facts[RECEIPTS_LEFT_OUT] = left_out + (previous if isinstance(previous, int) else 0)
    return replace(
        resolution,
        receipts=(*resolution.receipts, *receipts[:room]),
        facts=facts,
        next_check_at=min(due, default=None),
    )


def not_attempted(reference_id: str, reason: Reason, detail: str | None = None) -> Resolution:
    return Resolution(reference_id, ResolutionState.NOT_ATTEMPTED, reason=reason, detail=detail)
