"""The finding record and the evidence receipts behind it (MartianSecurity/martian-notes#398).

A finding is a statement of evidence at a level (decision A5). It names the rule that produced
it, the place in a file, a quoted excerpt, the level it reached and the receipts that support
that level. The record refuses to exist without a rule id, a category, a location and an
evidence level, and it refuses the word "malicious" below level 6.

The JSON shape is ``Finding.to_json``; ``contracts/scan-result.schema.json`` publishes the same
shape for the backend, and a test keeps the two in step. Severity and status use the vocabulary
shared with Red Team (decision A2).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from martian.scanner.findings.categories import Category
from martian.scanner.findings.levels import (
    EvidenceLevel,
    defuse_reserved_word,
    reserved_word_allowed,
    uses_reserved_word,
)

RULE_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+$")
"""Upper-case words joined by hyphens, family first: ``REF-INSTRUCTION-SOURCE``."""

MAX_RULE_ID = 64
MAX_TITLE = 200
MAX_TEXT = 4000
MAX_EXCERPT = 1000
"""A quoted excerpt is a bounded passage of the scanned file, not the file."""
MAX_RECEIPTS = 50
"""The most receipts one finding, or one reference, carries. ``contracts/scan-result.schema.json`` states the
same number (``maxItems``) and the backend refuses a whole report that breaks it, so whatever gathers more
keeps what fits and says how many it left out (MartianSecurity/martian-notes#860)."""

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class FindingRefused(ValueError):
    """A finding record that breaks the model. The message names the field."""


class Severity(StrEnum):
    """Shared with Red Team: S1 is the most severe."""

    S1 = "S1"
    S2 = "S2"
    S3 = "S3"
    S4 = "S4"
    S5 = "S5"


class FindingStatus(StrEnum):
    """Triage state, shared with Red Team. A new finding is open."""

    OPEN = "open"
    FIXED = "fixed"
    ACCEPTED = "accepted"


class EvidenceKind(StrEnum):
    """What a receipt records."""

    MATCH = "match"
    """A rule matched text or code (level 1)."""
    STRUCTURAL = "structural"
    """A deterministic check with the bytes or values shown (level 2)."""
    RESOLUTION = "resolution"
    """A reference was looked up: what was asked, from where, when, the answer and the next check (A7)."""
    FETCH = "fetch"
    """Referenced content was fetched and hashed."""
    ASSESSMENT = "assessment"
    """Fetched content was judged against the add-on's stated purpose (level 4)."""
    OBSERVATION = "observation"
    """A sandbox run recorded behaviour (level 5)."""
    CORROBORATION = "corroboration"
    """An independent match or a human review (level 6)."""


@dataclass(frozen=True)
class Evidence:
    """One receipt behind a finding.

    A receipt at level 3 or above says where and when it was taken. A resolution receipt also
    says what was asked, the answer and when it is due to be checked again (decisions A7, A8).
    """

    kind: EvidenceKind
    level: EvidenceLevel
    summary: str
    query: str | None = None
    source: str | None = None
    observed_at: datetime | None = None
    answer: str | None = None
    content_sha256: str | None = None
    next_check_at: datetime | None = None

    def __post_init__(self) -> None:
        _require_enum(self.kind, EvidenceKind, "evidence.kind")
        _require_enum(self.level, EvidenceLevel, "evidence.level")
        _require_text(self.summary, "evidence.summary", MAX_TEXT)
        for name in ("query", "source", "answer"):
            value = getattr(self, name)
            if value is not None:
                _require_text(value, f"evidence.{name}", MAX_TEXT)
        for name in ("observed_at", "next_check_at"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, datetime) or value.utcoffset() is None):
                raise FindingRefused(f"evidence.{name} must be a datetime with a time zone")
        if self.content_sha256 is not None and not _SHA256.match(self.content_sha256):
            raise FindingRefused("evidence.content_sha256 must be 64 lower-case hex characters")
        if self.level >= EvidenceLevel.RESOLVED and (self.observed_at is None or self.source is None):
            raise FindingRefused("evidence at level 3 or above needs observed_at and source")
        if self.kind is EvidenceKind.RESOLUTION and (
            self.query is None or self.answer is None or self.observed_at is None or self.next_check_at is None
        ):
            raise FindingRefused("a resolution receipt needs query, source, observed_at, answer and next_check_at")
        if uses_reserved_word(self.summary) and not reserved_word_allowed(self.level):
            # A summary quotes what was asked about; a name holding the word is shown, never claimed.
            object.__setattr__(self, "summary", defuse_reserved_word(self.summary))

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "level": int(self.level),
            "summary": self.summary,
            "query": self.query,
            "source": self.source,
            "observed_at": _iso(self.observed_at),
            "answer": self.answer,
            "content_sha256": self.content_sha256,
            "next_check_at": _iso(self.next_check_at),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Evidence:
        _require_keys(data, _EVIDENCE_KEYS, "evidence")
        return cls(
            kind=_parse_enum(data["kind"], EvidenceKind, "evidence.kind"),
            level=_parse_level(data["level"], "evidence.level"),
            summary=data["summary"],
            query=data["query"],
            source=data["source"],
            observed_at=_parse_time(data["observed_at"], "evidence.observed_at"),
            answer=data["answer"],
            content_sha256=data["content_sha256"],
            next_check_at=_parse_time(data["next_check_at"], "evidence.next_check_at"),
        )


@dataclass(frozen=True)
class Finding:
    """One finding of one scan.

    ``line_start`` and ``line_end`` are 1-based and inclusive; both are absent for a finding about a
    whole file. ``fingerprint`` is derived, not given: see ``fingerprint``.
    """

    rule_id: str
    category: Category
    severity: Severity
    evidence_level: EvidenceLevel
    title: str
    message: str
    path: str
    fix: str
    line_start: int | None = None
    line_end: int | None = None
    excerpt: str | None = None
    reference_id: str | None = None
    status: FindingStatus = FindingStatus.OPEN
    evidence: tuple[Evidence, ...] = ()
    gating: bool = True
    """Whether a gate may fail on this finding alone. False for a hunt finding: one from a rule at
    ``warn`` maturity, shown and counted but not precise enough to fail a build on
    (MartianSecurity/martian-notes#431)."""
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id:
            raise FindingRefused("rule_id is required")
        if len(self.rule_id) > MAX_RULE_ID or not RULE_ID_PATTERN.match(self.rule_id):
            raise FindingRefused(f"rule_id {self.rule_id!r} is not upper-case words joined by hyphens")
        if self.evidence_level is None:
            raise FindingRefused("evidence_level is required")
        _require_enum(self.evidence_level, EvidenceLevel, "evidence_level")
        _require_enum(self.category, Category, "category")
        _require_enum(self.severity, Severity, "severity")
        _require_enum(self.status, FindingStatus, "status")
        _require_text(self.title, "title", MAX_TITLE)
        _require_text(self.message, "message", MAX_TEXT)
        _require_text(self.fix, "fix", MAX_TEXT)
        _require_path(self.path)
        self._check_span()
        if self.reference_id is not None:
            _require_text(self.reference_id, "reference_id", MAX_TITLE)
        if not isinstance(self.gating, bool):
            raise FindingRefused("gating must be true or false")
        if not isinstance(self.evidence, tuple) or not all(isinstance(item, Evidence) for item in self.evidence):
            raise FindingRefused("evidence must be a tuple of Evidence")
        if len(self.evidence) > MAX_RECEIPTS:
            raise FindingRefused(f"evidence holds more than {MAX_RECEIPTS} receipts")
        self._check_level_is_supported()
        if not reserved_word_allowed(self.evidence_level):
            # The title and the fix are the rule's own words. The message quotes what the scan read (a name,
            # an address, a stated purpose): a quotation that holds the word is shown, never refused.
            for name in ("title", "fix"):
                if uses_reserved_word(getattr(self, name)):
                    raise FindingRefused(f'{name} may not say "malicious" below level 6')
            if uses_reserved_word(self.message):
                object.__setattr__(self, "message", defuse_reserved_word(self.message))
        # Scanned text is decoded with surrogateescape: a byte that is not UTF-8 is a lone surrogate, which neither
        # hashes nor posts. The finding quotes it as U+FFFD, as the posted JSON does, so the backend recomputes the
        # same fingerprint.
        for name in ("path", "excerpt"):
            value = getattr(self, name)
            if value is not None and _LONE_SURROGATE.search(value):
                object.__setattr__(self, name, _LONE_SURROGATE.sub("\ufffd", value))
        object.__setattr__(self, "fingerprint", fingerprint(self.rule_id, self.path, self.excerpt, self.reference_id))

    def _check_span(self) -> None:
        if (self.line_start is None) != (self.line_end is None):
            raise FindingRefused("line_start and line_end are given together or not at all")
        if self.line_start is not None and self.line_end is not None:
            for name in ("line_start", "line_end"):
                value = getattr(self, name)
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise FindingRefused(f"{name} must be a line number from 1")
            if self.line_end < self.line_start:
                raise FindingRefused("line_end is before line_start")
            if self.excerpt is None:
                raise FindingRefused("a finding with a line span quotes an excerpt")
        if self.excerpt is not None and (not isinstance(self.excerpt, str) or len(self.excerpt) > MAX_EXCERPT):
            raise FindingRefused(f"excerpt must be text of at most {MAX_EXCERPT} characters")

    def _check_level_is_supported(self) -> None:
        """A level of 3 or above stands on a receipt taken at that level."""
        if any(item.level > self.evidence_level for item in self.evidence):
            raise FindingRefused("a receipt is above the finding's evidence level; report the level reached")
        if self.evidence_level >= EvidenceLevel.RESOLVED and not any(
            item.level == self.evidence_level for item in self.evidence
        ):
            raise FindingRefused(f"evidence level {int(self.evidence_level)} needs a receipt at that level")

    def to_json(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category.value,
            "severity": self.severity.value,
            "evidence_level": int(self.evidence_level),
            "title": self.title,
            "message": self.message,
            "path": self.path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "excerpt": self.excerpt,
            "reference_id": self.reference_id,
            "fix": self.fix,
            "fingerprint": self.fingerprint,
            "status": self.status.value,
            "evidence": [item.to_json() for item in self.evidence],
            "gating": self.gating,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Finding:
        """Read the posted shape back. Refuses a missing field and a fingerprint that does not match."""
        _require_keys(data, _FINDING_KEYS, "finding")
        if data["rule_id"] is None:
            raise FindingRefused("rule_id is required")
        if data["evidence_level"] is None:
            raise FindingRefused("evidence_level is required")
        evidence = data["evidence"]
        if not isinstance(evidence, Sequence) or isinstance(evidence, str | bytes):
            raise FindingRefused("evidence must be a list")
        finding = cls(
            rule_id=data["rule_id"],
            category=_parse_enum(data["category"], Category, "category"),
            severity=_parse_enum(data["severity"], Severity, "severity"),
            evidence_level=_parse_level(data["evidence_level"], "evidence_level"),
            title=data["title"],
            message=data["message"],
            path=data["path"],
            fix=data["fix"],
            line_start=data["line_start"],
            line_end=data["line_end"],
            excerpt=data["excerpt"],
            reference_id=data["reference_id"],
            status=_parse_enum(data["status"], FindingStatus, "status"),
            evidence=tuple(Evidence.from_json(item) for item in evidence),
            gating=data["gating"],
        )
        if data["fingerprint"] != finding.fingerprint:
            raise FindingRefused("fingerprint does not match the rule, path, excerpt and reference")
        return finding


def fingerprint(rule_id: str, path: str, excerpt: str | None, reference_id: str | None) -> str:
    """Recognise the same finding in a later scan.

    Built from the rule, the file, the quoted text with its white space collapsed and the reference.
    Line numbers, severity, level and wording are left out, so a finding keeps its fingerprint when
    lines above it move or when its evidence rises. Two matches of one rule on the same text in the
    same file share a fingerprint and are triaged as one.
    """
    normalised = " ".join(excerpt.split()) if excerpt is not None else ""
    hasher = hashlib.sha256()
    for part in (rule_id, path, normalised, reference_id or ""):
        hasher.update(part.encode("utf-8"))
        hasher.update(b"\0")
    return f"sha256:{hasher.hexdigest()}"


_FINDING_KEYS = frozenset(
    {
        "rule_id",
        "category",
        "severity",
        "evidence_level",
        "title",
        "message",
        "path",
        "line_start",
        "line_end",
        "excerpt",
        "reference_id",
        "fix",
        "fingerprint",
        "status",
        "evidence",
        "gating",
    }
)
_EVIDENCE_KEYS = frozenset(
    {"kind", "level", "summary", "query", "source", "observed_at", "answer", "content_sha256", "next_check_at"}
)


def _require_keys(data: Mapping[str, Any], expected: frozenset[str], what: str) -> None:
    if not isinstance(data, Mapping):
        raise FindingRefused(f"{what} must be an object")
    missing = sorted(expected - data.keys())
    if missing:
        raise FindingRefused(f"{what} is missing {', '.join(missing)}")
    extra = sorted(data.keys() - expected)
    if extra:
        raise FindingRefused(f"{what} has unknown fields {', '.join(extra)}")


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _require_text(value: object, name: str, limit: int) -> None:
    if not isinstance(value, str) or not value.strip():
        raise FindingRefused(f"{name} is required")
    if len(value) > limit:
        raise FindingRefused(f"{name} is longer than {limit} characters")


def _require_path(path: object) -> None:
    """A path relative to the scanned root, with forward slashes, that stays inside it."""
    if not isinstance(path, str) or not path:
        raise FindingRefused("path is required")
    if path.startswith("/") or "\\" in path or "\0" in path or any(part in ("", ".", "..") for part in path.split("/")):
        raise FindingRefused(f"path {path!r} is not a relative path inside the scanned root")


def _require_enum(value: object, enum: type, name: str) -> None:
    if not isinstance(value, enum):
        raise FindingRefused(f"{name} must be a {enum.__name__}")


def _parse_enum[E: StrEnum](value: object, enum: type[E], name: str) -> E:
    choices = ", ".join(item.value for item in enum)
    if not isinstance(value, str):
        raise FindingRefused(f"{name} must be one of {choices}")
    try:
        return enum(value)
    except ValueError:
        raise FindingRefused(f"{name} {value!r} is not one of {choices}") from None


def _parse_level(value: object, name: str) -> EvidenceLevel:
    if not isinstance(value, int) or isinstance(value, bool):
        raise FindingRefused(f"{name} must be an integer from 0 to 6")
    try:
        return EvidenceLevel(value)
    except ValueError:
        raise FindingRefused(f"{name} must be an integer from 0 to 6") from None


def _parse_time(value: object, name: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise FindingRefused(f"{name} must be an ISO 8601 time")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise FindingRefused(f"{name} must be an ISO 8601 time") from None


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None
