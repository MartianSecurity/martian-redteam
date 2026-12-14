"""The scan report: what the worker posts to the backend for one scan.

It joins the content digest (decision A4), the coverage statement, the findings, one result
per category and one result per reference with its resolution receipts (decision A7).
``contracts/scan-result.schema.json`` publishes the same shape for the backend.
Posting it is the worker's job (MartianSecurity/martian-notes#393); storing it is the backend's.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from martian.scanner.findings.categories import Taxonomy
from martian.scanner.findings.coverage import CategoryResult, CoverageRefused, CoverageStatement, category_results
from martian.scanner.findings.levels import EvidenceLevel, Stage
from martian.scanner.findings.model import MAX_RECEIPTS, Evidence, Finding
from martian.scanner.model import ScanResult

SCHEMA_VERSION = 9
"""The version of ``contracts/scan-result.schema.json`` this code writes. 2 added ``references``
and the category results' ``incomplete_stages``; 3 added the findings' ``gating``; 4 added the ``runtime``
reference kind, the ``version_not_determined`` reason, and credibility per reference and for the subject;
5 added the coverage's ``fetch`` and ``analysis`` and the ``depth_limit`` reason;
6 added ``observation``, the runs of the observe stage with their timelines; 7 added each reference's
``allowed``, the organisation's allowed domain or registry it points under (MartianSecurity/martian-notes#464);
8 added ``rule_packs``, the version and content hash of each rule pack the rules stage ran (#516); 9 added the
analysis coverage reason ``budget``, a re-scan the backend queued claimed with its model calls a day spent (#566)."""

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

REFERENCE_STATES = ("resolved", "does_not_exist", "unresolved", "not_attempted")
"""The states an external reference ends in (``martian.scanner.resolvers.ResolutionState``)."""


@dataclass(frozen=True)
class ReferenceResult:
    """One reference of the scan, where it is written, and what resolving it found.

    ``state`` is ``None`` for a reference to nothing outside (a local path, a command): there is
    nothing to ask. For an external reference it is one of ``REFERENCE_STATES``, with the reason
    when it has no answer, and the receipts behind the answer, at most ``MAX_RECEIPTS`` of them. The
    backend stores these as ``scan_references`` and ``scan_resolutions`` (MartianSecurity/martian-notes#434).
    """

    id: str
    kind: str
    role: str
    value: str
    target: str
    via: str
    path: str
    line_start: int
    line_end: int
    ecosystem: str | None = None
    name: str | None = None
    version: str | None = None
    pin: str | None = None
    direct: bool = True
    pulled_in_by: tuple[str, ...] = ()
    state: str | None = None
    resolver: str | None = None
    reason: str | None = None
    detail: str | None = None
    checked_at: datetime | None = None
    next_check_at: datetime | None = None
    facts: Mapping[str, str | int | bool | None] = field(default_factory=dict)
    receipts: tuple[Evidence, ...] = ()
    credibility: Mapping[str, Any] | None = None
    """The credibility signals that fired for this reference's place, its score and rating
    (``martian.scanner.resolvers.credibility``); ``None`` when it was not resolved."""
    allowed: str | None = None
    """The entry of the organisation's allowed domains or registries this reference points under
    (``acme.example``, ``npm:@acme``; ``martian.scanner.resolvers.allowed``), or ``None``."""

    def __post_init__(self) -> None:
        if self.state is not None and self.state not in REFERENCE_STATES:
            raise CoverageRefused(f"reference state {self.state!r} is not one of {', '.join(REFERENCE_STATES)}")
        if len(self.receipts) > MAX_RECEIPTS:
            raise CoverageRefused(f"reference {self.id} holds more than {MAX_RECEIPTS} receipts")

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "role": self.role,
            "value": self.value,
            "target": self.target,
            "via": self.via,
            "path": self.path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "ecosystem": self.ecosystem,
            "name": self.name,
            "version": self.version,
            "pin": self.pin,
            "direct": self.direct,
            "pulled_in_by": list(self.pulled_in_by),
            "state": self.state,
            "resolver": self.resolver,
            "reason": self.reason,
            "detail": self.detail,
            "checked_at": self.checked_at.isoformat() if self.checked_at is not None else None,
            "next_check_at": self.next_check_at.isoformat() if self.next_check_at is not None else None,
            "facts": dict(sorted(self.facts.items())),
            "receipts": [receipt.to_json() for receipt in self.receipts],
            "credibility": dict(self.credibility) if self.credibility is not None else None,
            "allowed": self.allowed,
        }


@dataclass(frozen=True)
class RulePackRun:
    """A rule pack the rules stage ran: its id, released version and content hash
    (``martian.scanner.rules.versions``), and the ids of its rules that ran at the scan's maturity.
    The backend compares these with the newest versions to mark a scan stale and to tell a finding
    from a new or changed rule from one in changed content (MartianSecurity/martian-notes#516)."""

    pack: str
    version: int
    sha256: str
    rules: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {"pack": self.pack, "version": self.version, "sha256": self.sha256, "rules": list(self.rules)}


@dataclass(frozen=True)
class ScanReport:
    digest: str
    coverage: CoverageStatement
    findings: tuple[Finding, ...]
    categories: tuple[CategoryResult, ...]
    references: tuple[ReferenceResult, ...] = ()
    credibility: Mapping[str, Any] | None = None
    """The subject's credibility: the rating of its worst reference, which reference that is, and the
    policy it was rated under. ``None`` when the resolve stage did not run."""
    observation: Mapping[str, Any] | None = None
    """The observe stage's runs: the policy, the plan, each run with its
    isolation check and timeline, and the statement of what the runs may claim. ``None`` when the
    stage was not attempted."""
    rule_packs: tuple[RulePackRun, ...] = ()
    """The rule packs the rules stage ran; empty when it did not complete."""

    @classmethod
    def build(
        cls,
        digest: str,
        coverage: CoverageStatement,
        findings: tuple[Finding, ...] = (),
        source: Taxonomy | None = None,
        references: tuple[ReferenceResult, ...] = (),
        credibility: Mapping[str, Any] | None = None,
        observation: Mapping[str, Any] | None = None,
        rule_packs: tuple[RulePackRun, ...] = (),
    ) -> ScanReport:
        """A report whose category results follow from its findings and coverage.

        Refuses a finding above the levels the scan's stages can reach: a level-3 finding from a
        scan that resolved nothing contradicts its own coverage. Level 6 is exempt, because
        corroboration comes from an independent match or a review, not from a stage. When
        references are given, the coverage's reference counts must be their counts by state. Rule
        packs are named only by a scan whose rules stage ran, each once, and a rule in one pack only.
        """
        if not _DIGEST.match(digest):
            raise CoverageRefused("digest must be sha256: and 64 lower-case hex characters")
        if references:
            _check_reference_counts(coverage, references)
        ran = int(observation.get("runs_ran") or 0) if observation is not None else 0
        if (Stage.OBSERVE in coverage.stages_run) != (ran > 0):
            raise CoverageRefused(
                "the observe stage counts as run exactly when the observation has a run in which the add-on started"
            )
        _check_rule_packs(coverage, rule_packs)
        reached = coverage.levels_reached
        for finding in findings:
            if finding.evidence_level is EvidenceLevel.CORROBORATED:
                continue
            if reached is None or finding.evidence_level > reached:
                raise CoverageRefused(
                    f"{finding.rule_id} is at level {int(finding.evidence_level)}, "
                    "above the levels this scan's stages reach"
                )
        return cls(
            digest=digest,
            coverage=coverage,
            findings=findings,
            categories=category_results(findings, coverage, source),
            references=references,
            credibility=credibility,
            observation=observation,
            rule_packs=rule_packs,
        )

    @classmethod
    def from_inventory(cls, result: ScanResult) -> ScanReport:
        """The report for a scan that ran the inventory and nothing else."""
        return cls.build(result.digest, CoverageStatement.from_inventory(result))

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "digest": self.digest,
            "coverage": self.coverage.to_json(),
            "findings": [finding.to_json() for finding in self.findings],
            "categories": [result.to_json() for result in self.categories],
            "references": [result.to_json() for result in self.references],
            "credibility": dict(self.credibility) if self.credibility is not None else None,
            "observation": dict(self.observation) if self.observation is not None else None,
            "rule_packs": [pack.to_json() for pack in self.rule_packs],
        }


def _check_rule_packs(coverage: CoverageStatement, rule_packs: tuple[RulePackRun, ...]) -> None:
    if rule_packs and Stage.RULES not in coverage.stages_run:
        raise CoverageRefused("rule packs are named, but the rules stage did not run")
    packs = [pack.pack for pack in rule_packs]
    rules = [rule for pack in rule_packs for rule in pack.rules]
    if len(set(packs)) != len(packs) or len(set(rules)) != len(rules):
        raise CoverageRefused("a rule pack, or a rule, is listed twice")
    if any(pack.version < 1 or not _SHA256.match(pack.sha256) for pack in rule_packs):
        raise CoverageRefused("a rule pack's version counts from 1 and its sha256 is 64 lower-case hex characters")


def _check_reference_counts(coverage: CoverageStatement, references: tuple[ReferenceResult, ...]) -> None:
    ids = [reference.id for reference in references]
    if len(set(ids)) != len(ids):
        raise CoverageRefused("a reference is listed twice")
    states = [reference.state for reference in references]
    counted = {
        "references_resolved": states.count("resolved") + states.count("does_not_exist"),
        "references_unresolved": states.count("unresolved"),
        "references_not_attempted": states.count("not_attempted"),
    }
    for name, count in counted.items():
        if getattr(coverage, name) != count:
            raise CoverageRefused(f"coverage says {getattr(coverage, name)} {name}, the references say {count}")
