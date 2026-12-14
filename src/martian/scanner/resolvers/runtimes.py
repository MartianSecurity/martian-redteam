"""Runtimes named in instructions and build files, against advisories (MartianSecurity/martian-notes#441).

A runtime reference with an exact version (``runtime:node@16.20.0``) is looked up in OSV
(``POST /v1/query``): Node.js, Python, Ruby and PHP through the Bitnami ecosystem, which tracks the
runtimes' own advisories (CVE and PSF ids appear as aliases), and Go through the Go ecosystem's
``stdlib`` package. One finding per reference lists how many advisories cover that version and
their ids, rather than one finding per advisory: a runtime release line can carry dozens.

A version that is not exact (a release line such as ``16``, or none at all) is not looked up: the
reference is not attempted, reason ``version_not_determined``. A runtime without an advisory
source here (Java, Deno, Bun) is not attempted, reason ``no_resolver``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from martian.scanner.artifacts import PinState, Reference, ReferenceKind
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Severity
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.base import Outcome, ResolveContext
from martian.scanner.resolvers.http import Reason
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState, not_attempted
from martian.scanner.resolvers.session import Session, reason_for_status

API = "https://api.osv.dev/v1/query"
SOURCES: Mapping[str, tuple[str, str]] = {
    "node": ("Bitnami", "node"),
    "python": ("Bitnami", "python"),
    "ruby": ("Bitnami", "ruby"),
    "php": ("Bitnami", "php"),
    "go": ("Go", "stdlib"),
}
"""Runtime to the OSV ecosystem and package its advisories are listed under."""
DISPLAY = {"node": "Node.js", "python": "Python", "ruby": "Ruby", "php": "PHP", "go": "Go"}
_HIGH = {"CRITICAL", "HIGH"}
LISTED = 10
"""The advisory ids a finding names; the count covers all of them."""


class RuntimeResolver:
    name = "runtime"

    def accepts(self, reference: Reference) -> bool:
        return reference.kind is ReferenceKind.RUNTIME and bool(reference.name)

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        name = reference.name or ""
        if name not in SOURCES:
            return Outcome(not_attempted(reference.id, Reason.NO_RESOLVER, f"no advisory source for {name} runtimes"))
        if reference.pin is not PinState.PINNED or not reference.version:
            detail = (
                f"only the release line {reference.version} is written; advisories need an exact version"
                if reference.version
                else "no version is written"
            )
            return Outcome(not_attempted(reference.id, Reason.VERSION_NOT_DETERMINED, detail))
        ecosystem, package = SOURCES[name]
        label = f"{DISPLAY[name]} {reference.version}"
        body = json.dumps(
            {"package": {"ecosystem": ecosystem, "name": package}, "version": reference.version}, sort_keys=True
        ).encode("utf-8")
        exchange = session.ask("osv", API, method="POST", body=body, headers={"Content-Type": "application/json"})
        recheck = session.settings.recheck
        facts: dict[str, FactValue] = {"advisory_source": f"OSV {ecosystem}/{package}"}
        if exchange.error is not None or exchange.status != 200:
            receipt = session.receipt(exchange, f"OSV could not be asked about {label}", recheck.unresolved)
            reason = exchange.error.reason if exchange.error is not None else reason_for_status(exchange)
            detail = exchange.error.detail if exchange.error is not None else f"HTTP {exchange.status}"
            return _outcome(reference, ResolutionState.UNRESOLVED, [receipt], facts, reason, detail)
        try:
            vulns = exchange.json().get("vulns") or []
            ids = [str(item["id"]) for item in vulns]
        except (ValueError, KeyError, TypeError, AttributeError):
            receipt = session.receipt(exchange, f"OSV answered for {label} in an unexpected shape", recheck.unresolved)
            return _outcome(reference, ResolutionState.UNRESOLVED, [receipt], facts, Reason.UNEXPECTED_ANSWER)
        summary = f"OSV lists {len(ids)} advisories for {label}" if ids else f"OSV lists no advisories for {label}"
        receipt = session.receipt(exchange, summary, recheck.advisories)
        facts["advisories"] = len(ids)
        if not ids:
            return _outcome(reference, ResolutionState.RESOLVED, [receipt], facts)
        named = [_named(item) for item in vulns[:LISTED]]
        facts["advisory_ids"] = ", ".join(ids[:50])[:1000]
        more = f" and {len(ids) - LISTED} more" if len(ids) > LISTED else ""
        message = (
            f"{label} is in the affected range of {len(ids)} published advisories in OSV: {', '.join(named)}{more}. "
            "The advisories' own text is not quoted."
        )
        severity = Severity.S2 if any(_severity(item) in _HIGH for item in vulns) else Severity.S3
        finding = rules.reference_finding(
            rules.RUNTIME_VULNERABLE,
            reference,
            context.files,
            level=EvidenceLevel.RESOLVED,
            message=message,
            severity=severity,
            evidence=(receipt,),
        )
        return _outcome(reference, ResolutionState.RESOLVED, [receipt], facts, findings=(finding,))


def _named(item: Mapping[str, Any]) -> str:
    cves = [str(alias) for alias in item.get("aliases") or [] if str(alias).startswith("CVE-")]
    return f"{item['id']} ({cves[0]})" if cves else str(item["id"])


def _severity(item: Mapping[str, Any]) -> str:
    specific = item.get("database_specific")
    return str(specific.get("severity", "")).upper() if isinstance(specific, Mapping) else ""


def _outcome(
    reference: Reference,
    state: ResolutionState,
    receipts: list[Evidence],
    facts: dict[str, FactValue],
    reason: Reason | None = None,
    detail: str | None = None,
    *,
    findings: tuple[Any, ...] = (),
) -> Outcome:
    resolution = Resolution(
        reference.id,
        state,
        resolver=RuntimeResolver.name,
        reason=reason,
        detail=detail,
        receipts=tuple(receipts),
        facts=dict(facts),
        checked_at=receipts[0].observed_at,
        next_check_at=min((item.next_check_at for item in receipts if item.next_check_at is not None), default=None),
    )
    return Outcome(resolution, findings)
