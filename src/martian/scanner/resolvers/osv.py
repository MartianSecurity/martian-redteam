"""Known vulnerabilities from OSV (api.osv.dev) for the package versions a scan names.

One ``POST /v1/querybatch`` asks about every package version at once; each advisory it lists is
then read with ``GET /v1/vulns/{id}`` for its affected range and severity. The advisory's own text
is not quoted in a finding: it is outside content, and a finding's wording is the scanner's. A ``MAL-`` record is the
OpenSSF malicious-packages feed: an independent match, so the finding is corroborated (level 6)
and may say "malicious". Every other advisory is a resolved fact (level 3).

With an imported advisory database (``ResolverSettings.advisory_db``, ``martian.scanner.advisories``) the
same questions are answered from it and OSV is not asked over the network: the receipt names the
database, when it was built and the digest of each export, and a version the database cannot compare
with an advisory's range is unresolved, never "no advisories" (MartianSecurity/martian-notes#522).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from martian.scanner.advisories import AdvisoryDatabase, AdvisoryDatabaseError
from martian.scanner.artifacts import Reference
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_TEXT, Evidence, EvidenceKind, Finding, Severity
from martian.scanner.references.specs import NPM, PYPI, pypi_normalise
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.base import ResolveContext
from martian.scanner.resolvers.http import Reason, RequestRefused
from martian.scanner.resolvers.session import BudgetExhausted, Exchange, Session, reason_for_status

API = "https://api.osv.dev/v1"
ECOSYSTEMS = {PYPI: "PyPI", NPM: "npm"}
BATCH_SIZE = 500
MAX_ADVISORIES = 100
"""The most advisories read in detail per scan; the rest are named with their id only."""
_SEVERITY = {
    "CRITICAL": Severity.S1,
    "HIGH": Severity.S2,
    "MODERATE": Severity.S3,
    "MEDIUM": Severity.S3,
    "LOW": Severity.S4,
}


@dataclass(frozen=True)
class Query:
    reference: Reference
    version: str
    note: str | None = None
    """How the version was chosen, when it is not the version written."""


@dataclass(frozen=True)
class Advisories:
    """The lookup's result for one query: receipts, findings, or the reason it got no answer."""

    receipts: tuple[Evidence, ...] = ()
    findings: tuple[Finding, ...] = ()
    reason: Reason | None = None
    detail: str | None = None
    ids: tuple[str, ...] = ()
    """The advisory ids OSV listed for the version, as it answered them."""


def check(queries: Sequence[Query], session: Session, context: ResolveContext) -> dict[str, Advisories]:
    """Advisories for every query, by reference id."""
    usable = [query for query in queries if query.reference.ecosystem in ECOSYSTEMS and query.reference.name]
    if session.settings.advisory_db:
        return _check_imported(usable, session, context)
    results: dict[str, Advisories] = {}
    details: dict[str, tuple[Exchange, Any]] = {}
    recheck = session.settings.recheck
    for start in range(0, len(usable), BATCH_SIZE):
        batch = usable[start : start + BATCH_SIZE]
        body = json.dumps(
            {
                "queries": [
                    {
                        "package": {
                            "name": query.reference.name,
                            "ecosystem": ECOSYSTEMS[query.reference.ecosystem or ""],
                        },
                        "version": query.version,
                    }
                    for query in batch
                ]
            },
            sort_keys=True,
        ).encode("utf-8")
        try:
            exchange = session.ask(
                "osv", f"{API}/querybatch", method="POST", body=body, headers={"Content-Type": "application/json"}
            )
        except BudgetExhausted:
            for query in batch:
                results[query.reference.id] = Advisories(reason=Reason.BUDGET)
            continue
        except RequestRefused as refused:
            for query in batch:
                results[query.reference.id] = Advisories(reason=Reason.POLICY, detail=str(refused))
            continue
        answer = _batch_answer(exchange, len(batch))
        if isinstance(answer, Reason):
            receipt = session.receipt(exchange, "OSV could not be asked about these versions", recheck.unresolved)
            for query in batch:
                detail = exchange.error.detail if exchange.error is not None else None
                results[query.reference.id] = Advisories((receipt,), reason=answer, detail=detail)
            continue
        for query, ids in zip(batch, answer, strict=True):
            label = f"{query.reference.name} {query.version}"
            summary = (
                f"OSV lists {len(ids)} advisories for {label}: {', '.join(ids)}"
                if ids
                else f"OSV lists no advisories for {label}"
            )
            receipt = session.receipt(exchange, summary, recheck.advisories)
            findings: list[Finding] = []
            receipts = [receipt]
            reported: set[str] = set()
            for advisory_id in sorted(ids, key=_preference):
                if advisory_id not in details and len(details) < MAX_ADVISORIES:
                    try:
                        detail_exchange = session.ask("osv", f"{API}/vulns/{advisory_id}")
                    except (BudgetExhausted, RequestRefused):
                        detail_exchange = None
                    if detail_exchange is not None:
                        try:
                            details[advisory_id] = (
                                detail_exchange,
                                detail_exchange.json() if detail_exchange.status == 200 else None,
                            )
                        except ValueError:
                            details[advisory_id] = (detail_exchange, None)
                found = details.get(advisory_id)
                names = {advisory_id, *_aliases(found[1] if found else None)}
                if names & reported:
                    continue
                reported |= names
                detail_receipt = (
                    session.receipt(found[0], f"OSV advisory {advisory_id}", recheck.advisories)
                    if found is not None
                    else None
                )
                evidence = (receipt, detail_receipt) if detail_receipt is not None else (receipt,)
                if detail_receipt is not None:
                    receipts.append(detail_receipt)
                findings.append(_finding(query, advisory_id, found[1] if found else None, evidence, context))
            results[query.reference.id] = Advisories(tuple(receipts), tuple(findings), ids=tuple(sorted(ids)))
    return results


def _check_imported(queries: Sequence[Query], session: Session, context: ResolveContext) -> dict[str, Advisories]:
    """The same answers from the imported advisory database; nothing is sent."""
    recheck = session.settings.recheck
    results: dict[str, Advisories] = {}
    try:
        database = AdvisoryDatabase(Path(session.settings.advisory_db or ""))
    except AdvisoryDatabaseError as error:
        for query in queries:
            results[query.reference.id] = Advisories(reason=Reason.POLICY, detail=str(error)[:300])
        return results
    with database:
        source = database.describe()
        for query in queries:
            reference = query.reference
            label = f"{reference.name} {query.version}"
            answer = database.lookup(reference.ecosystem or "", reference.name or "", query.version)
            observed = session.clock()
            if answer.not_comparable is not None:
                receipt = _imported_receipt(
                    source,
                    label,
                    observed,
                    f"The database cannot compare {label} with an advisory's range",
                    f"not comparable: {answer.not_comparable}",
                    recheck.unresolved,
                )
                results[reference.id] = Advisories(
                    (receipt,), reason=Reason.UNEXPECTED_ANSWER, detail=answer.not_comparable[:300]
                )
                continue
            ids = answer.ids
            summary = (
                f"The imported advisory database lists {len(ids)} advisories for {label}: {', '.join(ids)}"
                if ids
                else f"The imported advisory database lists no advisories for {label}"
            )
            receipt = _imported_receipt(source, label, observed, summary, ", ".join(ids) or "none", recheck.advisories)
            findings: list[Finding] = []
            receipts = [receipt]
            reported: set[str] = set()
            for advisory_id in sorted(ids, key=_preference):
                data = database.record(advisory_id)
                names = {advisory_id, *_aliases(data)}
                if names & reported:
                    continue
                reported |= names
                findings.append(_finding(query, advisory_id, data, (receipt,), context))
            results[reference.id] = Advisories(tuple(receipts), tuple(findings), ids=tuple(sorted(ids)))
    return results


def _imported_receipt(
    source: str, label: str, observed: datetime, summary: str, answer: str, next_check: timedelta
) -> Evidence:
    return Evidence(
        kind=EvidenceKind.RESOLUTION,
        level=EvidenceLevel.RESOLVED,
        summary=summary[:MAX_TEXT],
        query=f"advisories for {label}"[:MAX_TEXT],
        source=source[:MAX_TEXT],
        observed_at=observed,
        answer=answer[:MAX_TEXT],
        next_check_at=observed + next_check,
    )


def _preference(advisory_id: str) -> tuple[int, str]:
    """Malicious-package records first, then GitHub advisories (they carry a severity), then the rest."""
    order = 0 if advisory_id.startswith("MAL-") else 1 if advisory_id.startswith("GHSA-") else 2
    return order, advisory_id


def _aliases(data: Any) -> list[str]:
    """The other ids an advisory is known by: one vulnerability is reported once, whatever databases list it."""
    if not isinstance(data, Mapping):
        return []
    names = [str(item) for item in data.get("aliases", []) if isinstance(item, str)]
    names.extend(str(item) for item in data.get("upstream", []) if isinstance(item, str))
    return names


def _batch_answer(exchange: Exchange, expected: int) -> list[list[str]] | Reason:
    if exchange.error is not None:
        return exchange.error.reason
    if exchange.status != 200:
        return reason_for_status(exchange)
    try:
        results = exchange.json()["results"]
        if len(results) != expected:
            return Reason.UNEXPECTED_ANSWER
        return [[str(item["id"]) for item in (result.get("vulns") or [])] for result in results]
    except (ValueError, KeyError, TypeError, AttributeError):
        return Reason.UNEXPECTED_ANSWER


def _finding(
    query: Query, advisory_id: str, data: Any, evidence: tuple[Evidence, ...], context: ResolveContext
) -> Finding:
    reference = query.reference
    label = f"{reference.name} {query.version}"
    chosen = f" The version checked is {query.note}." if query.note else ""
    aliases = _aliases(data)
    affected = affected_range(data, reference) if isinstance(data, Mapping) else None
    if advisory_id.startswith("MAL-"):
        receipt = evidence[0]
        corroboration = Evidence(
            kind=EvidenceKind.CORROBORATION,
            level=EvidenceLevel.CORROBORATED,
            summary=f"The OpenSSF malicious-packages feed, through OSV, lists {label} as malicious in {advisory_id}.",
            source=receipt.source,
            observed_at=receipt.observed_at,
            query=receipt.query,
            answer=advisory_id,
        )
        message = f"OSV advisory {advisory_id} lists {label} as malicious.{chosen}"
        return rules.reference_finding(
            rules.PACKAGE_KNOWN_MALICIOUS,
            reference,
            context.files,
            level=EvidenceLevel.CORROBORATED,
            message=message,
            evidence=(*evidence, corroboration),
        )
    named = advisory_id + (f" ({', '.join(aliases[:3])})" if aliases else "")
    message = f"{label} is in the affected range of {named}."
    message += f" Affected: {affected}." if affected else " The affected range could not be read."
    message += chosen
    return rules.reference_finding(
        rules.PACKAGE_VULNERABLE,
        reference,
        context.files,
        level=EvidenceLevel.RESOLVED,
        message=message.replace("..", "."),
        severity=_severity(data),
        evidence=evidence,
    )


def affected_range(data: Mapping[str, Any], reference: Reference) -> str | None:
    """The advisory's affected ranges for this package, as ``>=1.0, <1.4.2 or >=2.0, <2.0.1``."""
    wanted = ECOSYSTEMS.get(reference.ecosystem or "")
    name = reference.name or ""
    parts: list[str] = []
    for entry in data.get("affected", []) if isinstance(data.get("affected"), list) else []:
        package = entry.get("package") if isinstance(entry, Mapping) else None
        if not isinstance(package, Mapping) or package.get("ecosystem") != wanted:
            continue
        candidate = str(package.get("name", ""))
        if (pypi_normalise(candidate) if reference.ecosystem == PYPI else candidate.lower()) != name:
            continue
        for item in entry.get("ranges", []) if isinstance(entry.get("ranges"), list) else []:
            if not isinstance(item, Mapping) or item.get("type") not in {"SEMVER", "ECOSYSTEM"}:
                continue
            low: str | None = None
            for event in item.get("events", []) if isinstance(item.get("events"), list) else []:
                if not isinstance(event, Mapping):
                    continue
                if "introduced" in event:
                    low = str(event["introduced"])
                elif "fixed" in event and low is not None:
                    parts.append(f">={low}, <{event['fixed']}")
                    low = None
                elif "last_affected" in event and low is not None:
                    parts.append(f">={low}, <={event['last_affected']}")
                    low = None
            if low is not None:
                parts.append(f">={low}")
    return " or ".join(parts) if parts else None


def _severity(data: Any) -> Severity:
    if isinstance(data, Mapping):
        specific = data.get("database_specific")
        if isinstance(specific, Mapping):
            label = str(specific.get("severity", "")).upper()
            if label in _SEVERITY:
                return _SEVERITY[label]
    return Severity.S3
