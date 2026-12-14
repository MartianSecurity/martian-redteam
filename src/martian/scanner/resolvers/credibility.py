"""Credibility signals per reference: ranking signals, never verdicts (MartianSecurity/martian-notes#442).

Age, anonymity and low use are weak one at a time: about 99% of new domains are benign, and look-alike
names have a very low base rate of abuse. They are useful together, and only when the reader can see
which ones fired. So each reference gets the signals its resolution facts show, in four families:

- ``domain``: registered recently, a look-alike, expiring, being released, parked;
- ``source_owner``: a GitHub owner created recently, a renamed owner, an archived repository;
- ``package``: published recently, a look-alike name, a new publisher, few downloads;
- ``host``: a customer-chosen cloud host, a tunnel, plain HTTP, a bare IP address, a redirect to
  another domain.

A URL and the host read from it are one place in the file, so their signals are added together. A
reference that is not written in the file is not at the place it is reported on: what the fetch stage found
in fetched content, and a package another package pulls in, carry the span of the reference that led to
them, so everything one repository names shares one span. Each of those is a place of its own, with the host
read from it (:func:`places`). A
place is rated ``low`` only when its signals add up: the sum of their weights reaches ``low_at`` and
at least ``min_signals`` different signals fired. Under the default policy no single signal rates a
reference low, so one weak signal never fails a gate on its own. A low place is a finding that lists
every signal with its value, never only a score, and carries the receipts of the place's references: as
many as a finding carries, taken from each reference in turn, with the number left out stated in its
message. The subject gets the rating of its worst reference.

Every threshold and weight is in :class:`CredibilityPolicy`, which an organisation's policy replaces
(``CredibilityPolicy.from_mapping``). At a reference under one of the organisation's allowed domains or
registries (``martian.scanner.resolvers.allowed``), the signals that say only that the source is
unfamiliar are listed with weight 0 and the entry named; every other signal weighs as usual.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from enum import StrEnum
from itertools import zip_longest
from typing import Any
from urllib.parse import urlsplit

from martian.scanner.artifacts import Reference, ReferenceKind
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_RECEIPTS, MAX_TEXT, Evidence, Finding
from martian.scanner.references.urls import is_private_host
from martian.scanner.resolvers import cloud, rules
from martian.scanner.resolvers.allowed import FAMILIARITY_SIGNALS
from martian.scanner.resolvers.base import ResolveContext
from martian.scanner.resolvers.contexts import context_of
from martian.scanner.resolvers.lookalike import registrable
from martian.scanner.resolvers.model import Resolution
from martian.scanner.resolvers.rdap import CLAIM_SOON_STATUSES


class Family(StrEnum):
    DOMAIN = "domain"
    SOURCE_OWNER = "source_owner"
    PACKAGE = "package"
    HOST = "host"


SIGNALS: Mapping[str, Family] = {
    "domain.new": Family.DOMAIN,
    "domain.very_new": Family.DOMAIN,
    "domain.lookalike": Family.DOMAIN,
    "domain.expiring": Family.DOMAIN,
    "domain.releasing": Family.DOMAIN,
    "domain.parked": Family.DOMAIN,
    "owner.new": Family.SOURCE_OWNER,
    "owner.renamed": Family.SOURCE_OWNER,
    "owner.archived": Family.SOURCE_OWNER,
    "package.new": Family.PACKAGE,
    "package.lookalike": Family.PACKAGE,
    "package.publisher_changed": Family.PACKAGE,
    "package.low_downloads": Family.PACKAGE,
    "host.cloud": Family.HOST,
    "host.tunnel": Family.HOST,
    "host.plain_http": Family.HOST,
    "host.ip_address": Family.HOST,
    "host.redirect_offsite": Family.HOST,
}
"""Every signal, by id, with its family."""

DEFAULT_WEIGHTS: Mapping[str, int] = {
    "domain.new": 1,
    "domain.very_new": 2,
    "domain.lookalike": 2,
    "domain.expiring": 1,
    "domain.releasing": 2,
    "domain.parked": 2,
    "owner.new": 1,
    "owner.renamed": 1,
    "owner.archived": 1,
    "package.new": 1,
    "package.lookalike": 2,
    "package.publisher_changed": 1,
    "package.low_downloads": 1,
    "host.cloud": 1,
    "host.tunnel": 2,
    "host.plain_http": 1,
    "host.ip_address": 1,
    "host.redirect_offsite": 1,
}


class PolicyError(ValueError):
    """An organisation's credibility policy that cannot be used. The message names the field."""


@dataclass(frozen=True)
class CredibilityPolicy:
    """Thresholds and weights. The defaults rate nothing low on a single signal."""

    low_at: int = 3
    """A place whose signal weights add up to this or more is rated low (with ``min_signals``)."""
    min_signals: int = 2
    """And at least this many different signals must have fired."""
    new_domain_days: int = 365
    very_new_domain_days: int = 30
    expiring_domain_days: int = 30
    new_owner_days: int = 180
    new_package_days: int = 30
    low_weekly_downloads: int = 100
    weights: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> CredibilityPolicy:
        """An organisation's policy: any field may be given; ``weights`` overrides the default weights it names.

        Unknown fields and signals, and values that are not whole numbers of zero or more, are refused.
        """
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise PolicyError(f"unknown credibility policy field: {', '.join(unknown)}")
        values: dict[str, Any] = {}
        for name, value in data.items():
            if name == "weights":
                if not isinstance(value, Mapping):
                    raise PolicyError("weights must map signal ids to whole numbers")
                strange = sorted(set(value) - set(SIGNALS))
                if strange:
                    raise PolicyError(f"unknown signal in weights: {', '.join(strange)}")
                for signal, weight in value.items():
                    _whole(f"weights.{signal}", weight)
                values["weights"] = {**DEFAULT_WEIGHTS, **dict(value)}
            else:
                values[name] = _whole(name, value)
        policy = cls(**values)
        if policy.low_at < 1 or policy.min_signals < 1:
            raise PolicyError("low_at and min_signals must be at least 1")
        return policy

    def to_json(self) -> dict[str, Any]:
        return {
            item.name: dict(getattr(self, item.name)) if item.name == "weights" else getattr(self, item.name)
            for item in fields(self)
        }


def _whole(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PolicyError(f"{name} must be a whole number of zero or more")
    return value


@dataclass(frozen=True)
class Signal:
    id: str
    value: str
    """What fired, with its value: "registered 2026-10-26, 23 days before the check"."""
    weight: int

    @property
    def family(self) -> Family:
        return SIGNALS[self.id]

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "family": self.family.value, "value": self.value, "weight": self.weight}


class Rating(StrEnum):
    NONE = "none"
    """No signal fired."""
    WEAK = "weak"
    """Some signals fired, not enough to add up under the policy."""
    LOW = "low"


_ORDER = {Rating.NONE: 0, Rating.WEAK: 1, Rating.LOW: 2}


@dataclass(frozen=True)
class Assessment:
    rating: Rating
    score: int
    signals: tuple[Signal, ...]

    def to_json(self) -> dict[str, Any]:
        return {"rating": self.rating.value, "score": self.score, "signals": [item.to_json() for item in self.signals]}


@dataclass(frozen=True)
class Credibility:
    """Every external reference's assessment, the findings for low places, and the subject's rating."""

    by_reference: Mapping[str, Assessment]
    findings: tuple[Finding, ...]
    rating: Rating
    worst_reference: str | None
    policy: CredibilityPolicy

    def subject_json(self) -> dict[str, Any]:
        return {"rating": self.rating.value, "worst_reference": self.worst_reference, "policy": self.policy.to_json()}


def assess(
    references: Sequence[Reference],
    resolutions: Mapping[str, Resolution],
    context: ResolveContext,
    policy: CredibilityPolicy | None = None,
) -> Credibility:
    policy = policy or CredibilityPolicy()
    by_reference: dict[str, Assessment] = {}
    findings: list[Finding] = []
    worst: tuple[Rating, str | None] = (Rating.NONE, None)
    for group in places([item for item in references if item.external and item.id in resolutions]):
        signals: dict[str, Signal] = {}
        for reference in group:
            entry = context.allowed.match(reference)
            for signal in _signals(reference, resolutions[reference.id], policy):
                if entry is not None and signal.id in FAMILIARITY_SIGNALS:
                    signal = Signal(signal.id, f"{signal.value}; weight 0: allowed by the organisation ({entry})", 0)
                signals.setdefault(signal.id, signal)
        fired = tuple(sorted(signals.values(), key=lambda item: (-item.weight, item.id)))
        score = sum(item.weight for item in fired)
        weighted = [item for item in fired if item.weight > 0]
        if score >= policy.low_at and len(weighted) >= policy.min_signals:
            rating = Rating.LOW
        else:
            rating = Rating.WEAK if fired else Rating.NONE
        assessment = Assessment(rating, score, fired)
        primary = _primary(group)
        for reference in group:
            # A host carried with several URLs is in each of their places: it keeps its worst rating.
            known = by_reference.get(reference.id)
            if known is None or (_ORDER[rating], score) > (_ORDER[known.rating], known.score):
                by_reference[reference.id] = assessment
        if _ORDER[rating] > _ORDER[worst[0]]:
            worst = (rating, primary.id)
        if rating is Rating.LOW:
            findings.append(_finding(group, primary, assessment, resolutions, context, policy))
    return Credibility(by_reference, tuple(findings), worst[0], worst[1], policy)


def places(references: Sequence[Reference]) -> list[list[Reference]]:
    """The references grouped by place, in the order given: what is rated together.

    References written in the file are one place when they share a span: a URL and the host read from it. A
    carried reference (``pulled_in_by``) has its parent's span, as does everything else its parent led to, so it
    is a place of its own, joined by the host read from it: the ``url_host`` reference on its host that was
    carried there the same way. Such a host is listed once however many URLs name it, so it joins each of them;
    one that no carried URL names is a place of its own.
    """
    groups: list[list[Reference]] = []
    written: dict[tuple[str, int, int], list[Reference]] = {}
    carried: dict[str, list[Reference]] = {}
    hosts: dict[tuple[str, int, tuple[str, ...], str], Reference] = {}
    for reference in references:
        span = reference.span
        if not reference.pulled_in_by:
            key = (span.path, span.start_offset, span.end_offset)
            if key not in written:
                written[key] = []
                groups.append(written[key])
            if all(item.id != reference.id for item in written[key]):
                written[key].append(reference)
        elif reference.via == "url_host":
            hosts.setdefault(
                (span.path, span.start_offset, reference.pulled_in_by, reference.target.lower()), reference
            )
        elif reference.id not in carried:
            carried[reference.id] = [reference]
            groups.append(carried[reference.id])
    joined: set[str] = set()
    for group in carried.values():
        reference = group[0]
        named = _host(reference) if reference.kind in {ReferenceKind.URL, ReferenceKind.CLOUD_HOST} else None
        span = reference.span
        host = hosts.get((span.path, span.start_offset, reference.pulled_in_by, named)) if named else None
        if host is not None:
            group.append(host)
            joined.add(host.id)
    groups.extend([host] for host in hosts.values() if host.id not in joined)
    return groups


def _primary(group: list[Reference]) -> Reference:
    """The reference a place's finding is written against: what is written there, not the host read from it."""
    return next((item for item in group if item.via != "url_host"), group[0])


def _finding(
    group: list[Reference],
    primary: Reference,
    assessment: Assessment,
    resolutions: Mapping[str, Resolution],
    context: ResolveContext,
    policy: CredibilityPolicy,
) -> Finding:
    where = rules.Context.MCP if any(context_of(item, context) is rules.Context.MCP for item in group) else None
    rule = rules.LOW_CREDIBILITY[where or context_of(primary, context)]
    listed = "; ".join(f"{item.id} ({item.value}, weight {item.weight})" for item in assessment.signals)
    message = (
        f"{rule.message} Signals: {listed}. Together they weigh {assessment.score}, and this policy rates a "
        f"reference low at {policy.low_at} with at least {policy.min_signals} signals. Each signal is weak alone: "
        "about 99% of new domains are benign, and look-alike names have a very low base rate of abuse."
    )
    receipts, left_out = _receipts(group, resolutions)
    if left_out:
        note = (
            f" This finding carries {len(receipts)} of the {len(receipts) + left_out} receipts behind this place; "
            f"the other {left_out} are on its references."
        )
        message = message[: MAX_TEXT - len(note)] + note
    return rules.reference_finding(
        rule, primary, context.files, level=EvidenceLevel.RESOLVED, message=message, evidence=receipts
    )


def _receipts(group: list[Reference], resolutions: Mapping[str, Resolution]) -> tuple[tuple[Evidence, ...], int]:
    """The receipts behind a place, each once, in the order of its references, and how many do not fit in one finding.

    A finding carries at most ``MAX_RECEIPTS``. When a place has more, its references are taken in turn, a
    receipt from each, so every one of them keeps its first receipts before any keeps a later one: a
    reference's first receipts are its resolver's own, which its signals are read from. The caller says how
    many were left out; all of them are on the references.
    """
    taken: list[Evidence] = []
    by_reference: list[list[Evidence]] = []
    for item in group:
        own = [
            receipt
            for receipt in resolutions[item.id].receipts
            if receipt.level >= EvidenceLevel.RESOLVED and receipt not in taken
        ]
        own = list(dict.fromkeys(own))
        taken.extend(own)
        by_reference.append(own)
    if len(taken) <= MAX_RECEIPTS:
        return tuple(taken), 0
    in_turn = [receipt for round_ in zip_longest(*by_reference) for receipt in round_ if receipt is not None]
    kept = in_turn[:MAX_RECEIPTS]
    return tuple(receipt for receipt in taken if receipt in kept), len(taken) - MAX_RECEIPTS


def _signals(reference: Reference, resolution: Resolution, policy: CredibilityPolicy) -> list[Signal]:
    facts = resolution.facts
    now = resolution.checked_at
    found: list[Signal] = []

    def add(signal: str, value: str) -> None:
        found.append(Signal(signal, value, int(policy.weights.get(signal, DEFAULT_WEIGHTS[signal]))))

    registered = _time(facts.get("registered_at"))
    if registered is not None and now is not None:
        days = max(0, (now - registered).days)
        if days < policy.very_new_domain_days:
            add("domain.very_new", f"registered {registered.date().isoformat()}, {days} days before the check")
        elif days < policy.new_domain_days:
            add("domain.new", f"registered {registered.date().isoformat()}, {days} days before the check")
    if facts.get("lookalike_of") and reference.kind in {ReferenceKind.DOMAIN, ReferenceKind.CLOUD_HOST}:
        how = _HOW.get(str(facts.get("lookalike_how")), "")
        add("domain.lookalike", f"looks like {facts['lookalike_of']}{how}")
    expires = _time(facts.get("expires_at"))
    if expires is not None and now is not None and expires - now < timedelta(days=policy.expiring_domain_days):
        add("domain.expiring", f"expires {expires.date().isoformat()}")
    statuses = {item.strip() for item in str(facts.get("statuses") or "").split(",") if item.strip()}
    if statuses & CLAIM_SOON_STATUSES:
        add("domain.releasing", ", ".join(sorted(statuses & CLAIM_SOON_STATUSES)))
    if facts.get("parked_by"):
        add("domain.parked", f"name servers of {facts['parked_by']}")

    owner_created = _time(facts.get("owner_created_at"))
    if owner_created is not None and now is not None and now - owner_created < timedelta(days=policy.new_owner_days):
        add("owner.new", f"owner created {owner_created.date().isoformat()}")
    if facts.get("redirected_from"):
        add("owner.renamed", f"redirects from {facts['redirected_from']}")
    if facts.get("archived") is True:
        add("owner.archived", "the repository is archived")

    published = _time(facts.get("first_published_at"))
    if published is not None and now is not None and now - published < timedelta(days=policy.new_package_days):
        add("package.new", f"first published {published.date().isoformat()}")
    if facts.get("lookalike_of") and reference.kind is ReferenceKind.PACKAGE:
        add("package.lookalike", f"one edit from {facts['lookalike_of']}")
    latest, previous = facts.get("latest_publisher"), facts.get("previous_publisher")
    if latest and previous and latest != previous:
        add("package.publisher_changed", f"{previous} then {latest}")
    downloads = facts.get("weekly_downloads")
    if isinstance(downloads, int) and not isinstance(downloads, bool) and downloads < policy.low_weekly_downloads:
        add("package.low_downloads", f"{downloads} downloads last week")

    host = _host(reference)
    if reference.kind is ReferenceKind.CLOUD_HOST and host:
        if facts.get("tunnel") is True or cloud.is_tunnel(host):
            add("host.tunnel", f"{host} is a short-lived tunnel name")
        else:
            add("host.cloud", f"{host} is a name a customer chose on a shared host")
    plain = reference.kind in {ReferenceKind.URL, ReferenceKind.CLOUD_HOST} and reference.target.startswith("http://")
    if plain and host and not is_private_host(host):
        add("host.plain_http", "plain HTTP")
    if host and reference.kind is ReferenceKind.DOMAIN and _is_ip(host):
        add("host.ip_address", f"{host} is a bare IP address")
    final = facts.get("final_url")
    if isinstance(final, str) and host:
        moved_to = (urlsplit(final).hostname or "").lower()
        if moved_to and registrable(moved_to) != registrable(host):
            add("host.redirect_offsite", f"redirects to {moved_to}")
    return found


_HOW = {
    "confusable": " once look-alike characters are folded",
    "other_tld": " under another top-level domain",
    "one_edit": ", one character away",
    "combosquat": ", with another word added",
}


def _host(reference: Reference) -> str | None:
    if reference.kind is ReferenceKind.DOMAIN:
        return reference.target.lower()
    if "://" in reference.target:
        try:
            return (urlsplit(reference.target).hostname or "").lower() or None
        except ValueError:
            return None
    return reference.target.lower() if reference.kind is ReferenceKind.CLOUD_HOST else None


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def _time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.utcoffset() is not None else None
