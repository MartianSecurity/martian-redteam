"""The domain resolver: registration, expiry, look-alikes and dangling hosts (MartianSecurity/martian-notes#438).

For a domain reference (the host of a URL, or a host name in settings or inline code):

1. The registrable name (``docs.example.co.uk`` gives ``example.co.uk``) is looked up over RDAP
   (``rdap``) and its name servers over DNS (``dns``).
2. Not registered at the registry and not delegated in DNS: ``does_not_exist``, and a finding that
   anyone can register it, at a severity and category set by what the reference is (an instruction
   source, an MCP server's host, code, or a link). A registry answer that DNS contradicts is
   unresolved, never "unregistered".
3. Registered: its dates, statuses and registrar are facts. In redemption or pending delete, or
   expiring within 30 days: a finding. Registered within the last year: a signal with its date.
   Delegated to a domain-parking service: a finding.
4. A host under it that is an alias (CNAME) of a cloud host is probed like a cloud host.
5. Look-alikes: compared with the host names the add-on writes and the vendor list
   (``lookalike``); a signal, never a verdict. The names the add-on writes are the hosts it references
   and the dotted names in its files that end like a host; program source gives them only from quoted
   strings.

For a cloud host reference (``acme.vercel.app``, ``s3://acme-assets``) the provider is probed
(``cloud``): a name that matches the provider's free-name fingerprint is reported as free to claim.

The resolver reports that a name can be claimed. It never registers or creates anything (decision A15).
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from datetime import datetime, timedelta

from martian.scanner.artifacts import Reference, ReferenceKind
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Finding
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.references.text import hosts_are_quoted
from martian.scanner.references.urls import STANDALONE_HOST_TOP_LEVEL_DOMAINS
from martian.scanner.resolvers import cloud, rules
from martian.scanner.resolvers.base import Outcome, ResolveContext
from martian.scanner.resolvers.contexts import context_of
from martian.scanner.resolvers.dns import DnsAnswer, DnsClient, DnsStatus, DohClient
from martian.scanner.resolvers.http import Reason
from martian.scanner.resolvers.lookalike import (
    LOOKALIKE_CAVEAT,
    find_lookalike,
    hosts_in_text,
    looks_internal,
    parking_service,
    registrable,
)
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState, not_attempted
from martian.scanner.resolvers.rdap import CLAIM_SOON_STATUSES, HELD_STATUSES, Registered, Registration, lookup
from martian.scanner.resolvers.session import Session

NEW_DOMAIN_DAYS = 365
EXPIRY_WARNING_DAYS = 30


@dataclass(frozen=True)
class _Scanned:
    """What the add-on writes, read once per scan for look-alike comparisons."""

    hosts: frozenset[str]
    text: str


class DomainResolver:
    name = "domain"

    def __init__(self, dns: DnsClient | None = None) -> None:
        self._dns = dns
        self._scanned: dict[int, _Scanned] = {}

    def accepts(self, reference: Reference) -> bool:
        if reference.kind is ReferenceKind.DOMAIN:
            return True
        if reference.kind is ReferenceKind.CLOUD_HOST:
            return "://" not in reference.target or reference.target.split("://", 1)[0] in {"s3", "gs"}
        return False

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        dns = self._dns or DohClient(session)
        host = reference.target.lower().rstrip(".")
        if reference.kind is ReferenceKind.CLOUD_HOST:
            return self._cloud_host(reference, host, session, context, dns)
        try:
            ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            pass
        else:
            return Outcome(
                not_attempted(reference.id, Reason.NO_RESOLVER, "an IP address; there is no name to register")
            )
        return self._domain(reference, host, session, context, dns)

    # Domains

    def _domain(
        self, reference: Reference, host: str, session: Session, context: ResolveContext, dns: DnsClient
    ) -> Outcome:
        reg = registrable(host)
        registration = lookup(reg, session)
        receipts = list(registration.receipts)
        if not receipts:
            return Outcome(not_attempted(reference.id, Reason.NO_RESOLVER, registration.detail))
        delegation = dns.query(reg, "NS")
        _add(receipts, delegation)
        facts: dict[str, FactValue] = {"registrable": reg, "registration": registration.registered.value}
        facts["delegated"] = _delegated(delegation)
        if delegation.records:
            facts["nameservers"] = ", ".join(sorted(delegation.records))[:500]
        findings: list[Finding] = []
        where = context_of(reference, context)
        now = registration.observed_at or receipts[-1].observed_at or session.clock()

        if registration.registered is Registered.NO:
            if delegation.status is DnsStatus.NOERROR and delegation.records:
                detail = (
                    f"the registry has no {reg}, but DNS delegates it; the registrable name may be at another level"
                )
                return _outcome(
                    reference, ResolutionState.UNRESOLVED, receipts, facts, Reason.UNEXPECTED_ANSWER, detail
                )
            findings.append(self._unregistered(reference, reg, delegation, receipts, context, where))
            return _outcome(reference, ResolutionState.DOES_NOT_EXIST, receipts, facts, findings=findings)

        if registration.registered is Registered.UNKNOWN:
            if (
                registration.reason is Reason.UNSUPPORTED
                and delegation.status is DnsStatus.NOERROR
                and delegation.records
            ):
                facts["registration"] = "not available"
                facts["registration_detail"] = registration.detail
                findings.extend(self._lookalike(reference, host, receipts, context, facts))
                findings.extend(self._alias(reference, host, reg, session, context, dns, receipts, facts, where))
                return _outcome(reference, ResolutionState.RESOLVED, receipts, facts, findings=findings)
            why = registration.detail
            if registration.reason is Reason.UNSUPPORTED and delegation.status is DnsStatus.NXDOMAIN:
                why = f"{why}; {reg} is not in DNS"
            assert registration.reason is not None
            return _outcome(reference, ResolutionState.UNRESOLVED, receipts, facts, registration.reason, why)

        _registration_facts(facts, registration, now)
        facts["parked_by"] = parking_service(delegation.records)
        findings.extend(self._registered(reference, reg, registration, delegation, receipts, context, where, now))
        findings.extend(self._lookalike(reference, host, receipts, context, facts))
        findings.extend(self._alias(reference, host, reg, session, context, dns, receipts, facts, where))
        return _outcome(reference, ResolutionState.RESOLVED, receipts, facts, findings=findings)

    def _unregistered(
        self,
        reference: Reference,
        reg: str,
        delegation: DnsAnswer,
        receipts: list[Evidence],
        context: ResolveContext,
        where: rules.Context,
    ) -> Finding:
        rule = rules.DOMAIN_UNREGISTERED[where]
        message = f"{rule.message} The registry has no {reg}"
        message += " and it is not in DNS." if delegation.status is DnsStatus.NXDOMAIN else "; DNS was not read for it."
        if looks_internal(reg):
            message += (
                f" {reg} looks like an internal host name: software and people treat such names as private, "
                "so whoever registers it receives what was meant for an internal service."
            )
        if where in {rules.Context.CODE, rules.Context.OTHER}:
            message += f" {rules.ROLE_WORDS[reference.role]}"
        return rules.reference_finding(
            rule, reference, context.files, level=EvidenceLevel.RESOLVED, message=message, evidence=tuple(receipts)
        )

    def _registered(
        self,
        reference: Reference,
        reg: str,
        registration: Registration,
        delegation: DnsAnswer,
        receipts: list[Evidence],
        context: ResolveContext,
        where: rules.Context,
        now: datetime,
    ) -> list[Finding]:
        findings: list[Finding] = []
        evidence = tuple(receipts)
        releasing = sorted(set(registration.statuses) & CLAIM_SOON_STATUSES)
        expires = registration.expires_at
        if releasing:
            rule = rules.DOMAIN_RELEASING[where]
            message = (
                f"{rule.message} {reg} has the registry status {', '.join(releasing)}: its registration has ended "
                "and the registry is about to release it, after which anyone can register it."
            )
            findings.append(_finding(rule, reference, context, message, evidence))
        elif expires is not None and expires - now < timedelta(days=EXPIRY_WARNING_DAYS):
            rule = rules.DOMAIN_EXPIRING[where]
            days = max(0, (expires - now).days)
            message = (
                f"{rule.message} {reg} expires on {expires.date().isoformat()}, {days} days after the check. "
                "If it is not renewed, the registry releases it and anyone can register it."
            )
            findings.append(_finding(rule, reference, context, message, evidence))
        parking = parking_service(delegation.records)
        if parking is not None:
            rule = rules.DOMAIN_PARKED[where]
            message = (
                f"{rule.message} {reg} is delegated to {parking}'s name servers ({', '.join(delegation.records)})."
            )
            findings.append(_finding(rule, reference, context, message, evidence))
        registered = registration.registered_at
        if registered is not None and now - registered < timedelta(days=NEW_DOMAIN_DAYS):
            days = max(0, (now - registered).days)
            message = (
                f"{reg} was registered on {registered.date().isoformat()}, {days} days before the check. "
                f"{rules.DOMAIN_NEW.message.split('. ', 1)[1]}"
            )
            findings.append(_finding(rules.DOMAIN_NEW, reference, context, message, evidence))
        return findings

    def _lookalike(
        self,
        reference: Reference,
        host: str,
        receipts: list[Evidence],
        context: ResolveContext,
        facts: dict[str, FactValue],
    ) -> list[Finding]:
        scanned = self._read(context)
        match = find_lookalike(host, scanned.hosts, scanned.text)
        if match is None:
            return []
        facts["lookalike_of"] = match.of
        facts["lookalike_how"] = match.how
        facts["lookalike_vendor"] = match.vendor
        facts["lookalike_named_in_add_on"] = match.named_in_add_on
        if match.vendor and match.named_in_add_on:
            message = (
                f"The add-on names {match.vendor}; {match.domain} is not {match.vendor}'s domain: "
                f"it {match.how_text()}."
            )
        else:
            message = f"{match.domain} {match.how_text()}."
            if match.named_in_add_on:
                message += " The add-on also names that domain."
        message += f" {LOOKALIKE_CAVEAT}"
        return [_finding(rules.DOMAIN_LOOKALIKE, reference, context, message, tuple(receipts))]

    def _alias(
        self,
        reference: Reference,
        host: str,
        reg: str,
        session: Session,
        context: ResolveContext,
        dns: DnsClient,
        receipts: list[Evidence],
        facts: dict[str, FactValue],
        where: rules.Context,
    ) -> list[Finding]:
        """A host that is an alias of a cloud host: is the cloud name free to claim (subdomain takeover)?"""
        if host == reg:
            return []
        alias = dns.query(host, "CNAME")
        if not alias.records:
            return []
        _add(receipts, alias)
        target = alias.records[0]
        facts["cname"] = target
        provider, _name, _host = cloud.locate(target)
        if provider is None:
            return []
        result = cloud.probe(target, session, dns)
        receipts.extend(result.receipts)
        facts["cname_claim"] = result.claim.value
        if result.claim is not cloud.Claim.FREE:
            return []
        rule = rules.HOST_CLAIMABLE[where]
        message = (
            f"{rule.message} {host} is an alias (CNAME) of {target} on {provider.name}, and that name is free to "
            f"claim there: whoever creates it serves {host}. {provider.names}"
        )
        return [_finding(rule, reference, context, message, tuple(receipts))]

    # Cloud hosts

    def _cloud_host(
        self, reference: Reference, host: str, session: Session, context: ResolveContext, dns: DnsClient
    ) -> Outcome:
        result = cloud.probe(host, session, dns)
        receipts = list(result.receipts)
        facts: dict[str, FactValue] = dict(result.facts)
        facts["claim"] = result.claim.value
        facts["tunnel"] = cloud.is_tunnel(host)
        if result.provider is not None:
            facts["provider"] = result.provider.name
        if result.claim is cloud.Claim.UNKNOWN:
            if not receipts:
                return Outcome(not_attempted(reference.id, result.reason or Reason.POLICY, result.detail))
            return _outcome(reference, ResolutionState.UNRESOLVED, receipts, facts, result.reason, result.detail)
        if result.claim is cloud.Claim.HELD:
            return _outcome(reference, ResolutionState.RESOLVED, receipts, facts)
        if result.claim is cloud.Claim.NO_ADDRESS:
            facts["claimable"] = "not checked: no fingerprint for this provider"
            return _outcome(reference, ResolutionState.DOES_NOT_EXIST, receipts, facts)
        assert result.provider is not None
        where = context_of(reference, context)
        rule = rules.HOST_CLAIMABLE[where]
        message = (
            f"{rule.message} {result.provider.name} has no {result.name}: its answer matches the provider's "
            f"fingerprint of a name nobody holds. {result.provider.names}"
        )
        if where in {rules.Context.CODE, rules.Context.OTHER}:
            message += f" {rules.ROLE_WORDS[reference.role]}"
        finding = _finding(rule, reference, context, message, tuple(receipts))
        return _outcome(reference, ResolutionState.DOES_NOT_EXIST, receipts, facts, findings=[finding])

    def _read(self, context: ResolveContext) -> _Scanned:
        """The hosts the add-on references, and the names in its files that end like one: in a top-level domain
        a name is read as a host under with only its ending to say so, or in the top-level domain of a host it
        references."""
        key = id(context)
        if key not in self._scanned:
            hosts = {
                item.target.lower()
                for item in context.references
                if item.kind in {ReferenceKind.DOMAIN, ReferenceKind.CLOUD_HOST}
            }
            top_level = {
                *STANDALONE_HOST_TOP_LEVEL_DOMAINS,
                *(host.rsplit(".", 1)[-1] for host in hosts if "/" not in host),
            }
            texts = []
            for path, data in context.files.items():
                text = data.decode("utf-8", errors="replace")
                texts.append(text)
                hosts |= hosts_in_text(text, top_level=top_level, quoted_only=hosts_are_quoted(path))
            self._scanned = {key: _Scanned(frozenset(hosts), "\n".join(texts))}
        return self._scanned[key]


def _registration_facts(facts: dict[str, FactValue], registration: Registration, now: datetime) -> None:
    if registration.registered_at is not None:
        facts["registered_at"] = registration.registered_at.isoformat()
        facts["age_days"] = max(0, (now - registration.registered_at).days)
    if registration.expires_at is not None:
        facts["expires_at"] = registration.expires_at.isoformat()
    if registration.changed_at is not None:
        facts["changed_at"] = registration.changed_at.isoformat()
    if registration.statuses:
        facts["statuses"] = ", ".join(registration.statuses)[:500]
        facts["published_in_dns"] = not bool(set(registration.statuses) & HELD_STATUSES)
    if registration.registrar:
        facts["registrar"] = registration.registrar
    if registration.service:
        facts["rdap_service"] = registration.service


def _delegated(answer: DnsAnswer) -> bool | None:
    if answer.status is DnsStatus.NXDOMAIN:
        return False
    if answer.status is DnsStatus.NOERROR:
        return bool(answer.records)
    return None


def _add(receipts: list[Evidence], answer: DnsAnswer) -> None:
    if answer.receipt is not None:
        receipts.append(answer.receipt)


def _finding(
    rule: RuleMeta,
    reference: Reference,
    context: ResolveContext,
    message: str,
    evidence: tuple[Evidence, ...],
) -> Finding:
    return rules.reference_finding(
        rule, reference, context.files, level=EvidenceLevel.RESOLVED, message=message, evidence=evidence
    )


def _outcome(
    reference: Reference,
    state: ResolutionState,
    receipts: list[Evidence],
    facts: dict[str, FactValue],
    reason: Reason | None = None,
    detail: str | None = None,
    *,
    findings: list[Finding] | None = None,
) -> Outcome:
    resolution = Resolution(
        reference.id,
        state,
        resolver=DomainResolver.name,
        reason=reason,
        detail=detail,
        receipts=tuple(receipts),
        facts=dict(facts),
        checked_at=receipts[0].observed_at,
        next_check_at=min((item.next_check_at for item in receipts if item.next_check_at is not None), default=None),
    )
    return Outcome(resolution, tuple(findings or ()))
