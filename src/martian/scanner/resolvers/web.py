"""The URL resolver: does an address answer, and how (MartianSecurity/martian-notes#443).

It asks ``GET`` with a small byte cap and keeps the status, and for an answer read whole its content digest
(``probe_digest``, ``martian.scanner.fetch.http.answer_digest``): reading and judging the content is the
fetcher's job (MartianSecurity/martian-notes#444). Redirects are followed one hop at a time, up
to the configured limit, and each hop is asked through the transport again, so each hop's address
is checked again and gets its own receipt.

- 2xx: resolved.
- 404 or 410, or a host name with no address: does not exist at the time of the check. Whether the
  domain can be registered is the domain resolver's question (MartianSecurity/martian-notes#438).
- 401, 403, 407: unresolved, sign-in required. A private or local address: unresolved, private
  address, and nothing is sent. A timeout, a server error, a rate limit: unresolved with that reason.

An instruction source or executed code that does not exist is a finding here. One that is unresolved
is a finding of the engine, whatever the resolver.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from martian.scanner.artifacts import Reference, ReferenceKind, ReferenceRole
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Finding
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.base import Outcome, ResolveContext
from martian.scanner.resolvers.http import HttpResponse, NoSuchHost, Reason, next_location
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState
from martian.scanner.resolvers.session import Session, reason_for_status

PROBE_BYTES = 64 * 1024


class UrlResolver:
    name = "web"

    def accepts(self, reference: Reference) -> bool:
        if reference.kind not in {ReferenceKind.URL, ReferenceKind.CLOUD_HOST}:
            return False
        return urlsplit(reference.target).scheme in {"http", "https"}

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        recheck = session.settings.recheck
        receipts: list[Evidence] = []
        url = reference.target
        facts: dict[str, FactValue] = {}
        for hop in range(session.settings.max_redirects + 1):
            exchange = session.ask(self.name, url, headers={"Accept": "*/*"}, max_bytes=PROBE_BYTES)
            if isinstance(exchange.error, NoSuchHost):
                receipts.append(
                    session.receipt(exchange, f"{urlsplit(url).hostname} has no address", recheck.ownership)
                )
                facts["host_resolves"] = False
                return self._missing(reference, context, receipts, facts, "The host name did not resolve.")
            if exchange.error is not None:
                receipts.append(session.receipt(exchange, f"{url} could not be asked", recheck.unresolved))
                return _outcome(
                    reference, ResolutionState.UNRESOLVED, receipts, facts, exchange.error.reason, exchange.error.detail
                )
            status = exchange.status or 0
            if status in {301, 302, 303, 307, 308}:
                location = exchange.response.header("location") if exchange.response is not None else None
                receipts.append(session.receipt(exchange, f"{url} redirects, hop {hop + 1}", recheck.mutable))
                if not location:
                    return _outcome(
                        reference,
                        ResolutionState.UNRESOLVED,
                        receipts,
                        facts,
                        Reason.UNEXPECTED_ANSWER,
                        "redirect without a Location",
                    )
                following = next_location(url, location)
                if following is None:
                    return _outcome(
                        reference,
                        ResolutionState.UNRESOLVED,
                        receipts,
                        facts,
                        Reason.UNEXPECTED_ANSWER,
                        "redirect to a malformed address",
                    )
                url = following
                facts["redirects"] = hop + 1
                facts["final_url"] = url
                continue
            if 200 <= status < 300:
                receipts.append(session.receipt(exchange, f"{url} answered {status}", recheck.mutable))
                probe = _probe_digest(exchange.response)
                if probe is not None:
                    facts["probe_digest"] = probe
                return _outcome(reference, ResolutionState.RESOLVED, receipts, facts)
            if status in {404, 410}:
                receipts.append(session.receipt(exchange, f"{url} answered {status}: not found", recheck.ownership))
                return self._missing(reference, context, receipts, facts, f"The address answered {status}.")
            receipts.append(session.receipt(exchange, f"{url} answered {status}", recheck.unresolved))
            return _outcome(
                reference, ResolutionState.UNRESOLVED, receipts, facts, reason_for_status(exchange), f"HTTP {status}"
            )
        return _outcome(reference, ResolutionState.UNRESOLVED, receipts, facts, Reason.TOO_MANY_REDIRECTS)

    def _missing(
        self,
        reference: Reference,
        context: ResolveContext,
        receipts: list[Evidence],
        facts: dict[str, FactValue],
        what: str,
    ) -> Outcome:
        rule = {
            ReferenceRole.INSTRUCTION_SOURCE: rules.INSTRUCTION_SOURCE_MISSING,
            ReferenceRole.EXECUTED_CODE: rules.EXECUTED_CODE_MISSING,
        }.get(reference.role)
        findings: tuple[Finding, ...] = ()
        if rule is not None:
            message = (
                f"{rule.message} {what} Whether its domain can be registered is reported on the host's own reference."
            )
            findings = (
                rules.reference_finding(
                    rule,
                    reference,
                    context.files,
                    level=EvidenceLevel.RESOLVED,
                    message=message,
                    evidence=tuple(receipts),
                ),
            )
        return Outcome(_outcome(reference, ResolutionState.DOES_NOT_EXIST, receipts, facts).resolution, findings)


def _probe_digest(response: HttpResponse | None) -> str | None:
    """The content digest of the probe's answer when it was read whole: what the backend compares between checks
    (``probe_digest``), so a page whose nonces change with every load does not drift. A probe cut at
    ``PROBE_BYTES`` has none; the weekly deep fetch reads it whole."""
    if response is None:
        return None
    # Imported here: the fetch package imports the resolvers.
    from martian.scanner.fetch.http import response_digest

    return response_digest(response)


def _outcome(
    reference: Reference,
    state: ResolutionState,
    receipts: list[Evidence],
    facts: dict[str, FactValue],
    reason: Reason | None = None,
    detail: str | None = None,
) -> Outcome:
    resolution = Resolution(
        reference.id,
        state,
        resolver=UrlResolver.name,
        reason=reason,
        detail=detail,
        receipts=tuple(receipts),
        facts=dict(facts),
        checked_at=receipts[0].observed_at,
        next_check_at=min(item.next_check_at for item in receipts if item.next_check_at is not None),
    )
    return Outcome(resolution)
