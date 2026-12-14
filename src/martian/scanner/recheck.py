"""Re-checking watched references between scans (MartianSecurity/martian-notes#483, #484; decision A8).

The backend keeps each reference target of a scanned subject with its due times and hands due ones to the
worker through a lease (``POST /v1/scanner/worker/rechecks/claim``). For each, :func:`recheck` asks again
with the resolver a scan would use, given what the backend stored about the target (``prior``), so a
resolver's own comparisons (a re-registered owner, a replaced repository) still apply:

- **ownership clock** (daily): the resolution, its facts and receipts. For a package whose version could be
  determined, the advisory ids OSV lists for it now (``advisory_ids``), so a new advisory is a change. The
  lookup's receipts are added as in a scan: as many as a reference carries, with ``receipts_left_out``.
- **content clock** (weekly, and at once after a change): for an address, a deep re-fetch: one ``GET``
  of the address the resolution ended at, read whole up to the session's size cap, hashed (``sha256``) and
  digested (``digest``, ``martian.scanner.fetch.http.answer_digest``: the normalised readable text, so a
  nonce or a CSRF token is not a change). The backend compares the digest. A body cut at the cap is reported
  as ``truncated`` and has no digest, and the backend does not compare it.

Nothing fetched is parsed, run or kept; only its hash leaves the worker. The backend compares the answer
with what it stored and records any drift; a reference that got no answer is never reported as unchanged.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from martian.scanner.artifacts import PinState, Reference, ReferenceKind, ReferenceRole, Span
from martian.scanner.fetch.http import response_digest
from martian.scanner.resolvers import osv
from martian.scanner.resolvers.base import PriorState, ResolveContext, Resolver
from martian.scanner.resolvers.engine import default_resolvers
from martian.scanner.resolvers.http import Reason, RequestRefused
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState, add_receipts, not_attempted
from martian.scanner.resolvers.session import BudgetExhausted, Session

CONTENT_KINDS = frozenset({ReferenceKind.URL, ReferenceKind.CLOUD_HOST})


def reference_of(raw: Mapping[str, Any]) -> Reference:
    """The claim's reference as the resolvers take it. Raises ``ValueError`` for a shape other than the contract's."""
    line = int(raw.get("line_start") or 1)
    pin = raw.get("pin")
    return Reference(
        kind=ReferenceKind(str(raw["kind"])),
        role=ReferenceRole(str(raw["role"])),
        value=str(raw["value"]),
        target=str(raw["target"]),
        span=Span(str(raw.get("path") or ""), 0, 0, line, 1, line, 1),
        via="recheck",
        ecosystem=raw.get("ecosystem"),
        name=raw.get("name"),
        version=raw.get("version"),
        pin=PinState(pin) if pin else None,
    )


def prior_of(raw: Mapping[str, Any] | None) -> PriorState:
    raw = raw or {}
    first = raw.get("first_seen")
    when = datetime.fromisoformat(first) if isinstance(first, str) else None
    facts = raw.get("facts") or {}
    if not isinstance(facts, dict):
        raise ValueError("prior facts are not an object")
    return PriorState(first_seen=when, facts=dict(facts))


def _resolve(
    reference: Reference, session: Session, context: ResolveContext, resolvers: Sequence[Resolver]
) -> tuple[Resolution, str | None]:
    resolver = next((item for item in resolvers if item.accepts(reference)), None)
    if resolver is None:
        return not_attempted(reference.id, Reason.NO_RESOLVER, "no resolver for this kind of reference"), None
    try:
        outcome = resolver.resolve(reference, session, context)
    except BudgetExhausted:
        return not_attempted(reference.id, Reason.BUDGET), None
    except RequestRefused as refused:
        return not_attempted(reference.id, Reason.POLICY, str(refused)), None
    return outcome.resolution, outcome.version


def _advisories(
    reference: Reference, version: str, session: Session, context: ResolveContext, facts: dict[str, FactValue]
) -> tuple[Any, ...]:
    result = osv.check([osv.Query(reference, version)], session, context).get(reference.id)
    if result is None or result.reason is not None:
        facts["advisories"] = f"not checked: {result.reason.value if result and result.reason else 'budget'}"
        return result.receipts if result is not None else ()
    facts["advisories"] = "checked"
    facts["advisory_ids"] = ",".join(result.ids)
    return result.receipts


def deep_fetch(url: str, session: Session) -> dict[str, Any] | None:
    """The SHA-256 of the whole answer at ``url``, its content digest (``None`` when it is cut, not text or a bot
    challenge), its size and whether it was cut at the cap; ``None`` when it could not be read (the backend then
    compares nothing)."""
    try:
        exchange = session.ask("web", url, headers={"Accept": "*/*"})
    except (BudgetExhausted, RequestRefused):
        return None
    if exchange.response is None or not 200 <= exchange.response.status < 300:
        return None
    body = exchange.response.body
    return {
        "sha256": hashlib.sha256(body).hexdigest(),
        "digest": response_digest(exchange.response),
        "bytes": len(body),
        "truncated": exchange.response.truncated,
    }


def recheck(
    item: Mapping[str, Any], session: Session, *, resolvers: Sequence[Resolver] | None = None
) -> dict[str, Any]:
    """One claimed watch, checked again: the result the backend's ``rechecks/complete`` takes."""
    reference = reference_of(item["reference"])
    context = ResolveContext(prior={reference.target: prior_of(item.get("prior"))})
    resolution, version = _resolve(reference, session, context, resolvers or default_resolvers())
    if reference.kind is ReferenceKind.PACKAGE and resolution.state is ResolutionState.RESOLVED and version:
        facts = dict(resolution.facts)
        receipts = _advisories(reference, version, session, context, facts)
        # As many of the lookup's receipts as a reference carries; ``advisory_ids`` names every advisory.
        # The next check stays the registry's: the backend reads the ownership clock from it.
        resolution = replace(
            add_receipts(replace(resolution, facts=facts), receipts), next_check_at=resolution.next_check_at
        )
    data = resolution.to_json()
    content = None
    clocks = item.get("clocks") or []
    if (
        "content" in clocks
        and reference.kind in CONTENT_KINDS
        and resolution.state is ResolutionState.RESOLVED
        and urlsplit(reference.target).scheme in ("http", "https")
    ):
        final = resolution.facts.get("final_url")
        content = deep_fetch(final if isinstance(final, str) else reference.target, session)
    result: dict[str, Any] = {"watch_id": str(item["watch_id"]), "resolution": data}
    if content is not None:
        result["content"] = content
    return result
