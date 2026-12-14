"""MCP server integrity: does a remote server answer, speak MCP and keep its tools? (MartianSecurity/martian-notes#440)

For a remote MCP server an MCP server entry names (``url``, ``serverUrl`` and the like), the server is
asked through ``martian.scanner.servers.list_server``, the same client ``scan --list-servers`` uses: the
current ``server/discover`` handshake or the earlier ``initialize`` one, then ``tools/list`` (and the
prompt and resource lists the server declares), every request a receipt.

- Its host does not resolve, or it answers 404 or 410: the server is dead.
- It answers, but not with a JSON-RPC answer to the handshake: it does not speak MCP. A 405 may be
  the older HTTP+SSE transport, which is not read, so it is unresolved.
- 401, 403 or 407: it is there and wants a sign-in; its tools are not read.
- No answer, a server error, a rate limit: unresolved, and the engine reports it as not answering.
- Listed: a SHA-256 over the tool definitions' canonical JSON, sorted by name, is kept with the names.
  The MCP specification defines no hash for tool definitions (plan section 8, point 13), so this
  snapshot is what a later scan compares with: a different hash is a finding naming the tools added
  and removed. A list read only in part is not compared.

The official MCP Registry is asked for servers in the namespace of the address's domain, and an
entry whose remote address is this one is reported with its status: anything but ``active`` is a
finding. Whether the server's domain is registered, expiring or parked is the domain resolver's
question about the host reference at the same place; its findings fall in server integrity. Plain
HTTP is the rules stage's ``MCP-PLAIN-HTTP`` (MartianSecurity/martian-notes#428).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote, urlsplit

from martian.scanner.artifacts import Reference
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Finding
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.references.urls import is_private_host, normalise_url
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.base import Outcome, ResolveContext
from martian.scanner.resolvers.contexts import is_mcp_endpoint
from martian.scanner.resolvers.http import Reason, RequestRefused
from martian.scanner.resolvers.lookalike import registrable
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState
from martian.scanner.resolvers.session import Session

MAX_TOOL_PAGES = 5
_REGISTRY_META = "io.modelcontextprotocol.registry/official"


class McpServerResolver:
    name = "mcp"

    def accepts(self, reference: Reference) -> bool:
        return is_mcp_endpoint(reference)

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        # Imported here: martian.scanner.servers imports the resolver session, which imports this package.
        from martian.scanner.servers import ListingState, list_server

        listing = list_server(reference.target, session, max_pages=MAX_TOOL_PAGES)
        receipts: list[Evidence] = list(listing.receipts)
        facts: dict[str, FactValue] = {"listing": listing.state.value, "handshake": listing.handshake}
        findings: list[Finding] = []
        state = listing.state
        if state is ListingState.REFUSED and listing.reason is not Reason.PRIVATE_ADDRESS:
            raise RequestRefused(listing.detail)
        if state is ListingState.NOT_FOUND:
            facts["host_resolves"] = listing.reason is None
            what = (
                "Its host name does not resolve."
                if listing.reason is not None
                else f"The address answered {listing.detail.removeprefix('HTTP ')}."
            )
            findings.append(_finding(rules.MCP_SERVER_DEAD, reference, context, what, receipts))
            resolved = ResolutionState.DOES_NOT_EXIST
        elif state is ListingState.SIGN_IN_REQUIRED:
            facts.update({"sign_in_required": True, "tools": "not read: sign-in required"})
            resolved = ResolutionState.RESOLVED
        elif state is ListingState.NOT_MCP and listing.reason is not Reason.UNSUPPORTED:
            facts["speaks_mcp"] = False
            message = f"It answered with no MCP answer to the handshake ({listing.detail})."
            findings.append(_finding(rules.MCP_SERVER_NOT_MCP, reference, context, message, receipts))
            resolved = ResolutionState.RESOLVED
        elif state in {ListingState.LISTED, ListingState.PARTIAL}:
            resolved = ResolutionState.RESOLVED
            partial = state is ListingState.PARTIAL
            self._listed(reference, context, listing.capture or {}, partial, receipts, facts, findings)
        else:
            # Unreachable, a private address, or a 405 (the older HTTP+SSE transport, which is not read).
            reason = listing.reason or Reason.UNEXPECTED_ANSWER
            detail = listing.detail
            if listing.reason is Reason.UNSUPPORTED:
                detail = "answered 405: it may serve the older HTTP+SSE transport, which this check does not read"
            findings.extend(self._registry(reference, session, context, receipts, facts))
            outcome = _outcome(reference, ResolutionState.UNRESOLVED, receipts, facts, reason, detail)
            return Outcome(outcome.resolution, tuple(findings))
        findings.extend(self._registry(reference, session, context, receipts, facts))
        return Outcome(_outcome(reference, resolved, receipts, facts).resolution, tuple(findings))

    def _listed(
        self,
        reference: Reference,
        context: ResolveContext,
        capture: Mapping[str, Any],
        partial: bool,
        receipts: list[Evidence],
        facts: dict[str, FactValue],
        findings: list[Finding],
    ) -> None:
        info: Mapping[str, Any] = capture["server_info"] if isinstance(capture.get("server_info"), Mapping) else {}
        facts["speaks_mcp"] = True
        facts["protocol_version"] = str(capture.get("protocol_version") or "")[:40] or None
        facts["server_name"] = str(info.get("name", ""))[:200] or None
        facts["server_version"] = str(info.get("version", ""))[:80] or None
        tools = capture.get("tools")
        if not isinstance(tools, list):
            facts["tools"] = "not read"
            return
        digest, names = tool_snapshot(tools)
        facts["tools"] = "read in part" if partial else "read"
        facts["tools_sha256"] = digest
        facts["tools_count"] = len(names)
        facts["tool_names"] = ", ".join(names)[:1000]
        prior = context.prior.get(reference.target)
        before = prior.facts.get("tools_sha256") if prior is not None else None
        if partial or prior is None or before is None or before == digest:
            return
        then = {item.strip() for item in str(prior.facts.get("tool_names") or "").split(",") if item.strip()}
        added, removed = sorted(set(names) - then), sorted(then - set(names))
        changes = []
        if added:
            changes.append(f"added: {', '.join(added)}")
        if removed:
            changes.append(f"removed: {', '.join(removed)}")
        if not changes:
            changes.append("the same tool names with changed definitions")
        message = f"{rules.MCP_TOOLS_CHANGED.message} Hash {before} then, {digest} now; {'; '.join(changes)}."
        findings.append(_finding(rules.MCP_TOOLS_CHANGED, reference, context, message, receipts, replace=True))

    def _registry(
        self,
        reference: Reference,
        session: Session,
        context: ResolveContext,
        receipts: list[Evidence],
        facts: dict[str, FactValue],
    ) -> list[Finding]:
        host = urlsplit(reference.target).hostname or ""
        if not host or is_private_host(host):
            return []
        namespace = ".".join(reversed(registrable(host).split(".")))
        listing = session.ask_if_allowed(
            "mcp-registry", f"{session.settings.mcp_registry}?search={quote(namespace, safe='')}&limit=100"
        )
        recheck = session.settings.recheck
        if listing is None:
            facts["registry"] = "not asked"
            return []
        try:
            servers = listing.json()["servers"] if listing.status == 200 else None
        except (ValueError, KeyError, TypeError):
            servers = None
        if not isinstance(servers, list):
            receipts.append(session.receipt(listing, "The MCP Registry could not be read", recheck.unresolved))
            facts["registry"] = "not read"
            return []
        wanted = normalise_url(reference.target)
        for item in servers:
            server = item.get("server") if isinstance(item, Mapping) else None
            remotes = server.get("remotes") if isinstance(server, Mapping) else None
            if not isinstance(remotes, list) or not any(
                isinstance(remote, Mapping) and normalise_url(str(remote.get("url", ""))) == wanted
                for remote in remotes
            ):
                continue
            meta = item.get("_meta", {}).get(_REGISTRY_META, {}) if isinstance(item.get("_meta"), Mapping) else {}
            status = str(meta.get("status", "")) or "unknown"
            name = str(server.get("name", ""))[:200] if isinstance(server, Mapping) else ""
            facts["registry"] = "listed"
            facts["registry_name"] = name
            facts["registry_status"] = status
            receipts.append(
                session.receipt(
                    listing, f"The MCP Registry lists {name} at this address, status {status}", recheck.ownership
                )
            )
            if status == "active":
                return []
            message = f"{rules.MCP_REGISTRY_STATUS.message} It is listed as {name}, status {status}."
            return [_finding(rules.MCP_REGISTRY_STATUS, reference, context, message, receipts)]
        facts["registry"] = "not listed"
        receipts.append(
            session.receipt(
                listing, f"The MCP Registry lists no server at this address under {namespace}", recheck.ownership
            )
        )
        return []


def tool_snapshot(tools: Sequence[Any]) -> tuple[str, list[str]]:
    """SHA-256 over the canonical JSON of the tool definitions, sorted by name, and the names."""
    kept = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        kept.append(
            {
                key: tool[key]
                for key in ("name", "title", "description", "inputSchema", "outputSchema", "annotations")
                if key in tool
            }
        )
    kept.sort(key=lambda item: str(item.get("name", "")))
    canonical = json.dumps(kept, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest(), [str(item.get("name", "")) for item in kept]


def _finding(
    rule: RuleMeta,
    reference: Reference,
    context: ResolveContext,
    detail: str,
    receipts: list[Evidence],
    *,
    replace: bool = False,
) -> Finding:
    message = detail if replace else f"{rule.message} {detail}"
    return rules.reference_finding(
        rule, reference, context.files, level=EvidenceLevel.RESOLVED, message=message, evidence=tuple(receipts)
    )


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
        resolver=McpServerResolver.name,
        reason=reason,
        detail=detail,
        receipts=tuple(receipts),
        facts=dict(facts),
        checked_at=receipts[0].observed_at if receipts else None,
        next_check_at=min((item.next_check_at for item in receipts if item.next_check_at is not None), default=None),
    )
    return Outcome(resolution)
