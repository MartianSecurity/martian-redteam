"""List a remote MCP server's tools, prompts and resources for a scan (MartianSecurity/martian-notes#417).

For a remote server, a configuration holds only a URL; the tool names, descriptions, schemas, server
instructions, prompts and resources exist only when the server is asked. ``list_server`` asks, through
the resolvers' session and its address-checked transport, so a private, loopback, link-local or
metadata address is refused before anything is sent, and every answer has a receipt.

It speaks both handshakes:

- the current revision (2026-07-28): a ``server/discover`` call, with the ``Mcp-Method`` header, that
  returns the supported versions, the capabilities and the server ``instructions``;
- the previous one (2025-11-25 and earlier): ``initialize``, then ``notifications/initialized``, then
  the list calls with the ``Mcp-Session-Id`` the server returned.

``tools/list``, ``prompts/list`` and ``resources/list`` are paged by ``nextCursor`` up to a page cap.
The capture is a JSON document read by ``martian.scanner.parsers.tool_list`` into one artifact per
tool, prompt and resource, each with its hash. A server that answers with something other than
JSON-RPC is ``not_mcp``; one that wants a sign-in is ``sign_in_required``; an address whose host does not
resolve, or that answers 404 or 410, is ``not_found``; a server error, rate limit or no answer is
``unreachable``, with the reason. Servers started by a
command are not listed here; running them is the sandbox's job (SC-11). Credentials and headers
from the configuration are never sent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from typing import Any

from martian.scanner.findings.model import Evidence
from martian.scanner.resolvers.http import NoSuchHost, Reason, RequestRefused
from martian.scanner.resolvers.session import Exchange, Session, reason_for_status

CURRENT_REVISION = "2026-07-28"
PREVIOUS_REVISION = "2025-11-25"
PROVIDER = "mcp"
MAX_PAGES = 10
"""Pages read per list call; a server that pages further is reported as listed in part."""
CLIENT_INFO = {"name": "martian-scanner", "version": "1"}
_METHOD_NOT_FOUND = -32601


class ListingState(StrEnum):
    LISTED = "listed"
    PARTIAL = "partial"
    """Listed, but a list call failed or the page cap was reached."""
    REFUSED = "refused"
    """Not asked: the address is private or local, or policy forbids the request."""
    NOT_MCP = "not_mcp"
    """The address answered, but not with MCP."""
    SIGN_IN_REQUIRED = "sign_in_required"
    UNREACHABLE = "unreachable"
    NOT_FOUND = "not_found"
    """Nothing is at the address: its host does not resolve, or it answered 404 or 410."""


@dataclass
class Listing:
    url: str
    state: ListingState
    detail: str = ""
    handshake: str | None = None
    protocol_version: str | None = None
    capture: dict[str, Any] | None = None
    receipts: list[Evidence] = field(default_factory=list)
    reason: Reason | None = None
    """Why the listing stopped, when a transport error or an HTTP status stopped it."""

    def capture_bytes(self) -> bytes:
        """The capture as indented JSON, the bytes the tool-list parser reads and spans point into."""
        return json.dumps(self.capture, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n"


class _Stop(Exception):
    def __init__(self, state: ListingState, detail: str, reason: Reason | None = None) -> None:
        super().__init__(detail)
        self.state = state
        self.detail = detail
        self.reason = reason


class _Client:
    def __init__(self, url: str, session: Session) -> None:
        self.url = url
        self.session = session
        self.receipts: list[Evidence] = []
        self.session_id: str | None = None
        self.version = CURRENT_REVISION
        self.next_id = 1

    def call(self, method: str, params: dict[str, Any] | None = None, *, notification: bool = False) -> dict[str, Any]:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if not notification:
            message["id"] = self.next_id
            self.next_id += 1
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self.version,
            "Mcp-Method": method,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        body = json.dumps(message, separators=(",", ":")).encode("utf-8")
        try:
            exchange = self.session.ask(PROVIDER, self.url, method="POST", headers=headers, body=body)
        except RequestRefused as refused:
            raise _Stop(ListingState.REFUSED, str(refused), Reason.POLICY) from None
        self.receipts.append(self.session.receipt(exchange, f"MCP {method}", timedelta(0)))
        return self._answer(exchange, notification)

    def _answer(self, exchange: Exchange, notification: bool) -> dict[str, Any]:
        if isinstance(exchange.error, NoSuchHost):
            raise _Stop(ListingState.NOT_FOUND, exchange.error.detail, exchange.error.reason)
        if exchange.error is not None:
            state = (
                ListingState.REFUSED if exchange.error.reason is Reason.PRIVATE_ADDRESS else ListingState.UNREACHABLE
            )
            raise _Stop(state, f"{exchange.error.reason.value}: {exchange.error.detail}", exchange.error.reason)
        response = exchange.response
        assert response is not None
        if response.status in {401, 403, 407}:
            raise _Stop(ListingState.SIGN_IN_REQUIRED, f"HTTP {response.status}", Reason.SIGN_IN_REQUIRED)
        if response.status in {404, 410}:
            raise _Stop(ListingState.NOT_FOUND, f"HTTP {response.status}")
        if response.status == 429 or response.status >= 500:
            raise _Stop(ListingState.UNREACHABLE, f"HTTP {response.status}", reason_for_status(exchange))
        session_id = response.header("mcp-session-id")
        if session_id:
            self.session_id = session_id
        if notification and response.status in {200, 202, 204}:
            return {}
        message = _json_rpc(response.body, response.header("content-type") or "")
        if message is None:
            reason = Reason.UNSUPPORTED if response.status == 405 else None
            raise _Stop(ListingState.NOT_MCP, f"HTTP {response.status} with no JSON-RPC answer", reason)
        return message


def _json_rpc(body: bytes, content_type: str) -> dict[str, Any] | None:
    """The JSON-RPC message in a JSON body or the last ``data:`` event of a stream."""
    candidates: list[str] = []
    text = body.decode("utf-8", errors="replace")
    if "text/event-stream" in content_type:
        candidates = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
    else:
        candidates = [text]
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict) and value.get("jsonrpc") == "2.0" and ("result" in value or "error" in value):
            return value
    return None


def list_server(url: str, session: Session, *, max_pages: int = MAX_PAGES) -> Listing:
    """Ask a remote MCP server for its tools, prompts, resources and instructions."""
    client = _Client(url, session)
    listing = Listing(url, ListingState.LISTED)
    try:
        capabilities, instructions, server_info = _handshake(client, listing)
        capture: dict[str, Any] = {
            "server": url,
            "handshake": listing.handshake,
            "protocol_version": listing.protocol_version,
            "server_info": server_info,
            "capabilities": capabilities,
            "instructions": instructions,
        }
        incomplete: list[str] = []
        for method, key, capability in (
            ("tools/list", "tools", "tools"),
            ("prompts/list", "prompts", "prompts"),
            ("resources/list", "resources", "resources"),
        ):
            if capabilities and capability not in capabilities and key != "tools":
                continue
            items, complete = _paged(client, method, key, max_pages)
            capture[key] = items
            if not complete:
                incomplete.append(method)
        listing.capture = capture
        if incomplete:
            listing.state = ListingState.PARTIAL
            listing.detail = "not read in full: " + ", ".join(incomplete)
    except _Stop as stop:
        listing.state, listing.detail, listing.reason = stop.state, stop.detail, stop.reason
    listing.receipts = client.receipts
    return listing


def _handshake(client: _Client, listing: Listing) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
    params = {
        "_meta": {
            "io.modelcontextprotocol/protocolVersion": CURRENT_REVISION,
            "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
        }
    }
    try:
        answer = client.call("server/discover", params)
    except _Stop as stop:
        if stop.state not in {ListingState.NOT_MCP, ListingState.NOT_FOUND}:
            raise
        answer = {"error": {"message": stop.detail}}  # an earlier revision may refuse the unknown method outright
    result = answer.get("result")
    if isinstance(result, dict) and isinstance(result.get("supportedVersions"), list):
        listing.handshake = "discover"
        versions = [str(item) for item in result["supportedVersions"]]
        listing.protocol_version = (
            CURRENT_REVISION if CURRENT_REVISION in versions else (versions[-1] if versions else None)
        )
        client.version = listing.protocol_version or CURRENT_REVISION
        meta = _dict(result.get("_meta"))
        info = meta.get("io.modelcontextprotocol/serverInfo") or result.get("serverInfo") or {}
        return _dict(result.get("capabilities")), _text(result.get("instructions")), _dict(info)
    error = answer.get("error")
    if not isinstance(error, dict):
        raise _Stop(ListingState.NOT_MCP, "server/discover returned neither a result nor an error")
    # A server on an earlier revision does not know server/discover: use the initialize handshake.
    client.version = PREVIOUS_REVISION
    answer = client.call(
        "initialize",
        {
            "protocolVersion": PREVIOUS_REVISION,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        },
    )
    result = answer.get("result")
    if not isinstance(result, dict) or "protocolVersion" not in result:
        detail = answer.get("error", {}).get("message") if isinstance(answer.get("error"), dict) else None
        raise _Stop(ListingState.NOT_MCP, f"initialize failed: {detail or 'no result'}")
    listing.handshake = "initialize"
    listing.protocol_version = str(result["protocolVersion"])
    client.version = listing.protocol_version
    client.call("notifications/initialized", notification=True)
    return _dict(result.get("capabilities")), _text(result.get("instructions")), _dict(result.get("serverInfo"))


def _paged(client: _Client, method: str, key: str, max_pages: int) -> tuple[list[Any], bool]:
    items: list[Any] = []
    cursor: str | None = None
    for _ in range(max_pages):
        params: dict[str, Any] = {"_meta": {"io.modelcontextprotocol/protocolVersion": client.version}}
        if cursor:
            params["cursor"] = cursor
        try:
            answer = client.call(method, params)
        except _Stop as stop:
            if stop.state in {ListingState.NOT_MCP, ListingState.UNREACHABLE}:
                return items, False
            raise
        result = answer.get("result")
        if not isinstance(result, dict):
            return items, False
        page = result.get(key)
        if isinstance(page, list):
            items.extend(page)
        cursor = result.get("nextCursor") if isinstance(result.get("nextCursor"), str) else None
        if not cursor:
            return items, True
    return items, False


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


__all__ = ["CURRENT_REVISION", "PREVIOUS_REVISION", "Listing", "ListingState", "list_server"]
