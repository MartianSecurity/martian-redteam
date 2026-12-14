"""MCP servers implemented in the scanned code: transport, address and authentication.

MartianSecurity/martian-notes#493.

For each ``mcp_server_code`` artifact the file is read for:

- ``http``: whether the server is served over HTTP (``run(transport="streamable-http")``,
  ``streamable_http_app()``, ``sse_app()``, a TypeScript HTTP server transport) or stdio only;
- ``listens``: every address it is bound to that the file states (the server's ``host``, a ``run`` or
  ``uvicorn.run`` host, an Express ``listen``), with whether it is reachable beyond this machine;
- ``auth``: authentication the server has: the SDK's own (``auth=``, ``token_verifier=``), a
  middleware class of the file that checks the ``Authorization`` header and answers 401 or 403 (a
  bearer-token gate such as Mars Market's ``BearerGate``), or the TypeScript SDK's ``requireBearerAuth``;
- ``dns_rebinding``: whether DNS-rebinding protection is on. In the Python SDK it is on when transport
  security settings are given (``enable_dns_rebinding_protection`` defaults to true) or the host is
  loopback, and off when the settings are omitted on another host; in the TypeScript SDK 1.x it is
  ``enableDnsRebindingProtection`` on the transport, off by default.

A listening address or a setting the file builds at run time is reported as not resolvable.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from martian.scanner.agentcode.interpret import FileUnit
from martian.scanner.agentcode.ir import Lit, Ref
from martian.scanner.artifacts import Artifact, ComponentKind, Fact

LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
HTTP_TRANSPORTS = {"streamable-http", "streamable_http", "http", "sse"}
HTTP_METHODS = {"streamable_http_app", "sse_app", "http_app", "run_streamable_http_async", "run_sse_async"}
_AUTH_HEADER = re.compile(r"(?i)\bauthorization\b")
_REJECT = re.compile(r"\b40[13]\b")


def _facts(artifact: Artifact) -> dict[str, Any]:
    return {fact.name: fact.value for fact in artifact.facts}


def auth_class(unit: FileUnit, name: str) -> dict[str, Any] | None:
    """A class of the file that checks the Authorization header and refuses with 401 or 403."""
    reader = unit.reader
    if reader is None:
        return None
    for node in ast.walk(reader.tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            strings = [
                item.value if isinstance(item.value, str) else item.value.decode("latin-1")
                for item in ast.walk(node)
                if isinstance(item, ast.Constant) and isinstance(item.value, str | bytes)
            ]
            numbers = [
                item.value for item in ast.walk(node) if isinstance(item, ast.Constant) and isinstance(item.value, int)
            ]
            checks_header = any(_AUTH_HEADER.search(text) for text in strings)
            refuses = any(number in {401, 403} for number in numbers) or any(_REJECT.search(text) for text in strings)
            if checks_header and refuses:
                return {"kind": "middleware", "class": name, "line": node.lineno, "checks": "Authorization header"}
    return None


def analyse(units: Sequence[FileUnit], artifacts: list[Artifact]) -> list[Artifact]:
    by_path: dict[str, list[Artifact]] = {}
    for artifact in artifacts:
        by_path.setdefault(artifact.source.path, []).append(artifact)
    units_by_path = {unit.path: unit for unit in units}
    updated: dict[str, Artifact] = {}
    for path, group in by_path.items():
        servers = [item for item in group if item.kind is ComponentKind.MCP_SERVER_CODE]
        if not servers:
            continue
        unit = units_by_path[path]
        components = [item for item in group if item.kind is ComponentKind.AGENT_COMPONENT]
        tools = [item for item in group if item.kind is ComponentKind.AGENT_TOOL and _facts(item).get("server_tool")]
        file_facts = _file_level(unit, components)
        for server in servers:
            values = _facts(server)
            added: list[Fact] = []
            span = server.span or server.source.whole()
            http = file_facts["http"]
            listens = list(file_facts["listens"])
            host = values.get("host")
            if isinstance(host, dict) and not host.get("default"):
                listens.insert(0, _listen(host, "server host"))
            auth = values.get("auth") or file_facts["auth"]
            security = values.get("transport_security") or file_facts["transport_security"]
            added.append(Fact("http", http, span))
            added.append(Fact("listens", listens, span))
            if auth and "auth" not in values:
                added.append(Fact("auth", auth, span))
            added.append(Fact("dns_rebinding", _dns(unit, http, listens, host, security, file_facts), span))
            added.append(Fact("tools", [{"id": tool.id, "name": tool.name} for tool in tools], span))
            dynamic = [
                item
                for item in unit.module.calls
                if any(
                    item.callee.endswith(f"().{name}") or item.callee.endswith(f".{name}") for name in _dynamic(values)
                )
            ]
            if dynamic:
                added.append(Fact("tool_surface", {"enumerable": False, "line": dynamic[0].span.start_line}, span))
            updated[server.id] = replace(server, facts=(*server.facts, *added))
    return [updated.get(item.id, item) for item in artifacts]


def _dynamic(values: dict[str, Any]) -> list[str]:
    from martian.scanner.agentcode.constructs import constructs

    construct = constructs().by_id(values.get("construct", ""))
    return construct.list("dynamic_surface") if construct is not None else []


def _listen(value: dict[str, Any], via: str) -> dict[str, Any]:
    host = value.get("value")
    if isinstance(host, str):
        return {"host": host, "public": host not in LOOPBACK, "line": value.get("line"), "via": via}
    return {"host": None, "public": None, "not_resolvable": True, "line": value.get("line"), "via": via}


def _file_level(unit: FileUnit, components: list[Artifact]) -> dict[str, Any]:
    http = False
    listens: list[dict[str, Any]] = []
    auth: dict[str, Any] | None = None
    transport_security: dict[str, Any] | None = None
    ts_protection: dict[str, Any] | None = None
    for component in components:
        values = _facts(component)
        kind = values.get("component")
        if kind == "mcp_server_run":
            method = values.get("method")
            transport = values.get("transport", {}).get("value") if isinstance(values.get("transport"), dict) else None
            if method in HTTP_METHODS or transport in HTTP_TRANSPORTS:
                http = True
            if isinstance(values.get("host"), dict):
                listens.append(_listen(values["host"], f"{method}()"))
            security = values.get("transport_security")
            if isinstance(security, dict) and security.get("state") != "not_set":
                transport_security = security
        elif kind == "mcp_server_middleware":
            # The class object itself is kept on the draft, not as a fact; read it from the call.
            pass
        elif kind == "mcp_http_transport":
            http = True
            ts_protection = values.get("dns_rebinding_protection")
    for call in unit.module.calls:
        if call.callee.endswith(".add_middleware") and call.args:
            first = call.args[0]
            if isinstance(first, Ref) and first.symbol.startswith("local:"):
                found = auth_class(unit, first.symbol[6:])
                if found is not None:
                    auth = auth or {**found, "applied_at": call.span.start_line}
        if call.callee.startswith("local:") and auth is None:
            found = auth_class(unit, call.callee[6:])
            if found is not None:
                auth = {**found, "applied_at": call.span.start_line}
        if call.callee.endswith("requireBearerAuth") or call.callee.endswith("mcpAuthRouter"):
            auth = auth or {
                "kind": "sdk_middleware",
                "symbol": call.callee.rsplit(":", 1)[-1],
                "line": call.span.start_line,
            }
        if call.callee in {"uvicorn.run", "uvicorn.Config"}:
            host = call.kw("host")
            if host is not None:
                value = host.value if isinstance(host, Lit) else None
                listens.append(
                    {
                        "host": value,
                        "public": (value not in LOOPBACK) if isinstance(value, str) else None,
                        "line": host.span.start_line,
                        "via": call.callee,
                    }
                )
        if call.callee.endswith(".listen") and unit.module.language != "python" and http:
            host_arg = call.args[1] if len(call.args) > 1 else None
            if host_arg is None:
                listens.append(
                    {
                        "host": "all interfaces",
                        "public": True,
                        "line": call.span.start_line,
                        "via": "listen() without a host",
                    }
                )
            elif isinstance(host_arg, Lit) and isinstance(host_arg.value, str):
                listens.append(
                    {
                        "host": host_arg.value,
                        "public": host_arg.value not in LOOPBACK,
                        "line": host_arg.span.start_line,
                        "via": "listen()",
                    }
                )
    return {
        "http": http,
        "listens": listens,
        "auth": auth,
        "transport_security": transport_security,
        "ts_protection": ts_protection,
    }


def _dns(
    unit: FileUnit,
    http: bool,
    listens: list[dict[str, Any]],
    host: Any,
    security: dict[str, Any] | None,
    file_facts: dict[str, Any],
) -> dict[str, Any]:
    if not http:
        return {"state": "not_applicable", "reason": "no HTTP transport in this file"}
    if unit.module.language != "python":
        protection = file_facts.get("ts_protection")
        if isinstance(protection, dict):
            on = protection.get("value") is True
            return {
                "state": "on" if on else "off",
                "reason": "set on the transport" if not protection.get("default") else "the transport's default is off",
                "line": protection.get("line"),
            }
        return {"state": "not_determined", "reason": "no HTTP server transport of the SDK in this file"}
    if isinstance(security, dict):
        state = security.get("state")
        if state in {"on", "off"}:
            return {"state": state, "reason": "transport security settings", "line": security.get("line")}
        if state == "not_resolvable":
            return {"state": "not_resolvable", "reason": "transport security settings built at run time"}
    public = [item for item in listens if item.get("public")]
    if public:
        return {
            "state": "off",
            "reason": "no transport security settings on a host that is not loopback",
            "line": public[0].get("line"),
        }
    return {"state": "on", "reason": "the SDK turns it on for a loopback host when no settings are given"}
