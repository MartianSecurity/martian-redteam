"""The construct catalogue (``data/catalogue.toml``) and how a call is matched against it.

A construct is matched when the call's qualified name is in the construct's framework (its import
root starts the name) and ends with the construct's symbol on a name boundary: ``agents.Agent`` and
``agents.agent.Agent`` match ``Agent``; ``mcp.server.mcpserver.MCPServer().tool`` matches
``MCPServer().tool``; ``@openai/agents:Agent`` matches ``Agent``.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

from martian.scanner.agentcode.frameworks import catalogue as framework_catalogue


@dataclass(frozen=True)
class Construct:
    framework: str
    symbol: str
    role: str
    raw: Mapping[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def list(self, key: str) -> list[str]:
        value = self.raw.get(key, [])
        return list(value) if isinstance(value, list) else [value]

    @property
    def id(self) -> str:
        return f"{self.framework}:{self.symbol}"

    @property
    def typescript_only(self) -> bool:
        return bool(self.raw.get("typescript_only"))


@dataclass(frozen=True)
class ServerTool:
    servers: tuple[str, ...]
    method: str
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class ServerRun:
    servers: tuple[str, ...]
    methods: tuple[str, ...]
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class Transport:
    symbols: tuple[str, ...]
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class Constructs:
    constructs: tuple[Construct, ...]
    server_tools: tuple[ServerTool, ...]
    server_runs: tuple[ServerRun, ...]
    transports: tuple[Transport, ...]

    def by_id(self, construct_id: str) -> Construct | None:
        for item in self.constructs:
            if item.id == construct_id:
                return item
        return None


@cache
def constructs() -> Constructs:
    text = resources.files("martian.scanner.agentcode").joinpath("data/catalogue.toml").read_text("utf-8")
    raw = tomllib.loads(text)
    known = {item.id for item in framework_catalogue().frameworks}
    items = []
    for entry in raw.get("construct", []):
        if entry["framework"] not in known:
            raise ValueError(
                f"catalogue.toml: construct {entry['symbol']} names unknown framework {entry['framework']}"
            )
        items.append(Construct(entry["framework"], entry["symbol"], entry["role"], entry))
    return Constructs(
        tuple(items),
        tuple(ServerTool(tuple(e["servers"]), e["method"], e) for e in raw.get("server_tool", [])),
        tuple(ServerRun(tuple(e["servers"]), tuple(e["methods"]), e) for e in raw.get("server_run", [])),
        tuple(Transport(tuple(e["symbols"]), e) for e in raw.get("transport", [])),
    )


def ends_with_symbol(callee: str, symbol: str) -> bool:
    """Whether ``callee`` ends with ``symbol`` on a name boundary (``.``, ``:``, ``/`` or the start)."""
    if callee == symbol:
        return True
    if not callee.endswith(symbol):
        return False
    before = callee[-len(symbol) - 1]
    return before in ".:/"


def framework_of(callee: str, declared: frozenset[str]) -> str | None:
    """The framework a qualified name belongs to, if any.

    A name under an ambiguous import root (``agents``) counts only when a manifest declares the
    framework.
    """
    if callee.startswith("local:") or callee.startswith("relative:"):
        return None
    found = framework_catalogue().for_import(callee)
    if found is None:
        return None
    module = callee.split(":", 1)[0] if ":" in callee else callee
    for root in found.ambiguous_imports:
        if (module == root or module.startswith(root + ".")) and found.id not in declared:
            return None
    return found.id


def match(callee: str, language: str, declared: frozenset[str]) -> Construct | None:
    """The construct a call's qualified name names, if any."""
    framework = framework_of(callee, declared)
    if framework is None:
        return None
    best: Construct | None = None
    for item in constructs().constructs:
        if item.framework != framework or item.get("reference"):
            continue
        if item.typescript_only and language == "python":
            continue
        if ends_with_symbol(callee, item.symbol) and (best is None or len(item.symbol) > len(best.symbol)):
            best = item
    return best


def match_reference(symbol: str, declared: frozenset[str]) -> Construct | None:
    """A construct that is used by name rather than called (a tool module such as ``strands_tools.shell``)."""
    framework = framework_of(symbol, declared)
    for item in constructs().constructs:
        if item.get("reference") and item.framework == framework and ends_with_symbol(symbol, item.symbol):
            return item
    return None
