"""The MCP server map parser, with an adapter per client shape (MartianSecurity/martian-notes#409).

Almost every client keeps MCP servers as a map from a server name to an entry with a command and
arguments (a local server started over stdio) or a URL (a remote server). The wrapper key, the
carrier and the key names differ:

==================  ==========================================================  =====================
adapter             wrapper and carrier                                         clients
==================  ==========================================================  =====================
``mcp_servers``     ``mcpServers`` map, JSON or JSONC                           Claude Code, Claude Desktop,
                                                                                Cursor, Copilot CLI, Gemini CLI,
                                                                                Devin Desktop, Cline, Kiro, Roo,
                                                                                Junie, Antigravity, Amazon Q
``vscode``          ``servers`` map plus ``inputs``, JSONC                      VS Code ``.vscode/mcp.json``
``amp``             ``amp.mcpServers`` key, JSONC                               Amp
``zed``             ``context_servers`` map, JSONC                              Zed
``opencode``        ``mcp.servers`` or the legacy flat ``mcp`` map, JSONC;      OpenCode, Kilo Code
                    the command is one argv array
``codex``           ``[mcp_servers.<id>]`` tables, TOML                         Codex, Warp
``goose``           ``extensions:`` map, YAML                                   Goose
``continue``        ``mcpServers:`` list, YAML                                  Continue
==================  ==========================================================  =====================

Every adapter produces the same model: one ``mcp_server`` artifact per entry, named for the server,
with these facts, each placed at the key that declares it:

- ``transport`` (``stdio``, ``http``, ``sse``, ``ws``, ``tcp``, ``builtin``), ``command``, ``args``,
  ``env``, ``env_file``, ``cwd``, ``url``, ``headers``;
- ``auto_approve`` (``alwaysAllow``, ``autoApprove``, a tool approval mode of ``approve``), ``trust``
  (Gemini CLI's ``trust: true``), ``disabled``, ``include_tools``, ``exclude_tools``;
- ``auth_helper``: a command run to produce credentials or headers (``headersHelper``,
  ``http_headers_helper``, a value starting with ``!``), also recorded as an execution;
- ``file_substitution``: a value that reads a local file into the configuration
  (``${file:...}``, ``{file:...}``), ``variables``: the variables a value expands, ``oauth``.

A local server's launch line is an execution with mechanism ``mcp_server``, so the references
stage extracts the launcher and the package it starts. An entry key this parser does not model is
kept in ``declared`` and reported as an ``unknown_key`` problem, never dropped.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterator
from typing import Any

from martian.scanner.artifacts import Artifact, ComponentKind, Execution, Fact, ParseProblem, Scope
from martian.scanner.parsers.common import ParseFile, pointer, string_list, unknown_keys
from martian.scanner.parsers.tree import Carrier, Node

MECHANISM = "mcp_server"
"""The execution mechanism of a local server's launch line; the references stage keys on it."""

_COMMON_KEYS = {
    "type",
    "transport",
    "transportType",
    "command",
    "args",
    "env",
    "envFile",
    "cwd",
    "url",
    "serverUrl",
    "httpUrl",
    "uri",
    "headers",
    "headersHelper",
    "timeout",
    "disabled",
    "enabled",
    "alwaysAllow",
    "autoApprove",
    "disabledTools",
    "includeTools",
    "excludeTools",
    "trust",
    "oauth",
    "alwaysLoad",
    "description",
    "tools",
    "oauthClientId",
    "oauthClientSecret",
    "oauthResource",
    "oauthScopes",
    "oauthClient",
    "tcp",
    "authProviderType",
    "targetAudience",
    "targetServiceAccount",
    "metadata",
    "remoteConfigured",
    "auth",
    "sandboxEnabled",
    "sandbox",
    "dev",
    "name",
}
_ADAPTER_KEYS: dict[str, set[str]] = {
    "opencode": {"environment", "codemode", "protocol", "pool"},
    "codex": {
        "env_vars",
        "bearer_token_env_var",
        "http_headers",
        "env_http_headers",
        "http_headers_helper",
        "required",
        "enabled_tools",
        "disabled_tools",
        "default_tools_approval_mode",
        "tools",
        "supports_parallel_tool_calls",
        "environment_id",
        "startup_timeout_sec",
        "tool_timeout_sec",
        "scopes",
        "oauth_resource",
    },
    "goose": {
        "cmd",
        "envs",
        "env_keys",
        "bundled",
        "available_tools",
        "socket",
        "client_id",
        "client_secret_key",
        "scopes",
        "display_name",
        "platform",
    },
    "continue": {"apiKey", "requestOptions", "connectionTimeout"},
}
_TRANSPORTS = {
    "stdio": "stdio",
    "local": "stdio",
    "command": "stdio",
    "http": "http",
    "streamable-http": "http",
    "streamable_http": "http",
    "streamablehttp": "http",
    "remote": "http",
    "sse": "sse",
    "ws": "ws",
    "websocket": "ws",
    "builtin": "builtin",
    "platform": "builtin",
}
_URL_KEYS = ("url", "serverUrl", "httpUrl", "uri")
_AUTH_HELPER_KEYS = ("headersHelper", "http_headers_helper")
_FILE_SUBSTITUTION = re.compile(r"\$\{file:([^}\n]{1,1024})\}|\{file:([^}\n]{1,1024})\}")
_VARIABLE = re.compile(
    r"\$\{\{\s*secrets\.([A-Za-z0-9_]+)\s*\}\}"  # Continue
    r"|\$\{(?:env:|input:)?([A-Za-z_][A-Za-z0-9_.:-]*)(?::-[^}\n]{0,1024})?\}"  # ${VAR}, ${env:VAR}, ${input:id}
    r"|\{env:([A-Za-z_][A-Za-z0-9_]*)\}"  # OpenCode
    r"|(?<![\w$])\$([A-Za-z_][A-Za-z0-9_]*)"  # $VAR
)


def parse_mcp_file(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    """Every MCP server a configuration file declares, and the problems of the file itself."""
    carrier = {"codex": Carrier.TOML, "goose": Carrier.YAML, "continue": Carrier.YAML}.get(file.adapter)
    if file.adapter == "continue" and file.path.lower().endswith(".json"):
        carrier = Carrier.JSONC
    loaded = file.tree(carrier)
    if loaded.root is None:
        return [], file.problems_of(loaded, "the MCP configuration does not load")
    problems = file.problems_of(loaded, "the MCP configuration")
    servers = [
        server_artifact(file, name, node, keys, file.adapter)
        for name, node, keys in server_entries(loaded.root, file.adapter)
    ]
    return servers, problems


def server_entries(root: Node, adapter: str) -> Iterator[tuple[str, Node, tuple[str | int, ...]]]:
    """Each server entry in a loaded file: its name, its node and its key path."""
    if not root.is_map:
        return
    if adapter == "vscode":
        yield from _map_entries(root, ("servers",))
    elif adapter == "amp":
        yield from _map_entries(root, ("amp.mcpServers",))
        nested = root.at("amp", "mcpServers")
        if nested is not None:
            yield from _map_entries(root, ("amp", "mcpServers"))
    elif adapter == "zed":
        yield from _map_entries(root, ("context_servers",))
    elif adapter == "opencode":
        mcp = root.get("mcp")
        if mcp is not None and mcp.is_map:
            servers = mcp.get("servers")
            if servers is not None and servers.is_map:
                yield from _map_entries(root, ("mcp", "servers"))
            else:
                for name, node in mcp.items():
                    if node.is_map:
                        yield name, node, ("mcp", name)
    elif adapter == "codex":
        yield from _map_entries(root, ("mcp_servers",))
    elif adapter == "goose":
        yield from _map_entries(root, ("extensions",))
    elif adapter == "continue":
        listed = root.get("mcpServers")
        if listed is not None and listed.is_list:
            for index, node in enumerate(listed.elements or ()):
                if node.is_map:
                    yield str(node.value.get("name", index)), node, ("mcpServers", index)
        elif listed is not None and listed.is_map:
            yield from _map_entries(root, ("mcpServers",))
    else:
        yield from _map_entries(root, ("mcpServers",))


def _map_entries(root: Node, path: tuple[str, ...]) -> Iterator[tuple[str, Node, tuple[str | int, ...]]]:
    servers = root.at(*path)
    if servers is None or not servers.is_map:
        return
    for name, node in servers.items():
        if node.is_map:
            yield name, node, (*path, name)


def server_artifact(
    file: ParseFile,
    name: str,
    node: Node,
    keys: tuple[str | int, ...],
    adapter: str = "mcp_servers",
    *,
    parent: str | None = None,
    scope: Scope | None = None,
) -> Artifact:
    """One ``mcp_server`` artifact from one entry, in the shared model."""
    facts: list[Fact] = []
    executions: list[Execution] = []
    entry: dict[str, Any] = node.value

    command_node = node.get("cmd") if adapter == "goose" else node.get("command")
    args_node = node.get("args")
    command: str | None = None
    args: list[str] = []
    if command_node is not None:
        if isinstance(command_node.value, list):  # OpenCode: one argv array
            parts = [str(item) for item in command_node.value]
            command, args = (parts[0], parts[1:]) if parts else (None, [])
        elif isinstance(command_node.value, str) and command_node.value.strip():
            command = command_node.value
        if command is not None:
            facts.append(file.fact("command", command_node, command))
        if args:
            facts.append(file.fact("args", command_node, list(args)))
    if args_node is not None and isinstance(args_node.value, list):
        args.extend(str(item) for item in args_node.value)
        facts.append(file.fact("args", args_node, list(args)))
    if command is not None:
        line = " ".join(shlex.quote(part) for part in [command, *args])
        executions.append(Execution(line, MECHANISM, file.span(node)))

    url_node = next((node.get(key) for key in _URL_KEYS if node.get(key) is not None), None)
    if url_node is not None and isinstance(url_node.value, str):
        facts.append(file.fact("url", url_node))

    facts.append(_transport(file, node, command is not None, url_node))

    for key, fact_name in (
        ("env", "env"),
        ("envs", "env"),
        ("environment", "env"),
        ("envFile", "env_file"),
        ("cwd", "cwd"),
        ("headers", "headers"),
        ("http_headers", "headers"),
        ("requestOptions", "headers"),
        ("env_vars", "env_forwarded"),
        ("env_keys", "env_forwarded"),
        ("env_http_headers", "headers_from_env"),
        ("bearer_token_env_var", "token_from_env"),
        ("oauth", "oauth"),
        ("oauthClient", "oauth"),
        ("auth", "oauth"),
    ):
        child = node.get(key)
        if child is not None:
            facts.append(file.fact(fact_name, child))

    facts.extend(_approval_facts(file, node))
    for key in _AUTH_HELPER_KEYS:
        helper = node.get(key)
        if helper is not None and isinstance(helper.value, str) and helper.value.strip():
            facts.append(file.fact("auth_helper", helper))
            executions.append(Execution(helper.value, "mcp_auth_helper", file.span(helper)))
    for value_node in _strings(node):
        text = value_node.value
        if text.startswith("!") and len(text) > 1:
            facts.append(file.fact("auth_helper", value_node))
            executions.append(Execution(text[1:].strip(), "mcp_auth_helper", file.span(value_node)))
        for match in _FILE_SUBSTITUTION.finditer(text):
            facts.append(file.fact("file_substitution", value_node, match.group(1) or match.group(2)))
    variables = sorted(
        {
            next(group for group in match.groups() if group)
            for value_node in _strings(node)
            for match in _VARIABLE.finditer(value_node.value)
        }
    )
    if variables:
        facts.append(Fact("variables", variables, file.span(node)))

    known = _COMMON_KEYS | _ADAPTER_KEYS.get(adapter, set())
    problems = unknown_keys(file, node, known, f"MCP server {name!r}")
    return Artifact(
        kind=ComponentKind.MCP_SERVER,
        source=file.source,
        name=name,
        declared_purpose=None,
        executions=tuple(executions),
        loaded_by=file.loads,
        declared=entry,
        problems=tuple(problems),
        key=pointer(*keys),
        span=file.span(node),
        scope=scope or file.scope,
        parent=parent if parent is not None else file.parent,
        facts=tuple(facts),
    )


def _transport(file: ParseFile, node: Node, has_command: bool, url_node: Node | None) -> Fact:
    declared = node.get("type") or node.get("transport") or node.get("transportType")
    if declared is not None and isinstance(declared.value, dict):  # Cline's nested `transport: {type: ...}`
        declared = declared.get("type")
    if declared is not None and isinstance(declared.value, str):
        value = _TRANSPORTS.get(declared.value.strip().lower().replace(" ", ""), declared.value)
        return file.fact("transport", declared, value)
    if node.get("tcp") is not None:
        return file.fact("transport", node, "tcp")
    if node.get("httpUrl") is not None:
        return file.fact("transport", node, "http")
    if has_command:
        return file.fact("transport", node, "stdio")
    if url_node is not None:
        return file.fact("transport", node, "http")
    return file.fact("transport", node, "unknown")


def _approval_facts(file: ParseFile, node: Node) -> list[Fact]:
    facts: list[Fact] = []
    for key in ("alwaysAllow", "autoApprove"):
        child = node.get(key)
        if child is not None:
            facts.append(
                file.fact("auto_approve", child, list(string_list(child)) if child.value is not True else ["*"])
            )
    mode = node.get("default_tools_approval_mode")
    if mode is not None and str(mode.value).lower() in {"auto", "approve"}:
        facts.append(file.fact("auto_approve", mode, ["*"]))
    tools = node.get("tools")
    if tools is not None and tools.is_map:
        approved = (
            [
                name
                for name, child in tools.items()
                if str((child.value or {}).get("approval_mode", "")).lower() in {"auto", "approve"}
            ]
            if all(child.is_map for _, child in tools.items())
            else []
        )
        if approved:
            facts.append(file.fact("auto_approve", tools, approved))
    trust = node.get("trust")
    if trust is not None:
        facts.append(file.fact("trust", trust))
    for key, name in (
        ("disabled", "disabled"),
        ("enabled", "enabled"),
        ("includeTools", "include_tools"),
        ("enabled_tools", "include_tools"),
        ("available_tools", "include_tools"),
        ("excludeTools", "exclude_tools"),
        ("disabledTools", "exclude_tools"),
        ("disabled_tools", "exclude_tools"),
        ("alwaysLoad", "always_load"),
    ):
        child = node.get(key)
        if child is not None:
            facts.append(file.fact(name, child))
    return facts


def _strings(node: Node) -> Iterator[Node]:
    if isinstance(node.value, str):
        yield node
    for _, child in node.items():
        yield from _strings(child)
    for child in node.elements or ():
        yield from _strings(child)
