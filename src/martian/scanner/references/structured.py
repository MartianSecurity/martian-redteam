"""References in parsed configuration: MCP server entries, hook commands and install specs.

The values come from ``json.loads``, ``yaml.safe_load`` or ``tomllib`` and are never evaluated. A
launch command is recorded whole as a command reference, and the packages and URLs it names are
read from it with the command reader.
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from typing import Any

from martian.scanner.artifacts import ReferenceKind, ReferenceRole
from martian.scanner.references.commands import command_references
from martian.scanner.references.found import Found, package
from martian.scanner.references.specs import NPM, PYPI, PackageSpec, npm_pin, parse_npm_spec, parse_pypi_requirement
from martian.scanner.references.urls import URL_PATTERN, url_reference

_SERVER_MAPS = ("mcpServers", "servers", "context_servers", "mcp_servers")
_REMOTE_KEYS = ("url", "serverUrl", "httpUrl", "endpoint")


def server_map(value: Any) -> Mapping[str, Any] | None:
    """The map of MCP servers in a parsed configuration file, in the shapes clients use."""
    if not isinstance(value, Mapping):
        return None
    for key in _SERVER_MAPS:
        servers = value.get(key)
        if isinstance(servers, Mapping) and all(isinstance(item, Mapping) for item in servers.values()):
            return servers
    nested = value.get("mcp")
    if isinstance(nested, Mapping):
        return server_map(nested)
    return None


def mcp_servers_in(value: Any, *, via: str = "mcp_server") -> list[Found]:
    """Every launch command and remote endpoint in a parsed configuration's MCP server map."""
    servers = server_map(value)
    return mcp_servers(servers, via=via) if servers is not None else []


def mcp_servers(servers: Mapping[str, Any], *, via: str = "mcp_server") -> list[Found]:
    found: list[Found] = []
    for entry in servers.values():
        if not isinstance(entry, Mapping):
            continue
        command = entry.get("command")
        args = entry.get("args")
        if isinstance(command, str) and command.strip():
            parts = [command, *(str(arg) for arg in args)] if isinstance(args, list) else [command]
            found.extend(launch_command(" ".join(shlex.quote(part) for part in parts), via=via))
        for key in _REMOTE_KEYS:
            url = entry.get(key)
            if isinstance(url, str) and URL_PATTERN.fullmatch(url.strip()):
                found.append(url_reference(url.strip(), ReferenceRole.EXECUTED_CODE, via, 0, len(url)))
    return found


def launch_command(line: str, *, via: str) -> list[Found]:
    """A command a client or hook runs: the command itself, then what it names. Every role is executed code
    except an installed package, which stays a dependency."""
    found = [Found(ReferenceKind.COMMAND, ReferenceRole.EXECUTED_CODE, line, " ".join(line.split()), via, 0, len(line))]
    found.extend(command_references(line, via=via, default_role=ReferenceRole.EXECUTED_CODE))
    return found


def hook_commands(value: Any, *, via: str = "hook") -> list[Found]:
    """Commands in a Claude Code style ``hooks`` map: event, then matchers, then ``{"type": "command"}``."""
    found: list[Found] = []
    if not isinstance(value, Mapping):
        return found
    for matchers in value.values():
        if not isinstance(matchers, list):
            continue
        for matcher in matchers:
            hooks = matcher.get("hooks") if isinstance(matcher, Mapping) else None
            for hook in hooks if isinstance(hooks, list) else []:
                command = hook.get("command") if isinstance(hook, Mapping) else None
                if isinstance(command, str) and command.strip():
                    found.extend(launch_command(command, via=via))
    return found


def install_specs(value: Any, *, via: str = "install_spec") -> list[Found]:
    """``metadata.openclaw.install``: a list of ``{kind, package|formula|module}`` the client installs."""
    found: list[Found] = []
    for item in value if isinstance(value, list) else [value]:
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("kind", "")).lower()
        name = item.get("package") or item.get("formula") or item.get("module") or item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        spec: PackageSpec | None
        if kind in {"uv", "pip", "pipx", "python"}:
            spec = parse_pypi_requirement(name)
        elif kind in {"node", "npm", "pnpm", "yarn", "bun"}:
            spec = parse_npm_spec(name)
        else:
            ecosystem = {"brew": "homebrew", "go": "go", "cargo": "crates.io"}.get(kind, kind or "unknown")
            spec = PackageSpec(ecosystem, name.strip(), None, npm_pin(None))
        if spec is not None:
            found.append(package(spec, ReferenceRole.DEPENDENCY, name, via, 0, len(name)))
    return found


__all__ = [
    "NPM",
    "PYPI",
    "hook_commands",
    "install_specs",
    "launch_command",
    "mcp_servers",
    "mcp_servers_in",
    "server_map",
]
