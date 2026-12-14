"""Find every agent file in a scanned folder and name the clients that load it
(MartianSecurity/martian-notes#416).

The client path map (``data/clients.toml``) lists, per client, the files it loads from a repository
or a plugin: the parser family, the path, the approval the client asks for, whether the path is a
legacy one, and the row of the format inventory it comes from. Discovery matches every file the
inventory read against it. One file is usually loaded by several clients (``.claude/settings.json``
hooks run in Claude Code, Cursor, Devin Desktop, Copilot and Continue), so every match is kept.

- A pattern matches at any depth, because each package of a monorepo is a project root to the
  client started there; a pattern that starts with ``/`` is anchored at the scanned root.
- Within one family, when a file matches patterns read by different adapters, the most specific
  pattern (most literal folder names) decides the adapter, and only its entries attribute the file.
- A plugin root is a folder holding a plugin manifest. A file under it at a component path of that
  plugin format is attributed to the clients that load the manifest, with scope ``plugin``.
- A file inside an installed package (``node_modules``, ``site-packages``, a virtual environment)
  is found and labelled with its package; a skill there is listed, and no client is said to load it
  because no client reads skills from those folders by itself.
"""

from __future__ import annotations

import functools
import posixpath
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from martian.scanner.artifacts import AgentFile, Approval, ClientLoad, Headless, Scope
from martian.scanner.parsers.tree import load_json

FAMILIES = frozenset(
    {"skill", "mcp", "rules", "hooks", "settings", "plugin", "marketplace", "agent", "command", "config_code"}
)
_STATUSES = frozenset({"current", "renamed", "retired", "read_only"})
DEFAULT_ADAPTER = {
    "mcp": "mcp_servers",
    "hooks": "event_map",
    "settings": "generic",
    "plugin": "claude_plugin",
    "marketplace": "claude_marketplace",
    "agent": "markdown",
    "command": "markdown",
    "rules": "markdown",
    "skill": "skill",
    "config_code": "code",
}
_PACKAGE_FOLDERS = ("node_modules", "site-packages", "dist-packages")
_VENV_MARKERS = (".venv", "venv", ".tox")


class ClientMapError(ValueError):
    """The client path map does not have the shape this module expects."""


@dataclass(frozen=True)
class Client:
    client_id: str
    name: str
    status: str
    headless: Headless


@dataclass(frozen=True)
class Entry:
    """One file a client loads: a family, a path pattern and how the client treats it."""

    client: Client
    family: str
    pattern: str
    approval: Approval
    adapter: str
    scope: Scope = Scope.PROJECT
    legacy: bool = False
    default_off: bool = False
    row: int | None = None

    @property
    def specificity(self) -> int:
        return sum(1 for part in self.pattern.strip("/").split("/") if "*" not in part)

    def load(self, scope: Scope | None = None, approval: Approval | None = None) -> ClientLoad:
        return ClientLoad(
            client=self.client.client_id,
            pattern=self.pattern,
            scope=scope or self.scope,
            approval=approval or self.approval,
            headless=self.client.headless,
            legacy=self.legacy,
            by_default=not self.default_off,
            source=f"format inventory row {self.row}" if self.row else "format inventory sections 2 and 5",
        )


@dataclass(frozen=True)
class Component:
    family: str
    pattern: str
    adapter: str


@dataclass(frozen=True)
class PluginFormat:
    format_id: str
    manifests: tuple[str, ...]
    components: tuple[Component, ...]


@dataclass(frozen=True)
class ClientMap:
    clients: Mapping[str, Client]
    entries: tuple[Entry, ...]
    plugin_formats: Mapping[str, PluginFormat]


@functools.cache
def client_map() -> ClientMap:
    """The shipped client path map."""
    text = resources.files("martian.scanner.parsers").joinpath("data/clients.toml").read_text("utf-8")
    return read_client_map(tomllib.loads(text))


def read_client_map(raw: Mapping[str, Any]) -> ClientMap:
    clients: dict[str, Client] = {}
    entries: list[Entry] = []
    for client_id, body in dict(raw.get("clients", {})).items():
        status = body.get("status")
        if status not in _STATUSES:
            raise ClientMapError(f"client {client_id}: status {status!r} is not one of {sorted(_STATUSES)}")
        client = Client(client_id, str(body["name"]), status, Headless(body["headless"]))
        clients[client_id] = client
        default_approval = Approval(body.get("approval", "unknown"))
        for item in body.get("files", []):
            family = item["family"]
            if family not in FAMILIES:
                raise ClientMapError(f"client {client_id}: family {family!r} is not known")
            pattern = str(item["path"])
            _compile(pattern)
            entries.append(
                Entry(
                    client=client,
                    family=family,
                    pattern=pattern,
                    approval=Approval(item.get("approval", default_approval)),
                    adapter=str(item.get("adapter", DEFAULT_ADAPTER[family])),
                    scope=Scope(item.get("scope", "project")),
                    legacy=bool(item.get("legacy", False)),
                    default_off=bool(item.get("default_off", False)),
                    row=item.get("row"),
                )
            )
    formats: dict[str, PluginFormat] = {}
    for format_id, body in dict(raw.get("plugin_formats", {})).items():
        components = tuple(
            Component(item["family"], item["path"], item.get("adapter", DEFAULT_ADAPTER[item["family"]]))
            for item in body.get("components", [])
        )
        formats[format_id] = PluginFormat(format_id, tuple(body["manifests"]), components)
    return ClientMap(clients, tuple(entries), formats)


@functools.cache
def _compile(pattern: str) -> re.Pattern[str]:
    """``*`` matches within one folder name, ``**`` any number of folders; unanchored patterns match at any depth."""
    anchored = pattern.startswith("/")
    parts = pattern.strip("/").split("/")
    regex = ""
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        if part == "**":
            regex += "(?:[^/]+/)*" if not last else "(?:[^/]+/)*[^/]+"
            continue
        regex += "".join("[^/]*" if char == "*" else re.escape(char) for char in part)
        if not last:
            regex += "/"
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(f"^{prefix}{regex}$")


def matches(pattern: str, path: str) -> bool:
    return _compile(pattern).match(path) is not None


def package_of(path: str) -> str | None:
    """The installed package a path lies in, as ``npm:<name>`` or ``pypi:<name>``; ``None`` outside one."""
    parts = path.split("/")
    for index, part in enumerate(parts[:-1]):
        if part == "node_modules" and index + 1 < len(parts) - 1:
            name = parts[index + 1]
            if name.startswith("@") and index + 2 < len(parts) - 1:
                name = f"{name}/{parts[index + 2]}"
            return f"npm:{name}"
        if part in {"site-packages", "dist-packages"} and index + 1 < len(parts) - 1:
            return f"pypi:{re.split(r'[-.]', parts[index + 1], maxsplit=1)[0] or parts[index + 1]}"
    if parts and parts[0] in _VENV_MARKERS:
        return "pypi:(virtual environment)"
    return None


@dataclass
class _Plugin:
    root: str
    manifest: str
    format: PluginFormat
    loads: list[ClientLoad] = field(default_factory=list)


def is_manifest(format_id: str, data: bytes | None) -> bool:
    """Whether a file named like a manifest of ``format_id`` has that format's marker.

    A root ``plugin.json`` is an Agent Plugins manifest only with the Agent Plugins ``$schema``, and
    a ``manifest.json`` is an MCPB manifest only with ``manifest_version`` (or ``dxt_version``) and
    ``server``; any other file of that name is not an agent file.
    """
    if format_id not in {"agent_plugins", "mcpb"}:
        return True
    if data is None:
        return False
    loaded = load_json(data)
    if loaded.root is None or not loaded.root.is_map:
        return False
    value = loaded.root.value
    if format_id == "agent_plugins":
        return "agent-plugins.org" in str(value.get("$schema", ""))
    return ("manifest_version" in value or "dxt_version" in value) and isinstance(value.get("server"), dict)


def discover(
    paths: Iterable[str],
    *,
    contents: Mapping[str, bytes] | None = None,
    extra_plugin_roots: Sequence[str] = (),
) -> tuple[AgentFile, ...]:
    """Every agent file among ``paths``, each with the clients that load it.

    ``contents`` holds the bytes of the files whose format is decided by a marker in the content
    (:func:`is_manifest`). ``extra_plugin_roots`` are plugin folders known from elsewhere (a
    marketplace's relative plugin sources); they use the Claude Code plugin layout.
    """
    contents = contents or {}
    the_map = client_map()
    ordered = sorted(set(paths))
    found: dict[tuple[str, str], AgentFile] = {}

    plugins: dict[str, _Plugin] = {}
    for path in ordered:
        if package_of(path) is not None and posixpath.basename(path) != "SKILL.md":
            continue
        for plugin_format in the_map.plugin_formats.values():
            for manifest in plugin_format.manifests:
                if (path == manifest or path.endswith("/" + manifest)) and is_manifest(
                    plugin_format.format_id, contents.get(path)
                ):
                    root = path[: -len(manifest)].rstrip("/")
                    known = plugins.get(root)
                    if known is None or len(path) > len(known.manifest):
                        plugins[root] = _Plugin(root, path, plugin_format)
    claude = the_map.plugin_formats.get("claude")
    for root in extra_plugin_roots:
        if root not in plugins and claude is not None:
            plugins[root] = _Plugin(root, "", claude)

    for path in ordered:
        package = package_of(path)
        if package is not None:
            if posixpath.basename(path) == "SKILL.md":
                found[(path, "skill")] = AgentFile(path, "skill", "skill", (), None, package)
            continue
        by_family: dict[str, list[Entry]] = {}
        for entry in the_map.entries:
            if matches(entry.pattern, path):
                by_family.setdefault(entry.family, []).append(entry)
        for family, entries in by_family.items():
            best = max(entries, key=lambda item: item.specificity)
            if family == "plugin" and not is_manifest(best.adapter, contents.get(path)):
                continue
            chosen = [entry for entry in entries if entry.adapter == best.adapter]
            loads = tuple(entry.load() for entry in chosen)
            found[(path, family)] = AgentFile(path, family, best.adapter, loads)

    for plugin in plugins.values():
        candidates = [
            entry
            for entry in the_map.entries
            if entry.family == "plugin" and plugin.manifest and matches(entry.pattern, plugin.manifest)
        ]
        if not plugin.manifest:
            candidates = [entry for entry in the_map.entries if entry.pattern == ".claude-plugin/plugin.json"]
        best_adapter = max(candidates, key=lambda item: item.specificity).adapter if candidates else None
        manifest_loads = tuple(entry.load(Scope.PLUGIN) for entry in candidates if entry.adapter == best_adapter)
        for path in ordered:
            inside = path.startswith(plugin.root + "/") if plugin.root else True
            if not inside or package_of(path) is not None:
                continue
            relative = path[len(plugin.root) + 1 :] if plugin.root else path
            for component in plugin.format.components:
                if not matches("/" + component.pattern, relative):
                    continue
                key = (path, component.family)
                existing = found.get(key)
                loads = tuple(
                    ClientLoad(
                        load.client,
                        f"<plugin>/{component.pattern}",
                        Scope.PLUGIN,
                        load.approval,
                        load.headless,
                        load.legacy,
                        load.by_default,
                        load.source,
                    )
                    for load in manifest_loads
                )
                if existing is None:
                    found[key] = AgentFile(path, component.family, component.adapter, loads, plugin.root)
                else:
                    merged = (*existing.loads, *(load for load in loads if load not in existing.loads))
                    found[key] = AgentFile(path, existing.family, existing.adapter, merged, plugin.root)
    return tuple(sorted(found.values(), key=lambda item: (item.path, item.family)))


def plugin_roots(agent_files: Sequence[AgentFile]) -> dict[str, str]:
    """The plugin root of each file that belongs to one."""
    return {item.path: item.plugin_root for item in agent_files if item.plugin_root is not None}


__all__ = [
    "AgentFile",
    "Client",
    "ClientMap",
    "ClientMapError",
    "Entry",
    "client_map",
    "discover",
    "matches",
    "package_of",
    "read_client_map",
]
