"""Add-on parsers: one per file family, each producing artifacts with spans (MartianSecurity/martian-notes#406).

``parse_files`` runs them over the files the inventory read:

1. Discovery (``clients``) finds every agent file and names the clients that load it.
2. Marketplaces are read first, so plugin folders they name by relative path are plugin roots too.
3. Each agent file goes to its family's parser: ``skill``, ``mcp``, ``hooks``, ``permissions``
   (settings), ``plugins`` (plugins and marketplaces), ``agents`` (sub-agents and commands),
   ``instructions`` (rules and memory files, with their imports). Configuration that is code is
   listed as a ``config_code`` artifact for the code analysis of MartianSecurity/martian-notes#429.
4. Agent harness code (``martian.scanner.agentcode``): agents, tools, prompts, MCP servers and
   framework versions read from Python and TypeScript source files.
   An onboarded MCP agent's tool list, which the backend puts at ``.martian/mcp-tool-list.json``
   (``tool_list.CAPTURED_TOOL_LIST``), is read by the tool-list parser into the server and one
   artifact per tool, prompt and resource (MartianSecurity/martian-notes#418).
5. Relations are set: a component in a plugin folder has the plugin as its parent, a hook or a
   server written in a settings file has the settings file, and a sub-agent whose permission mode is
   wider than its project's settings carries the fact ``wider_than_settings``.

A file whose format does not load is still an artifact, with the problem and the fact
``parse_failed``: it is reported, never treated as clean.
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from martian.scanner.agentcode import extract_agent_code
from martian.scanner.artifacts import AgentFile, Artifact, ComponentKind, Fact, ParseProblem, SourceFile
from martian.scanner.model import InventoryEntry, SkippedFile
from martian.scanner.parsers import agents, hooks, mcp, permissions, plugins
from martian.scanner.parsers.clients import discover
from martian.scanner.parsers.common import ParseFile
from martian.scanner.parsers.instructions import parse_rules
from martian.scanner.parsers.skill import parse_skill_folders
from martian.scanner.parsers.tool_list import CAPTURED_TOOL_LIST, parse_tool_list

Parser = Callable[[ParseFile], tuple[list[Artifact], list[ParseProblem]]]

_PARSERS: dict[str, Parser] = {
    "mcp": mcp.parse_mcp_file,
    "hooks": hooks.parse_hooks_file,
    "settings": permissions.parse_settings_file,
    "plugin": plugins.parse_plugin_file,
    "marketplace": plugins.parse_marketplace_file,
    "agent": agents.parse_agent_file,
    "command": agents.parse_command_file,
}
_FAILED_KIND = {
    "mcp": ComponentKind.SETTINGS,
    "hooks": ComponentKind.SETTINGS,
    "settings": ComponentKind.SETTINGS,
    "marketplace": ComponentKind.MARKETPLACE,
    "plugin": ComponentKind.PLUGIN,
    "agent": ComponentKind.SUB_AGENT,
    "command": ComponentKind.COMMAND,
}
_ORDER = ("settings", "plugin", "marketplace", "mcp", "hooks", "agent", "command")


def parse_files(
    contents: Mapping[str, bytes],
    entries: Sequence[InventoryEntry],
    skipped: Sequence[SkippedFile],
    link_targets: Mapping[str, str],
) -> tuple[tuple[Artifact, ...], tuple[AgentFile, ...]]:
    """Every artifact in the files read, and every agent file with the clients that load it."""
    paths = [entry.path for entry in entries]
    found = discover(paths, contents=contents)
    marketplaces = [_run(item, contents, None) for item in found if item.family == "marketplace"]
    roots = plugins.relative_plugin_roots([artifact for group in marketplaces for artifact in group])
    if roots:
        found = discover(paths, contents=contents, extra_plugin_roots=roots)

    by_family: dict[str, list[AgentFile]] = {}
    for item in found:
        by_family.setdefault(item.family, []).append(item)

    plugin_ids: dict[str, str] = {}
    artifacts: list[Artifact] = []
    for family in (name for name in _ORDER if name in _PARSERS):
        for item in by_family.get(family, []):
            parent = _parent(plugin_ids, item)
            made = _run(item, contents, parent)
            if family == "plugin" and made:
                plugin_ids.setdefault(_plugin_root_of(item.path), made[0].id)
            if family == "marketplace":
                for artifact in made:
                    local = _local_source(artifact)
                    if artifact.kind is ComponentKind.PLUGIN and local is not None:
                        plugin_ids.setdefault(local, artifact.id)
            artifacts.extend(made)

    not_read = frozenset(item.path for item in skipped)
    rules_files = [
        _file(item, contents, _parent(plugin_ids, item)) for item in by_family.get("rules", []) if item.path in contents
    ]
    rules, _ = parse_rules(rules_files, contents, not_read)
    artifacts.extend(rules)

    for item in by_family.get("config_code", []):
        if item.path in contents:
            artifacts.append(_config_code(_file(item, contents, _parent(plugin_ids, item))))

    skills_by_path = {item.path: item for item in by_family.get("skill", [])}
    manifests = {path: data for path, data in contents.items() if posixpath.basename(path) == "SKILL.md"}
    for artifact in parse_skill_folders(manifests, entries, skipped, link_targets):
        skill_file = skills_by_path.get(artifact.source.path)
        if skill_file is not None:
            parent = _parent(plugin_ids, skill_file)
            artifact = replace(artifact, loaded_by=skill_file.loads, scope=skill_file.scope, parent=parent)
        artifacts.append(artifact)

    entries_by_root = {
        local: artifact.id
        for artifact in artifacts
        if artifact.kind is ComponentKind.PLUGIN and (local := _local_source(artifact)) is not None
    }
    linked = []
    for artifact in artifacts:
        root = _plugin_root_of(artifact.source.path)
        if (
            artifact.kind is ComponentKind.PLUGIN
            and artifact.key is None
            and artifact.parent is None
            and root in entries_by_root
        ):
            artifact = replace(artifact, parent=entries_by_root[root])
        linked.append(artifact)
    # Agent harness code: agents, tools, prompts and MCP servers built in source files (#488).
    linked.extend(extract_agent_code(contents))
    # An onboarded MCP agent's captured tool list, in the bundle the backend made of it (#418).
    if CAPTURED_TOOL_LIST in paths and CAPTURED_TOOL_LIST in contents:
        linked.extend(parse_tool_list(SourceFile(CAPTURED_TOOL_LIST, contents[CAPTURED_TOOL_LIST])))
    return tuple(_unique(_relate(linked))), found


def _local_source(artifact: Artifact) -> str | None:
    """The plugin folder a marketplace entry's relative source names."""
    source = artifact.fact("source")
    if source is None or not isinstance(source.value, dict):
        return None
    local = source.value.get("local_path")
    return local if isinstance(local, str) else None


def _unique(artifacts: list[Artifact]) -> list[Artifact]:
    """One artifact per id. Two families reading one file can each fail on it; the problems merge."""
    kept: dict[str, Artifact] = {}
    for artifact in artifacts:
        known = kept.get(artifact.id)
        if known is None:
            kept[artifact.id] = artifact
            continue
        problems = (*known.problems, *(item for item in artifact.problems if item not in known.problems))
        loads = (*known.loaded_by, *(item for item in artifact.loaded_by if item not in known.loaded_by))
        kept[artifact.id] = replace(known, problems=problems, loaded_by=loads)
    return list(kept.values())


def _parent(plugin_ids: Mapping[str, str], item: AgentFile) -> str | None:
    return plugin_ids.get(item.plugin_root) if item.plugin_root is not None else None


def _file(item: AgentFile, contents: Mapping[str, bytes], parent: str | None) -> ParseFile:
    return ParseFile(SourceFile(item.path, contents[item.path]), item.adapter, item.loads, item.scope, parent)


def _run(item: AgentFile, contents: Mapping[str, bytes], parent: str | None) -> list[Artifact]:
    if item.path not in contents:
        return []
    file = _file(item, contents, parent)
    made, problems = _PARSERS[item.family](file)
    if not made and problems:
        whole = file.source.whole()
        return [
            Artifact(
                kind=_FAILED_KIND[item.family],
                source=file.source,
                name=item.path,
                loaded_by=item.loads,
                problems=tuple(problems),
                span=whole,
                scope=item.scope,
                parent=parent,
                facts=(Fact("parse_failed", item.family, whole),),
            )
        ]
    if problems and made:
        made[0] = replace(made[0], problems=(*problems, *made[0].problems))
    return made


def _config_code(file: ParseFile) -> Artifact:
    whole = file.source.whole()
    language = {
        ".js": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".py": "python",
        ".sh": "shell",
        ".rules": "starlark",
        ".json": "json",
        ".yml": "yaml",
        ".yaml": "yaml",
        ".toml": "toml",
        ".sb": "seatbelt_profile",
    }.get(posixpath.splitext(file.path)[1].lower(), "shell" if file.source.data.startswith(b"#!") else "unknown")
    if posixpath.basename(file.path) in {".crushrc", "crushrc"}:
        language = "shell"
    return Artifact(
        kind=ComponentKind.CONFIG_CODE,
        source=file.source,
        name=file.path,
        loaded_by=file.loads,
        span=whole,
        scope=file.scope,
        parent=file.parent,
        facts=(Fact("language", language, whole), Fact("analysis", "code analysis (martian-notes#429)", whole)),
    )


def _plugin_root_of(manifest: str) -> str:
    for suffix in (
        "/.github/plugin/plugin.json",
        "/plugin.json",
        "/manifest.json",
        "/gemini-extension.json",
        "/qwen-extension.json",
        "/POWER.md",
    ):
        full = "/" + manifest
        if full.endswith(suffix):
            root = full[: -len(suffix)]
            folder = posixpath.basename(root)
            if suffix == "/plugin.json" and folder.startswith(".") and folder.endswith("plugin"):
                root = posixpath.dirname(root)
            return root.strip("/")
    return posixpath.dirname(manifest)


def _relate(artifacts: list[Artifact]) -> list[Artifact]:
    """Parents from the file a component is written in (a settings file, a skill folder's bundled
    ``mcp.json``), and the sub-agents wider than their project's settings."""
    settings_ids = {
        item.source.path: item.id
        for item in artifacts
        if item.kind is ComponentKind.SETTINGS and item.fact("parse_failed") is None
    }
    skill_files = {
        bundled.path: item.id
        for item in artifacts
        if item.kind is ComponentKind.SKILL
        for bundled in item.bundled_files
    }
    related = []
    for artifact in artifacts:
        if artifact.parent is None and artifact.kind is not ComponentKind.SETTINGS:
            owner = settings_ids.get(artifact.source.path) or skill_files.get(artifact.source.path)
            if owner is not None and owner != artifact.id:
                artifact = replace(artifact, parent=owner)
        related.append(artifact)
    sub_agents = [item for item in related if item.kind is ComponentKind.SUB_AGENT]
    settings = [item for item in related if item.kind is ComponentKind.SETTINGS]
    wider = agents.wider_than_settings(sub_agents, settings)
    return [replace(item, facts=(*item.facts, wider[item.id])) if item.id in wider else item for item in related]


__all__ = ["AgentFile", "parse_files"]
