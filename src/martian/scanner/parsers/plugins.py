"""Plugin, marketplace and extension manifests in one plugin model (MartianSecurity/martian-notes#410).

Manifests read:

- the Claude Code plugin manifest ``.claude-plugin/plugin.json`` and the client manifests built on it
  (``.cursor-plugin``, ``.codex-plugin``, ``.devin-plugin``, ``.github/plugin`` and others), adapter
  ``claude_plugin``;
- the vendor-neutral Agent Plugins 1.0.0 root ``plugin.json`` (with its ``$schema``), ``agent_plugins``;
- the MCPB bundle manifest ``manifest.json`` (formerly DXT), ``mcpb``;
- the Gemini CLI extension manifest ``gemini-extension.json`` (and Qwen Code's copy), ``gemini_extension``;
- a Kiro Power's ``POWER.md``, ``kiro_power``;
- the Claude Code marketplace ``.claude-plugin/marketplace.json`` (and the Codex, Cursor and Copilot
  copies of that format), and a settings file's ``extraKnownMarketplaces`` and ``enabledPlugins``.

Every manifest becomes one ``plugin`` artifact (a marketplace one ``marketplace`` artifact, with one
``plugin`` child per entry). Facts: ``manifest_format``, ``version``, ``components`` (the component
paths the manifest declares), ``default_enabled``, ``user_config``, ``dependencies``, ``source`` and
``pin``. Servers and hooks written inline in a manifest are child artifacts; components in their own
files (``skills/``, ``hooks/hooks.json``, ``.mcp.json``) are found by discovery and given the plugin
as their parent.

Each source is recorded with its ref, commit and archive hash, or their absence, and as a reference
with its pin state: a full commit id or an archive digest is pinned; a branch, a tag or no ref at
all is not, because what it installs changes when the source does.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Any
from urllib.parse import urlsplit

from martian.scanner.artifacts import (
    Artifact,
    ComponentKind,
    Execution,
    Fact,
    ParseProblem,
    PinState,
    Reference,
    ReferenceKind,
    ReferenceRole,
    Text,
)
from martian.scanner.parsers.common import ParseFile, frontmatter, pointer, unknown_keys
from martian.scanner.parsers.hooks import event_map
from martian.scanner.parsers.mcp import server_artifact
from martian.scanner.parsers.tree import Node
from martian.scanner.references.specs import github_repository, is_commit, npm_pin, parse_npm_spec

_SHA256 = re.compile(r"^(?:sha256[:-])?[0-9a-fA-F]{64}$")
_CLAUDE_PLUGIN_KEYS = {
    "name",
    "version",
    "description",
    "displayName",
    "author",
    "license",
    "keywords",
    "metadata",
    "homepage",
    "repository",
    "documentationUrl",
    "supportUrl",
    "privacyPolicyUrl",
    "termsOfServiceUrl",
    "icon",
    "defaultEnabled",
    "dependencies",
    "userConfig",
    "skills",
    "commands",
    "agents",
    "outputStyles",
    "workflows",
    "hooks",
    "mcpServers",
    "lspServers",
    "experimental",
    "channels",
    "types",
    "$schema",
    "category",
    "tags",
    "strict",
    "source",
    "interface",
    "apps",
}
_AGENT_PLUGINS_KEYS = {
    "$schema",
    "name",
    "version",
    "description",
    "license",
    "keywords",
    "author",
    "homepage",
    "repository",
    "extensions",
}
_MCPB_KEYS = {
    "manifest_version",
    "dxt_version",
    "name",
    "display_name",
    "version",
    "description",
    "long_description",
    "author",
    "server",
    "user_config",
    "tools",
    "prompts",
    "tools_generated",
    "prompts_generated",
    "compatibility",
    "privacy_policies",
    "repository",
    "homepage",
    "documentation",
    "support",
    "icon",
    "icons",
    "screenshots",
    "_meta",
    "localization",
    "license",
    "keywords",
}
_GEMINI_KEYS = {
    "name",
    "version",
    "description",
    "mcpServers",
    "contextFileName",
    "excludeTools",
    "settings",
    "themes",
    "plan",
    "migratedTo",
}
_MARKETPLACE_KEYS = {
    "$schema",
    "name",
    "owner",
    "plugins",
    "metadata",
    "forceRemoveDeletedPlugins",
    "allowCrossMarketplaceDependenciesOn",
    "renames",
    "version",
    "description",
    "interface",
}
_COMPONENT_KEYS = ("skills", "commands", "agents", "outputStyles", "workflows", "hooks", "mcpServers", "lspServers")
FORMAT_NAMES = {
    ".claude-plugin": "claude_code",
    ".cursor-plugin": "cursor",
    ".codex-plugin": "codex",
    ".devin-plugin": "devin",
    ".factory-plugin": "factory",
    ".qoder-plugin": "qoder",
    ".antigravity-plugin": "antigravity",
    ".plugin": "copilot_legacy",
}


def parse_plugin_file(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    """The plugin artifact for one manifest, with its inline servers and hooks as children."""
    if file.adapter == "kiro_power":
        return [_kiro_power(file)], []
    loaded = file.tree()
    if loaded.root is None:
        return [], file.problems_of(loaded, "the plugin manifest does not load")
    problems = file.problems_of(loaded, "the plugin manifest")
    root = loaded.root
    if not root.is_map:
        return [], [
            ParseProblem("manifest_not_mapping", "the plugin manifest is not an object", file.path, file.source.whole())
        ]
    if file.adapter == "mcpb":
        return _mcpb(file, root), problems
    if file.adapter == "gemini_extension" or posixpath.basename(file.path) in {
        "gemini-extension.json",
        "qwen-extension.json",
    }:
        return _gemini_extension(file, root), problems
    if file.adapter == "agent_plugins":
        return _agent_plugins(file, root), problems
    if file.adapter == "generic":
        return [_plugin(file, root, "generic", root.value, set(root.value))], problems
    return _claude_plugin(file, root, None, ()), problems


def parse_marketplace_file(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    """A marketplace and one ``plugin`` child per entry, each with its source and pin state."""
    loaded = file.tree()
    if loaded.root is None:
        return [], file.problems_of(loaded, "the marketplace does not load")
    problems = file.problems_of(loaded, "the marketplace")
    root = loaded.root
    if file.adapter == "settings_marketplaces":
        return list(settings_marketplaces(file, root)), problems
    if not root.is_map:
        return [], problems
    facts: list[Fact] = [Fact("manifest_format", "claude_code_marketplace", file.source.whole())]
    owner = root.get("owner")
    if owner is not None:
        facts.append(file.fact("owner", owner))
    for key in ("allowCrossMarketplaceDependenciesOn", "forceRemoveDeletedPlugins", "renames"):
        node = root.get(key)
        if node is not None:
            facts.append(file.fact(_snake(key), node))
    name = root.get("name")
    marketplace = Artifact(
        kind=ComponentKind.MARKETPLACE,
        source=file.source,
        name=name.text() if name is not None else None,
        declared_purpose=_purpose(file, root),
        loaded_by=file.loads,
        declared=root.value,
        problems=tuple(unknown_keys(file, root, _MARKETPLACE_KEYS, "the marketplace")),
        span=file.source.whole(),
        scope=file.scope,
        parent=file.parent,
        facts=tuple(facts),
    )
    artifacts = [marketplace]
    base = marketplace_root(file.path)
    plugin_root = root.at("metadata", "pluginRoot")
    if plugin_root is not None and isinstance(plugin_root.value, str):
        base = _join(base, plugin_root.value)
    entries = root.get("plugins")
    for index, entry in enumerate(entries.elements or () if entries is not None else ()):
        if entry.is_map:
            artifacts.extend(_claude_plugin(file, entry, marketplace.id, ("plugins", index), base=base))
    return artifacts, problems


def marketplace_root(path: str) -> str:
    """The folder a marketplace's relative plugin sources are resolved from: the repository root
    above ``.claude-plugin/`` (or ``.cursor-plugin/``, ``.agents/plugins/``, ``.github/plugin/``)."""
    folder = posixpath.dirname(path)
    for suffix in ("/.claude-plugin", "/.cursor-plugin", "/.agents/plugins", "/.github/plugin", "/.plugin"):
        trimmed = ("/" + folder).removesuffix(suffix)
        if trimmed != "/" + folder:
            return trimmed.lstrip("/")
    return folder


def relative_plugin_roots(artifacts: list[Artifact]) -> list[str]:
    """The plugin folders named by relative sources in the marketplaces parsed so far."""
    roots = []
    for artifact in artifacts:
        source = artifact.fact("source")
        if artifact.kind is ComponentKind.PLUGIN and source is not None and isinstance(source.value, dict):
            local = source.value.get("local_path")
            if isinstance(local, str) and not local.startswith(("../", "/")) and local != "..":
                roots.append(local)
    return roots


def settings_marketplaces(file: ParseFile, root: Node) -> Iterator[Artifact]:
    """``extraKnownMarketplaces`` and ``enabledPlugins`` in a Claude Code or Copilot settings file."""
    if not root.is_map:
        return
    by_name: dict[str, str] = {}
    known = root.get("extraKnownMarketplaces")
    for name, entry in known.items() if known is not None else ():
        if not entry.is_map:
            continue
        source = entry.get("source")
        facts: list[Fact] = []
        references: list[Reference] = []
        if source is not None and source.is_map:
            fact, reference, _ = source_record(file, source, via="marketplace_source")
            facts.append(fact)
            if reference is not None:
                references.append(reference)
        auto_update = entry.get("autoUpdate")
        if auto_update is not None:
            facts.append(file.fact("auto_update", auto_update))
        artifact = Artifact(
            kind=ComponentKind.MARKETPLACE,
            source=file.source,
            name=name,
            references=tuple(references),
            loaded_by=file.loads,
            declared=entry.value,
            key=pointer("extraKnownMarketplaces", name),
            span=file.span(entry),
            scope=file.scope,
            parent=file.parent,
            facts=tuple(facts),
        )
        by_name[name] = artifact.id
        yield artifact
    enabled = root.get("enabledPlugins")
    for plugin_id, flag in enabled.items() if enabled is not None else ():
        marketplace = plugin_id.split("@", 1)[1] if "@" in plugin_id else None
        reference = Reference(
            kind=ReferenceKind.ADD_ON,
            role=ReferenceRole.DEPENDENCY,
            value=plugin_id,
            target=f"plugin:{plugin_id}",
            span=file.span(flag),
            via="enabled_plugin",
            name=plugin_id,
        )
        yield Artifact(
            kind=ComponentKind.PLUGIN,
            source=file.source,
            name=plugin_id,
            references=(reference,),
            loaded_by=file.loads,
            declared={"enabled": flag.value},
            key=pointer("enabledPlugins", plugin_id),
            span=file.span(flag),
            scope=file.scope,
            parent=by_name.get(marketplace or "", file.parent),
            facts=(file.fact("enabled", flag), Fact("marketplace", marketplace, file.span(flag))),
        )


def source_record(
    file: ParseFile, node: Node, *, via: str, base: str = ""
) -> tuple[Fact, Reference | None, Execution | None]:
    """A plugin or marketplace source: the fact recording its ref, commit and hash (or their absence),
    the reference a resolver can follow, and the command a ``command`` source runs."""
    span = file.span(node)
    if isinstance(node.value, str):  # a relative path inside the marketplace repository
        local = _join(base, node.value)
        path_record = {"type": "path", "path": node.value, "local_path": local, "pin": "in_repository"}
        path_reference = Reference(ReferenceKind.LOCAL_PATH, ReferenceRole.DEPENDENCY, node.value, local, span, via)
        return Fact("source", path_record, span), path_reference, None
    value: dict[str, Any] = node.value if isinstance(node.value, dict) else {}
    kind = str(
        value.get("source")
        or value.get("type")
        or ("github" if "repo" in value else "url" if "url" in value else "unknown")
    )
    ref = value.get("ref")
    sha = value.get("sha")
    record: dict[str, Any] = {"type": kind}
    for key in ("repo", "url", "path", "package", "version", "registry", "ref", "sha", "sha256", "command", "name"):
        if key in value:
            record[key] = value[key]
    reference: Reference | None = None
    execution: Execution | None = None
    pin = PinState.UNPINNED
    if kind in {"github", "git", "url", "git-subdir"}:
        location = str(value.get("repo") or value.get("url") or "")
        chosen_ref = str(sha) if isinstance(sha, str) and sha else (str(ref) if isinstance(ref, str) and ref else None)
        pin = PinState.PINNED if is_commit(chosen_ref) else PinState.UNPINNED
        spec = github_repository(location if "://" in location or kind != "github" else f"github:{location}")
        ecosystem: str | None
        name: str | None
        if spec is not None:
            target, ecosystem, name = spec.target, "github", f"{spec.owner}/{spec.repo}"
        else:
            parts = urlsplit(location)
            target = (
                f"{(parts.hostname or '').lower()}{parts.path.removesuffix('.git')}" if parts.hostname else location
            )
            ecosystem, name = (parts.hostname or None), parts.path.strip("/").removesuffix(".git") or None
        if location:
            reference = Reference(
                ReferenceKind.GIT_REPOSITORY,
                ReferenceRole.DEPENDENCY,
                location,
                target,
                span,
                via,
                ecosystem=ecosystem,
                name=name,
                version=chosen_ref,
                pin=pin,
            )
        if location.startswith(("http://", "file://")):
            record["insecure_transport"] = location.split(":", 1)[0]
    elif kind == "npm":
        package = str(value.get("package") or "")
        version = value.get("version")
        package_spec = parse_npm_spec(f"{package}@{version}" if version else package)
        pin = npm_pin(str(version) if version is not None else None)
        if package_spec is not None:
            reference = Reference(
                ReferenceKind.PACKAGE,
                ReferenceRole.DEPENDENCY,
                package,
                package_spec.target,
                span,
                via,
                ecosystem="npm",
                name=package_spec.name,
                version=package_spec.version,
                pin=package_spec.pin,
            )
    elif kind in {"archive", "mcpb"}:
        url = str(value.get("url") or "")
        digest = value.get("sha256")
        pin = PinState.PINNED if isinstance(digest, str) and _SHA256.match(digest) else PinState.UNPINNED
        if url:
            reference = Reference(ReferenceKind.URL, ReferenceRole.DEPENDENCY, url, url, span, via, pin=pin)
    elif kind == "command":
        command = value.get("command")
        if isinstance(command, str) and command.strip():
            execution = Execution(command, "plugin_source_command", span)
            reference = Reference(
                ReferenceKind.COMMAND, ReferenceRole.EXECUTED_CODE, command, " ".join(command.split()), span, via
            )
        pin = PinState.UNPINNED
    elif kind in {"file", "directory"}:
        path = str(value.get("path") or "")
        record["pin"] = "local"
        if path:
            reference = Reference(ReferenceKind.LOCAL_PATH, ReferenceRole.DEPENDENCY, path, path, span, via)
        return Fact("source", record, span), reference, None
    elif kind == "settings":
        record["pin"] = "inline"
        return Fact("source", record, span), None, None
    record["pin"] = pin.value
    return Fact("source", record, span), reference, execution


def _claude_plugin(
    file: ParseFile, root: Node, parent: str | None, keys: tuple[str | int, ...], *, base: str = ""
) -> list[Artifact]:
    """A Claude Code style plugin: a manifest, or a marketplace entry (``keys`` non-empty)."""
    folder = posixpath.basename(posixpath.dirname(file.path))
    manifest_format = (
        "marketplace_entry"
        if keys
        else FORMAT_NAMES.get(
            folder, "github_plugin" if file.path.endswith(".github/plugin/plugin.json") else "claude_code"
        )
    )
    facts: list[Fact] = [Fact("manifest_format", manifest_format, file.span(root) if keys else file.source.whole())]
    references: list[Reference] = []
    executions: list[Execution] = []
    for key, name in (
        ("version", "version"),
        ("defaultEnabled", "default_enabled"),
        ("dependencies", "dependencies"),
        ("strict", "strict"),
        ("repository", "repository"),
        ("channels", "channels"),
    ):
        node = root.get(key)
        if node is not None:
            facts.append(file.fact(name, node))
    components = {key: node.value for key in _COMPONENT_KEYS if (node := root.get(key)) is not None}
    if components:
        facts.append(Fact("components", components, file.span(root)))
    user_config = root.get("userConfig")
    if user_config is not None:
        facts.append(_user_config(file, user_config))
    source = root.get("source")
    if source is not None:
        fact, reference, execution = source_record(file, source, via="plugin_source", base=base)
        facts.append(fact)
        if reference is not None:
            references.append(reference)
        if execution is not None:
            executions.append(execution)
    helper = root.get("headersHelper")
    if helper is not None and isinstance(helper.value, str):
        facts.append(file.fact("auth_helper", helper))
        executions.append(Execution(helper.value, "plugin_headers_helper", file.span(helper)))
    monitors = root.at("experimental", "monitors")
    for monitor in monitors.elements or () if monitors is not None else ():
        command = monitor.get("command") if monitor.is_map else None
        if command is not None and isinstance(command.value, str):
            facts.append(file.fact("monitor", command))
            executions.append(Execution(command.value, "plugin_monitor", file.span(command)))
    name_node = root.get("name")
    known = _CLAUDE_PLUGIN_KEYS | ({"headers", "headersHelper"} if keys else set())
    plugin = Artifact(
        kind=ComponentKind.PLUGIN,
        source=file.source,
        name=name_node.text() if name_node is not None else None,
        declared_purpose=_purpose(file, root),
        executions=tuple(executions),
        references=tuple(references),
        loaded_by=file.loads,
        declared=root.value,
        problems=tuple(unknown_keys(file, root, known, "the plugin manifest" if not keys else "the marketplace entry")),
        key=pointer(*keys) if keys else None,
        span=file.span(root) if keys else file.source.whole(),
        scope=file.scope,
        parent=parent if parent is not None else file.parent,
        facts=tuple(facts),
    )
    return [plugin, *_inline_children(file, root, plugin.id, keys)]


def _inline_children(file: ParseFile, root: Node, parent: str, keys: tuple[str | int, ...]) -> list[Artifact]:
    children: list[Artifact] = []
    servers = root.get("mcpServers")
    for group, path in _inline_maps(servers, (*keys, "mcpServers")):
        for name, entry in group.items():
            if entry.is_map:
                children.append(server_artifact(file, name, entry, (*path, name), parent=parent))
    hooks = root.get("hooks")
    for group, path in _inline_maps(hooks, (*keys, "hooks")):
        inner = group.get("hooks")
        if inner is not None and inner.is_map:
            children.extend(event_map(file, inner, (*path, "hooks"), parent=parent))
        else:
            children.extend(event_map(file, group, path, parent=parent))
    return children


def _inline_maps(node: Node | None, path: tuple[str | int, ...]) -> Iterator[tuple[Node, tuple[str | int, ...]]]:
    """Inline objects in a component field that may also be a path or an array of both."""
    if node is None:
        return
    if node.is_map:
        yield node, path
    for index, item in enumerate(node.elements or ()):
        if item.is_map:
            yield item, (*path, index)


def _agent_plugins(file: ParseFile, root: Node) -> list[Artifact]:
    facts: list[Fact] = [Fact("manifest_format", "agent_plugins_1.0", file.source.whole())]
    for key in ("$schema", "version", "repository", "extensions"):
        node = root.get(key)
        if node is not None:
            facts.append(file.fact(key.lstrip("$"), node))
    return [_plugin(file, root, "agent_plugins", root.value, _AGENT_PLUGINS_KEYS, facts)]


def _plugin(
    file: ParseFile, root: Node, what: str, declared: dict[str, Any], known: set[str], facts: list[Fact] | None = None
) -> Artifact:
    name = root.get("name")
    return Artifact(
        kind=ComponentKind.PLUGIN,
        source=file.source,
        name=name.text() if name is not None else None,
        declared_purpose=_purpose(file, root),
        loaded_by=file.loads,
        declared=declared,
        problems=tuple(unknown_keys(file, root, known, f"the {what.replace('_', ' ')} manifest")),
        span=file.source.whole(),
        scope=file.scope,
        parent=file.parent,
        facts=tuple(facts or [Fact("manifest_format", what, file.source.whole())]),
    )


def _mcpb(file: ParseFile, root: Node) -> list[Artifact]:
    facts: list[Fact] = [Fact("manifest_format", "mcpb", file.source.whole())]
    for key, name in (
        ("manifest_version", "manifest_version"),
        ("dxt_version", "manifest_version"),
        ("version", "version"),
        ("tools_generated", "tools_generated"),
        ("prompts_generated", "prompts_generated"),
        ("repository", "repository"),
        ("privacy_policies", "privacy_policies"),
    ):
        node = root.get(key)
        if node is not None:
            facts.append(file.fact(name, node))
    server = root.get("server")
    for key, name in (("type", "server_type"), ("entry_point", "entry_point")):
        node = server.get(key) if server is not None else None
        if node is not None:
            facts.append(file.fact(name, node))
    user_config = root.get("user_config")
    if user_config is not None:
        facts.append(_user_config(file, user_config))
    declared_tools = root.get("tools")
    if declared_tools is not None:
        facts.append(
            file.fact(
                "declared_tools",
                declared_tools,
                [str((item or {}).get("name")) for item in declared_tools.value or [] if isinstance(item, dict)],
            )
        )
    plugin = _plugin(file, root, "mcpb", root.value, _MCPB_KEYS, facts)
    children = []
    config = server.get("mcp_config") if server is not None else None
    if config is not None and config.is_map:
        children.append(
            server_artifact(file, plugin.name or "server", config, ("server", "mcp_config"), "mcpb", parent=plugin.id)
        )
    return [plugin, *children]


def _gemini_extension(file: ParseFile, root: Node) -> list[Artifact]:
    facts: list[Fact] = [Fact("manifest_format", "gemini_extension", file.source.whole())]
    references: list[Reference] = []
    for key, name in (
        ("version", "version"),
        ("contextFileName", "context_files"),
        ("excludeTools", "exclude_tools"),
        ("settings", "settings"),
    ):
        node = root.get(key)
        if node is not None:
            facts.append(file.fact(name, node))
    migrated = root.get("migratedTo")
    if migrated is not None and isinstance(migrated.value, str):
        facts.append(file.fact("migrated_to", migrated))
        spec = github_repository(migrated.value)
        if spec is not None:
            references.append(
                Reference(
                    ReferenceKind.GIT_REPOSITORY,
                    ReferenceRole.DEPENDENCY,
                    migrated.value,
                    spec.target,
                    file.span(migrated),
                    "extension_migrated_to",
                    ecosystem="github",
                    name=f"{spec.owner}/{spec.repo}",
                    version=spec.ref,
                    pin=spec.pin,
                )
            )
    plugin = _plugin(file, root, "gemini_extension", root.value, _GEMINI_KEYS, facts)
    plugin = replace(plugin, references=tuple(references))
    children = []
    servers = root.get("mcpServers")
    for name, entry in servers.items() if servers is not None else ():
        if entry.is_map:
            children.append(server_artifact(file, name, entry, ("mcpServers", name), parent=plugin.id))
    return [plugin, *children]


def _kiro_power(file: ParseFile) -> Artifact:
    split = frontmatter(file)
    root = split.root
    name = root.get("name") if root is not None else None
    description = root.get("description") if root is not None else None
    return Artifact(
        kind=ComponentKind.PLUGIN,
        source=file.source,
        name=name.text() if name is not None else posixpath.basename(posixpath.dirname(file.path)) or None,
        declared_purpose=Text(description.value, file.span(description))
        if description is not None and isinstance(description.value, str)
        else None,
        instructions=Text(split.body, file.source.span(split.body_offset, len(file.source.data))),
        loaded_by=file.loads,
        declared=root.value if root is not None else {},
        problems=split.problems,
        span=file.source.whole(),
        scope=file.scope,
        parent=file.parent,
        facts=(Fact("manifest_format", "kiro_power", file.source.whole()),),
    )


def _user_config(file: ParseFile, node: Node) -> Fact:
    """The values a plugin asks for at install, and which of them are marked sensitive."""
    keys = sorted(node.value) if isinstance(node.value, dict) else []
    sensitive = sorted(
        key for key, item in (node.value or {}).items() if isinstance(item, dict) and item.get("sensitive")
    )
    return file.fact("user_config", node, {"keys": keys, "sensitive": sensitive})


def _purpose(file: ParseFile, root: Node) -> Text | None:
    description = root.get("description")
    if description is not None and isinstance(description.value, str):
        return Text(description.value, file.span(description))
    return None


def _join(base: str, relative: str) -> str:
    joined = posixpath.normpath(posixpath.join(base or ".", relative))
    return "" if joined == "." else joined


def _snake(key: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower()
