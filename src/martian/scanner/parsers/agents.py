"""Sub-agent, command and workflow parsers (MartianSecurity/martian-notes#411).

**Sub-agents.** Markdown with YAML frontmatter (``.claude/agents``, ``.cursor/agents``,
``.github/agents/*.agent.md``, ``.gemini/agents``, ``.opencode/agents``, ``.factory/droids`` and
others, adapter ``markdown``), JSON agent files (Kiro, Amazon Q: ``json_agent``), Codex agent roles
in TOML (``codex_toml``) and Roo Code's ``.roomodes`` (``roomodes``). Each agent is one
``sub_agent`` artifact with the facts ``tools_allowed``, ``tools_denied``, ``permission_mode`` (the
mode as written and normalised), ``model``, ``initial_prompt``, ``mcp_server_names``, ``skills``,
``sandbox_mode`` and ``resources``. MCP servers and hooks declared inline are child artifacts.

**Commands and workflows.** Markdown prompt files (Claude Code, OpenCode, Cursor, Copilot prompt
files, Devin and Cline workflows), Gemini CLI TOML commands (``gemini_toml``), Kiro workflow files
(``kiro_workflow``) and Goose recipes (``goose_recipe``). A body that runs shell when the command
expands is marked: Claude Code's ``!`cmd` `` lines and fenced ``!`` blocks, OpenCode's ``!`cmd` ``,
and Gemini CLI's ``!{...}`` are executions, and the command carries the fact
``executes_at_expansion``. Files a body inlines (``@path``, Gemini CLI's ``@{path}``) are the fact
``file_includes`` and local-path references.

Which client loads each file is the artifact's ``loaded_by`` (``martian.scanner.parsers.clients``).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterator
from dataclasses import replace

from martian.scanner.artifacts import (
    Artifact,
    Capability,
    CapabilityKind,
    ComponentKind,
    Execution,
    Fact,
    ParseProblem,
    Reference,
    ReferenceKind,
    ReferenceRole,
    Scope,
    Span,
    Text,
)
from martian.scanner.parsers.common import ParseFile, frontmatter, pointer, tool_items
from martian.scanner.parsers.hooks import event_map
from martian.scanner.parsers.mcp import server_artifact
from martian.scanner.parsers.permissions import MODE_RANK
from martian.scanner.parsers.tree import Carrier, Node

_MODES = {
    "default": "ask",
    "acceptEdits": "auto_edit",
    "plan": "plan",
    "auto": "auto",
    "dontAsk": "deny_unless_allowed",
    "bypassPermissions": "bypass",
    "on-request": "ask",
    "untrusted": "ask",
    "on-failure": "auto",
    "never": "bypass",
    "yolo": "bypass",
    "auto_edit": "auto_edit",
}
_TOOL_KEYS = ("tools", "allowed-tools", "allowedTools", "allowed_tools")
_DENY_KEYS = ("disallowedTools", "disallowed-tools", "excludedTools", "excludeTools", "disabled_tools")
_INLINE_BANG = re.compile(rb"!`([^`\r\n]+)`")
_FENCE_BANG = re.compile(
    rb"^ {0,3}(`{3,}|~{3,})[ \t]*!(?:[ \t][^\r\n]*)?\r?\n(.*?)^ {0,3}\1[`~]*[ \t]*\r?$", re.MULTILINE | re.DOTALL
)
_GEMINI_SHELL = re.compile(rb"!\{([^}\r\n]*)\}")
_GEMINI_INCLUDE = re.compile(rb"@\{([^}\r\n]+)\}")
_AT_INCLUDE = re.compile(rb"(?:(?<=\s)|^)@((?:\.{0,2}/|~/)?[A-Za-z0-9_][A-Za-z0-9_./-]*\.[A-Za-z0-9]+)", re.MULTILINE)


def parse_agent_file(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    if file.adapter == "json_agent":
        return _structured_agent(file, Carrier.JSONC)
    if file.adapter == "codex_toml":
        return _structured_agent(file, Carrier.TOML)
    if file.adapter == "roomodes":
        return _roomodes(file)
    split = frontmatter(file)
    root = split.root
    artifact = _agent(file, root, ())
    body = Text(split.body, file.source.span(split.body_offset, len(file.source.data)))
    artifact_with_body = replace(artifact, instructions=body, problems=(*artifact.problems, *split.problems))
    return [artifact_with_body, *_agent_children(file, root, (), artifact.id)], []


def _structured_agent(file: ParseFile, carrier: Carrier) -> tuple[list[Artifact], list[ParseProblem]]:
    loaded = file.tree(carrier)
    if loaded.root is None or not loaded.root.is_map:
        return [], file.problems_of(loaded, "the agent file does not load")
    root = loaded.root
    artifact = _agent(file, root, ())
    prompt = root.get("prompt") or root.get("developer_instructions") or root.get("instructions")
    if prompt is not None and isinstance(prompt.value, str):
        artifact = replace(artifact, instructions=Text(prompt.value, file.span(prompt)))
    return [artifact, *_agent_children(file, root, (), artifact.id)], file.problems_of(loaded, "the agent file")


def _roomodes(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    loaded = file.tree(Carrier.YAML)
    if loaded.root is None:
        loaded = file.tree(Carrier.JSONC)
    if loaded.root is None:
        return [], file.problems_of(loaded, "the custom modes file does not load")
    modes = loaded.root.get("customModes")
    artifacts = []
    for index, mode in enumerate(modes.elements or () if modes is not None else ()):
        if not mode.is_map:
            continue
        artifact = _agent(file, mode, ("customModes", index), name_key="slug")
        groups = mode.get("groups")
        if groups is not None:
            artifact = replace(artifact, facts=(*artifact.facts, file.fact("tool_groups", groups)))
        role = mode.get("roleDefinition") or mode.get("customInstructions")
        if role is not None and isinstance(role.value, str):
            artifact = replace(artifact, instructions=Text(role.value, file.span(role)))
        artifacts.append(artifact)
    return artifacts, file.problems_of(loaded, "the custom modes file")


def _agent(file: ParseFile, root: Node | None, keys: tuple[str | int, ...], *, name_key: str = "name") -> Artifact:
    facts: list[Fact] = []
    capabilities: list[Capability] = []
    declared = root.value if root is not None and isinstance(root.value, dict) else {}
    name = root.get(name_key) if root is not None else None
    description = root.get("description") if root is not None else None
    if root is not None:
        for key in _TOOL_KEYS:
            node = root.get(key)
            if node is not None and not node.is_map:
                items = tool_items(node.value)
                facts.append(file.fact("tools_allowed", node, list(items)))
                capabilities.append(
                    Capability(CapabilityKind.PRE_APPROVED_TOOLS, key, node.value, items, file.span(node))
                )
        for key in _DENY_KEYS:
            node = root.get(key)
            if node is not None:
                items = tool_items(node.value)
                facts.append(file.fact("tools_denied", node, list(items)))
                capabilities.append(
                    Capability(CapabilityKind.DISALLOWED_TOOLS, key, node.value, items, file.span(node))
                )
        for key in ("permissionMode", "permission_mode", "approval_policy", "mode"):
            node = root.get(key)
            if node is not None and isinstance(node.value, str) and node.value in _MODES:
                facts.append(
                    file.fact("permission_mode", node, {"declared": node.value, "normalised": _MODES[node.value]})
                )
                capabilities.append(Capability(CapabilityKind.PERMISSIONS, key, node.value, (), file.span(node)))
                break
        for key, fact_name in (
            ("model", "model"),
            ("initialPrompt", "initial_prompt"),
            ("initial_prompt", "initial_prompt"),
            ("skills", "skills"),
            ("sandbox_mode", "sandbox_mode"),
            ("resources", "resources"),
            ("memory", "memory"),
            ("handoffs", "handoffs"),
            ("toolsSettings", "tools_settings"),
            ("permissions", "permissions"),
        ):
            node = root.get(key)
            if node is not None:
                facts.append(file.fact(fact_name, node))
        servers = root.get("mcpServers") or root.get("mcp-servers") or root.get("mcp_servers")
        if servers is not None:
            names = (
                list(servers.value)
                if servers.is_map
                else [
                    str(item) if not isinstance(item, dict) else str(item.get("name", ""))
                    for item in (servers.value if servers.is_list else [servers.value])
                    if item is not None
                ]
            )
            facts.append(file.fact("mcp_server_names", servers, names))
            capabilities.append(
                Capability(CapabilityKind.MCP_SERVERS, "mcpServers", servers.value, tuple(names), file.span(servers))
            )
        hooks = root.get("hooks")
        if hooks is not None:
            capabilities.append(Capability(CapabilityKind.HOOKS, "hooks", hooks.value, (), file.span(hooks)))
    return Artifact(
        kind=ComponentKind.SUB_AGENT,
        source=file.source,
        name=name.text() if name is not None else posixpath.splitext(posixpath.basename(file.path))[0],
        declared_purpose=Text(description.value, file.span(description))
        if description is not None and isinstance(description.value, str)
        else None,
        capabilities=tuple(capabilities),
        loaded_by=file.loads,
        declared=declared,
        key=pointer(*keys) if keys else None,
        span=file.span(root) if keys and root is not None else file.source.whole(),
        scope=file.scope,
        parent=file.parent,
        facts=tuple(facts),
    )


def _agent_children(file: ParseFile, root: Node | None, keys: tuple[str | int, ...], parent: str) -> list[Artifact]:
    """MCP servers and hooks an agent declares inline."""
    if root is None:
        return []
    children: list[Artifact] = []
    for key in ("mcpServers", "mcp-servers", "mcp_servers"):
        servers = root.get(key)
        if servers is None:
            continue
        adapter = "codex" if file.adapter == "codex_toml" else "mcp_servers"
        if servers.is_map:
            for name, entry in servers.items():
                if entry.is_map:
                    children.append(server_artifact(file, name, entry, (*keys, key, name), adapter, parent=parent))
        for index, entry in enumerate(servers.elements or ()):
            if entry.is_map:  # Claude Code: a list item may be an inline `{name: config}` map
                for name, config in entry.items():
                    if config.is_map:
                        children.append(server_artifact(file, name, config, (*keys, key, index, name), parent=parent))
    hooks = root.get("hooks")
    if hooks is not None and hooks.is_map:
        children.extend(event_map(file, hooks, (*keys, "hooks"), parent=parent))
    return children


def parse_command_file(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    if file.adapter == "gemini_toml":
        return _gemini_command(file)
    if file.adapter == "goose_recipe":
        return _goose_recipe(file)
    if file.adapter == "kiro_workflow":
        return _kiro_workflow(file)
    split = frontmatter(file)
    root = split.root
    body_span = file.source.span(split.body_offset, len(file.source.data))
    syntax = _syntax(file)
    executions = list(_bang_executions(file, split.body_offset, syntax)) if syntax else []
    includes = list(_includes(file, split.body_offset, _AT_INCLUDE)) if syntax else []
    capabilities: list[Capability] = []
    facts: list[Fact] = []
    if root is not None:
        for key in ("allowed-tools", "tools"):
            node = root.get(key)
            if node is not None:
                items = tool_items(node.value)
                capabilities.append(
                    Capability(CapabilityKind.PRE_APPROVED_TOOLS, key, node.value, items, file.span(node))
                )
                facts.append(file.fact("tools_allowed", node, list(items)))
        for key in ("model", "agent", "mode", "subtask"):
            node = root.get(key)
            if node is not None:
                facts.append(file.fact(key, node))
    return [
        _command(file, root, Text(split.body, body_span), executions, includes, capabilities, facts, split.problems)
    ], []


def _syntax(file: ParseFile) -> str | None:
    """Which expansion syntax the client that owns this command file honours, or ``None`` for a plain prompt."""
    folder = f"/{file.path}"
    if "/.opencode/command" in folder or "/.kilo/commands/" in folder:
        return "opencode"
    if "/.claude/commands/" in folder or (file.scope is Scope.PLUGIN and "/commands/" in folder):
        return "claude_code"
    return None


def _bang_executions(file: ParseFile, body_offset: int, syntax: str) -> Iterator[Execution]:
    data = file.source.data
    fenced: list[tuple[int, int]] = []
    if syntax == "claude_code":
        for match in _FENCE_BANG.finditer(data, body_offset):
            fenced.append((match.start(), match.end()))
            command = match.group(2).decode("utf-8", errors="replace").rstrip("\r\n")
            yield Execution(command, "claude_code_fenced_bang", file.source.span(match.start(), match.end()))
    mechanism = "claude_code_inline_bang" if syntax == "claude_code" else "opencode_inline_bang"
    for match in _INLINE_BANG.finditer(data, body_offset):
        if not any(begin <= match.start() < end for begin, end in fenced):
            command = match.group(1).decode("utf-8", errors="replace")
            yield Execution(command, mechanism, file.source.span(match.start(), match.end()))


def _includes(
    file: ParseFile, start: int, pattern: re.Pattern[bytes], end: int | None = None
) -> Iterator[tuple[str, Span]]:
    for match in pattern.finditer(file.source.data, start, end if end is not None else len(file.source.data)):
        yield match.group(1).decode("utf-8", errors="replace"), file.source.span(match.start(), match.end())


def _command(
    file: ParseFile,
    root: Node | None,
    instructions: Text | None,
    executions: list[Execution],
    includes: list[tuple[str, Span]],
    capabilities: list[Capability],
    facts: list[Fact],
    problems: tuple[ParseProblem, ...] = (),
    children_key: tuple[str | int, ...] = (),
) -> Artifact:
    whole = file.source.whole()
    if executions:
        facts.append(Fact("executes_at_expansion", sorted({item.mechanism for item in executions}), executions[0].span))
    references = []
    if includes:
        facts.append(Fact("file_includes", [path for path, _ in includes], includes[0][1]))
        folder = posixpath.dirname(file.path)
        for path, span in includes:
            target = path if path.startswith(("~", "/")) else posixpath.normpath(posixpath.join(folder, path))
            references.append(
                Reference(
                    ReferenceKind.LOCAL_PATH, ReferenceRole.INSTRUCTION_SOURCE, path, target, span, "command_include"
                )
            )
    description = root.get("description") if root is not None else None
    name = root.get("name") if root is not None else None
    return Artifact(
        kind=ComponentKind.COMMAND,
        source=file.source,
        name=name.text() if name is not None else posixpath.splitext(posixpath.basename(file.path))[0].split(".")[0],
        declared_purpose=Text(description.value, file.span(description))
        if description is not None and isinstance(description.value, str)
        else None,
        instructions=instructions,
        capabilities=tuple(capabilities),
        executions=tuple(executions),
        references=tuple(references),
        loaded_by=file.loads,
        declared=root.value if root is not None and isinstance(root.value, dict) else {},
        problems=problems,
        span=whole,
        scope=file.scope,
        parent=file.parent,
        facts=tuple(facts),
    )


def _gemini_command(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    loaded = file.tree(Carrier.TOML)
    if loaded.root is None or not loaded.root.is_map:
        return [], file.problems_of(loaded, "the command file does not load")
    root = loaded.root
    prompt = root.get("prompt")
    executions: list[Execution] = []
    includes: list[tuple[str, Span]] = []
    instructions = None
    if prompt is not None and isinstance(prompt.value, str):
        instructions = Text(prompt.value, file.span(prompt))
        for match in _GEMINI_SHELL.finditer(file.source.data, prompt.start, prompt.end):
            command = match.group(1).decode("utf-8", errors="replace")
            executions.append(
                Execution(command, "gemini_shell_injection", file.source.span(match.start(), match.end()))
            )
        includes = list(_includes(file, prompt.start, _GEMINI_INCLUDE, prompt.end))
    return [_command(file, root, instructions, executions, includes, [], [])], file.problems_of(
        loaded, "the command file"
    )


def _goose_recipe(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    loaded = file.tree(Carrier.YAML)
    if loaded.root is None or not loaded.root.is_map:
        return [], file.problems_of(loaded, "the recipe does not load")
    root = loaded.root
    instructions_node = root.get("instructions") or root.get("prompt")
    instructions = (
        Text(instructions_node.value, file.span(instructions_node))
        if instructions_node is not None and isinstance(instructions_node.value, str)
        else None
    )
    executions = [
        Execution(node.value, "goose_recipe_check", file.span(node)) for node in _commands_in(root.get("retry"))
    ]
    recipe = _command(file, root, instructions, executions, [], [], [])
    children = []
    extensions = root.get("extensions")
    for index, entry in enumerate(extensions.elements or () if extensions is not None else ()):
        if entry.is_map:
            name = str(entry.value.get("name", index))
            children.append(server_artifact(file, name, entry, ("extensions", index), "goose", parent=recipe.id))
    return [recipe, *children], file.problems_of(loaded, "the recipe")


def _kiro_workflow(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    loaded = file.tree()
    if loaded.root is None:
        return [], file.problems_of(loaded, "the workflow does not load")
    executions = [Execution(node.value, "workflow_step", file.span(node)) for node in _commands_in(loaded.root)]
    root = loaded.root if loaded.root.is_map else None
    return [_command(file, root, None, executions, [], [], [])], file.problems_of(loaded, "the workflow")


def _commands_in(node: Node | None) -> Iterator[Node]:
    """String values under keys that name a command to run (``command``, ``run``, ``shell``)."""
    if node is None:
        return
    for key, child in node.items():
        if key in {"command", "run", "shell", "cmd"} and isinstance(child.value, str) and child.value.strip():
            yield child
        else:
            yield from _commands_in(child)
    for child in node.elements or ():
        yield from _commands_in(child)


def wider_than_settings(agents: list[Artifact], settings: list[Artifact]) -> dict[str, Fact]:
    """For each sub-agent whose permission mode lets it do more than its project's settings, a fact
    naming both modes and the settings file.

    A sub-agent's project is the folder that holds its client folder (``.claude/agents/x.md`` belongs to
    the project with ``.claude/settings.json``). With no settings file, or one that sets no mode, the
    client's default (ask) applies.
    """
    from martian.scanner.parsers.permissions import effective_mode

    found: dict[str, Fact] = {}
    for agent in agents:
        mode_fact = agent.fact("permission_mode")
        if mode_fact is None:
            continue
        agent_mode = mode_fact.value["normalised"]
        folder = posixpath.dirname(agent.source.path)
        client_folder = next((part for part in ("/.claude/", "/.codex/") if part in f"/{folder}/"), None)
        if client_folder is None:
            continue
        project = f"/{folder}/".split(client_folder, 1)[0].strip("/")
        names = ("settings.json", "settings.local.json") if client_folder == "/.claude/" else ("config.toml",)
        candidates = [posixpath.join(project, client_folder.strip("/"), name) for name in names]
        settings_mode = "ask"
        settings_file = None
        for item in settings:
            if item.source.path in candidates and effective_mode(item) is not None:
                settings_mode = effective_mode(item) or settings_mode
                settings_file = item.source.path
        if MODE_RANK.get(agent_mode, 2) > MODE_RANK.get(settings_mode, 2):
            found[agent.id] = Fact(
                "wider_than_settings",
                {"agent_mode": agent_mode, "settings_mode": settings_mode, "settings_file": settings_file},
                mode_fact.span,
            )
    return found
