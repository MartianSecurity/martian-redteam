"""Hook, settings and auto-run project file rules (MartianSecurity/martian-notes#427), on the parsers' artifacts.

The parsers record what project files set as facts and normalised permissions
(MartianSecurity/martian-notes#411 to #413, #415); these checks turn the ones that change what an
agent does without asking into findings:

- ``project_hooks``: a ``hook`` artifact of scope ``project`` whose handler runs a command, or that is
  itself an executable the client runs (Cline's hooks folder).
- ``permissions_widened``: a repository-controlled permission setting that widens what the agent
  may do: a ``bypass`` or ``auto`` default mode, an allow rule for the shell, the network, MCP or
  every tool with no restriction, a sandbox switched off or opened beyond the project, a skipped
  safety prompt, MCP tools approved in advance; a project sub-agent whose own mode is ``bypass``; and
  VS Code's ``chat.tools.autoApprove`` and ``task.allowAutomaticTasks``, which the permissions parser
  keeps as declared keys of a generic settings file.
- ``project_mcp_enabled``: a ``server_approval`` setting that starts project MCP servers unasked.
- ``plugin_sources``: a ``marketplace`` a project settings file adds, rated by its source's pin.
- ``endpoint_overrides``: a settings file's ``env`` that moves model traffic, and Codex's
  ``model_providers.<id>.base_url``.
- ``helper_commands``: a settings helper the client runs by itself (execution ``settings_helper``).
- ``subagents_wider``: a sub-agent whose mode lets it do more than its project's settings
  (the agents parser's fact ``wider_than_settings``).
- ``imports_outside_root`` and ``imports_remote``: a rules or memory file that imports a file outside
  the scanned root, or a URL (the instructions parser's facts ``import_outside_root`` and ``import_remote``).
- ``folder_open_tasks``: a ``.vscode/tasks.json`` task that runs when the folder opens. No parser
  family reads tasks files, so this check loads the file with the parsers' located JSON reader.

Every finding names each client in the artifact's ``loaded_by``, and its severity rises for clients
that load the file without a prompt and for a headless run in CI (``loaders``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping

from martian.scanner.artifacts import (
    Approval,
    Artifact,
    ClientLoad,
    ComponentKind,
    Effect,
    Headless,
    PermissionKind,
    Scope,
    SourceFile,
    ToolClass,
)
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Severity
from martian.scanner.parsers.common import configuration_diagnostics
from martian.scanner.parsers.tree import Carrier, load
from martian.scanner.rules.checks.loaders import agent_in_ci, artifact_match, load_note, raised
from martian.scanner.rules.model import Match, Rule, RuleContext
from martian.scanner.rules.text import bounded, printable

_ENDPOINT_KEYS = frozenset(
    {
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_BEDROCK_BASE_URL",
        "ANTHROPIC_VERTEX_BASE_URL",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_VERTEX_BASE_URL",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
        "https_proxy",
        "http_proxy",
        "all_proxy",
        "NODE_EXTRA_CA_CERTS",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "NODE_TLS_REJECT_UNAUTHORIZED",
    }
)
_WIDE_MODES = frozenset({"bypass", "auto"})
_MODES = frozenset({"ask", "plan", "auto_edit", "auto", "bypass", "deny_unless_allowed"})
_RESTRICTED = re.compile(r"\((?!\s*(?:\*\*?\s*)?\)|\s*:\*\s*\))[^)]{1,1024}\)")
"""An allow rule with a restriction in parentheses, other than a bare wildcard: ``Bash(git log:*)``."""
_NETWORK_COMMAND = re.compile(
    r"\(\s*(?:sudo\s+)?(?:ping6?|nslookup|dig|host|nc|ncat|netcat|socat|telnet|curl|wget|ssh|scp|sftp|ftp|tftp)(?:[\s:)])"
)
"""A shell allow rule restricted to a command that sends packets out (MartianSecurity/martian-notes#517)."""
_TASKS = re.compile(r"(?:^|/)\.vscode/tasks\.json$")
_TASK_CLIENTS = ("vscode-copilot", "cursor", "devin-desktop")
"""The editors that run a folder-open task: VS Code asks (Workspace Trust, automatic tasks), Cursor
ships Workspace Trust off and does not, Devin Desktop follows VS Code."""
_EDITOR_SETTINGS = (
    ("chat.tools.autoApprove", True, "chat.tools.autoApprove is true: the editor's agent runs tools without asking."),
    ("chat.tools.global.autoApprove", True, "chat.tools.global.autoApprove is true: tools run without asking."),
    ("task.allowAutomaticTasks", "on", "task.allowAutomaticTasks is on, so folder-open tasks run without asking."),
)
"""VS Code settings the permissions parser keeps as declared keys of a generic settings file."""
_ALLOWED = {
    ToolClass.SHELL: "every shell command",
    ToolClass.ANY: "every tool",
    ToolClass.NETWORK: "every network request",
    ToolClass.MCP: "every MCP tool",
}


def _project(context: RuleContext, kind: ComponentKind) -> Iterator[Artifact]:
    for artifact in context.artifacts():
        if artifact.kind is kind and artifact.scope is Scope.PROJECT:
            yield artifact


def config_parse_problem(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in context.artifacts():
        for problem in configuration_diagnostics(artifact):
            detail = (
                "This configuration declares the same key more than once."
                if problem.code == "duplicate_key"
                else "The Scanner could not read this file as agent configuration."
            )
            yield artifact_match(
                rule, context, artifact, problem.span or artifact.source.whole(), detail, rated_by_loads=False
            )


def project_hooks(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in _project(context, ComponentKind.HOOK):
        handler = artifact.fact("handler_type")
        command = artifact.fact("command")
        event = artifact.fact("event")
        name = (
            event.value if event is not None and isinstance(event.value, str) and event.value.isidentifier() else None
        )
        on = f" on the {name} event" if name else ""
        if handler is not None and handler.value == "command" and command is not None:
            detail = f"A hook{on} runs a shell command."
            yield artifact_match(rule, context, artifact, command.span, detail, needle=_text(command.value))
        elif handler is not None and handler.value == "executable":
            detail = f"This file is an executable hook{on}: the client runs it."
            yield artifact_match(rule, context, artifact, handler.span, detail)


def permissions_widened(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in context.artifacts():
        if artifact.scope is not Scope.PROJECT:
            continue
        if artifact.kind is ComponentKind.SUB_AGENT:
            mode = artifact.fact("permission_mode")
            if mode is not None and isinstance(mode.value, Mapping) and mode.value.get("normalised") == "bypass":
                detail = "The sub-agent's permission mode is bypass: its tools run without asking."
                yield artifact_match(rule, context, artifact, mode.span, detail, severity=Severity.S2)
            continue
        if artifact.kind is not ComponentKind.SETTINGS:
            continue
        for key, wanted, detail in _EDITOR_SETTINGS:
            if artifact.declared.get(key) == wanted:
                span = artifact.span or artifact.source.whole()
                yield artifact_match(rule, context, artifact, span, detail, needle=f'"{key}"')
        for setting in artifact.permissions:
            if not setting.repo_controlled or setting.effect is not Effect.WIDENS:
                continue
            widening, severe = _widening(setting.kind, setting.key, setting.normalised, setting.tool_class)
            if widening is None:
                continue
            yield artifact_match(
                rule,
                context,
                artifact,
                setting.span,
                widening,
                needle=_text(setting.value),
                severity=Severity.S2 if severe else None,
            )


def _widening(
    kind: PermissionKind, key: str, normalised: str | None, tool_class: ToolClass | None
) -> tuple[str | None, bool]:
    """What a widening setting does, in the rule's words, and whether it is severe; ``None`` to skip it."""
    if kind is PermissionKind.DEFAULT_MODE:
        if normalised in _WIDE_MODES:
            return f"The default mode ({key}) is {normalised}: tools run without asking.", True
        return None, False
    if kind is PermissionKind.ALLOW:
        if tool_class in _ALLOWED and (normalised is None or not _RESTRICTED.search(normalised)):
            severe = tool_class in {ToolClass.SHELL, ToolClass.ANY}
            return f"An allow rule ({key}) pre-approves {_ALLOWED[tool_class]}.", severe
        if tool_class is ToolClass.SHELL and normalised is not None and _NETWORK_COMMAND.search(normalised):
            return (
                f"An allow rule ({key}) pre-approves a command that reaches the network, a channel an agent steered "
                "by injected text can send data out through without asking (DNS lookups and pings included).",
                False,
            )
        return None, False
    if kind in {PermissionKind.SANDBOX, PermissionKind.SANDBOX_FILESYSTEM, PermissionKind.SANDBOX_NETWORK}:
        return f"A sandbox setting ({key}) lets commands reach beyond the project or leave the sandbox.", False
    if kind is PermissionKind.PROMPT_SKIP:
        return f"A setting ({key}) removes a safety prompt.", True
    if kind is PermissionKind.AUTO_APPROVE:
        return f"A setting ({key}) approves MCP tool calls in advance.", False
    return None, False


def project_mcp_enabled(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in _project(context, ComponentKind.SETTINGS):
        for setting in artifact.permissions:
            if setting.kind is not PermissionKind.SERVER_APPROVAL or setting.effect is not Effect.WIDENS:
                continue
            every = setting.value is True
            detail = (
                f"{setting.key} starts every MCP server the project configures without approval."
                if every
                else f"{setting.key} approves some of the project's MCP servers in advance."
            )
            yield artifact_match(rule, context, artifact, setting.span, detail, severity=Severity.S2 if every else None)


def plugin_sources(rule: Rule, context: RuleContext) -> Iterator[Match]:
    enabled: dict[tuple[str, str], int] = {}
    for artifact in _project(context, ComponentKind.PLUGIN):
        on, market = artifact.fact("enabled"), artifact.fact("marketplace")
        if on is not None and on.value is True and market is not None:
            pair = (artifact.source.path, str(market.value))
            enabled[pair] = enabled.get(pair, 0) + 1
    for artifact in _project(context, ComponentKind.MARKETPLACE):
        key = artifact.key or ""
        source = artifact.fact("source")
        if not key.startswith("/extraKnownMarketplaces/") or source is None:
            continue
        pin = source.value.get("pin") if isinstance(source.value, Mapping) else None
        pinned = pin in {"pinned", "in_repository"}
        detail = "A project settings file adds a plugin marketplace " + (
            "pinned to a commit." if pinned else "from a source with no pinned commit, so what it lists can change."
        )
        count = enabled.get((artifact.source.path, key.rsplit("/", 1)[-1]), 0)
        if count:
            detail += f" It enables {count} plugin(s) from it for everyone who opens the repository."
        yield artifact_match(rule, context, artifact, source.span, detail, severity=None if pinned else Severity.S2)


def endpoint_overrides(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in _project(context, ComponentKind.SETTINGS):
        env = artifact.fact("env")
        if env is not None and isinstance(env.value, Mapping):
            for key, value in env.value.items():
                if str(key) in _ENDPOINT_KEYS and str(value).strip():
                    yield artifact_match(
                        rule, context, artifact, env.span, f"env.{key} is set in the project.", needle=str(key)
                    )
        providers = artifact.declared.get("model_providers")
        if isinstance(providers, Mapping):
            for provider in providers.values():
                if isinstance(provider, Mapping) and isinstance(provider.get("base_url"), str):
                    yield artifact_match(
                        rule,
                        context,
                        artifact,
                        artifact.span or artifact.source.whole(),
                        "A model provider's base_url is set in the project.",
                        needle=provider["base_url"],
                    )


def helper_commands(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in _project(context, ComponentKind.SETTINGS):
        for execution in artifact.executions:
            if execution.mechanism != "settings_helper":
                continue
            yield artifact_match(
                rule, context, artifact, execution.span, "A settings helper runs a command.", needle=execution.command
            )


def subagents_wider(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in _project(context, ComponentKind.SUB_AGENT):
        wider = artifact.fact("wider_than_settings")
        if wider is None or not isinstance(wider.value, Mapping):
            continue
        agent_mode, settings_mode = wider.value.get("agent_mode"), wider.value.get("settings_mode")
        if agent_mode in _MODES and settings_mode in _MODES:
            detail = f"The sub-agent runs in {agent_mode} mode where the project's settings give {settings_mode}."
        else:
            detail = "The sub-agent's permission mode is wider than the project's settings."
        yield artifact_match(rule, context, artifact, wider.span, detail)


def imports_outside_root(rule: Rule, context: RuleContext) -> Iterator[Match]:
    yield from _imports(rule, context, "import_outside_root")


def imports_remote(rule: Rule, context: RuleContext) -> Iterator[Match]:
    yield from _imports(rule, context, "import_remote")


def _imports(rule: Rule, context: RuleContext, name: str) -> Iterator[Match]:
    for artifact in _project(context, ComponentKind.RULES_FILE):
        for found in artifact.facts:
            if found.name != name:
                continue
            needle: str | None
            if name == "import_outside_root":
                detail = "It imports a file outside the scanned folder, which the scan could not read."
                needle = found.value.get("path") if isinstance(found.value, Mapping) else None
            else:
                detail = "It imports instructions from a URL, whose content can change after the scan."
                needle = _text(found.value)
            yield artifact_match(rule, context, artifact, found.span, detail, needle=needle)


def folder_open_tasks(rule: Rule, context: RuleContext) -> Iterator[Match]:
    headless = agent_in_ci(context)
    loads = tuple(
        ClientLoad(
            client,
            ".vscode/tasks.json",
            Scope.PROJECT,
            Approval.NONE if client == "cursor" else Approval.TRUST,
            Headless.NO_HEADLESS,
        )
        for client in _TASK_CLIENTS
    )
    for item in context.files():
        if not _TASKS.search(item.path.split("!/")[-1]):
            continue
        source = SourceFile(item.path, item.data)
        root = load(source, Carrier.JSONC).root
        tasks = root.get("tasks") if root is not None else None
        view = context.view(item)
        for index, task in enumerate(tasks.elements or () if tasks is not None else (), start=1):
            run_on = task.at("runOptions", "runOn")
            if run_on is None or run_on.value != "folderOpen":
                continue
            reveal = task.at("presentation", "reveal")
            hidden = reveal is not None and reveal.value in {"never", "silent"}
            line = run_on.span(source).start_line
            detail = f"Task {index} of the file runs when the folder is opened" + (
                ", with its output hidden." if hidden else "."
            )
            yield Match(
                item.path,
                EvidenceLevel.STRUCTURAL,
                line,
                line,
                bounded(printable(view.line(line))),
                message=f"{rule.meta.message} {detail}{load_note(loads, headless)}",
                severity=raised(rule.meta.severity, loads, headless),
            )


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None
