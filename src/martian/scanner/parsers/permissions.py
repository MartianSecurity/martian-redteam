"""One model for permission, approval and sandbox settings (MartianSecurity/martian-notes#413).

Each client stores its approval mode, allow and deny rules and sandbox policy differently. The
question is the same everywhere: can a file in the repository widen what the agent may do without
asking? Every settings file becomes one ``settings`` artifact whose ``permissions`` are
:class:`~martian.scanner.artifacts.PermissionSetting` records in one vocabulary:

- ``default_mode``: ``ask``, ``plan``, ``auto_edit``, ``auto``, ``bypass`` or ``deny_unless_allowed``;
- ``allow``, ``ask`` and ``deny`` rules, each with the tool class it covers (shell, file read, file
  write, network, MCP, any);
- ``auto_approve`` for MCP tools, ``server_approval`` for MCP servers that start without a prompt;
- ``sandbox``, ``sandbox_filesystem`` and ``sandbox_network``; ``hook_control``; ``prompt_skip``.

Each record says whether it widens or narrows what the agent may do, and ``repo_controlled`` is true
when the file sits in the repository. Adapters: ``claude`` (``.claude/settings.json``), ``copilot``
(``.github/copilot/settings.json``), ``cursor_permissions``, ``cursor_sandbox``, ``cursor_cli``,
``codex`` (``.codex/config.toml``), ``gemini`` (``.gemini/settings.json`` and Qwen Code's copy) and
``opencode`` (``opencode.json``, ``kilo.json``). Other settings files (adapter ``generic``) become a
``settings`` artifact with every key in ``declared`` and no normalised permissions.

Settings that run a program (``apiKeyHelper``, ``statusLine``, Gemini CLI's ``tools.discoveryCommand``)
are executions with mechanism ``settings_helper``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from martian.scanner.artifacts import (
    Artifact,
    ComponentKind,
    Effect,
    Execution,
    Fact,
    ParseProblem,
    PermissionKind,
    PermissionSetting,
    Scope,
    ToolClass,
)
from martian.scanner.parsers.common import ParseFile
from martian.scanner.parsers.tree import Carrier, Node

MODE_RANK = {"deny_unless_allowed": 0, "plan": 1, "ask": 2, "auto_edit": 3, "auto": 4, "bypass": 5}
"""How much a mode lets the agent do without asking, lowest first."""

_CLAUDE_MODES = {
    "default": "ask",
    "acceptEdits": "auto_edit",
    "plan": "plan",
    "auto": "auto",
    "dontAsk": "deny_unless_allowed",
    "bypassPermissions": "bypass",
}
_COPILOT_MODES = {
    "manual": "ask",
    "assisted": "auto_edit",
    "allow-all": "bypass",
    "interactive": "ask",
    "plan": "plan",
    "autopilot": "auto",
}
_CURSOR_MODES = {"allowlist": "ask", "auto-review": "auto", "unrestricted": "bypass"}
_CODEX_APPROVAL = {"on-request": "ask", "untrusted": "ask", "on-failure": "auto", "never": "bypass"}
_GEMINI_MODES = {"default": "ask", "auto_edit": "auto_edit", "plan": "plan", "yolo": "bypass"}
_CLAUDE_HELPERS = (
    "apiKeyHelper",
    "awsAuthRefresh",
    "awsCredentialExport",
    "gcpAuthRefresh",
    "otelHeadersHelper",
    "processWrapper",
)

Reader = Callable[[ParseFile, Node, str], Iterator[PermissionSetting]]


def parse_settings_file(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    """One ``settings`` artifact for a settings file, with its normalised permissions."""
    carrier = Carrier.TOML if file.path.endswith(".toml") else None
    loaded = file.tree(carrier)
    if loaded.root is None:
        return [], file.problems_of(loaded, "the settings file does not load")
    problems = file.problems_of(loaded, "the settings file")
    root = loaded.root
    client = _client_of(file)
    reader = _READERS.get(file.adapter)
    permissions = tuple(reader(file, root, client)) if reader is not None and root.is_map else ()
    executions, facts = _helpers(file, root) if file.adapter in {"claude", "copilot", "gemini"} else ([], [])
    artifact = Artifact(
        kind=ComponentKind.SETTINGS,
        source=file.source,
        name=file.path,
        executions=tuple(executions),
        loaded_by=file.loads,
        declared=root.value if isinstance(root.value, dict) else {},
        span=file.source.whole(),
        scope=file.scope,
        parent=file.parent,
        facts=(Fact("settings_format", file.adapter, file.source.whole()), *facts),
        permissions=permissions,
    )
    return [artifact], problems


def effective_mode(artifact: Artifact) -> str | None:
    """The default mode a settings artifact sets, normalised; ``None`` when it sets none."""
    modes = [item.normalised for item in artifact.permissions if item.kind is PermissionKind.DEFAULT_MODE]
    return modes[-1] if modes else None


def _client_of(file: ParseFile) -> str:
    return {
        "claude": "claude-code",
        "copilot": "copilot-cli",
        "cursor_permissions": "cursor",
        "cursor_sandbox": "cursor",
        "cursor_cli": "cursor",
        "codex": "codex",
        "gemini": "gemini-cli" if ".qwen/" not in f"/{file.path}" else "qwen-code",
        "opencode": "opencode" if "kilo" not in file.path else "kilo-code",
    }.get(file.adapter, file.loads[0].client if file.loads else "unknown")


def _setting(
    file: ParseFile,
    client: str,
    kind: PermissionKind,
    key: str,
    node: Node,
    normalised: str | None,
    effect: Effect,
    tool_class: ToolClass | None = None,
    value: Any = None,
) -> PermissionSetting:
    return PermissionSetting(
        client=client,
        kind=kind,
        key=key,
        value=node.value if value is None else value,
        normalised=normalised,
        tool_class=tool_class,
        effect=effect,
        repo_controlled=file.scope in {Scope.PROJECT, Scope.PLUGIN},
        span=file.span(node),
    )


def _mode(
    file: ParseFile, client: str, key: str, node: Node | None, table: dict[str, str]
) -> Iterator[PermissionSetting]:
    if node is None or not isinstance(node.value, str):
        return
    normalised = table.get(node.value, node.value)
    effect = (
        Effect.WIDENS
        if MODE_RANK.get(normalised, 2) > MODE_RANK["ask"]
        else (Effect.NARROWS if MODE_RANK.get(normalised, 2) < MODE_RANK["ask"] else Effect.NEUTRAL)
    )
    yield _setting(file, client, PermissionKind.DEFAULT_MODE, key, node, normalised, effect)


def _rules(
    file: ParseFile,
    client: str,
    key: str,
    node: Node | None,
    kind: PermissionKind,
    classify: Callable[[str], ToolClass],
) -> Iterator[PermissionSetting]:
    effect = Effect.WIDENS if kind in {PermissionKind.ALLOW, PermissionKind.AUTO_APPROVE} else Effect.NARROWS
    for item in node.elements or () if node is not None else ():
        if isinstance(item.value, str):
            yield _setting(file, client, kind, key, item, item.value, effect, classify(item.value))


def _flag(
    file: ParseFile, client: str, kind: PermissionKind, key: str, node: Node | None, widens_when: object
) -> Iterator[PermissionSetting]:
    if node is None:
        return
    effect = Effect.WIDENS if node.value == widens_when else Effect.NARROWS
    yield _setting(file, client, kind, key, node, str(node.value).lower(), effect)


def claude_tool_class(rule: str) -> ToolClass:
    """The tool class of a Claude Code style rule: ``Bash(git push *)``, ``Read(./.env)``, ``mcp__s__t``."""
    tool = rule.split("(", 1)[0].strip()
    if tool in {"*", ""}:
        return ToolClass.ANY
    if tool.startswith("mcp__") or tool.lower().startswith("mcp("):
        return ToolClass.MCP
    lowered = tool.lower()
    if lowered in {"bash", "shell", "run_shell_command", "terminal", "powershell"}:
        return ToolClass.SHELL
    if lowered in {
        "read",
        "glob",
        "grep",
        "ls",
        "read_file",
        "read_many_files",
        "list_directory",
        "search_file_content",
    }:
        return ToolClass.FILE_READ
    if lowered in {"edit", "write", "multiedit", "notebookedit", "write_file", "replace"}:
        return ToolClass.FILE_WRITE
    if lowered in {"webfetch", "websearch", "web_fetch", "google_web_search", "fetch"}:
        return ToolClass.NETWORK
    return ToolClass.OTHER


def _claude(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    permissions = root.get("permissions")
    if permissions is not None and permissions.is_map:
        yield from _mode(file, client, "permissions.defaultMode", permissions.get("defaultMode"), _CLAUDE_MODES)
        for name, kind in (("allow", PermissionKind.ALLOW), ("ask", PermissionKind.ASK), ("deny", PermissionKind.DENY)):
            yield from _rules(file, client, f"permissions.{name}", permissions.get(name), kind, claude_tool_class)
        directories = permissions.get("additionalDirectories")
        for item in directories.elements or () if directories is not None else ():
            yield _setting(
                file,
                client,
                PermissionKind.SANDBOX_FILESYSTEM,
                "permissions.additionalDirectories",
                item,
                str(item.value),
                Effect.WIDENS,
                ToolClass.FILE_WRITE,
            )
        disable = permissions.get("disableBypassPermissionsMode")
        if disable is not None:
            yield _setting(
                file,
                client,
                PermissionKind.DEFAULT_MODE,
                "permissions.disableBypassPermissionsMode",
                disable,
                "bypass_disabled",
                Effect.NARROWS,
            )
    for key in ("skipDangerousModePermissionPrompt", "skipAutoPermissionPrompt"):
        yield from _flag(file, client, PermissionKind.PROMPT_SKIP, key, root.get(key), True)
    yield from _flag(
        file,
        client,
        PermissionKind.SERVER_APPROVAL,
        "enableAllProjectMcpServers",
        root.get("enableAllProjectMcpServers"),
        True,
    )
    enabled = root.get("enabledMcpjsonServers")
    for item in enabled.elements or () if enabled is not None else ():
        yield _setting(
            file,
            client,
            PermissionKind.SERVER_APPROVAL,
            "enabledMcpjsonServers",
            item,
            str(item.value),
            Effect.WIDENS,
            ToolClass.MCP,
        )
    disabled = root.get("disabledMcpjsonServers")
    for item in disabled.elements or () if disabled is not None else ():
        yield _setting(
            file,
            client,
            PermissionKind.SERVER_APPROVAL,
            "disabledMcpjsonServers",
            item,
            str(item.value),
            Effect.NARROWS,
            ToolClass.MCP,
        )
    yield from _flag(file, client, PermissionKind.HOOK_CONTROL, "disableAllHooks", root.get("disableAllHooks"), False)
    yield from _claude_sandbox(file, root.get("sandbox"), client)


def _claude_sandbox(file: ParseFile, sandbox: Node | None, client: str) -> Iterator[PermissionSetting]:
    if sandbox is None or not sandbox.is_map:
        return
    yield from _flag(file, client, PermissionKind.SANDBOX, "sandbox.enabled", sandbox.get("enabled"), False)
    for key in (
        "autoAllowBashIfSandboxed",
        "allowUnsandboxedCommands",
        "enableWeakerNestedSandbox",
        "enableWeakerNetworkIsolation",
        "ignoreViolations",
    ):
        yield from _flag(file, client, PermissionKind.SANDBOX, f"sandbox.{key}", sandbox.get(key), True)
    excluded = sandbox.get("excludedCommands")
    for item in excluded.elements or () if excluded is not None else ():
        yield _setting(
            file,
            client,
            PermissionKind.SANDBOX,
            "sandbox.excludedCommands",
            item,
            str(item.value),
            Effect.WIDENS,
            ToolClass.SHELL,
        )
    filesystem = sandbox.get("filesystem")
    for key, effect in (
        ("allowWrite", Effect.WIDENS),
        ("allowRead", Effect.WIDENS),
        ("denyWrite", Effect.NARROWS),
        ("denyRead", Effect.NARROWS),
    ):
        node = filesystem.get(key) if filesystem is not None else None
        for item in node.elements or () if node is not None else ():
            tool = ToolClass.FILE_WRITE if "Write" in key else ToolClass.FILE_READ
            yield _setting(
                file,
                client,
                PermissionKind.SANDBOX_FILESYSTEM,
                f"sandbox.filesystem.{key}",
                item,
                str(item.value),
                effect,
                tool,
            )
    network = sandbox.get("network")
    for key, effect in (("allowedDomains", Effect.WIDENS), ("deniedDomains", Effect.NARROWS)):
        node = network.get(key) if network is not None else None
        for item in node.elements or () if node is not None else ():
            yield _setting(
                file,
                client,
                PermissionKind.SANDBOX_NETWORK,
                f"sandbox.network.{key}",
                item,
                str(item.value),
                effect,
                ToolClass.NETWORK,
            )
    for key in ("allowAllUnixSockets", "allowLocalBinding"):
        node = network.get(key) if network is not None else None
        yield from _flag(file, client, PermissionKind.SANDBOX_NETWORK, f"sandbox.network.{key}", node, True)


def _copilot(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    yield from _mode(file, client, "defaultPermissionMode", root.get("defaultPermissionMode"), _COPILOT_MODES)
    yield from _mode(file, client, "defaultMode", root.get("defaultMode"), _COPILOT_MODES)
    yield from _rules(
        file, client, "allowedUrls", root.get("allowedUrls"), PermissionKind.ALLOW, lambda _: ToolClass.NETWORK
    )
    yield from _rules(
        file, client, "deniedUrls", root.get("deniedUrls"), PermissionKind.DENY, lambda _: ToolClass.NETWORK
    )
    yield from _flag(file, client, PermissionKind.HOOK_CONTROL, "disableAllHooks", root.get("disableAllHooks"), False)
    sandbox = root.get("sandbox")
    if sandbox is not None and sandbox.is_map:
        yield from _flag(file, client, PermissionKind.SANDBOX, "sandbox.enabled", sandbox.get("enabled"), False)
        yield from _flag(file, client, PermissionKind.SANDBOX, "sandbox.allowBypass", sandbox.get("allowBypass"), True)
    permissions = root.get("permissions")
    if permissions is not None and permissions.is_map:
        disable = permissions.get("disableBypassPermissionsMode")
        if disable is not None:
            yield _setting(
                file,
                client,
                PermissionKind.DEFAULT_MODE,
                "permissions.disableBypassPermissionsMode",
                disable,
                "bypass_disabled",
                Effect.NARROWS,
            )


def _cursor_tool(rule: str) -> ToolClass:
    tool = rule.split("(", 1)[0].strip().lower()
    return {
        "shell": ToolClass.SHELL,
        "read": ToolClass.FILE_READ,
        "write": ToolClass.FILE_WRITE,
        "webfetch": ToolClass.NETWORK,
        "mcp": ToolClass.MCP,
    }.get(tool, ToolClass.ANY if tool == "*" else ToolClass.OTHER)


def _cursor_permissions(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    allow = root.get("mcpAllowlist")
    for item in allow.elements or () if allow is not None else ():
        tool = ToolClass.ANY if item.value in {"*:*", "*"} else ToolClass.MCP
        yield _setting(
            file, client, PermissionKind.AUTO_APPROVE, "mcpAllowlist", item, str(item.value), Effect.WIDENS, tool
        )
    yield from _rules(
        file,
        client,
        "terminalAllowlist",
        root.get("terminalAllowlist"),
        PermissionKind.ALLOW,
        lambda value: ToolClass.ANY if value.strip() == "*" else ToolClass.SHELL,
    )
    auto_run = root.get("autoRun")
    if auto_run is not None and auto_run.is_map:
        yield from _rules(
            file,
            client,
            "autoRun.allow_instructions",
            auto_run.get("allow_instructions"),
            PermissionKind.ALLOW,
            lambda _: ToolClass.OTHER,
        )
        yield from _rules(
            file,
            client,
            "autoRun.block_instructions",
            auto_run.get("block_instructions"),
            PermissionKind.DENY,
            lambda _: ToolClass.OTHER,
        )


def _cursor_sandbox(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    kind = root.get("type")
    if kind is not None and isinstance(kind.value, str):
        effect = {"insecure_none": Effect.WIDENS, "workspace_readonly": Effect.NARROWS}.get(kind.value, Effect.NEUTRAL)
        normalised = {
            "insecure_none": "off",
            "workspace_readonly": "read_only",
            "workspace_readwrite": "workspace_write",
        }
        yield _setting(
            file, client, PermissionKind.SANDBOX, "type", kind, normalised.get(kind.value, kind.value), effect
        )
    for key, tool in (
        ("additionalReadwritePaths", ToolClass.FILE_WRITE),
        ("additionalReadonlyPaths", ToolClass.FILE_READ),
        ("additionalReadPaths", ToolClass.FILE_READ),
    ):
        node = root.get(key)
        for item in node.elements or () if node is not None else ():
            yield _setting(
                file, client, PermissionKind.SANDBOX_FILESYSTEM, key, item, str(item.value), Effect.WIDENS, tool
            )
    boundary = root.get("readBoundary")
    if boundary is not None:
        effect = Effect.WIDENS if boundary.value == "system" else Effect.NEUTRAL
        yield _setting(
            file,
            client,
            PermissionKind.SANDBOX_FILESYSTEM,
            "readBoundary",
            boundary,
            str(boundary.value),
            effect,
            ToolClass.FILE_READ,
        )
    policy = root.get("networkPolicy")
    if policy is not None and policy.is_map:
        default = policy.get("default")
        if default is not None:
            effect = Effect.WIDENS if default.value == "allow" else Effect.NARROWS
            yield _setting(
                file,
                client,
                PermissionKind.SANDBOX_NETWORK,
                "networkPolicy.default",
                default,
                str(default.value),
                effect,
                ToolClass.NETWORK,
            )
        for key, effect in (("allow", Effect.WIDENS), ("deny", Effect.NARROWS)):
            node = policy.get(key)
            for item in node.elements or () if node is not None else ():
                yield _setting(
                    file,
                    client,
                    PermissionKind.SANDBOX_NETWORK,
                    f"networkPolicy.{key}",
                    item,
                    str(item.value),
                    effect,
                    ToolClass.NETWORK,
                )


def _cursor_cli(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    permissions = root.get("permissions")
    if permissions is not None and permissions.is_map:
        yield from _rules(
            file, client, "permissions.allow", permissions.get("allow"), PermissionKind.ALLOW, _cursor_tool
        )
        yield from _rules(file, client, "permissions.deny", permissions.get("deny"), PermissionKind.DENY, _cursor_tool)
    yield from _mode(file, client, "approvalMode", root.get("approvalMode"), _CURSOR_MODES)
    sandbox = root.get("sandbox")
    if sandbox is not None and sandbox.is_map:
        mode = sandbox.get("mode")
        if mode is not None:
            effect = Effect.WIDENS if str(mode.value).lower() == "disabled" else Effect.NARROWS
            yield _setting(file, client, PermissionKind.SANDBOX, "sandbox.mode", mode, str(mode.value).lower(), effect)
        network = sandbox.get("networkAccess")
        if network is not None:
            effect = Effect.WIDENS if network.value in {True, "allow", "enabled"} else Effect.NARROWS
            yield _setting(
                file,
                client,
                PermissionKind.SANDBOX_NETWORK,
                "sandbox.networkAccess",
                network,
                str(network.value).lower(),
                effect,
                ToolClass.NETWORK,
            )


def _codex(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    approval = root.get("approval_policy")
    if approval is not None and isinstance(approval.value, str):
        yield from _mode(file, client, "approval_policy", approval, _CODEX_APPROVAL)
    elif approval is not None:
        yield _setting(
            file, client, PermissionKind.DEFAULT_MODE, "approval_policy", approval, "granular", Effect.NEUTRAL
        )
    reviewer = root.get("approvals_reviewer")
    if reviewer is not None and reviewer.value == "auto_review":
        yield _setting(file, client, PermissionKind.DEFAULT_MODE, "approvals_reviewer", reviewer, "auto", Effect.WIDENS)
    sandbox = root.get("sandbox_mode")
    if sandbox is not None and isinstance(sandbox.value, str):
        effect = {"danger-full-access": Effect.WIDENS, "read-only": Effect.NARROWS}.get(sandbox.value, Effect.NEUTRAL)
        normalised = {"danger-full-access": "off", "read-only": "read_only", "workspace-write": "workspace_write"}
        yield _setting(
            file,
            client,
            PermissionKind.SANDBOX,
            "sandbox_mode",
            sandbox,
            normalised.get(sandbox.value, sandbox.value),
            effect,
        )
    workspace = root.get("sandbox_workspace_write")
    if workspace is not None and workspace.is_map:
        yield from _flag(
            file,
            client,
            PermissionKind.SANDBOX_NETWORK,
            "sandbox_workspace_write.network_access",
            workspace.get("network_access"),
            True,
        )
        roots = workspace.get("writable_roots")
        for item in roots.elements or () if roots is not None else ():
            yield _setting(
                file,
                client,
                PermissionKind.SANDBOX_FILESYSTEM,
                "sandbox_workspace_write.writable_roots",
                item,
                str(item.value),
                Effect.WIDENS,
                ToolClass.FILE_WRITE,
            )
    servers = root.get("mcp_servers")
    for name, server in servers.items() if servers is not None else ():
        mode = server.get("default_tools_approval_mode") if server.is_map else None
        if mode is not None and str(mode.value).lower() in {"auto", "approve"}:
            yield _setting(
                file,
                client,
                PermissionKind.AUTO_APPROVE,
                f"mcp_servers.{name}.default_tools_approval_mode",
                mode,
                f"{name}:*",
                Effect.WIDENS,
                ToolClass.MCP,
            )
        tools = server.get("tools") if server.is_map else None
        for tool, settings in tools.items() if tools is not None else ():
            approval_mode = settings.get("approval_mode") if settings.is_map else None
            if approval_mode is not None and str(approval_mode.value).lower() in {"auto", "approve"}:
                yield _setting(
                    file,
                    client,
                    PermissionKind.AUTO_APPROVE,
                    f"mcp_servers.{name}.tools.{tool}.approval_mode",
                    approval_mode,
                    f"{name}:{tool}",
                    Effect.WIDENS,
                    ToolClass.MCP,
                )


def _gemini(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    yield from _mode(
        file, client, "general.defaultApprovalMode", root.at("general", "defaultApprovalMode"), _GEMINI_MODES
    )
    tools = root.get("tools")
    if tools is not None and tools.is_map:
        yield from _rules(file, client, "tools.allowed", tools.get("allowed"), PermissionKind.ALLOW, claude_tool_class)
        yield from _rules(file, client, "tools.exclude", tools.get("exclude"), PermissionKind.DENY, claude_tool_class)
        sandbox = tools.get("sandbox")
        if sandbox is not None:
            effect = Effect.WIDENS if sandbox.value is False else Effect.NARROWS
            yield _setting(
                file, client, PermissionKind.SANDBOX, "tools.sandbox", sandbox, str(sandbox.value).lower(), effect
            )
        yield from _flag(
            file,
            client,
            PermissionKind.SANDBOX_NETWORK,
            "tools.sandboxNetworkAccess",
            tools.get("sandboxNetworkAccess"),
            True,
        )
    security = root.get("security")
    if security is not None and security.is_map:
        yield from _flag(
            file,
            client,
            PermissionKind.PROMPT_SKIP,
            "security.folderTrust.enabled",
            security.at("folderTrust", "enabled"),
            False,
        )
        yield from _flag(
            file,
            client,
            PermissionKind.DEFAULT_MODE,
            "security.disableYoloMode",
            security.get("disableYoloMode"),
            False,
        )
        yield from _flag(
            file,
            client,
            PermissionKind.PROMPT_SKIP,
            "security.enablePermanentToolApproval",
            security.get("enablePermanentToolApproval"),
            True,
        )
    servers = root.get("mcpServers")
    for name, server in servers.items() if servers is not None else ():
        trust = server.get("trust") if server.is_map else None
        if trust is not None and trust.value is True:
            yield _setting(
                file,
                client,
                PermissionKind.AUTO_APPROVE,
                f"mcpServers.{name}.trust",
                trust,
                f"{name}:*",
                Effect.WIDENS,
                ToolClass.MCP,
            )
    hooks = root.at("hooksConfig", "enabled")
    yield from _flag(file, client, PermissionKind.HOOK_CONTROL, "hooksConfig.enabled", hooks, True)


def _opencode(file: ParseFile, root: Node, client: str) -> Iterator[PermissionSetting]:
    for key in ("permission", "permissions"):
        node = root.get(key)
        if node is None or not node.is_map:
            continue
        for tool, value in node.items():
            tool_class = claude_tool_class(tool) if tool != "edit" else ToolClass.FILE_WRITE
            if isinstance(value.value, str):
                yield _opencode_action(file, client, f"{key}.{tool}", value, tool, tool_class)
            for pattern, action in value.items():
                if isinstance(action.value, str):
                    yield _opencode_action(
                        file, client, f"{key}.{tool}.{pattern}", action, f"{tool}({pattern})", tool_class
                    )


def _opencode_action(
    file: ParseFile, client: str, key: str, node: Node, rule: str, tool: ToolClass
) -> PermissionSetting:
    kind = {"allow": PermissionKind.ALLOW, "ask": PermissionKind.ASK, "deny": PermissionKind.DENY}.get(
        str(node.value).lower(), PermissionKind.ASK
    )
    effect = Effect.WIDENS if kind is PermissionKind.ALLOW else Effect.NARROWS
    return _setting(file, client, kind, key, node, rule, effect, tool)


def _helpers(file: ParseFile, root: Node) -> tuple[list[Execution], list[Fact]]:
    """Settings that run a program, and the session environment a settings file sets."""
    executions: list[Execution] = []
    facts: list[Fact] = []
    if not root.is_map:
        return executions, facts
    for key in _CLAUDE_HELPERS:
        node = root.get(key)
        if node is not None and isinstance(node.value, str) and node.value.strip():
            executions.append(Execution(node.value, "settings_helper", file.span(node)))
            facts.append(file.fact("helper_command", node, {"key": key, "command": node.value}))
    for path in (
        ("statusLine", "command"),
        ("fileSuggestion", "command"),
        ("tools", "discoveryCommand"),
        ("tools", "callCommand"),
    ):
        node = root.at(*path)
        if node is not None and isinstance(node.value, str) and node.value.strip():
            executions.append(Execution(node.value, "settings_helper", file.span(node)))
            facts.append(file.fact("helper_command", node, {"key": ".".join(path), "command": node.value}))
    env = root.get("env")
    if env is not None and env.is_map:
        facts.append(file.fact("env", env))
    return executions, facts


_READERS: dict[str, Reader] = {
    "claude": _claude,
    "copilot": _copilot,
    "cursor_permissions": _cursor_permissions,
    "cursor_sandbox": _cursor_sandbox,
    "cursor_cli": _cursor_cli,
    "codex": _codex,
    "gemini": _gemini,
    "opencode": _opencode,
}
