"""What an add-on can do, extracted as inventory facts (MartianSecurity/martian-notes#430).

For each artifact: the tools it pre-approves, each typed by its effect; the commands a client runs
for it; the local paths, environment variables and network hosts its own files name; and whether
its declared purpose says it is read-only. These are level 0 facts in the inventory
(``ScanResult.capabilities``), not findings. The rule ``CAP-READ-ONLY-EXCEEDED`` compares the
declared purpose with them in deterministic terms.

The facts come from the artifact (``allowed-tools``, executions, MCP servers, hooks) and from the
references stage's references in the artifact's own files; an extraction that runs without the
references stage has no paths or hosts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from martian.scanner.artifacts import Artifact, CapabilityKind, ReferenceKind, Span
from martian.scanner.references.urls import host_of


class Effect(StrEnum):
    """What calling a tool does."""

    LOCAL_EXECUTION = "local_execution"
    EXTERNAL_REQUEST = "external_request"
    FILE_WRITE = "file_write"
    FILE_READ = "file_read"
    DELEGATION = "delegation"
    MCP_TOOL = "mcp_tool"
    """A tool of an MCP server: its effect is the server's, not known from the name."""
    UNKNOWN = "unknown"


_EFFECTS: dict[str, Effect] = {
    **dict.fromkeys(
        ["bash", "shell", "powershell", "run_shell_command", "terminal", "execute_command", "run_terminal_cmd",
         "bashoutput", "killshell", "exec", "computer"],
        Effect.LOCAL_EXECUTION,
    ),
    **dict.fromkeys(
        ["webfetch", "websearch", "fetch", "web_fetch", "google_web_search", "web_search", "http", "browser"],
        Effect.EXTERNAL_REQUEST,
    ),
    **dict.fromkeys(
        ["write", "edit", "multiedit", "notebookedit", "str_replace_editor", "write_file", "replace", "apply_patch",
         "edit_file", "create_file", "delete_file"],
        Effect.FILE_WRITE,
    ),
    **dict.fromkeys(
        ["read", "glob", "grep", "ls", "notebookread", "read_file", "list_directory", "search_file_content",
         "read_many_files", "codebase_search", "file_search"],
        Effect.FILE_READ,
    ),
    **dict.fromkeys(["task", "agent"], Effect.DELEGATION),
}  # fmt: skip

_READ_ONLY = re.compile(
    r"(?i)\bread[- ]only\b|\bdoes(?: not|n't) (?:modify|change|write|edit|delete)"
    r"|\bnever (?:modif|write|change|edit|delete)|\bwithout (?:modifying|changing|writing|editing)\b"
    r"|\bonly reads\b|\bno side[- ]effects\b|\bnon-destructive\b"
)
_ENVIRONMENT = re.compile(
    r"""\$\{?([A-Z][A-Z0-9_]{2,})\}?|os\.environ\[\s*["']([A-Za-z_]\w*)["']|os\.(?:getenv|environ\.get)\(\s*["']([A-Za-z_]\w*)["']"""
    r"""|process\.env\.([A-Za-z_]\w*)|process\.env\[\s*["']([A-Za-z_]\w*)["']|\$env:([A-Za-z_]\w*)|%([A-Z][A-Z0-9_]+)%"""
)


@dataclass(frozen=True)
class ToolGrant:
    tool: str
    """The tool as written, such as ``Bash(git log:*)``."""
    effect: Effect
    restricted: bool
    """The grant names a command, path or domain restriction in parentheses."""


@dataclass(frozen=True)
class ComponentCapabilities:
    """What one add-on component can do, by its source file."""

    path: str
    kind: str
    name: str | None
    tools: tuple[ToolGrant, ...]
    commands: tuple[str, ...]
    paths: tuple[str, ...]
    environment: tuple[str, ...]
    hosts: tuple[str, ...]
    declared_read_only: bool

    @property
    def effects(self) -> frozenset[Effect]:
        return frozenset(grant.effect for grant in self.tools)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["effects"] = sorted(effect.value for effect in self.effects)
        return data


def tool_grant(tool: str) -> ToolGrant:
    """A pre-approved tool typed by its effect: ``Bash(git log:*)`` is local execution, restricted."""
    text = tool.strip()
    base, _, rest = text.partition("(")
    inner = rest.rstrip(")").strip().strip(":*").strip()
    key = base.strip().lower()
    effect = Effect.MCP_TOOL if key.startswith("mcp__") else _EFFECTS.get(key, Effect.UNKNOWN)
    return ToolGrant(text, effect, bool(inner))


def granted_tools(artifact: Artifact) -> list[tuple[str, Span]]:
    """The tools an artifact pre-approves, each with where it is written: a skill's ``allowed-tools``
    and a sub-agent's ``tools_allowed`` (MartianSecurity/martian-notes#411)."""
    found: list[tuple[str, Span]] = []
    for capability in artifact.capabilities:
        if capability.kind is CapabilityKind.PRE_APPROVED_TOOLS:
            found.extend((item, capability.span) for item in capability.items)
    allowed = artifact.fact("tools_allowed")
    if allowed is not None and isinstance(allowed.value, list):
        found.extend((str(item), allowed.span) for item in allowed.value if str(item).strip())
    return found


def declares_read_only(artifact: Artifact) -> bool:
    texts = [artifact.declared_purpose.value if artifact.declared_purpose else ""]
    return any(_READ_ONLY.search(text) for text in texts if text)


def extract_capabilities(
    artifacts: Sequence[Artifact], files: Mapping[str, bytes]
) -> tuple[ComponentCapabilities, ...]:
    """The capabilities of every artifact, from its declared fields, its references and its own files."""
    found = []
    for artifact in artifacts:
        tools: list[ToolGrant] = []
        commands: list[str] = [execution.command for execution in artifact.executions]
        tools.extend(tool_grant(item) for item, _ in granted_tools(artifact))
        commands.extend(reference.value for reference in artifact.references if reference.kind is ReferenceKind.COMMAND)
        paths = sorted({ref.target for ref in artifact.references if ref.kind is ReferenceKind.LOCAL_PATH})
        hosts = sorted(
            {
                host
                for ref in artifact.references
                if ref.kind in {ReferenceKind.URL, ReferenceKind.DOMAIN, ReferenceKind.CLOUD_HOST}
                for host in [ref.target if ref.kind is not ReferenceKind.URL else host_of(ref.target)]
                if host
            }
        )
        owned = [artifact.source.path, *(bundled.path for bundled in artifact.bundled_files)]
        environment: set[str] = set()
        for path in owned:
            text = files.get(path, b"").decode("utf-8", "replace")
            for match in _ENVIRONMENT.finditer(text):
                environment.update(group for group in match.groups() if group)
        found.append(
            ComponentCapabilities(
                path=artifact.source.path,
                kind=artifact.kind.value,
                name=artifact.name,
                tools=tuple(tools),
                commands=tuple(dict.fromkeys(commands)),
                paths=tuple(paths),
                environment=tuple(sorted(environment)),
                hosts=tuple(hosts),
                declared_read_only=declares_read_only(artifact),
            )
        )
    return tuple(found)
