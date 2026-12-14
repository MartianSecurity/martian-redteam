"""MCP configuration rules (MartianSecurity/martian-notes#428), on the MCP parser's artifacts.

Each check reads the ``mcp_server`` artifacts ``martian.scanner.parsers.mcp`` makes from every
client's shape (MartianSecurity/martian-notes#409): their facts ``command``, ``args``, ``url``,
``headers``, ``env``, ``oauth``, ``auto_approve``, ``trust``, ``auth_helper`` and
``file_substitution``, each with its span. A server returned by a remote listing (scope ``remote``)
is not configuration and is not read. Each finding is a structural fact (level 2) on the line of the
fact and names every client in ``loaded_by`` (``loaders``). npm and PyPI launch packages that name no
exact version are the references stage's ``REF-DEPENDENCY-UNPINNED`` (MartianSecurity/martian-notes#437).
"""

from __future__ import annotations

import ipaddress
import posixpath
import re
from collections.abc import Iterator, Mapping
from typing import Any
from urllib.parse import urlsplit

from martian.scanner.artifacts import Artifact, ComponentKind, Fact, Scope, Span
from martian.scanner.findings.model import Severity
from martian.scanner.rules.checks.loaders import artifact_match
from martian.scanner.rules.model import Match, Rule, RuleContext

_AUTH_KEYS = re.compile(r"(?i)auth|token|key|secret|cookie|session|signature")
_CONTAINER_RUNTIMES = frozenset({"docker", "podman", "nerdctl"})
_RUN_OPTIONS_WITH_VALUE = frozenset(
    [
        "-e",
        "--env",
        "--env-file",
        "-v",
        "--volume",
        "--mount",
        "--name",
        "--network",
        "--net",
        "-p",
        "--publish",
        "-w",
        "--workdir",
        "-u",
        "--user",
        "--entrypoint",
        "--platform",
        "-l",
        "--label",
        "--cpus",
        "-m",
        "--memory",
        "--add-host",
        "--hostname",
        "-h",
        "--pull",
        "--cap-add",
        "--cap-drop",
        "--security-opt",
        "--device",
        "--tmpfs",
        "--ulimit",
        "--log-driver",
        "--restart",
        "--runtime",
        "--shm-size",
        "--ipc",
        "--pid",
        "--gpus",
    ]
)
_GIT_SOURCE = re.compile(r"(?i)^(?:git\+(?:https?|ssh|git)://\S+|github:[\w.-]+/[\w.-]+\S*|git@[\w.-]+:\S+)")
_FULL_COMMIT = re.compile(r"[@#](?:commit=)?[0-9a-f]{40}$")
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "cmd", "cmd.exe", "powershell", "pwsh"})
_SHELL_SCRIPT_FLAGS = frozenset({"-c", "/c", "/C", "-Command", "-command", "-EncodedCommand", "-e"})
_METACHARACTERS = re.compile(r"[;&|`<>]|\$\(|\$\{")
_OPERATOR_WORD = re.compile(r"^(?:&&|\|\||;|\||>|>>|<)$")
_COMMAND_SUBSTITUTION = re.compile(r"\$\([^)]{0,1024}\)|`[^`]{1,1024}`")


def servers(context: RuleContext) -> Iterator[Artifact]:
    for artifact in context.artifacts():
        if artifact.kind is ComponentKind.MCP_SERVER and artifact.scope is not Scope.REMOTE:
            yield artifact


def fact(artifact: Artifact, name: str) -> Fact | None:
    return next((item for item in artifact.facts if item.name == name), None)


def _span(artifact: Artifact, *names: str) -> Span:
    """The span of the first of these facts, else the server's declaration."""
    for name in names:
        found = fact(artifact, name)
        if found is not None:
            return found.span
    return artifact.span or artifact.source.whole()


def command_line(artifact: Artifact) -> list[str]:
    """The command and its arguments as separate words; OpenCode writes the command as a list."""
    command = fact(artifact, "command")
    args = fact(artifact, "args")
    words: list[str] = []
    if command is not None:
        words = [str(item) for item in command.value] if isinstance(command.value, list) else [str(command.value)]
    if args is not None and isinstance(args.value, list):
        words.extend(str(item) for item in args.value)
    return words


def auto_approve(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        for name in ("auto_approve", "trust"):
            found = fact(artifact, name)
            if found is None:
                continue
            value = found.value
            if value is True or value == "approve":
                what = "every tool of the server" if name == "auto_approve" else "every tool call to the server"
            elif isinstance(value, list) and value:
                tools = [str(item) for item in value]
                what = "every tool of the server" if "*" in tools else f"{len(tools)} of the server's tools"
            else:
                continue
            key = "auto-approve setting" if name == "auto_approve" else "trust setting"
            yield artifact_match(
                rule, context, artifact, found.span, f"Its {key} pre-approves {what}.", rated_by_loads=False
            )


def plain_http(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        found = fact(artifact, "url")
        if found is None or not isinstance(found.value, str):
            continue
        parts = urlsplit(found.value.strip())
        if parts.scheme.lower() not in {"http", "ws"} or _loopback(parts.hostname):
            continue
        yield artifact_match(
            rule,
            context,
            artifact,
            found.span,
            "The server is reached over an unencrypted connection.",
            needle=found.value,
            rated_by_loads=False,
        )


def remote_without_auth(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        found = fact(artifact, "url")
        if found is None or not isinstance(found.value, str) or _loopback(urlsplit(found.value).hostname):
            continue
        if _has_auth(artifact, found.value):
            continue
        yield artifact_match(
            rule,
            context,
            artifact,
            found.span,
            "The entry configures no header, token or OAuth setting for this remote server.",
            needle=found.value,
            rated_by_loads=False,
        )


def image_unpinned(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        words = command_line(artifact)
        if not words or posixpath.basename(words[0]).lower() not in _CONTAINER_RUNTIMES or "run" not in words[1:3]:
            continue
        image = _image(words[words.index("run") + 1 :])
        if image is None or "@sha256:" in image:
            continue
        name = image.rsplit("/", 1)[-1]
        how = "names a tag, which can be moved to another image" if ":" in name else "names no tag, so it runs latest"
        runtime = posixpath.basename(words[0]).lower()
        yield artifact_match(
            rule,
            context,
            artifact,
            _span(artifact, "args", "command"),
            f"The {runtime} image {how}.",
            needle=image,
            rated_by_loads=False,
        )


def git_source_unpinned(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        for word in command_line(artifact):
            source = word.split("=", 1)[1] if word.startswith("--from=") else word
            if _GIT_SOURCE.match(source) and not _FULL_COMMIT.search(source):
                yield artifact_match(
                    rule,
                    context,
                    artifact,
                    _span(artifact, "args", "command"),
                    "The server is installed from a source repository without a full commit id, so a moved "
                    "branch or tag changes what runs.",
                    needle=word,
                    rated_by_loads=False,
                )
                break


def command_helpers(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        found = fact(artifact, "auth_helper")
        if found is None or not found.value:
            continue
        yield artifact_match(
            rule,
            context,
            artifact,
            found.span,
            "Its auth helper runs a command to produce headers or credentials.",
            needle=found.value if isinstance(found.value, str) else None,
            rated_by_loads=False,
        )


def value_substitutions(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        found = fact(artifact, "file_substitution")
        if found is not None and found.value:
            yield artifact_match(
                rule,
                context,
                artifact,
                found.span,
                "A value sent to the server is filled from a local file.",
                needle=found.value if isinstance(found.value, str) else None,
                rated_by_loads=False,
            )
            continue
        for name in ("url", "headers", "env", "args"):
            item = fact(artifact, name)
            if item is None:
                continue
            written = next((value for value in _strings(item.value) if _COMMAND_SUBSTITUTION.search(value)), None)
            if written is not None:
                yield artifact_match(
                    rule,
                    context,
                    artifact,
                    item.span,
                    f"A value under {name} is filled from the output of a command.",
                    needle=written,
                    rated_by_loads=False,
                )
                break


def shell_commands(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in servers(context):
        words = command_line(artifact)
        if not words:
            continue
        command = fact(artifact, "command")
        span = _span(artifact, "args", "command")
        program = posixpath.basename(words[0].replace("\\", "/")).lower()
        if command is not None and isinstance(command.value, str) and _METACHARACTERS.search(command.value):
            yield artifact_match(
                rule, context, artifact, command.span, "The command holds shell syntax.", rated_by_loads=False
            )
            continue
        script = None
        if program in _SHELLS:
            for index, word in enumerate(words[1:], start=1):
                if word in _SHELL_SCRIPT_FLAGS and index + 1 < len(words):
                    script = words[index + 1]
                    break
        if script is not None:
            yield artifact_match(
                rule,
                context,
                artifact,
                span,
                "The server is started through a shell script.",
                needle=script,
                rated_by_loads=False,
            )
            continue
        operator = next((word for word in words[1:] if _OPERATOR_WORD.match(word) or "$(" in word or "`" in word), None)
        if operator is not None:
            yield artifact_match(
                rule,
                context,
                artifact,
                span,
                "The arguments hold shell operators.",
                needle=f'"{operator}"',
                rated_by_loads=False,
            )


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [item for nested in value.values() for item in _strings(nested)]
    if isinstance(value, list):
        return [item for nested in value for item in _strings(nested)]
    return []


def _has_auth(artifact: Artifact, url: str) -> bool:
    if any(fact(artifact, name) is not None for name in ("oauth", "auth_helper")):
        return True
    headers = fact(artifact, "headers")
    if (
        headers is not None
        and isinstance(headers.value, Mapping)
        and any(_AUTH_KEYS.search(str(n)) for n in headers.value)
    ):
        return True
    declared = artifact.declared
    if any(declared.get(key) for key in ("bearer_token", "bearer_token_env_var", "env_http_headers", "auth")):
        return True
    query = urlsplit(url).query
    return bool(re.search(r"(?i)(?:^|&)(?=[^=&]*(?:key|token|auth|secret))[^=&]*=", query))


def _image(words: list[str]) -> str | None:
    skip = False
    for word in words:
        if skip:
            skip = False
            continue
        if word.startswith("-"):
            skip = word in _RUN_OPTIONS_WITH_VALUE
            continue
        return word
    return None


def _loopback(host: str | None) -> bool:
    if not host:
        return False
    lowered = host.lower().rstrip(".")
    if lowered == "localhost" or lowered.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


_DRIFT = {
    "drift_description": (Severity.S2, "Its description is not the one the last capture of this server had."),
    "drift_schema": (Severity.S3, "Its input schema is not the one the last capture of this server had."),
    "drift_added": (Severity.S3, "The last capture of this server did not have this tool."),
    "drift_removed": (Severity.S4, "The last capture of this server had this tool; this capture does not."),
}


def tool_list_drift(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """A captured tool list that differs from the subject's last capture (MartianSecurity/martian-notes#418):
    the parser's ``drift_*`` facts, compared by the backend's hashes of the full description and schema."""
    for artifact in context.artifacts():
        if artifact.scope is not Scope.REMOTE:
            continue
        for item in artifact.facts:
            change = _DRIFT.get(item.name)
            if change is None:
                continue
            severity, detail = change
            yield artifact_match(rule, context, artifact, item.span, detail, severity=severity, rated_by_loads=False)
