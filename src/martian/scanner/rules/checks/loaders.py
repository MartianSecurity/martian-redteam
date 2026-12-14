"""What the configuration rules say about the clients that load an artifact, and where.

Every artifact a parser makes carries ``loaded_by``: one ``ClientLoad`` per client, with the approval
the client asks for and what its headless run does (``martian.scanner.parsers.clients`` and
``parsers/data/clients.toml``). A finding names every one of those clients by its display name.

Severity is the rule's, raised one step when a client loads the artifact with no prompt at all
(Cursor ships Workspace Trust off), and one more when the repository is used by a coding agent in
CI and a loading client's headless run skips the prompt it would ask (plan section 8, item 11:
``claude -p`` and the Agent SDK treat the folder as trusted). The scan is marked that way by
``RuleInput.agent_in_ci`` (``scan --agent-in-ci``), or by a CI file in the scan that runs a coding
agent headless.

Messages are rule text plus client names and key names from the client map and the rule's own
vocabulary; scanned values appear only in the excerpt.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from martian.scanner.artifacts import Approval, Artifact, ClientLoad, Span
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Severity
from martian.scanner.findings.severity import UNPROMPTED_NOTE
from martian.scanner.parsers.clients import client_map
from martian.scanner.rules.model import Match, Rule, RuleContext
from martian.scanner.rules.text import TextView, bounded, printable

_SEVERITY_ORDER = (Severity.S1, Severity.S2, Severity.S3, Severity.S4, Severity.S5)
_HEADLESS = re.compile(
    r"anthropics/claude-code(?:-base)?-action|openai/codex-action|google-github-actions/run-gemini-cli|"
    r"\bclaude\s+(?:[^\n|;&]{0,400}\s)?(?:-p|--print)\b|\bcodex\s+exec\b|\bgemini\s+(?:[^\n|;&]{0,400}\s)?(?:-p|--prompt|--yolo)\b|"
    r"\bcursor-agent\s+(?:[^\n|;&]{0,400}\s)?(?:-p|--print)\b|\bcopilot\s+(?:[^\n|;&]{0,400}\s)?(?:-p|--prompt)\b|"
    r"\bopencode\s+run\b|claude_agent_sdk|@anthropic-ai/claude-agent-sdk"
)
_CI_FILES = re.compile(
    r"(?:^|/)(?:\.github/workflows/[^/]+\.ya?ml|\.gitlab-ci\.ya?ml|\.circleci/config\.ya?ml|azure-pipelines\.ya?ml|"
    r"bitbucket-pipelines\.ya?ml|Jenkinsfile|\.buildkite/[^/]+\.ya?ml)$"
)


def client_name(client_id: str) -> str:
    client = client_map().clients.get(client_id)
    return client.name if client is not None else client_id


def client_names(loads: Iterable[ClientLoad]) -> str:
    """Every client that loads the artifact, by display name, in a sentence."""
    names = sorted({client_name(load.client) for load in loads})
    if not names:
        return "no client in the client path map"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def agent_in_ci(context: RuleContext) -> bool:
    """The scan is marked as used by a coding agent in CI, or one of its CI files runs an agent headless."""
    if context.scan.agent_in_ci:
        return True
    key = ("agent_in_ci",)
    if key not in context.cache:
        context.cache[key] = any(
            _CI_FILES.search(item.path.split("!/")[-1]) and _HEADLESS.search(item.data.decode("utf-8", "replace"))
            for item in context.all_files
            if item.opaque is None
        )
    return bool(context.cache[key])


def raised(base: Severity, loads: Iterable[ClientLoad], headless: bool) -> Severity:
    loads = tuple(loads)
    steps = int(any(load.approval is Approval.NONE for load in loads))
    steps += int(headless and any(load.without_approval for load in loads))
    return _SEVERITY_ORDER[max(0, _SEVERITY_ORDER.index(base) - steps)]


def load_note(loads: Iterable[ClientLoad], headless: bool) -> str:
    """Which clients load it with no prompt, and, in CI, which skip their prompt headless."""
    loads = tuple(loads)
    note = f" Loaded by {client_names(loads)}."
    unprompted = [load for load in loads if load.approval is Approval.NONE]
    if unprompted:
        verb = "loads" if len({load.client for load in unprompted}) == 1 else "load"
        note += f" {client_names(unprompted)} {verb}{UNPROMPTED_NOTE}"
    if headless:
        skipping = [load for load in loads if load.without_approval]
        if skipping:
            note += f" This repository is used by a coding agent in CI, where {client_names(skipping)} ask nobody."
    return note


def line_of(artifact: Artifact, span: Span, needle: str | None = None) -> int:
    """The line of ``needle`` inside ``span`` (a value inside a multi-line block), or the span's first line."""
    if needle:
        data = artifact.source.data
        for written in (needle, needle.replace("\\", "\\\\").replace('"', '\\"')):
            at = data.find(written.encode("utf-8", "surrogateescape"), span.start_offset, span.end_offset)
            if at != -1:
                return data.count(b"\n", 0, at) + 1
    return span.start_line


def artifact_match(
    rule: Rule,
    context: RuleContext,
    artifact: Artifact,
    span: Span,
    detail: str,
    *,
    needle: str | None = None,
    severity: Severity | None = None,
    rated_by_loads: bool = True,
) -> Match:
    """A finding on the line of ``needle`` in ``span``, naming the artifact's clients.

    With ``rated_by_loads`` the severity rises for clients that load without a prompt and for a
    headless run in CI (``raised``); otherwise it is ``severity`` or the rule's.
    """
    line = line_of(artifact, span, needle)
    headless = agent_in_ci(context)
    base = severity or rule.meta.severity
    level = raised(base, artifact.loaded_by, headless) if rated_by_loads else base
    # The artifact's own bytes: a component read from a captured tool list is not a scanned file.
    excerpt = bounded(printable(TextView(artifact.source.path, artifact.source.data).line(line)))
    return Match(
        span.path,
        EvidenceLevel.STRUCTURAL,
        line,
        line,
        excerpt,
        message=f"{rule.meta.message} {detail}{load_note(artifact.loaded_by, headless)}",
        severity=level,
    )
