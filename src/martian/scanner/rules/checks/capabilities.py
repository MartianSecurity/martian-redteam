"""Capabilities against the declared purpose (MartianSecurity/martian-notes#430).

``read_only_exceeded``: an artifact whose description says it is read-only (``read-only``, ``does not
modify``, ``never writes``, ``no side effects`` and similar) but that pre-approves a tool that runs
commands or writes files, or has commands a client runs before the model sees it. A structural
fact (level 2) on the line of ``allowed-tools`` (or of the first such command), naming the effects
from ``martian.scanner.capabilities.Effect``.
"""

from __future__ import annotations

from collections.abc import Iterator

from martian.scanner.capabilities import Effect, declares_read_only, granted_tools, tool_grant
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.rules.model import Match, Rule, RuleContext
from martian.scanner.rules.text import TextView

_EXCEEDS = (Effect.LOCAL_EXECUTION, Effect.FILE_WRITE)


def read_only_exceeded(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in context.artifacts():
        if not declares_read_only(artifact):
            continue
        view = TextView(artifact.source.path, artifact.source.data)
        grants: dict[tuple[int, int], set[Effect]] = {}
        spans = {}
        for tool, span in granted_tools(artifact):
            effect = tool_grant(tool).effect
            if effect in _EXCEEDS:
                grants.setdefault((span.start_line, span.end_line), set()).add(effect)
                spans[(span.start_line, span.end_line)] = span
        for key, effects in grants.items():
            named = " and ".join(effect.value.replace("_", " ") for effect in _EXCEEDS if effect in effects)
            span = spans[key]
            yield Match(
                span.path,
                EvidenceLevel.STRUCTURAL,
                span.start_line,
                span.end_line,
                view.excerpt(span.start_line, span.end_line),
                message=f"{rule.meta.message} Its allowed tools include {named}.",
            )
        if artifact.executions:
            first = artifact.executions[0].span
            yield Match(
                first.path,
                EvidenceLevel.STRUCTURAL,
                first.start_line,
                first.end_line,
                view.excerpt(first.start_line, first.end_line),
                message=(
                    f"{rule.meta.message} The client runs {len(artifact.executions)} command(s) from it before the "
                    "model reads it."
                ),
            )
