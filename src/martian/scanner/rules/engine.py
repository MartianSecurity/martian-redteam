"""The rule engine: run a rule set over one scan and return findings with locations.

- A **pattern** rule matches its regular expressions (compiled with ``re.MULTILINE``) over the
  whole text of every readable file of the kinds it applies to, on the original text or, with
  ``normalise``, on ``text.fold`` of it. Each match is one finding at level 1, quoting the lines
  it spans; a second match starting on the same line is not reported again.
- A **structural** rule tests the capabilities or executions of the artifacts it applies to.
  Each matching fact is one finding at level 2, quoting the lines the fact spans.
- A **code** rule runs its check, which yields matches at level 1 or 2.

A finding from a rule at ``enforce`` maturity is ``gating``: a gate may fail on it. A finding from
a rule at ``warn`` maturity is a hunt finding: reported, and marked ``gating: false``.

A prompt-injection or hidden-text rule that reads instruction files reads a captured MCP tool list as
its decoded strings, not its raw JSON, and reports on the tool list's lines
(``martian.scanner.rules.captured``).

Every match becomes a finding through ``RuleMeta.finding``, which refuses a level above the
rule's declared one. A rule reports at most ``MAX_PER_FILE`` lines of one file; past that it adds
one whole-file finding that says how many more lines matched, so nothing is dropped unsaid.
"""

from __future__ import annotations

import bisect
import itertools
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace

from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Finding
from martian.scanner.rules.captured import captured_texts, placed, reads_captured, virtual_files
from martian.scanner.rules.model import Match, Maturity, Rule, RuleContext, RuleInput, RuleKind, ScanFile
from martian.scanner.rules.text import TextView

MAX_PER_FILE = 50
"""The most findings one rule reports with lines in one file."""


def run_rules(rules: Sequence[Rule], scan: RuleInput, *, min_maturity: Maturity = Maturity.WARN) -> tuple[Finding, ...]:
    """Every finding of every rule at or above ``min_maturity``, ordered by path, line and rule."""
    views: dict[str, TextView] = {}
    cache: dict[object, object] = {}
    findings: dict[tuple[object, ...], Finding] = {}
    captured = captured_texts(scan.files)
    decoded = replace(scan, files=virtual_files(captured))
    raw = frozenset(text.path for text in captured.values())
    for rule in rules:
        if rule.maturity.rank < min_maturity.rank:
            continue
        if captured and reads_captured(rule):
            context = RuleContext(rule, scan, views, cache, skip=raw)
            inside = placed(iter(_matches(rule, RuleContext(rule, decoded, views, cache))), captured, rule.meta.message)
            matches: Iterable[Match] = itertools.chain(_matches(rule, context), inside)
        else:
            matches = _matches(rule, RuleContext(rule, scan, views, cache))
        for match in _capped(rule, matches):
            finding = rule.meta.finding(
                level=match.level,
                path=match.path,
                line_start=match.line_start,
                line_end=match.line_end,
                excerpt=match.excerpt,
                message=match.message,
                severity=match.severity,
                evidence=match.evidence,
                gating=rule.maturity is Maturity.ENFORCE,
            )
            key = (finding.rule_id, finding.path, finding.line_start, finding.line_end, finding.excerpt)
            findings.setdefault(key, finding)
    return tuple(sorted(findings.values(), key=lambda item: (item.path, item.line_start or 0, item.rule_id)))


def _matches(rule: Rule, context: RuleContext) -> Iterable[Match]:
    if rule.kind is RuleKind.PATTERN:
        return _pattern_matches(rule, context)
    if rule.kind is RuleKind.STRUCTURAL:
        return _structural_matches(rule, context)
    if rule.check is None:  # the loader always sets it for a code rule
        raise ValueError(f"{rule.rule_id} is a code rule without a check")
    return rule.check(rule, context)


def _pattern_matches(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """Each pattern over the whole text of each file, one match per line span it covers."""
    for item in context.files():
        view = context.view(item)
        text = view.folded_text if rule.normalise else view.text
        starts = view.line_index(rule.normalise)
        reported: set[int] = set()
        for pattern in rule.patterns:
            for found in pattern.finditer(text):
                first = bisect.bisect_right(starts, found.start())
                if first in reported or _suppressed(context, item, text, starts[first - 1], found.start()):
                    continue
                if rule.exclude and _excluded(rule, text, starts, first):
                    continue
                reported.add(first)
                last = bisect.bisect_right(starts, max(found.start(), found.end() - 1))
                yield Match(item.path, EvidenceLevel.PATTERN, first, last, view.excerpt(first, last))


def _excluded(rule: Rule, text: str, starts: Sequence[int], line: int) -> bool:
    begin = starts[line - 1]
    end = starts[line] - 1 if line < len(starts) else len(text)
    return any(pattern.search(text, begin, end) for pattern in rule.exclude)


def _suppressed(context: RuleContext, item: ScanFile, text: str, line_start: int, start: int) -> bool:
    return context.suppressed(item, text[line_start:start], start - line_start)


def _structural_matches(rule: Rule, context: RuleContext) -> Iterator[Match]:
    select = rule.select
    if select is None:  # the loader always sets it for a structural rule
        raise ValueError(f"{rule.rule_id} is a structural rule without a selector")
    for artifact in context.artifacts():
        view = TextView(artifact.source.path, artifact.source.data)
        if select.fact == "capability":
            for capability in artifact.capabilities:
                if capability.kind is not select.capability:
                    continue
                values = capability.items or (str(capability.value),)
                if any(select.pattern.search(value) for value in values):
                    span = capability.span
                    excerpt = view.excerpt(span.start_line, span.end_line)
                    yield Match(span.path, EvidenceLevel.STRUCTURAL, span.start_line, span.end_line, excerpt)
        else:
            for execution in artifact.executions:
                if select.pattern.search(execution.command):
                    span = execution.span
                    excerpt = view.excerpt(span.start_line, span.end_line)
                    yield Match(span.path, EvidenceLevel.STRUCTURAL, span.start_line, span.end_line, excerpt)


def _capped(rule: Rule, matches: Iterable[Match]) -> Iterator[Match]:
    counts: dict[str, int] = {}
    levels: dict[str, EvidenceLevel] = {}
    for match in matches:
        if match.line_start is None:
            yield match
            continue
        seen = counts.get(match.path, 0)
        counts[match.path] = seen + 1
        if seen < MAX_PER_FILE:
            yield match
        else:
            levels[match.path] = max(levels.get(match.path, match.level), match.level)
    for path, count in sorted(counts.items()):
        extra = count - MAX_PER_FILE
        if extra > 0:
            yield Match(
                path,
                levels[path],
                message=(
                    f"{rule.meta.message} The rule matched {extra} more lines of this file than the "
                    f"{MAX_PER_FILE} listed; they are not listed separately."
                ),
            )
