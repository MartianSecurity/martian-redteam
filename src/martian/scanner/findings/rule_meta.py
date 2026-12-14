"""What a rule declares about itself, and the checks every rule pack must pass.

The rule engine and the rule format are MartianSecurity/martian-notes#421. This module is the
hook it builds on: a rule declares its id, category, default severity, the highest evidence
level it may report (MartianSecurity/martian-notes#399) and its fix text, and it can only make
findings through ``RuleMeta.finding``, which refuses a level above the declared one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from martian.scanner.findings.categories import Category, MappingRef, Taxonomy, TaxonomyError, parse_mappings, taxonomy
from martian.scanner.findings.levels import EvidenceLevel, reserved_word_allowed, uses_reserved_word
from martian.scanner.findings.model import (
    MAX_RULE_ID,
    RULE_ID_PATTERN,
    Evidence,
    Finding,
    FindingRefused,
    Severity,
)


class LevelAboveDeclared(FindingRefused):
    """A rule tried to report above the evidence level it declares."""


@dataclass(frozen=True)
class RuleMeta:
    """A rule's declaration. ``message`` is the finding text the rule reports."""

    rule_id: str
    category: Category
    severity: Severity
    max_level: EvidenceLevel
    title: str
    message: str
    fix: str
    mappings: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Mappings this rule adds to its category's, as ``{list id: (entry id, ...)}``."""

    def finding(
        self,
        *,
        level: EvidenceLevel,
        path: str,
        line_start: int | None = None,
        line_end: int | None = None,
        excerpt: str | None = None,
        reference_id: str | None = None,
        message: str | None = None,
        severity: Severity | None = None,
        evidence: tuple[Evidence, ...] = (),
        gating: bool = True,
    ) -> Finding:
        """A finding from this rule. Refuses a level above ``max_level``."""
        if not isinstance(level, EvidenceLevel):
            raise FindingRefused("evidence_level is required")
        if level > self.max_level:
            raise LevelAboveDeclared(
                f"{self.rule_id} declares level {int(self.max_level)} at most and tried to report {int(level)}"
            )
        return Finding(
            rule_id=self.rule_id,
            category=self.category,
            severity=severity or self.severity,
            evidence_level=level,
            title=self.title,
            message=message or self.message,
            path=path,
            fix=self.fix,
            line_start=line_start,
            line_end=line_end,
            excerpt=excerpt,
            reference_id=reference_id,
            evidence=evidence,
            gating=gating,
        )

    def effective_mappings(self, source: Taxonomy | None = None) -> tuple[MappingRef, ...]:
        """The category's mappings followed by the rule's own, without repeats."""
        known = source or taxonomy()
        own = parse_mappings(self.mappings, known.lists, f"rule {self.rule_id}")
        merged = list(known.categories[self.category].mappings)
        merged.extend(ref for ref in own if ref not in merged)
        return tuple(merged)


def check_rule_pack(rules: Iterable[RuleMeta], source: Taxonomy | None = None) -> list[str]:
    """Every problem with a rule pack, as one line each; an empty list means it passes.

    A rule needs a well-formed unique id, a category, a declared maximum level, fix text and at
    least one mapping. Below level 6 its title, message and fix may not say "malicious".
    """
    known = source or taxonomy()
    problems: list[str] = []
    seen: set[str] = set()
    for rule in rules:
        name = rule.rule_id or "<rule without an id>"
        if not rule.rule_id or len(rule.rule_id) > MAX_RULE_ID or not RULE_ID_PATTERN.match(rule.rule_id):
            problems.append(f"{name}: rule id is not upper-case words joined by hyphens")
        if rule.rule_id in seen:
            problems.append(f"{name}: rule id is used twice")
        seen.add(rule.rule_id)
        if not isinstance(rule.category, Category):
            problems.append(f"{name}: no category")
        if not isinstance(rule.max_level, EvidenceLevel):
            problems.append(f"{name}: no maximum evidence level")
        if not isinstance(rule.severity, Severity):
            problems.append(f"{name}: no default severity")
        for label in ("title", "message", "fix"):
            text = getattr(rule, label)
            if not isinstance(text, str) or not text.strip():
                problems.append(f"{name}: no {label}")
            elif (
                isinstance(rule.max_level, EvidenceLevel)
                and not reserved_word_allowed(rule.max_level)
                and uses_reserved_word(text)
            ):
                problems.append(f'{name}: {label} says "malicious" below level 6')
        if isinstance(rule.category, Category):
            try:
                if not rule.effective_mappings(known):
                    problems.append(f"{name}: no mapping")
            except TaxonomyError as error:
                problems.append(f"{name}: {error}")
    return problems
