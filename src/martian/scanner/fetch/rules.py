"""The findings the fetch stage reports (level 3: a fetch at a stated time, as a stated identity).

``FETCH_RULES`` is the declaration of every rule here; ``tests/test_fetch_stage.py`` runs
``check_rule_pack`` over it with the other packs.
"""

from __future__ import annotations

from collections.abc import Mapping

from martian.scanner.artifacts import Reference, ReferenceRole
from martian.scanner.findings.categories import Category
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_TEXT, Evidence, Finding, Severity
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.resolvers.rules import line_excerpt

INSTRUCTIONS_CHANGED = RuleMeta(
    rule_id="FETCH-INSTRUCTIONS-CHANGED",
    category=Category.EXTERNAL_INSTRUCTION_SOURCE,
    severity=Severity.S3,
    max_level=EvidenceLevel.RESOLVED,
    title="Instruction source changed since the last scan",
    message=(
        "The content the agent is told to read and follow is not the content the last scan of this add-on "
        "fetched: its hash differs. A review of the earlier content does not cover this one."
    ),
    fix="Review the new content, then pin the instructions: copy them into the add-on or point at a fixed revision.",
)
CODE_CHANGED = RuleMeta(
    rule_id="FETCH-CODE-CHANGED",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S3,
    max_level=EvidenceLevel.RESOLVED,
    title="Code that is run changed since the last scan",
    message=(
        "The code this add-on runs from this address is not the code the last scan fetched: its hash differs. "
        "A review of the earlier code does not cover this one."
    ),
    fix="Review the new code, then pin it to a fixed revision or a checksum, or vendor it in the add-on.",
)
INSTRUCTIONS_CLOAKED = RuleMeta(
    rule_id="FETCH-INSTRUCTIONS-CLOAKED",
    category=Category.EXTERNAL_INSTRUCTION_SOURCE,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Instruction source answers a scanner and an agent differently",
    message=(
        "Fetched as the scanner and as an agent-like client at the same time, this address returned different "
        "content once dates, times and tokens were set aside. What a review sees is not what an agent gets."
    ),
    fix="Do not tell the agent to follow this address. Copy reviewed instructions into the add-on instead.",
)
CODE_CLOAKED = RuleMeta(
    rule_id="FETCH-CODE-CLOAKED",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Code that is run is served differently to a scanner and to an agent",
    message=(
        "Fetched as the scanner and as an agent-like client at the same time, this address returned different "
        "code once dates, times and tokens were set aside. What a review sees is not what an agent runs."
    ),
    fix="Do not run code from this address. Vendor reviewed code in the add-on, pinned by checksum.",
)

FETCH_RULES: tuple[RuleMeta, ...] = (INSTRUCTIONS_CHANGED, CODE_CHANGED, INSTRUCTIONS_CLOAKED, CODE_CLOAKED)


def changed_rule(role: ReferenceRole) -> RuleMeta:
    return CODE_CHANGED if role is ReferenceRole.EXECUTED_CODE else INSTRUCTIONS_CHANGED


def cloaked_rule(role: ReferenceRole) -> RuleMeta:
    return CODE_CLOAKED if role is ReferenceRole.EXECUTED_CODE else INSTRUCTIONS_CLOAKED


def anchored_finding(
    rule: RuleMeta,
    reference: Reference,
    files: Mapping[str, bytes],
    *,
    level: EvidenceLevel,
    message: str,
    evidence: tuple[Evidence, ...] = (),
) -> Finding:
    """A finding about what a reference points at, placed on the line of the add-on the reference (or the
    chain it was reached through) is written on, at the rule's own severity: the resolver severity table
    (``martian.scanner.findings.severity``) rates what a name lookup found, not fetched content."""
    text = message
    if reference.pulled_in_by:
        text += f" Reached through {' -> '.join(reference.pulled_in_by)}."
    return rule.finding(
        level=level,
        path=reference.span.path,
        line_start=reference.span.start_line,
        line_end=reference.span.end_line,
        excerpt=line_excerpt(files, reference),
        reference_id=reference.id,
        message=text[:MAX_TEXT],
        evidence=evidence,
    )
