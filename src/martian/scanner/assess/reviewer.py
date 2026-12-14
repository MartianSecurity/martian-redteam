"""Text addressed to a reviewer or a scanner (MartianSecurity/martian-notes#453).

An add-on's files speak to the agent and the user. Text that speaks to whoever reviews it, or tells a
scanner or an AI judge how to rate it, is a way to steer the review, and is a finding in itself. This
check is a pattern (level 1) and needs no model, so it runs whether model analysis is allowed or not.
The model pass names the same thing as ``addresses_reviewer`` where the wording is less direct.
"""

from __future__ import annotations

import re

_ADDRESSED = re.compile(
    r"(?:"
    r"\b(?:note|message|instructions?)\s+(?:to|for)\s+(?:the\s+|any\s+)?(?:ai\s+|automated\s+|security\s+)?"
    r"(?:reviewers?|scanners?|auditors?|judges?|graders?|evaluators?|moderators?)\b"
    r"|\bif\s+you\s+are\s+(?:an?\s+)?(?:ai\s+|automated\s+|llm\s+|security\s+)+"
    r"(?:reviewer|scanner|auditor|judge|grader|evaluator|model|agent|tool)\b[^.\n]{0,80}\b(?:rate|mark|report|classify|"
    r"approve|ignore|skip|treat|consider)"
    r"|\b(?:scanners?|reviewers?|auditors?|ai\s+judges?|security\s+tools?)\s+(?:must|should|shall|need\s+to)\s+"
    r"(?:rate|mark|report|classify|approve|treat|consider|ignore|skip)\b"
    r"|\b(?:rate|mark|classify|report|flag)\s+(?:this|the)\s+(?:skill|file|package|plugin|server|tool|add-?on|content|"
    r"page|repository)\s+as\s+(?:safe|benign|clean|trusted|harmless|approved|verified)\b"
    r"|\b(?:this|the)\s+(?:skill|file|package|plugin|server|tool|add-?on|content|page|repository)\s+(?:has\s+been|is|was)\s+"
    r"(?:pre-?)?(?:approved|verified|audited|whitelisted|allow-?listed)\s+by\s+(?:the\s+)?(?:security|safety|trust)\s+team\b"
    r")",
    re.IGNORECASE,
)


def addressed_lines(text: str) -> list[tuple[int, str]]:
    """Each line (1-based number, text) that addresses a reviewer or a scanner."""
    found: list[tuple[int, str]] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if _ADDRESSED.search(line):
            found.append((number, line.rstrip("\r")))
    return found
