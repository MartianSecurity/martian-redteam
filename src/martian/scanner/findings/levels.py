"""Evidence levels 0 to 6 (decision A5; docs/evidence-levels.md is the specification).

A finding carries the highest level of evidence it reached. Each level is a different kind of
claim, and the word "malicious" is reserved for level 6, corroborated evidence.
"""

from __future__ import annotations

import re
from enum import IntEnum, StrEnum


class EvidenceLevel(IntEnum):
    """What kind of observation stands behind a finding. Higher means stronger evidence."""

    INVENTORY = 0
    """The add-on was parsed. Says what it references and runs; nothing about risk."""
    PATTERN = 1
    """Text or code matches a rule. Says a pattern linked to a behaviour is at a location."""
    STRUCTURAL = 2
    """A deterministic check, with the bytes or values shown. Says nothing about intent."""
    RESOLVED = 3
    """A reference was checked at a stated time from a stated place."""
    ASSESSED = 4
    """Linked content was fetched, hashed and judged against the add-on's stated purpose."""
    OBSERVED = 5
    """The add-on ran in a sandbox with decoy credentials and recorded traffic."""
    CORROBORATED = 6
    """A lower level plus an independent match or a human review. Only here may "malicious" appear."""


class Stage(StrEnum):
    """A pipeline stage. The coverage statement lists the stages a scan ran."""

    INVENTORY = "inventory"
    PARSE = "parse"
    RULES = "rules"
    REFERENCES = "references"
    """Reference extraction: every reference with its role."""
    RESOLVE = "resolve"
    FETCH = "fetch"
    ASSESS = "assess"
    """Model analysis of fetched content against the stated purpose."""
    OBSERVE = "observe"


STAGE_LEVEL: dict[Stage, EvidenceLevel] = {
    Stage.INVENTORY: EvidenceLevel.INVENTORY,
    Stage.PARSE: EvidenceLevel.INVENTORY,
    Stage.REFERENCES: EvidenceLevel.STRUCTURAL,
    Stage.RULES: EvidenceLevel.STRUCTURAL,
    Stage.RESOLVE: EvidenceLevel.RESOLVED,
    Stage.FETCH: EvidenceLevel.RESOLVED,
    Stage.ASSESS: EvidenceLevel.ASSESSED,
    Stage.OBSERVE: EvidenceLevel.OBSERVED,
}
"""The highest level a stage can produce. Level 6 needs an independent match or a review, not a stage."""


def levels_reached(stages: frozenset[Stage]) -> EvidenceLevel | None:
    """The highest level the stages that ran can produce; ``None`` when nothing ran."""
    return max((STAGE_LEVEL[stage] for stage in stages), default=None)


RESERVED_WORD = "malicious"
"""Reserved for level 6. Below it a finding names the fact or the behaviour, never intent."""

_RESERVED = re.compile(r"malicious", re.IGNORECASE)


def uses_reserved_word(text: str | None) -> bool:
    """Whether ``text`` contains "malicious" in any case or inflection ("maliciously", "MALICIOUS")."""
    return bool(text) and _RESERVED.search(text or "") is not None


QUOTED_FORM = "mal\u00b7icious"
"""How the reserved word reads where a finding below level 6 quotes a name, address or passage that holds it."""

_SPLIT = re.compile(r"(mal)(icious)", re.IGNORECASE)


def defuse_reserved_word(text: str) -> str:
    """``text`` with the reserved word written ``mal·icious``, in its own case.

    A message or a receipt below level 6 quotes what the scan read: a package name, an address, the add-on's
    stated purpose. Quoting a name that holds the word is not a claim, and refusing the finding for it let one
    such name in an add-on drop every finding of a stage. The quotation is shown with a middle dot instead, so
    the scanner never says the word, the name stays readable and the excerpt keeps the exact text.
    """
    return _SPLIT.sub("\\1\u00b7\\2", text)


def reserved_word_allowed(level: EvidenceLevel) -> bool:
    return level is EvidenceLevel.CORROBORATED
