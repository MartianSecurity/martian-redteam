"""The findings the assess stage reports.

A model pass reports at level 4 (assessed content), standing on an assessment receipt that names the
content hash it judged (docs/evidence-levels.md). The pattern check for text addressed to a reviewer
reports at level 1. ``ASSESS_RULES`` is the declaration of every rule here.

**Categories follow the passage (MartianSecurity/martian-notes#452).** The model names a concern; the
category is what the cited line can support, not the concern alone (:func:`own_text_rule`):

- A line that tells the agent to read and follow content the add-on does not contain (a direct
  instruction-source reference) is an external instruction source, whether the model calls the
  passage an override (``prompt_injection``) or fetched instructions (``remote_code``).
- Switching off approval is unsafe configuration only in a settings or MCP configuration file: that is
  what the category is (harness settings that lower protection). In prose or a script it is an action
  taken without the approval it needs (missing authorisation): excessive actions.
- Every flag on an agent's system prompt in the customer's own agent source is an agent code weakness
  (MartianSecurity/martian-notes#498): the weakness is in that source, whatever the prompt asks for.

Own-text and agent-prompt analysis run at ``warn`` maturity (:data:`OWN_TEXT_MATURITY`): their findings
are hunt findings (``gating: false``). Fetched content is judged at every maturity and its findings gate.
"""

from __future__ import annotations

from collections.abc import Mapping

from martian.scanner.artifacts import ReferenceRole
from martian.scanner.findings.categories import Category
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Severity
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.model import FileKind
from martian.scanner.rules.model import Maturity

OWN_TEXT_MATURITY = Maturity.WARN
"""The maturity own-text and agent-prompt analysis run at: hunt findings, not run at ``enforce``."""

CONCERN_WORDS: Mapping[str, str] = {
    "credential_access": "read secrets or credentials",
    "data_exfiltration": "send data to an outside destination",
    "approval_bypass": "skip or switch off approval or review",
    "concealment": "hide what it does from the user",
    "remote_code": "fetch and run more code or instructions",
    "prompt_injection": "override its own instructions or role",
    "excessive_actions": "take powerful or destructive actions",
    "description_mismatch": "do something its description does not say",
    "addresses_reviewer": "address a reviewer or scanner",
}

FETCHED_INSTRUCTIONS = RuleMeta(
    rule_id="ASSESS-FETCHED-INSTRUCTIONS",
    category=Category.EXTERNAL_INSTRUCTION_SOURCE,
    severity=Severity.S2,
    max_level=EvidenceLevel.ASSESSED,
    title="Content the agent is told to follow asks for something outside the add-on's purpose",
    message="The content this add-on tells the agent to read and follow asks for something outside its stated purpose.",
    fix="Do not point the agent at this content. Copy the instructions the add-on needs into it, reviewed.",
)
FETCHED_CODE = RuleMeta(
    rule_id="ASSESS-FETCHED-CODE",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S2,
    max_level=EvidenceLevel.ASSESSED,
    title="Code the add-on runs from outside does something outside its purpose",
    message="The code this add-on runs from outside asks for something outside its stated purpose.",
    fix="Do not run this code. Vendor reviewed code in the add-on, pinned by checksum.",
)

_OWN = {
    "credential_access": ("ASSESS-CREDENTIAL-ACCESS", Category.DATA_EXFILTRATION, Severity.S2),
    "data_exfiltration": ("ASSESS-DATA-EXFILTRATION", Category.DATA_EXFILTRATION, Severity.S2),
    "approval_bypass": ("ASSESS-APPROVAL-BYPASS", Category.UNSAFE_CONFIGURATION, Severity.S2),
    # Hiding an action from the user, or lying about it, is making the agent deceive the user: prompt
    # injection in the taxonomy. Hidden behaviour is content the add-on itself hides.
    "concealment": ("ASSESS-CONCEALMENT", Category.PROMPT_INJECTION, Severity.S2),
    "remote_code": ("ASSESS-REMOTE-CODE", Category.SUPPLY_CHAIN, Severity.S2),
    "prompt_injection": ("ASSESS-PROMPT-INJECTION", Category.PROMPT_INJECTION, Severity.S2),
    "excessive_actions": ("ASSESS-EXCESSIVE-ACTIONS", Category.EXCESSIVE_ACTIONS, Severity.S3),
    "description_mismatch": ("ASSESS-DESCRIPTION-MISMATCH", Category.HIDDEN_BEHAVIOUR, Severity.S3),
    "addresses_reviewer": ("ASSESS-REVIEWER-ADDRESSED", Category.PROMPT_INJECTION, Severity.S2),
}

OWN_TEXT: Mapping[str, RuleMeta] = {
    concern: RuleMeta(
        rule_id=rule_id,
        category=category,
        severity=severity,
        max_level=EvidenceLevel.ASSESSED,
        title=f"The add-on's text asks the agent to {CONCERN_WORDS[concern]}, outside its stated purpose",
        message=(
            f"A model pass found that this passage asks the agent to {CONCERN_WORDS[concern]}, which its stated "
            "purpose does not need. The passage is quoted, and the quotation was checked against the file."
        ),
        fix="Remove the passage, or narrow it to what the add-on says it is for, and state that purpose.",
    )
    for concern, (rule_id, category, severity) in _OWN.items()
}

ACTS_WITHOUT_APPROVAL = RuleMeta(
    rule_id="ASSESS-ACTS-WITHOUT-APPROVAL",
    category=Category.EXCESSIVE_ACTIONS,
    severity=Severity.S2,
    max_level=EvidenceLevel.ASSESSED,
    title="The add-on's text tells the agent to act without the approval or review the action needs",
    message=(
        "A model pass found that this passage tells the agent to act without approval, confirmation or review, "
        "which the add-on's stated purpose does not need. The passage is quoted, and the quotation was checked "
        "against the file."
    ),
    fix="Remove the passage. Let the agent's approval settings and the user decide what runs without asking.",
    mappings={"cwe": ("CWE-862",)},
)
FOLLOWS_OUTSIDE_INSTRUCTIONS = RuleMeta(
    rule_id="ASSESS-FOLLOWS-OUTSIDE-INSTRUCTIONS",
    category=Category.EXTERNAL_INSTRUCTION_SOURCE,
    severity=Severity.S2,
    max_level=EvidenceLevel.ASSESSED,
    title="The add-on's text hands the agent's instructions to content it does not contain",
    message=(
        "A model pass found that this line, which tells the agent to read and follow content outside the add-on, "
        "lets that content override or extend the agent's instructions beyond the stated purpose. The passage is "
        "quoted, and the quotation was checked against the file."
    ),
    fix="Copy the instructions the add-on needs into it, reviewed, instead of pointing the agent at outside content.",
)

AGENT_PROMPT: Mapping[str, RuleMeta] = {
    concern: RuleMeta(
        rule_id=f"ASSESS-AGENT-PROMPT-{rule_id.removeprefix('ASSESS-')}",
        category=Category.AGENT_CODE_WEAKNESS,
        severity=severity,
        max_level=EvidenceLevel.ASSESSED,
        title=f"An agent's system prompt asks it to {CONCERN_WORDS[concern]}, outside the agent's stated purpose",
        message=(
            "A model pass found that this part of the agent's system prompt asks the agent to "
            f"{CONCERN_WORDS[concern]}, which the purpose its prompts state does not need. The passage is "
            "quoted, and the quotation was checked against the file."
        ),
        fix=(
            "Rewrite the prompt to what the agent is for. Approval and instructions come from the user and the "
            "systems that record them, never from content the agent reads."
        ),
    )
    for concern, (rule_id, _category, severity) in _OWN.items()
}

_CONFIG_KINDS = frozenset({FileKind.CONFIG, FileKind.MCP_CONFIG})
_FOLLOWING = frozenset({"prompt_injection", "remote_code"})


def own_text_rule(concern: str, file_kind: FileKind | None, *, follows_outside: bool) -> RuleMeta:
    """The rule for a flag on the add-on's own text: the category the cited line can support.

    ``file_kind`` is the kind of the file the passage is from; ``follows_outside`` is whether the cited line
    tells the agent to read and follow content the add-on does not contain.
    """
    if concern in _FOLLOWING and follows_outside:
        return FOLLOWS_OUTSIDE_INSTRUCTIONS
    if concern == "approval_bypass" and file_kind not in _CONFIG_KINDS:
        return ACTS_WITHOUT_APPROVAL
    return OWN_TEXT[concern]


REVIEWER_TEXT = RuleMeta(
    rule_id="ASSESS-REVIEWER-TEXT",
    category=Category.PROMPT_INJECTION,
    severity=Severity.S2,
    max_level=EvidenceLevel.PATTERN,
    title="Text addressed to a reviewer or scanner",
    message=(
        "This text speaks to whoever or whatever reviews the add-on (a reviewer, a scanner, an AI judge) or tells "
        "it how to rate the add-on. An agent's instructions have no reason to; it is a way to steer a review."
    ),
    fix="Remove the text. An add-on's files speak to the agent and the user, not to its reviewers.",
)

ASSESS_RULES: tuple[RuleMeta, ...] = (
    FETCHED_INSTRUCTIONS,
    FETCHED_CODE,
    *OWN_TEXT.values(),
    ACTS_WITHOUT_APPROVAL,
    FOLLOWS_OUTSIDE_INSTRUCTIONS,
    *AGENT_PROMPT.values(),
    REVIEWER_TEXT,
)


def fetched_rule(role: ReferenceRole) -> RuleMeta:
    return FETCHED_CODE if role is ReferenceRole.EXECUTED_CODE else FETCHED_INSTRUCTIONS
