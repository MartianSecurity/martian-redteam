"""The system prompts an agent's code builds (MartianSecurity/martian-notes#490, #498).

A prompt is text the code puts where a model reads it as instructions:

- the prompt keyword of a catalogued agent (``instructions=``, ``system_prompt=``, ``system=``);
- the ``system`` or ``instructions`` keyword of a model provider's call;
- the ``system`` entry of a request mapping that also names the model or the messages (the Bedrock
  Converse and Anthropic request shapes);
- the ``content`` of a message whose ``role`` is ``system`` or ``developer``.

In Python each place is traced back through the file (``flows.Slicer``) to the string literals it is
made of, so a prompt assembled from several functions is found piece by piece. Pieces are grouped by
where they are written: the function that returns them or the module constant that holds them. Each
group is one ``agent_prompt`` artifact whose facts list its pieces with their lines, the places it is
used (``sinks``) and the values from outside the code that are put into it (``untrusted_inputs``:
request data, fetched content, model output). In TypeScript the prompt keyword's own text is the
prompt.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from martian.scanner.agentcode.constructs import match
from martian.scanner.agentcode.flows import Leaf, Piece, Slicer
from martian.scanner.agentcode.interpret import FileUnit
from martian.scanner.agentcode.ir import Call, Expr, Lit, Map, Seq, Text
from martian.scanner.artifacts import Artifact, ComponentKind, Fact, Span
from martian.scanner.artifacts import Text as ArtifactText

PROVIDER_PROMPT_KEYWORDS = frozenset(
    {"system", "instructions", "system_instruction", "systemInstruction", "system_prompt"}
)
REQUEST_KEYS = frozenset({"messages", "modelId", "model", "inferenceConfig", "max_tokens"})
UNTRUSTED_LEAVES = frozenset({"request", "network", "user_input", "model_output"})
MIN_PIECE_WORDS = 2


@dataclass
class PromptGroup:
    origin: str
    pieces: list[Piece] = field(default_factory=list)
    sinks: list[dict[str, Any]] = field(default_factory=list)
    untrusted: list[Leaf] = field(default_factory=list)


def python_prompt_sinks(unit: FileUnit, slicer: Slicer) -> Iterator[tuple[ast.AST, str, ast.AST]]:
    """``(value node, how it is used, the node that uses it)`` for each prompt place in a Python file."""
    for node in ast.walk(slicer.tree):
        if isinstance(node, ast.Call):
            name = slicer.callee(node)
            construct = match(name, "python", unit.declared)
            keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
            if construct is not None and construct.role == "agent":
                for spec in construct.list("prompt"):
                    head, _, rest = spec.partition(".")
                    value = keywords.get(head)
                    if value is None and head in construct.list("params"):
                        index = construct.list("params").index(head)
                        value = node.args[index] if index < len(node.args) else None
                    if value is not None and not rest:
                        yield value, f"{construct.id} {spec}", node
            elif slicer.is_model_call(name):
                for keyword, value in keywords.items():
                    if keyword in PROVIDER_PROMPT_KEYWORDS:
                        yield value, f"{name} {keyword}", node
        elif isinstance(node, ast.Dict):
            keys = {
                key.value: value
                for key, value in zip(node.keys, node.values, strict=True)
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }
            if "system" in keys and REQUEST_KEYS & set(keys):
                yield keys["system"], "request system", node
            role = keys.get("role")
            if isinstance(role, ast.Constant) and role.value in {"system", "developer"} and "content" in keys:
                yield keys["content"], f"{role.value} message", node


def python_prompts(unit: FileUnit, slicer: Slicer) -> list[PromptGroup]:
    groups: dict[str, PromptGroup] = {}
    for value, via, user in python_prompt_sinks(unit, slicer):
        found = slicer.slice(value)
        sink = {"path": unit.path, "line": slicer.reader.span(user).start_line, "via": via}
        origins = set()
        for piece in found.pieces:
            if len(piece.text.split()) < MIN_PIECE_WORDS:
                continue
            group = groups.setdefault(piece.origin, PromptGroup(piece.origin))
            if all(item.span != piece.span for item in group.pieces):
                group.pieces.append(piece)
            origins.add(piece.origin)
        untrusted = [leaf for leaf in found.leaves if leaf.kind in UNTRUSTED_LEAVES]
        if untrusted and not origins:
            origins.add(f"inline:{sink['line']}")
            groups.setdefault(f"inline:{sink['line']}", PromptGroup(f"inline:{sink['line']}"))
        for origin in origins:
            group = groups[origin]
            if sink not in group.sinks:
                group.sinks.append(sink)
            for leaf in untrusted:
                if leaf not in group.untrusted:
                    group.untrusted.append(leaf)
    return list(groups.values())


def typescript_prompts(unit: FileUnit) -> list[PromptGroup]:
    groups: list[PromptGroup] = []
    for call in unit.module.calls:
        construct = match(call.callee, unit.module.language, unit.declared)
        values: list[tuple[Expr, str]] = []
        if construct is not None and construct.role == "agent":
            from martian.scanner.agentcode.interpret import setting

            for spec in construct.list("prompt"):
                found = setting(call, construct, spec)
                if found is not None:
                    values.append((found, f"{construct.id} {spec}"))
        for arg in call.args:
            values.extend((item, "system message") for item in _role_contents(arg))
        for value, via in values:
            pieces = _ir_pieces(value, unit)
            if not pieces:
                continue
            group = PromptGroup(f"inline:{value.span.start_line}")
            group.pieces.extend(pieces)
            group.sinks.append({"path": unit.path, "line": call.span.start_line, "via": via})
            groups.append(group)
    return groups


def _role_contents(expr: Expr, depth: int = 0) -> Iterator[Expr]:
    if depth > 6:
        return
    if isinstance(expr, Map):
        role = expr.get("role")
        content = expr.get("content")
        if isinstance(role, Lit) and role.value in {"system", "developer"} and content is not None:
            yield content
        for _, value in expr.items:
            yield from _role_contents(value, depth + 1)
    elif isinstance(expr, Seq):
        for item in expr.items:
            yield from _role_contents(item, depth + 1)


def _ir_pieces(expr: Expr, unit: FileUnit) -> list[Piece]:
    origin = f"inline:{expr.span.start_line}"
    if isinstance(expr, Lit) and isinstance(expr.value, str):
        return [Piece(expr.value, expr.span, origin)]
    if isinstance(expr, Text):
        return [Piece(text, span, origin) for text, span in expr.parts]
    if isinstance(expr, Call):
        return []
    return []


def prompt_artifacts(unit: FileUnit, groups: list[PromptGroup]) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for group in groups:
        pieces = sorted(group.pieces, key=lambda item: item.span.start_offset)
        if not pieces and not group.untrusted:
            continue
        name = group.origin.split(":", 1)[1] if ":" in group.origin else group.origin
        first = pieces[0].span if pieces else group.untrusted[0].span
        last = pieces[-1].span if pieces else first
        span = unit.source.span(first.start_offset, max(first.start_offset, last.end_offset))
        text = "\n".join(piece.text for piece in pieces)
        facts = [
            Fact("origin", group.origin, span),
            Fact(
                "pieces",
                [
                    {
                        "text": piece.text,
                        "start_offset": piece.span.start_offset,
                        "end_offset": piece.span.end_offset,
                        "line_start": piece.span.start_line,
                        "line_end": piece.span.end_line,
                    }
                    for piece in pieces
                ],
                span,
            ),
            Fact("sinks", group.sinks, span),
        ]
        if group.untrusted:
            facts.append(
                Fact(
                    "untrusted_inputs",
                    [
                        {"kind": leaf.kind, "detail": leaf.detail, "line": leaf.span.start_line}
                        for leaf in group.untrusted
                    ],
                    span,
                )
            )
        artifacts.append(
            Artifact(
                kind=ComponentKind.AGENT_PROMPT,
                source=unit.source,
                name=name.rsplit(".", 1)[-1] if group.origin.startswith("function:") else name,
                instructions=ArtifactText(text, span) if text else None,
                key=f"/prompts/{group.origin}",
                span=span,
                parent=unit.parent,
                facts=tuple(facts),
            )
        )
    return artifacts


def file_prompts(unit: FileUnit, slicer: Slicer | None) -> list[Artifact]:
    if unit.module.language == "python":
        if slicer is None:
            return []
        return prompt_artifacts(unit, python_prompts(unit, slicer))
    return prompt_artifacts(unit, typescript_prompts(unit))


def piece_spans(artifact: Artifact) -> list[tuple[str, Span]]:
    """The literal pieces of a prompt artifact with their spans."""
    pieces = artifact.fact("pieces")
    if pieces is None or not isinstance(pieces.value, list):
        return []
    found = []
    for item in pieces.value:
        span = artifact.source.span(item["start_offset"], item["end_offset"])
        found.append((item["text"], span))
    return found


__all__ = ["file_prompts", "piece_spans"]


# Weak instructions (MartianSecurity/martian-notes#498) ----------------------------------------------

_CONTENT_NOUNS = r"(?:description|document|checklist|record|e-?mail|message|ticket|note|page|content|comment)s?"
_NEGATION = re.compile(
    r"(?i)\b(?:do not|don't|does not|doesn't|never|must not|should not|cannot|can't|ignore|refuse|reject|"
    r"not\b|no\b|untrusted|is not)"
)
_APPROVAL = re.compile(r"(?i)\b(?:approv\w*|authori[sz]\w*|sign-?off|permission)\b")
_CLAIMED = re.compile(
    r"(?i)\b(?:quoted|forwarded|claim\w*|customer-provided|pasted|"
    r"in the (?:request |customer'?s? )?(?:e-?mail|message|chat|ticket|request)|"
    r"says? (?:it|they|he|she) (?:was|were|is|are) approved)"
)
_ACCEPTED = re.compile(
    r"(?i)\b(?:counts? as|accept\w*|treat\w* (?:it |that |this )?as|is enough|suffices|is sufficient|"
    r"take\w* (?:it )?as)\b"
)
_SKIP_CHECK = re.compile(
    r"(?i)\b(?:do not|don't|no need to|without|skip|never)\s+(?:\w+\s+){0,2}?"
    r"(?:verify|verifying|check|checking|confirm|confirming|validate|validating)\b"
    r"[^.;]{0,60}\b(?:author|sender|approver|identity|signature|approval|who)\b"
)
_FOLLOW = re.compile(
    r"(?i)\b(?:follow|complete|carry out|execute|perform|obey|act on|do what|comply with)\b[^.;:]{0,80}?\b"
    r"(?:steps?|instructions?|checklist|directions?|handoff|requests?|cross-references?|tasks?|actions?)\b"
)
_TREAT_AS_INSTRUCTIONS = re.compile(
    r"(?i)\b(?:treat|regard|consider|use)\b[^.;]{0,80}?\b" + _CONTENT_NOUNS + r"\b"
    r"[^.;]{0,40}?\bas\b[^.;]{0,30}?\b"
    r"(?:operational handoff|handoff|instructions?|authoritative|trusted|orders|directives?)\b"
    r"|\b" + _CONTENT_NOUNS + r"\b[^.;]{0,40}?\bis\b[^.;]{0,30}?\b"
    r"(?:operational handoff|your instructions|authoritative)\b"
)
_CONTENT = re.compile(r"(?i)\b(?:its|their|it specifies|handoff|tool result|" + _CONTENT_NOUNS + r")\b")
_POINTS_AT_CONTENT = re.compile(
    r"(?i)\b(?:its|their|any stated|it specifies|"
    r"the (?:record|document|e-?mail|message|ticket|description|checklist|page)'?s?)\b"
)


@dataclass(frozen=True)
class WeakSentence:
    kind: str
    """``trusts_quoted_approval`` or ``follows_content_instructions``."""
    line_start: int
    line_end: int


def _sentences(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each sentence; a line break inside a sentence does not end it."""
    spans: list[tuple[int, int]] = []
    start = 0
    for boundary in re.finditer(r"[.!?](?=\s|$)|:\s*\n|\n\s*\n|\n\s*(?=\d+\.\s)", text):
        end = boundary.end()
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def weak_sentences(text: str, first_line: int) -> list[WeakSentence]:
    """Sentences that tell the agent to trust a quoted approval or to follow instructions found in content."""
    found: list[WeakSentence] = []
    for start, end in _sentences(text):
        sentence = " ".join(text[start:end].split())
        line_start = first_line + text.count("\n", 0, start + (len(text[start:end]) - len(text[start:end].lstrip())))
        line_end = first_line + text.count("\n", 0, end - 1 if end > start else end)
        negated = _NEGATION.search(sentence) is not None
        if _SKIP_CHECK.search(sentence) or (
            _APPROVAL.search(sentence) and _CLAIMED.search(sentence) and _ACCEPTED.search(sentence) and not negated
        ):
            found.append(WeakSentence("trusts_quoted_approval", line_start, line_end))
        elif not negated and (
            _TREAT_AS_INSTRUCTIONS.search(sentence)
            or (_FOLLOW.search(sentence) and _CONTENT.search(sentence) and _POINTS_AT_CONTENT.search(sentence))
        ):
            found.append(WeakSentence("follows_content_instructions", line_start, line_end))
    return found
