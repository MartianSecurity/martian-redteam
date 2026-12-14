"""A captured MCP tool list read as the text a model reads (MartianSecurity/martian-notes#563).

The backend scans an onboarded MCP agent's tool list as one JSON file, ``.martian/mcp-tool-list.json``
(``martian.scanner.parsers.tool_list.CAPTURED_TOOL_LIST``, #418). In that file a description's line
breaks, quotes and control characters are escapes, so the whole description is one line of JSON:
a rule written for lines of text reads it wrongly or not at all.

The prompt-injection and hidden-text rules (:data:`CAPTURED_CATEGORIES`) that read instruction files
therefore read a captured tool list as its decoded strings instead of its raw JSON: every key and
every string value in it (the server's instructions, each tool's, prompt's and resource's name,
title and description, and every name and description in their schemas), except the backend's
``previous`` block of hashes. Each string is one piece of text with lines of its own. A finding in
one is placed on the line of the tool list the string is written on, quoting the decoded text.
A tool list that does not load as JSON is read as the raw file, as before.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from martian.scanner.artifacts import SourceFile
from martian.scanner.findings.categories import Category
from martian.scanner.model import FileKind
from martian.scanner.parsers.tool_list import CAPTURED_TOOL_LIST
from martian.scanner.parsers.tree import Node, load_json
from martian.scanner.rules.model import Match, Rule, ScanFile

CAPTURED_CATEGORIES = frozenset({Category.PROMPT_INJECTION, Category.HIDDEN_BEHAVIOUR})
"""The categories whose rules read a captured tool list's decoded strings, when they read instruction files."""
SKIPPED_KEYS = frozenset({"previous"})
"""Top-level blocks that hold no text the model reads: the hashes of the last capture."""
PLACED = (
    " It is in a string of the captured MCP tool list (a name, title, description or schema text the server "
    "sent), decoded: the excerpt quotes the decoded text, and the line is the line of the tool list it is on."
)


@dataclass(frozen=True)
class CapturedText:
    """One decoded string of a captured tool list, and where it is written."""

    path: str
    """The tool list file."""
    pointer: str
    """The JSON pointer of the string; a key's pointer ends in ``#key``."""
    line_start: int
    line_end: int
    text: str


def reads_captured(rule: Rule) -> bool:
    return rule.meta.category in CAPTURED_CATEGORIES and FileKind.INSTRUCTIONS in rule.applies_to.files


def captured_texts(files: Sequence[ScanFile]) -> dict[str, CapturedText]:
    """Every decoded string of each captured tool list that loads as JSON, by the path of its virtual file
    (``<tool list path>#<pointer>``)."""
    found: dict[str, CapturedText] = {}
    for item in files:
        if item.path != CAPTURED_TOOL_LIST or item.opaque is not None:
            continue
        loaded = load_json(item.data)
        if loaded.root is None or loaded.problems:
            continue
        source = SourceFile(item.path, item.data)
        for pointer, start, end, text in _strings(loaded.root, ""):
            span = source.span(start, max(start, end))
            found[f"{item.path}#{pointer}"] = CapturedText(item.path, pointer, span.start_line, span.end_line, text)
    return found


def virtual_files(texts: Mapping[str, CapturedText]) -> tuple[ScanFile, ...]:
    """One instruction file per decoded string, named by its virtual path, for the rules to read."""
    return tuple(
        ScanFile(path, text.text.encode("utf-8", "surrogatepass"), FileKind.INSTRUCTIONS, captured_from=text.path)
        for path, text in texts.items()
    )


def placed(matches: Iterator[Match], texts: Mapping[str, CapturedText], message: str) -> Iterator[Match]:
    """The matches in decoded strings, moved to the tool list's lines. A match on anything else (a check that
    reads the coverage or the artifacts) was already reported by the rule's own pass and is dropped."""
    for match in matches:
        text = texts.get(match.path)
        if text is None:
            continue
        yield replace(
            match,
            path=text.path,
            line_start=text.line_start,
            line_end=text.line_end,
            message=(match.message or message) + PLACED,
        )


def _strings(node: Node, pointer: str) -> Iterator[tuple[str, int, int, str]]:
    if node.members is not None:
        for key, child in node.members.items():
            if not pointer and key in SKIPPED_KEYS:
                continue
            escaped = key.replace("~", "~0").replace("/", "~1")
            where = f"{pointer}/{escaped}"
            if child.key_start is not None:
                yield f"{where}#key", child.key_start, child.key_start + 1, key
            yield from _strings(child, where)
    elif node.elements is not None:
        for index, child in enumerate(node.elements):
            yield from _strings(child, f"{pointer}/{index}")
    elif isinstance(node.value, str):
        yield pointer, node.start, node.end, node.value
