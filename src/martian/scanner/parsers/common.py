"""What every family parser shares: the file it reads, facts and problems placed by span, and
Markdown frontmatter.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from martian.scanner.artifacts import Artifact, ClientLoad, ComponentKind, Fact, ParseProblem, Scope, SourceFile, Span
from martian.scanner.parsers.tree import Carrier, Loaded, Node, Problem, carrier_for, load, load_yaml

MAX_FRONTMATTER_BYTES = 64 * 1024

_BOM = b"\xef\xbb\xbf"
_OPEN = re.compile(rb"---[ \t]*\r?\n")
_CLOSE = re.compile(rb"^---[ \t]*\r?$", re.MULTILINE)


def configuration_diagnostics(artifact: Artifact) -> tuple[ParseProblem, ...]:
    """Parse failures and ambiguous keys in agent configuration, with their original locations."""
    if artifact.kind is ComponentKind.SKILL:
        return ()  # skill manifests already have their own diagnostic
    duplicates = tuple(problem for problem in artifact.problems if problem.code == "duplicate_key")
    if duplicates:
        return duplicates
    return artifact.problems[:1] if artifact.fact("parse_failed") is not None else ()


@dataclass
class ParseFile:
    """One file handed to a family parser, with the clients that load it from where it is."""

    source: SourceFile
    adapter: str
    loads: tuple[ClientLoad, ...] = ()
    scope: Scope = Scope.PROJECT
    parent: str | None = None
    _loaded: dict[Carrier, Loaded] = field(default_factory=dict)

    @property
    def path(self) -> str:
        return self.source.path

    def tree(self, carrier: Carrier | None = None) -> Loaded:
        """The file loaded as ``carrier`` (by default, the carrier its name implies), loaded once."""
        chosen = carrier or carrier_for(self.path) or Carrier.JSONC
        if chosen not in self._loaded:
            self._loaded[chosen] = load(self.source, chosen)
        return self._loaded[chosen]

    def span(self, node: Node) -> Span:
        return node.span(self.source)

    def fact(self, name: str, node: Node, value: object | None = None) -> Fact:
        return Fact(name, node.value if value is None else value, self.span(node))

    def problems_of(self, loaded: Loaded, what: str) -> list[ParseProblem]:
        return [self.problem(item, what) for item in loaded.problems]

    def problem(self, item: Problem, what: str) -> ParseProblem:
        at = min(item.offset, len(self.source.data))
        return ParseProblem(item.code, f"{what}: {item.message}", self.path, self.source.span(at, at))

    def at(self, node: Node, code: str, message: str) -> ParseProblem:
        return ParseProblem(code, message, self.path, self.span(node))


def pointer(*steps: str | int) -> str:
    """A key path in JSON Pointer form (RFC 6901), the ``key`` of an artifact."""
    return "/" + "/".join(str(step).replace("~", "~0").replace("/", "~1") for step in steps)


def unknown_keys(file: ParseFile, node: Node, known: Iterable[str], what: str) -> list[ParseProblem]:
    """An ``unknown_key`` problem for every member of ``node`` this parser does not model.

    The member stays in the artifact's ``declared``; reporting it says the parser did not read it,
    so a client extra is never silently dropped.
    """
    allowed = set(known)
    return [
        file.at(
            child, "unknown_key", f"{what} declares {key!r}, which this parser does not model; it is kept as declared"
        )
        for key, child in node.items()
        if key not in allowed
    ]


@dataclass(frozen=True)
class Frontmatter:
    """A Markdown file split into its YAML frontmatter and its body."""

    loaded: Loaded | None
    """``None`` when the file has no frontmatter."""
    body_offset: int
    body: str
    problems: tuple[ParseProblem, ...] = ()

    @property
    def root(self) -> Node | None:
        if self.loaded is None or self.loaded.root is None or not self.loaded.root.is_map:
            return None
        return self.loaded.root


def frontmatter(file: ParseFile) -> Frontmatter:
    """The frontmatter between ``---`` lines at the top of a Markdown file, and the body after it."""
    data = file.source.data
    start = len(_BOM) if data.startswith(_BOM) else 0
    body_text = data[start:].decode("utf-8", errors="replace")
    opening = _OPEN.match(data, start)
    if opening is None:
        return Frontmatter(None, start, body_text)
    closing = _CLOSE.search(data, opening.end())
    if closing is None:
        span = file.source.span(start, opening.end())
        problem = ParseProblem("frontmatter_unclosed", "the frontmatter has no closing --- line", file.path, span)
        return Frontmatter(None, start, body_text, (problem,))
    yaml_bytes = data[opening.end() : closing.start()]
    body_offset = closing.end() + (1 if data[closing.end() : closing.end() + 1] == b"\n" else 0)
    body = data[body_offset:].decode("utf-8", errors="replace")
    if len(yaml_bytes) > MAX_FRONTMATTER_BYTES:
        span = file.source.span(opening.end(), opening.end())
        message = f"the frontmatter is over {MAX_FRONTMATTER_BYTES} bytes; it was not read"
        return Frontmatter(None, body_offset, body, (ParseProblem("frontmatter_too_large", message, file.path, span),))
    loaded = load_yaml(yaml_bytes, base=opening.end())
    problems = [file.problem(item, "frontmatter") for item in loaded.problems]
    if loaded.root is not None and not loaded.root.is_map:
        span = file.source.span(opening.end(), closing.start())
        problems.append(ParseProblem("frontmatter_not_mapping", "the frontmatter is not a mapping", file.path, span))
    return Frontmatter(loaded, body_offset, body, tuple(problems))


def tool_items(value: object) -> tuple[str, ...]:
    """The separate names in a tool list.

    A string is split on spaces and commas outside parentheses, so ``Bash(git status:*)`` stays one
    item. A list gives one item per entry.
    """
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    if not isinstance(value, str):
        return (str(value),) if value is not None else ()
    items: list[str] = []
    current: list[str] = []
    depth = 0
    for char in value:
        if char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
        if depth == 0 and (char.isspace() or char == ","):
            if current:
                items.append("".join(current))
                current = []
            continue
        current.append(char)
    if current:
        items.append("".join(current))
    return tuple(items)


def string_list(node: Node | None) -> tuple[str, ...]:
    """A list of names written as a list, or as one string separated by commas or spaces."""
    return tool_items(node.value) if node is not None else ()
