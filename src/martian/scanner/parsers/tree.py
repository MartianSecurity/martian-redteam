"""Configuration carriers read into a tree of values that each know their place in the file.

Every add-on family keeps its settings in one of four carriers: JSON, JSON with comments and
trailing commas (JSONC), YAML and TOML. Each loader returns a :class:`Node` tree: the plain value
of every node, the byte range of the value and, for a mapping member, of its key. A parser then
cites any value it reads by file, line and byte range.

None of the loaders constructs an object, follows an include or expands anything:

- JSON and JSONC are read by a small reader of our own that works on the original bytes. It keeps
  duplicate keys as the last one wins (as ``JSON.parse`` does) and reports them.
- YAML goes through ``yaml.compose`` with the safe loader after an event scan that refuses aliases
  and deep nesting, as the skill parser does.
- TOML values come from ``tomllib``; spans are found by reading the table headers and key lines.

A file that does not load is a :class:`Problem` on the result, never an exception.
"""

from __future__ import annotations

import base64
import datetime
import json
import math
import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import yaml

from martian.scanner.artifacts import SourceFile, Span

MAX_DEPTH = 64
"""A value nested deeper than this is reported, not read."""

_BOM = b"\xef\xbb\xbf"


class Carrier(StrEnum):
    JSON = "json"
    JSONC = "jsonc"
    """JSON with ``//`` and ``/* */`` comments and trailing commas (VS Code, Zed, OpenCode)."""
    YAML = "yaml"
    TOML = "toml"


@dataclass(frozen=True)
class Node:
    """One value in a loaded file.

    ``start`` and ``end`` are byte offsets of the value; ``key_start`` is the byte offset of the key
    that names it when it is a mapping member. ``members`` holds a mapping's children by key (the
    last of duplicate keys), ``elements`` a list's children.
    """

    value: Any
    start: int
    end: int
    key_start: int | None = None
    members: dict[str, Node] | None = None
    elements: tuple[Node, ...] | None = None

    @property
    def is_map(self) -> bool:
        return self.members is not None

    @property
    def is_list(self) -> bool:
        return self.elements is not None

    def get(self, key: str) -> Node | None:
        return self.members.get(key) if self.members is not None else None

    def at(self, *path: str | int) -> Node | None:
        """The node at a path of keys and list indexes, or ``None``."""
        node: Node | None = self
        for step in path:
            if node is None:
                return None
            if isinstance(step, int):
                node = node.elements[step] if node.elements is not None and 0 <= step < len(node.elements) else None
            else:
                node = node.get(step)
        return node

    def items(self) -> Iterator[tuple[str, Node]]:
        return iter((self.members or {}).items())

    def span(self, source: SourceFile) -> Span:
        """The key (when there is one) through the end of the value."""
        begin = self.key_start if self.key_start is not None else self.start
        return source.span(begin, max(begin, self.end))

    def text(self) -> str | None:
        return self.value if isinstance(self.value, str) else None


@dataclass(frozen=True)
class Problem:
    code: str
    message: str
    offset: int


@dataclass
class Loaded:
    root: Node | None
    problems: list[Problem] = field(default_factory=list)
    used_extensions: bool = False
    """The JSON used comments or trailing commas."""


def load(source: SourceFile, carrier: Carrier) -> Loaded:
    """Load ``source`` as ``carrier``. A file that does not load has ``root`` ``None`` and a problem."""
    if carrier in {Carrier.JSON, Carrier.JSONC}:
        return load_json(source.data)
    if carrier is Carrier.YAML:
        return load_yaml(source.data)
    return load_toml(source.data)


def carrier_for(path: str) -> Carrier | None:
    """The carrier a file's name implies; ``None`` for a name that is not a configuration file."""
    lower = path.lower()
    if lower.endswith((".jsonc", ".json5")):
        return Carrier.JSONC
    if lower.endswith(".json"):
        return Carrier.JSON
    if lower.endswith((".yaml", ".yml")) or lower.rsplit("/", 1)[-1] == ".roomodes":
        return Carrier.YAML
    if lower.endswith(".toml"):
        return Carrier.TOML
    return None


# JSON and JSONC


class _JsonError(Exception):
    def __init__(self, message: str, offset: int, code: str = "invalid_json") -> None:
        super().__init__(message)
        self.message = message
        self.offset = offset
        self.code = code


_WHITESPACE = re.compile(rb"[ \t\r\n]*")
_STRING = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\.)*"', re.DOTALL)
_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_LITERALS = {b"true": True, b"false": False, b"null": None}
_MAX_INT_DIGITS = 4000
"""Below Python's own limit on converting text to an integer (4300 digits)."""


class _JsonReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.position = 0
        self.extensions = False
        self.problems: list[Problem] = []

    def skip(self) -> None:
        data = self.data
        while True:
            match = _WHITESPACE.match(data, self.position)
            self.position = match.end() if match else self.position
            if data.startswith(b"//", self.position):
                end = data.find(b"\n", self.position)
                self.position = len(data) if end < 0 else end + 1
                self.extensions = True
            elif data.startswith(b"/*", self.position):
                end = data.find(b"*/", self.position + 2)
                if end < 0:
                    raise _JsonError("a /* comment is not closed", self.position)
                self.position = end + 2
                self.extensions = True
            else:
                return

    def value(self, depth: int, key_start: int | None = None) -> Node:
        if depth > MAX_DEPTH:
            raise _JsonError(f"the value nests deeper than {MAX_DEPTH} levels", self.position, "too_deep")
        self.skip()
        data = self.data
        start = self.position
        if start >= len(data):
            raise _JsonError("the file ends where a value is expected", start)
        first = data[start : start + 1]
        if first == b"{":
            return self.mapping(depth, key_start)
        if first == b"[":
            return self.sequence(depth, key_start)
        if first == b'"':
            text = self.string()
            return Node(text, start, self.position, key_start)
        number = _NUMBER.match(data, start)
        if number:
            self.position = number.end()
            raw = number.group().decode("ascii")
            parsed: Any = raw
            if any(char in raw for char in ".eE"):
                parsed = float(raw)
                if not math.isfinite(parsed):
                    parsed = raw
            elif len(raw) <= _MAX_INT_DIGITS:
                parsed = int(raw)
            # A longer integer stays its text: Python refuses to convert it, and no client reads it as a number.
            return Node(parsed, start, self.position, key_start)
        for literal, parsed in _LITERALS.items():
            if data.startswith(literal, start):
                self.position = start + len(literal)
                return Node(parsed, start, self.position, key_start)
        raise _JsonError(f"unexpected {first.decode('latin-1')!r} where a value is expected", start)

    def string(self) -> str:
        match = _STRING.match(self.data, self.position)
        if match is None:
            raise _JsonError("a string is not closed or holds a control character", self.position)
        self.position = match.end()
        try:
            loaded = json.loads(match.group().decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise _JsonError(f"a string is not valid: {error}", match.start()) from None
        return str(loaded)

    def mapping(self, depth: int, key_start: int | None) -> Node:
        start = self.position
        self.position += 1
        members: dict[str, Node] = {}
        while True:
            self.skip()
            if self.data[self.position : self.position + 1] == b"}":
                self.position += 1
                break
            at = self.position
            if self.data[at : at + 1] != b'"':
                raise _JsonError("a key is not a quoted string", at)
            key = self.string()
            self.skip()
            if self.data[self.position : self.position + 1] != b":":
                raise _JsonError("a key is not followed by ':'", self.position)
            self.position += 1
            child = self.value(depth + 1, at)
            if key in members:
                self.problems.append(Problem("duplicate_key", f"{key!r} is declared more than once; the last wins", at))
            members[key] = child
            self.skip()
            following = self.data[self.position : self.position + 1]
            if following == b",":
                self.position += 1
                self.skip()
                if self.data[self.position : self.position + 1] == b"}":
                    self.extensions = True
            elif following != b"}":
                raise _JsonError("a member is not followed by ',' or '}'", self.position)
        value = {name: node.value for name, node in members.items()}
        return Node(value, start, self.position, key_start, members=members)

    def sequence(self, depth: int, key_start: int | None) -> Node:
        start = self.position
        self.position += 1
        elements: list[Node] = []
        while True:
            self.skip()
            if self.data[self.position : self.position + 1] == b"]":
                self.position += 1
                break
            elements.append(self.value(depth + 1))
            self.skip()
            following = self.data[self.position : self.position + 1]
            if following == b",":
                self.position += 1
                self.skip()
                if self.data[self.position : self.position + 1] == b"]":
                    self.extensions = True
            elif following != b"]":
                raise _JsonError("an element is not followed by ',' or ']'", self.position)
        return Node([node.value for node in elements], start, self.position, key_start, elements=tuple(elements))


def load_json(data: bytes) -> Loaded:
    """JSON, accepting comments and trailing commas and noting that it did."""
    reader = _JsonReader(data)
    if data.startswith(_BOM):
        reader.position = len(_BOM)
    try:
        root = reader.value(0)
        reader.skip()
        if reader.position != len(data):
            raise _JsonError("text follows the value", reader.position)
    except _JsonError as error:
        return Loaded(None, [*reader.problems, Problem(error.code, error.message, error.offset)])
    except RecursionError:
        return Loaded(None, [Problem("too_deep", "the value nests too deeply to read", 0)])
    return Loaded(root, reader.problems, reader.extensions)


# YAML


def load_yaml(data: bytes, *, base: int = 0) -> Loaded:
    """YAML through the safe loader, with no alias expanded and no tag constructing an object.

    ``base`` is the byte offset of ``data`` in its file, for YAML cut out of a larger file (Markdown
    frontmatter).
    """
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        return Loaded(None, [Problem("invalid_utf8", "the file is not valid UTF-8", base + error.start)])
    offset_of = _yaml_offsets(text, base + (len(_BOM) if data.startswith(_BOM) else 0))
    try:
        depth = 0
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            mark = event.start_mark
            if isinstance(event, yaml.AliasEvent):
                return Loaded(
                    None, [Problem("yaml_alias", "the file uses a YAML alias; it was not expanded", offset_of(mark))]
                )
            if isinstance(event, yaml.CollectionStartEvent):
                depth += 1
                if depth > MAX_DEPTH:
                    message = f"the file nests deeper than {MAX_DEPTH} levels"
                    return Loaded(None, [Problem("too_deep", message, offset_of(mark))])
            elif isinstance(event, yaml.CollectionEndEvent):
                depth -= 1
        yaml.safe_load(text)  # refuses a tag the safe constructor does not know, as clients that use it do
        loader = yaml.SafeLoader(text)
        try:
            root = loader.get_single_node()
            if root is None:
                return Loaded(None, [])
            problems: list[Problem] = []
            return Loaded(_yaml_node(loader, root, offset_of, None, problems), problems)
        finally:
            loader.dispose()
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        detail = getattr(error, "problem", None) or type(error).__name__
        return Loaded(None, [Problem("invalid_yaml", f"the file is not valid YAML: {detail}", offset_of(mark))])
    except ValueError as error:
        # The safe constructor raises a plain ValueError for an integer longer than Python converts.
        return Loaded(None, [Problem("invalid_yaml", f"the file does not load: {str(error)[:120]}", base)])


def _yaml_offsets(text: str, base: int) -> Any:
    line_bytes: list[int] = []
    offset = base
    for line in text.split("\n"):
        line_bytes.append(offset)
        offset += len(line.encode("utf-8")) + 1
    lines = text.split("\n")

    def offset_of(mark: Any) -> int:
        if mark is None:
            return base
        row = min(int(mark.line), len(lines) - 1)
        return line_bytes[row] + len(lines[row][: int(mark.column)].encode("utf-8"))

    return offset_of


def _yaml_node(
    loader: yaml.SafeLoader, node: yaml.Node, offset_of: Any, key_start: int | None, problems: list[Problem]
) -> Node:
    start, end = offset_of(node.start_mark), offset_of(node.end_mark)
    if isinstance(node, yaml.MappingNode):
        members: dict[str, Node] = {}
        for key_node, value_node in node.value:
            key = str(_plain(loader.construct_object(key_node, deep=True)))
            at = offset_of(key_node.start_mark)
            if key in members:
                problems.append(Problem("duplicate_key", f"{key!r} is declared more than once; the last wins", at))
            members[key] = _yaml_node(loader, value_node, offset_of, at, problems)
        return Node({key: child.value for key, child in members.items()}, start, end, key_start, members=members)
    if isinstance(node, yaml.SequenceNode):
        elements = tuple(_yaml_node(loader, item, offset_of, None, problems) for item in node.value)
        return Node([item.value for item in elements], start, end, key_start, elements=elements)
    return Node(_plain(loader.construct_object(node, deep=True)), start, end, key_start)


def _plain(value: Any) -> Any:
    """A JSON-safe copy of a value the safe loader built."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_plain(item) for item in value]
    if isinstance(value, datetime.date | datetime.datetime | datetime.time):
        return value.isoformat()
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


# TOML

_KEY_ATOM = r"(?:[A-Za-z0-9_-]+|\"(?:[^\"\\]|\\.)*\"|'[^']*')"
_KEY_PATH = rf"{_KEY_ATOM}(?:[ \t]*\.[ \t]*{_KEY_ATOM})*"
# A header is a key path in brackets. Matching the path by its atoms, not by ``.+?`` between runs of spaces, keeps
# the match linear: the lazy form backtracked cubically on a line of a nested array that starts with "[".
_HEADER = re.compile(rf"^[ \t]*(\[\[?)[ \t]*({_KEY_PATH})[ \t]*\]\]?[ \t]*(?:#.*)?$")
_KEY_LINE = re.compile(rf"^[ \t]*({_KEY_PATH})[ \t]*=")
_KEY_PART = re.compile(_KEY_ATOM)


def load_toml(data: bytes) -> Loaded:
    """TOML through ``tomllib``, with the span of each table and key found from its header or key line."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        return Loaded(None, [Problem("invalid_utf8", "the file is not valid UTF-8", error.start)])
    try:
        value = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        return Loaded(
            None, [Problem("invalid_toml", f"the file is not valid TOML: {error}", _toml_error_offset(text, error))]
        )
    except RecursionError:
        # tomllib reads nested arrays and inline tables recursively, with no depth limit of its own.
        return Loaded(None, [Problem("too_deep", "the value nests too deeply to read", 0)])
    except ValueError as error:
        # An integer longer than Python converts raises a plain ValueError, not a TOMLDecodeError.
        return Loaded(None, [Problem("invalid_toml", f"the file does not load: {str(error)[:120]}", 0)])
    spans = _toml_spans(data, text)
    return Loaded(_toml_node(_plain(value), (), spans, (len(_BOM) if data.startswith(_BOM) else 0, len(data), None)))


def _toml_error_offset(text: str, error: tomllib.TOMLDecodeError) -> int:
    match = re.search(r"line (\d+), column (\d+)", str(error))
    if not match:
        return 0
    lines = text.split("\n")
    row = min(int(match.group(1)) - 1, len(lines) - 1)
    return sum(len(line.encode("utf-8")) + 1 for line in lines[:row]) + len(
        lines[row][: int(match.group(2)) - 1].encode()
    )


def _key_parts(raw: str) -> tuple[str, ...]:
    parts = []
    for match in _KEY_PART.finditer(raw):
        part = match.group()
        if part.startswith('"'):
            part = json.loads(part)
        elif part.startswith("'"):
            part = part[1:-1]
        parts.append(part)
    return tuple(parts)


def _toml_spans(data: bytes, text: str) -> dict[tuple[str | int, ...], tuple[int, int, int | None]]:
    """The byte range of every table header and key line, by its path (array-of-tables by index)."""
    spans: dict[tuple[str | int, ...], tuple[int, int, int | None]] = {}
    counts: dict[tuple[str | int, ...], int] = {}
    table: tuple[str | int, ...] = ()
    offset = len(_BOM) if data.startswith(_BOM) else 0
    lines = text.split("\n")
    open_until = -1
    open_path: tuple[str | int, ...] | None = None
    starts = []
    for line in lines:
        starts.append(offset)
        offset += len(line.encode("utf-8")) + 1
    total = len(data)
    for index, line in enumerate(lines):
        start = starts[index]
        end = min(starts[index] + len(line.encode("utf-8")), total)
        if index <= open_until:
            if open_path is not None:
                begin, _, key_at = spans[open_path]
                spans[open_path] = (begin, end, key_at)
            continue
        header = _HEADER.match(line)
        if header and not _KEY_LINE.match(line):
            parts = _key_parts(header.group(2))
            if header.group(1) == "[[":
                position = counts.get(parts, 0)
                counts[parts] = position + 1
                table = (*parts, position)
            else:
                table = _resolve_table(parts, counts)
            spans[table] = (start, end, start)
            continue
        key = _KEY_LINE.match(line)
        if key:
            path = (*table, *_key_parts(key.group(1)))
            spans[path] = (start + len(line[: key.end()].encode()), end, start)
            close = _value_end(lines, index, key.end())
            open_until, open_path = close, path
            if close > index:
                spans[path] = (spans[path][0], min(starts[close] + len(lines[close].encode("utf-8")), total), start)
            # extend each enclosing table to this line
            for depth in range(len(table), 0, -1):
                if table[:depth] in spans:
                    begin, _, key_at = spans[table[:depth]]
                    spans[table[:depth]] = (begin, spans[path][1], key_at)
    return spans


def _resolve_table(parts: tuple[str, ...], counts: dict[tuple[str | int, ...], int]) -> tuple[str | int, ...]:
    """A ``[a.b]`` header under an array of tables ``[[a]]`` names the last element of that array."""
    resolved: list[str | int] = []
    for part in parts:
        resolved.append(part)
        count = counts.get(tuple(resolved))
        if count:
            resolved.append(count - 1)
    return tuple(resolved)


def _value_end(lines: list[str], index: int, column: int) -> int:
    """The last line of a value that may span lines: an open array, inline table or multi-line string."""
    rest = lines[index][column:]
    for quote in ('"""', "'''"):
        if quote in rest and rest.count(quote) % 2 == 1:
            for later in range(index + 1, len(lines)):
                if quote in lines[later]:
                    return later
            return len(lines) - 1
    depth = _bracket_depth(rest)
    later = index
    while depth > 0 and later + 1 < len(lines):
        later += 1
        depth += _bracket_depth(lines[later])
    return later


def _bracket_depth(text: str) -> int:
    depth = 0
    quote: str | None = None
    escaped = False
    for char in text:
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\" and quote == '"':
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char == "#":
            break
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
    return depth


def _toml_node(
    value: Any,
    path: tuple[str | int, ...],
    spans: dict[tuple[str | int, ...], tuple[int, int, int | None]],
    fallback: tuple[int, int, int | None],
) -> Node:
    start, end, key_start = spans.get(path, fallback)
    own = (start, end, key_start)
    if isinstance(value, dict):
        members = {key: _toml_node(item, (*path, key), spans, (own[0], own[1], None)) for key, item in value.items()}
        return Node(value, start, end, key_start, members=members)
    if isinstance(value, list):
        elements = tuple(
            _toml_node(item, (*path, index), spans, (own[0], own[1], None)) for index, item in enumerate(value)
        )
        return Node(value, start, end, key_start, elements=elements)
    return Node(value, start, end, key_start)
