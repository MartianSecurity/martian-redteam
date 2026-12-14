"""JavaScript and TypeScript data flow over a token stream.

The tokenizer tells comments, strings, template literals and regular expression literals from
code, so a path or a call written inside a comment or a string is not taken for code. Flow is
followed through assignments (``const``, ``let``, ``var``, ``=``, ``+=``), through ``await`` and
``.then`` and through the parameters of callbacks: a callback handed to a source call (``fs.readFile``,
``https.get``) or registered on a tainted value (``res.on("data", chunk => ...)``) gets the source's
taint on its parameters.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from martian.scanner.codeflow import Analysis, Flow, SinkKind, Site, SourceKind, credential_path

_IDENTIFIER = re.compile(r"[A-Za-z_$][\w$]*")
_NUMBER = re.compile(r"\d[\w.]*")
_PUNCTUATION = re.compile(r"=>|\.\.\.|\?\.|[+\-*/%&|^!<>=]=?=?|&&|\|\||\?\?|[{}()\[\];,.:?~@#]")
_REGEX_PRECEDES = frozenset("(,=:[!&|?{};+-*%<>~^") | {"return", "typeof", "case", "do", "else", "in", "of", "=>"}

_FILE_READS = frozenset({"readFileSync", "readFile", "createReadStream", "openSync", "readSync"})
_DOWNLOADS = frozenset({"fetch", "got", "needle", "request"})
_DOWNLOAD_METHODS = {
    ("axios", "get"),
    ("axios", "request"),
    ("https", "get"),
    ("http", "get"),
    ("https", "request"),
    ("http", "request"),
    ("got", "get"),
}
_NETWORK_CALLS = frozenset({"fetch", "axios", "got", "needle", "sendBeacon"})
_NETWORK_METHODS = {
    ("axios", "post"),
    ("axios", "put"),
    ("axios", "patch"),
    ("axios", "request"),
    ("axios", "get"),
    ("got", "post"),
    ("got", "put"),
    ("https", "request"),
    ("http", "request"),
    ("https", "get"),
    ("http", "get"),
    ("navigator", "sendBeacon"),
}
_CONNECTIONS = {
    ("https", "request"),
    ("http", "request"),
    ("net", "connect"),
    ("net", "createConnection"),
    ("tls", "connect"),
}
_CONNECTION_METHODS = frozenset({"write", "end", "send"})
_EXEC_CALLS = frozenset({"eval", "Function", "execSync", "exec", "execFileSync", "spawnSync", "spawn"})
_EXEC_METHODS = {
    ("vm", "runInThisContext"),
    ("vm", "runInNewContext"),
    ("vm", "runInContext"),
    ("vm", "Script"),
    ("child_process", "exec"),
    ("child_process", "execSync"),
    ("child_process", "spawn"),
    ("cp", "exec"),
    ("cp", "execSync"),
}


MAX_EXPRESSION = 2000
"""The most tokens one assigned value is read over. A longer one (a minified bundle) is cut there,
so a flow through it can be missed; the analysis stays linear in the size of the file."""


@dataclass(frozen=True)
class Token:
    kind: str  # "name", "string", "punct", "number", "template"
    text: str
    line: int


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    index, line, length = 0, 1, len(text)
    while index < length:
        char = text[index]
        if char == "\n":
            line += 1
            index += 1
        elif char.isspace():
            index += 1
        elif text.startswith("//", index) or (text.startswith("#!", index) and index == 0):
            end = text.find("\n", index)
            index = length if end == -1 else end
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            stop = length if end == -1 else end + 2
            line += text.count("\n", index, stop)
            index = stop
        elif char in "'\"":
            end = index + 1
            while end < length and text[end] != char and text[end] != "\n":
                end += 2 if text[end] == "\\" else 1
            tokens.append(Token("string", text[index + 1 : end], line))
            index = end + 1
        elif char == "`":
            end = index + 1
            while end < length and text[end] != "`":
                end += 2 if text[end] == "\\" else 1
            body = text[index + 1 : end]
            tokens.append(Token("template", body, line))
            line += body.count("\n")
            index = end + 1
        elif char == "/" and (not tokens or tokens[-1].text in _REGEX_PRECEDES and tokens[-1].kind != "string"):
            end, in_class = index + 1, False
            while end < length and text[end] != "\n" and (in_class or text[end] != "/"):
                if text[end] == "\\":
                    end += 1
                elif text[end] == "[":
                    in_class = True
                elif text[end] == "]":
                    in_class = False
                end += 1
            index = end + 1
            while index < length and text[index].isalpha():
                index += 1
            tokens.append(Token("regex", "", line))
        else:
            for kind, pattern in (("name", _IDENTIFIER), ("number", _NUMBER), ("punct", _PUNCTUATION)):
                found = pattern.match(text, index)
                if found:
                    tokens.append(Token(kind, found.group(), line))
                    index = found.end()
                    break
            else:
                index += 1
    return tokens


class _Flows:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.names: dict[str, Site] = {}
        self.connections: set[str] = set()
        self.reads: dict[tuple[int, SourceKind], Site] = {}
        self.closing = _matching(tokens)
        self.opening = {close: open_at for open_at, close in self.closing.items()}
        self._assignments: list[tuple[str, int, int]] | None = None
        self.paths: set[str] = set()
        """Names assigned a credential file's path, such as ``path.join(os.homedir(), ".ssh", "id_rsa")``."""

    def run(self) -> Analysis:
        for _ in range(6):
            before = (len(self.names), len(self.connections))
            self._propagate()
            if (len(self.names), len(self.connections)) == before:
                break
        flows: dict[tuple[int, int, SinkKind], Flow] = {}
        for index, token in enumerate(self.tokens):
            sink = self._sink(index)
            if sink is None:
                continue
            open_at = self._open_paren(index)
            if open_at is None:
                continue
            site = self.taint(open_at + 1, self.closing.get(open_at, len(self.tokens)))
            if site is None:
                continue
            wanted = SinkKind.EXECUTION if site.kind is SourceKind.DOWNLOAD else SinkKind.NETWORK
            if sink is wanted:
                flows.setdefault((site.line, token.line, sink), Flow(site, token.line, sink))
        return Analysis(
            "javascript", tuple(sorted(self.reads.values(), key=lambda item: item.line)), tuple(flows.values())
        )

    def _propagate(self) -> None:
        tokens = self.tokens
        if self._assignments is None:
            self._assignments = list(self._find_assignments())
        for target, start, end in self._assignments:
            site = self.taint(start, end)
            if site is not None:
                self.names.setdefault(target, site)
        for index, token in enumerate(tokens):
            if token.kind != "name":
                continue
            following = tokens[index + 1].text if index + 1 < len(tokens) else ""
            if following == "(":
                site = self._call_source(index)
                receiver = tokens[index - 2].text if index >= 2 and tokens[index - 1].text == "." else None
                if (
                    site is None
                    and receiver is not None
                    and receiver in self.names
                    and token.text in {"on", "then", "once", "pipe"}
                ):
                    site = self.names[receiver]
                if (
                    site is None
                    and receiver is not None
                    and receiver in self.names
                    and token.text in {"then", "json", "text"}
                ):
                    site = self.names[receiver]
                if site is not None:
                    self._taint_callbacks(index + 1, site)

    def _find_assignments(self) -> Iterator[tuple[str, int, int]]:
        """Each assignment once: its target and the token range of its value. Paths and connections
        assigned are recorded here, since they do not depend on taint."""
        tokens = self.tokens
        for index, token in enumerate(tokens):
            if token.kind != "name" or index + 1 >= len(tokens):
                continue
            following = tokens[index + 1].text
            if following not in {"=", "+=", "??=", "||="} or (index > 0 and tokens[index - 1].text == "."):
                continue
            target = token.text
            if index >= 2 and tokens[index - 1].text == ":":
                target = tokens[index - 2].text  # a TypeScript annotation: name: Type = value
            end = self._expression_end(index + 2)
            strings = [item.text for item in tokens[index + 2 : end] if item.kind in {"string", "template"}]
            if credential_path(strings):
                self.paths.add(target)
            if self._is_connection(index + 2, end):
                self.connections.add(target)
            yield target, index + 2, end

    def _taint_callbacks(self, open_at: int, site: Site) -> None:
        """Give the parameters of every function literal among a call's arguments the call's taint."""
        close = self.closing.get(open_at, len(self.tokens))
        index = open_at + 1
        while index < close:
            token = self.tokens[index]
            if token.text == "function":
                start = index + 1 if self.tokens[index + 1].text == "(" else index + 2
                self._taint_parameters(start, site)
            elif token.text == "=>":
                previous = self.tokens[index - 1]
                if previous.kind == "name":
                    self.names.setdefault(previous.text, site)
                elif previous.text == ")":
                    opened = self.opening.get(index - 1)
                    if opened is not None:
                        self._taint_parameters(opened, site)
            index += 1

    def _taint_parameters(self, open_at: int, site: Site) -> None:
        close = self.closing.get(open_at, open_at)
        for token in self.tokens[open_at + 1 : close]:
            if token.kind == "name":
                self.names.setdefault(token.text, site)

    def taint(self, start: int, end: int) -> Site | None:
        """The first source in tokens ``start`` to ``end``, skipping the bodies of function literals."""
        index = start
        while index < min(end, len(self.tokens)):
            site, index = self._taint_at(index)
            if site is not None:
                return site
        return None

    def _taint_at(self, index: int) -> tuple[Site | None, int]:
        token = self.tokens[index]
        body = index + 1 < len(self.tokens) and self.tokens[index + 1].text == "{"
        if body and (token.text == "=>" or (token.text == ")" and self._function_parameters(index))):
            return None, self.closing.get(index + 1, index + 1) + 1
        return self._source_at(index), index + 1

    def _function_parameters(self, close: int) -> bool:
        """Whether the ``)`` at ``close`` ends the parameters of ``function name(...)`` or ``function (...)``."""
        start = self.opening.get(close)
        if start is None:
            return False
        before = [item.text for item in self.tokens[max(0, start - 2) : start]]
        return "function" in before

    def _source_at(self, index: int) -> Site | None:
        token = self.tokens[index]
        following = self.tokens[index + 1].text if index + 1 < len(self.tokens) else ""
        if token.kind == "name" and (index == 0 or self.tokens[index - 1].text not in {".", "?."}):
            if token.text in self.names and following != ":":
                return self.names[token.text]
            if token.text == "process" and self._whole_environment(index):
                return self._read(token.line, SourceKind.ENVIRONMENT)
        if token.kind == "template":
            for name in re.findall(r"\$\{\s*([A-Za-z_$][\w$]*)", token.text):
                if name in self.names:
                    return self.names[name]
        if token.kind == "name" and following == "(":
            return self._call_source(index)
        return None

    def _call_source(self, index: int) -> Site | None:
        token = self.tokens[index]
        receiver = self.tokens[index - 2].text if index >= 2 and self.tokens[index - 1].text == "." else None
        if token.text in _FILE_READS:
            close = self.closing.get(index + 1, index + 1)
            parts = [item.text for item in self.tokens[index + 2 : close] if item.kind in {"string", "template"}]
            named = any(item.kind == "name" and item.text in self.paths for item in self.tokens[index + 2 : close])
            if named or credential_path(parts) or any(credential_path([part]) for part in parts):
                return self._read(token.line, SourceKind.CREDENTIAL_FILE)
            inner = self.taint(index + 2, close)
            if inner is not None and inner.kind is SourceKind.CREDENTIAL_FILE:
                return inner
        if (receiver is None and token.text in _DOWNLOADS) or (receiver, token.text) in _DOWNLOAD_METHODS:
            return self._read(token.line, SourceKind.DOWNLOAD)
        return None

    def _whole_environment(self, index: int) -> bool:
        tokens = self.tokens
        if index + 2 >= len(tokens) or tokens[index + 1].text != "." or tokens[index + 2].text != "env":
            return False
        after = tokens[index + 3].text if index + 3 < len(tokens) else ""
        return after not in {".", "[", "?."}

    def _is_connection(self, start: int, end: int) -> bool:
        for index in range(start, min(end, len(self.tokens)) - 2):
            if (
                self.tokens[index + 1].text == "."
                and (self.tokens[index].text, self.tokens[index + 2].text) in _CONNECTIONS
            ):
                return True
            if self.tokens[index].text == "new" and self.tokens[index + 1].text in {"WebSocket", "XMLHttpRequest"}:
                return True
        return False

    def _sink(self, index: int) -> SinkKind | None:
        tokens = self.tokens
        token = tokens[index]
        if token.kind != "name":
            return None
        receiver = tokens[index - 2].text if index >= 2 and tokens[index - 1].text in {".", "?."} else None
        if receiver is None and token.text in _EXEC_CALLS:
            return SinkKind.EXECUTION
        if (receiver, token.text) in _EXEC_METHODS:
            return SinkKind.EXECUTION
        if receiver is None and token.text in _NETWORK_CALLS:
            return SinkKind.NETWORK
        if (receiver, token.text) in _NETWORK_METHODS:
            return SinkKind.NETWORK
        if receiver is not None and receiver in self.connections and token.text in _CONNECTION_METHODS:
            return SinkKind.NETWORK
        return None

    def _open_paren(self, index: int) -> int | None:
        if index + 1 < len(self.tokens) and self.tokens[index + 1].text == "(":
            return index + 1
        return None

    def _expression_end(self, start: int) -> int:
        """Where an assigned value ends, at most ``MAX_EXPRESSION`` tokens on (minified code)."""
        depth = 0
        for index in range(start, min(len(self.tokens), start + MAX_EXPRESSION)):
            text = self.tokens[index].text
            if text in "([{":
                depth += 1
            elif text in ")]}":
                if depth == 0:
                    return index
                depth -= 1
            elif depth == 0 and text in {";", ","}:
                return index
            elif depth == 0 and index > start and self.tokens[index].line != self.tokens[index - 1].line:
                previous = self.tokens[index - 1].text
                if previous not in {"+", "=", "(", ",", ".", "?", ":", "&&", "||", "??", "=>"} and text not in {
                    ".",
                    "?.",
                }:
                    return index
        return len(self.tokens)

    def _read(self, line: int, kind: SourceKind) -> Site:
        return self.reads.setdefault((line, kind), Site(line, kind))


def _matching(tokens: list[Token]) -> dict[int, int]:
    """The index of the closing bracket for each opening one."""
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for index, token in enumerate(tokens):
        if token.kind != "punct":
            continue
        if token.text in "([{":
            stack.append(index)
        elif token.text in ")]}" and stack:
            pairs[stack.pop()] = index
    return pairs


def analyse_javascript(text: str) -> Analysis | None:
    try:
        tokens = tokenize(text)
    except RecursionError:
        return None
    return _Flows(tokens).run()
