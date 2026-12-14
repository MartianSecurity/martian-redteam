"""Read a TypeScript or JavaScript file into the shared expression form (MartianSecurity/martian-notes#491).

No TypeScript parser is used. A tokenizer tells comments, strings, template literals, regular
expressions, numbers, names and punctuation apart, and a small expression parser reads what the
catalogue needs: imports (``import``, ``require``), ``const``/``let``/``var`` bindings for constant
resolution, and every call (``f(...)``, ``new C(...)``, ``x.m(...)``) with its arguments as literals,
arrays, object literals, functions and names. Type annotations, generics, ``as`` and ``satisfies``
are skipped. Anything the parser does not read is an opaque value, reported as not resolvable.

Why not a parser library: tree-sitter (MIT) with its TypeScript grammar (MIT) would pass the licence
check, but ships native code per platform in the worker image, and the Claude Agent SDK's type file
may not be vendored at all (its licence is all rights reserved). The facts read here are call
arguments, which a tokenizer reads reliably; a file it cannot follow is reported, never treated as
clean. The scanned file is never run, evaluated or imported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from martian.scanner.agentcode.ir import Call, Expr, Func, Lit, Map, Module, Opaque, Ref, Seq, Text
from martian.scanner.artifacts import SourceFile, Span

MAX_DEPTH = 40
MAX_TOKENS = 400_000
"""A file with more tokens than this is reported as not read, not read in part."""

_PUNCT = sorted(
    [
        "...", "===", "!==", "**=", "<<=", ">>=", ">>>", "&&=", "||=", "??=", "=>", "==", "!=", "<=", ">=",
        "&&", "||", "??", "?.", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "**", "<<", ">>",
        "{", "}", "(", ")", "[", "]", ";", ",", "<", ">", "+", "-", "*", "/", "%", "&", "|", "^", "!", "~",
        "?", ":", "=", ".", "@", "#",
    ],
    key=len,
    reverse=True,
)  # fmt: skip
_IDENT = re.compile(r"[A-Za-z_$\u0080-￿][\w$\u0080-￿]*")
_NUMBER = re.compile(r"(?:0[xXoObB][\da-fA-F_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?|\.\d[\d_]*)n?")
_REGEX_BEFORE = {
    "(", ",", "=", ":", "[", "!", "&", "|", "?", "{", "}", ";", "+", "-", "*", "%", "<", ">", "~", "^",
    "=>", "==", "===", "!=", "!==", "&&", "||", "??", "return", "typeof", "case", "do", "else", "in",
    "of", "new", "delete", "void", "throw", "yield", "await",
}  # fmt: skip
_KEYWORD_LITERALS = {"true": True, "false": False, "null": None, "undefined": None}
_BINARY = {
    "+", "-", "*", "/", "%", "**", "==", "===", "!=", "!==", "<", ">", "<=", ">=", "&&", "||", "??", "&",
    "|", "^", "<<", ">>", ">>>", "in", "instanceof",
}  # fmt: skip


@dataclass(frozen=True)
class Token:
    kind: str
    """``name``, ``string``, ``template``, ``number``, ``regex`` or ``punct``."""
    text: str
    start: int
    end: int
    """Character offsets into the decoded text."""


class TokenizeError(ValueError):
    pass


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in " \t\r\n\f\v﻿   ":
            index += 1
            continue
        if text.startswith("//", index) or (index == 0 and text.startswith("#!")):
            end = text.find("\n", index)
            index = length if end < 0 else end
            continue
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            if end < 0:
                raise TokenizeError("an unclosed comment")
            index = end + 2
            continue
        if char in "\"'":
            end = _string_end(text, index, char)
            tokens.append(Token("string", text[index:end], index, end))
            index = end
            continue
        if char == "`":
            end = _template_end(text, index)
            tokens.append(Token("template", text[index:end], index, end))
            index = end
            continue
        if char == "/" and _regex_allowed(tokens):
            regex_end = _regex_end(text, index)
            if regex_end is not None:
                tokens.append(Token("regex", text[index:regex_end], index, regex_end))
                index = regex_end
                continue
        match = _IDENT.match(text, index)
        if match:
            tokens.append(Token("name", match.group(0), index, match.end()))
            index = match.end()
            continue
        match = _NUMBER.match(text, index)
        if match and match.end() > index:
            tokens.append(Token("number", match.group(0), index, match.end()))
            index = match.end()
            continue
        for punct in _PUNCT:
            if text.startswith(punct, index):
                tokens.append(Token("punct", punct, index, index + len(punct)))
                index += len(punct)
                break
        else:
            index += 1  # a character no token starts with (a stray backslash); skipped
        if len(tokens) > MAX_TOKENS:
            raise TokenizeError(f"more than {MAX_TOKENS} tokens")
    return tokens


def _string_end(text: str, start: int, quote: str) -> int:
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == quote:
            return index + 1
        if char == "\n":
            raise TokenizeError("a string runs past the end of its line")
        index += 1
    raise TokenizeError("an unclosed string")


def _template_end(text: str, start: int) -> int:
    index = start + 1
    depth = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if depth == 0 and char == "`":
            return index + 1
        if text.startswith("${", index):
            depth += 1
            index += 2
            continue
        if depth > 0:
            if char in "\"'":
                index = _string_end(text, index, char)
                continue
            if char == "`":
                index = _template_end(text, index)
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
        index += 1
    raise TokenizeError("an unclosed template literal")


def _regex_allowed(tokens: list[Token]) -> bool:
    if not tokens:
        return True
    last = tokens[-1]
    if last.kind == "punct":
        return last.text in _REGEX_BEFORE
    return last.kind == "name" and last.text in _REGEX_BEFORE


def _regex_end(text: str, start: int) -> int | None:
    index = start + 1
    in_class = False
    while index < len(text):
        char = text[index]
        if char == "\n":
            return None
        if char == "\\":
            index += 2
            continue
        if char == "[":
            in_class = True
        elif char == "]":
            in_class = False
        elif char == "/" and not in_class:
            index += 1
            while index < len(text) and (text[index].isalnum() or text[index] == "_"):
                index += 1
            return index
        index += 1
    return None


def _unquote(token: str) -> str:
    body = token[1:-1]
    if "\\" not in body:
        return body
    replacements = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "b": "\b", "f": "\f", "v": "\v"}
    out: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            nxt = body[index + 1]
            if nxt == "u" and body[index + 2 : index + 3] == "{":
                close = body.find("}", index)
                try:
                    out.append(chr(int(body[index + 3 : close], 16)))
                except ValueError:
                    out.append(body[index : close + 1])
                index = close + 1
                continue
            if nxt == "u":
                try:
                    out.append(chr(int(body[index + 2 : index + 6], 16)))
                except ValueError:
                    out.append(body[index : index + 6])
                index += 6
                continue
            if nxt == "x":
                try:
                    out.append(chr(int(body[index + 2 : index + 4], 16)))
                except ValueError:
                    out.append(body[index : index + 4])
                index += 4
                continue
            if nxt == "\n":
                index += 2
                continue
            out.append(replacements.get(nxt, nxt))
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


class ParseError(ValueError):
    pass


class TypeScriptFile:
    """The tokens of one file and the expressions read from them."""

    def __init__(self, source: SourceFile) -> None:
        self.source = source
        self.text = source.data.decode("utf-8", errors="surrogateescape")
        self.ascii = source.data.isascii()
        self._byte_offsets: list[int] | None = None
        self.tokens = tokenize(self.text)
        self.module = Module(source.path, "typescript")
        self.bindings: dict[str, list[int]] = {}
        """Name to the token index where each binding's value starts."""
        self.functions: dict[str, int] = {}
        """Name of a function declaration to the token index of its parameter list."""
        self._resolving: set[str] = set()

    # Spans ------------------------------------------------------------------------------------

    def byte(self, char_offset: int) -> int:
        if self.ascii:
            return char_offset
        if self._byte_offsets is None:
            offsets = [0]
            total = 0
            for char in self.text:
                total += len(char.encode("utf-8", errors="surrogateescape"))
                offsets.append(total)
            self._byte_offsets = offsets
        return self._byte_offsets[min(char_offset, len(self._byte_offsets) - 1)]

    def span(self, start_token: int, end_token: int) -> Span:
        """The span from the start of one token to the end of another (inclusive)."""
        end_token = max(start_token, min(end_token, len(self.tokens) - 1))
        start = self.byte(self.tokens[start_token].start)
        end = self.byte(self.tokens[end_token].end)
        return self.source.span(start, end)

    def char_span(self, start: int, end: int) -> Span:
        return self.source.span(self.byte(start), self.byte(end))

    # Helpers ----------------------------------------------------------------------------------

    def at(self, index: int, text: str) -> bool:
        return (
            index < len(self.tokens)
            and self.tokens[index].text == text
            and self.tokens[index].kind in {"punct", "name"}
        )

    def closing(self, index: int) -> int:
        """The index of the bracket that closes the one at ``index``."""
        pairs = {"(": ")", "[": "]", "{": "}"}
        opener = self.tokens[index].text
        closer = pairs[opener]
        depth = 0
        for position in range(index, len(self.tokens)):
            token = self.tokens[position]
            if token.kind != "punct":
                continue
            if token.text in pairs:
                depth += 1
            elif token.text in {")", "]", "}"}:
                depth -= 1
                if depth == 0:
                    if token.text != closer:
                        raise ParseError("brackets do not match")
                    return position
        raise ParseError("an unclosed bracket")

    def skip_type(self, index: int) -> int:
        """The index after a type annotation starting at ``index``."""
        depth = 0
        while index < len(self.tokens):
            token = self.tokens[index]
            if token.kind == "punct":
                if token.text in {"(", "[", "{", "<"}:
                    depth += 1
                elif token.text in {")", "]", "}", ">"}:
                    if depth == 0:
                        return index
                    depth -= 1
                elif token.text == ">>":
                    depth -= 2
                    if depth < 0:
                        return index
                elif token.text in {",", ";", "=", "=>"} and depth == 0:
                    return index
            index += 1
        return index

    # Declarations -----------------------------------------------------------------------------

    def collect(self) -> None:
        tokens = self.tokens
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if token.kind == "name":
                if token.text == "import" and not self.at(index + 1, "(") and not self.at(index - 1, "."):
                    index = self._import(index)
                    continue
                if token.text in {"const", "let", "var"} and not self.at(index - 1, "."):
                    index = self._declaration(index)
                    continue
                if token.text == "function" and index + 1 < len(tokens) and tokens[index + 1].kind == "name":
                    name = tokens[index + 1].text
                    params = index + 2
                    if self.at(params, "<"):
                        params = self.skip_type(params + 1) + 1
                    if self.at(params, "("):
                        self.functions.setdefault(name, params)
            index += 1

    def _import(self, index: int) -> int:
        tokens = self.tokens
        end = index + 1
        while end < len(tokens) and not (tokens[end].kind == "string" and self.at(end - 1, "from")):
            if tokens[end].text == ";" or (tokens[end].kind == "string" and end == index + 1):
                break
            end += 1
            if end - index > 400:
                return index + 1
        if end >= len(tokens) or tokens[end].kind != "string":
            return index + 1
        module = _unquote(tokens[end].text)
        position = index + 1
        if self.at(position, "type"):
            return end + 1
        while position < end:
            token = tokens[position]
            if (
                token.kind == "name"
                and token.text not in {"from", "as", "type"}
                and (self.at(position + 1, ",") or self.at(position + 1, "from"))
            ):
                self.module.imports[token.text] = f"{module}:default"
            elif token.text == "*" and self.at(position + 1, "as") and position + 2 < end:
                self.module.imports[tokens[position + 2].text] = module
                position += 3
                continue
            elif token.text == "{":
                close = self.closing(position)
                self._named(position + 1, close, module)
                position = close + 1
                continue
            position += 1
        return end + 1

    def _named(self, start: int, end: int, module: str) -> None:
        position = start
        while position < end:
            token = self.tokens[position]
            if token.kind == "name" and token.text != "type":
                local = token.text
                exported = token.text
                if position + 2 < end and (self.at(position + 1, "as") or self.at(position + 1, ":")):
                    local = self.tokens[position + 2].text
                    position += 2
                self.module.imports[local] = f"{module}:{exported}"
            position += 1

    def _declaration(self, index: int) -> int:
        tokens = self.tokens
        position = index + 1
        if position >= len(tokens):
            return position
        if tokens[position].kind == "name":
            name = tokens[position].text
            position += 1
            if self.at(position, ":"):
                position = self.skip_type(position + 1)
            if self.at(position, "="):
                value = position + 1
                if self._require(value) is not None:
                    self.module.imports[name] = self._require(value) or ""
                else:
                    self.bindings.setdefault(name, []).append(value)
            return position
        if self.at(position, "{"):
            close = self.closing(position)
            if self.at(close + 1, "="):
                module = self._require(close + 2)
                if module is not None:
                    self._named(position + 1, close, module)
            return close + 1
        return position

    def _require(self, index: int) -> str | None:
        tokens = self.tokens
        if self.at(index, "await"):
            index += 1
        if (
            (self.at(index, "require") or self.at(index, "import"))
            and self.at(index + 1, "(")
            and index + 2 < len(tokens)
            and tokens[index + 2].kind == "string"
        ):
            return _unquote(tokens[index + 2].text)
        return None

    # Expressions ------------------------------------------------------------------------------

    def resolve(self, name: str, at: int, depth: int) -> Expr:
        token_span = self.span(at, at)
        if name in self.module.imports:
            return Ref(token_span, self.module.imports[name], True)
        if name in _KEYWORD_LITERALS:
            return Lit(token_span, _KEYWORD_LITERALS[name])
        starts = self.bindings.get(name)
        if starts:
            if len(starts) > 1:
                return Opaque(token_span, name, "assigned more than once")
            if name in self._resolving or depth > MAX_DEPTH:
                return Opaque(token_span, name, "refers to itself")
            self._resolving.add(name)
            try:
                value, _ = self.expression(starts[0], depth + 1)
            except ParseError:
                return Opaque(token_span, name, "not read")
            finally:
                self._resolving.discard(name)
            return value
        if name in self.functions:
            try:
                return self._function_from(self.functions[name], name, depth)
            except ParseError:
                return Ref(token_span, f"local:{name}")
        return Opaque(token_span, name, "a value built at run time")

    def expression(self, index: int, depth: int = 0) -> tuple[Expr, int]:
        """The expression starting at ``index`` and the index after it."""
        if depth > MAX_DEPTH:
            raise ParseError("nested too deeply")
        value, position = self._unary(index, depth)
        while position < len(self.tokens):
            token = self.tokens[position]
            if token.kind == "name" and token.text in {"as", "satisfies"}:
                position = self.skip_type(position + 1)
                continue
            if token.kind == "punct" and token.text == "!" and not self.at(position + 1, "="):
                position += 1
                continue
            if token.text in _BINARY and token.kind in {"punct", "name"}:
                right, after = self._unary(position + 1, depth + 1)
                if token.text == "+" and _is_text(value) and _is_text(right):
                    value = _concat(value, right, self.span(index, after - 1))
                else:
                    value = Opaque(self.span(index, after - 1), self._text(index, after), "computed at run time")
                position = after
                continue
            if token.text == "?" and token.kind == "punct":
                _, after_true = self.expression(position + 1, depth + 1)
                if not self.at(after_true, ":"):
                    raise ParseError("a conditional without its second branch")
                _, after = self.expression(after_true + 1, depth + 1)
                value = Opaque(self.span(index, after - 1), self._text(index, after), "chosen at run time")
                position = after
                continue
            break
        return value, position

    def _text(self, start: int, end: int) -> str:
        if start >= len(self.tokens):
            return ""
        last = self.tokens[min(end, len(self.tokens)) - 1]
        return self.text[self.tokens[start].start : last.end][:200]

    def _unary(self, index: int, depth: int) -> tuple[Expr, int]:
        if index >= len(self.tokens):
            raise ParseError("the file ends inside an expression")
        token = self.tokens[index]
        if token.kind == "name" and token.text in {"await", "void", "typeof", "delete"}:
            inner, after = self._unary(index + 1, depth + 1)
            if token.text == "await":
                return inner, after
            return Opaque(self.span(index, after - 1), self._text(index, after), "computed at run time"), after
        if token.kind == "punct" and token.text in {"!", "-", "+", "~", "++", "--", "..."}:
            inner, after = self._unary(index + 1, depth + 1)
            if token.text == "-" and isinstance(inner, Lit) and isinstance(inner.value, int | float):
                return Lit(self.span(index, after - 1), -inner.value), after
            return Opaque(self.span(index, after - 1), self._text(index, after), "computed at run time"), after
        if token.kind == "punct" and token.text == "<":  # an old-style type assertion <T>x
            return self._unary(self.skip_type(index + 1) + 1, depth + 1)
        value, position = self._primary(index, depth)
        return self._postfix(value, index, position, depth)

    def _postfix(self, value: Expr, start: int, position: int, depth: int) -> tuple[Expr, int]:
        tokens = self.tokens
        while position < len(tokens):
            token = tokens[position]
            if token.kind == "punct" and token.text in {".", "?."}:
                if position + 1 >= len(tokens):
                    break
                member = tokens[position + 1]
                if member.kind == "punct" and member.text in {"(", "["}:  # a?.(x) and a?.[x]
                    position += 1
                    continue
                value = _member(value, member.text, self.span(start, position + 1))
                position += 2
                continue
            if token.kind == "punct" and token.text == "[":
                close = self.closing(position)
                value = Opaque(self.span(start, close), self._text(start, close + 1), "an element chosen at run time")
                position = close + 1
                continue
            if token.kind == "punct" and token.text == "(":
                value, position = self._call(value, start, position, depth, new=False)
                continue
            if token.kind == "punct" and token.text == "<" and _generic_call(self, position):
                position = self.skip_type(position + 1) + 1
                continue
            if token.kind == "template":
                value = Opaque(self.span(start, position), self._text(start, position + 1), "a tagged template")
                position += 1
                continue
            break
        return value, position

    def _call(self, callee: Expr, start: int, open_index: int, depth: int, *, new: bool) -> tuple[Expr, int]:
        close = self.closing(open_index)
        args = self._arguments(open_index + 1, close, depth)
        name = _callee_name(callee)
        receiver = callee.receiver if isinstance(callee, _Member) else None
        call = Call(self.span(start, close), name, tuple(args), receiver=receiver)
        return call, close + 1

    def _arguments(self, start: int, end: int, depth: int) -> list[Expr]:
        args: list[Expr] = []
        position = start
        while position < end:
            if self.at(position, ","):
                position += 1
                continue
            value, after = self.expression(position, depth + 1)
            args.append(value)
            if after <= position:
                raise ParseError("an argument that does not advance")
            position = after
            if position < end and not self.at(position, ","):
                raise ParseError("an argument list this reader does not follow")
        return args

    def _primary(self, index: int, depth: int) -> tuple[Expr, int]:
        tokens = self.tokens
        token = tokens[index]
        span = self.span(index, index)
        if token.kind == "string":
            return Lit(span, _unquote(token.text)), index + 1
        if token.kind == "template":
            return self._template(token), index + 1
        if token.kind == "number":
            text = token.text.replace("_", "").rstrip("n")
            try:
                number: int | float = (
                    int(text, 0) if not any(c in text for c in ".eE") or text.startswith("0x") else float(text)
                )
            except ValueError:
                return Opaque(span, token.text, "a number this reader does not follow"), index + 1
            return Lit(span, number), index + 1
        if token.kind == "regex":
            return Opaque(span, token.text, "a regular expression"), index + 1
        if token.kind == "punct" and token.text == "[":
            close = self.closing(index)
            items: list[Expr] = []
            position = index + 1
            while position < close:
                if self.at(position, ","):
                    position += 1
                    continue
                if self.at(position, "..."):
                    item, position = self.expression(position + 1, depth + 1)
                    items.append(Opaque(item.span, describe_spread(item), "spread at run time"))
                else:
                    item, position = self.expression(position, depth + 1)
                    items.append(item)
                if position < close and not self.at(position, ","):
                    raise ParseError("an array this reader does not follow")
            return Seq(self.span(index, close), tuple(items)), close + 1
        if token.kind == "punct" and token.text == "{":
            return self._object(index, depth)
        if token.kind == "punct" and token.text == "(":
            close = self.closing(index)
            if self.at(close + 1, "=>") or (self.at(close + 1, ":") and self._arrow_after_type(close + 2)):
                return self._arrow(index, close, depth)
            inner, after = self.expression(index + 1, depth + 1)
            return inner, close + 1
        if token.kind == "name":
            if token.text == "new":
                return self._new(index, depth)
            if token.text in {"function", "async"}:
                if token.text == "async" and self.at(index + 1, "function"):
                    return self._function_expression(index + 1, depth)
                if token.text == "async" and (
                    self.at(index + 1, "(")
                    or (index + 1 < len(tokens) and tokens[index + 1].kind == "name" and self.at(index + 2, "=>"))
                ):
                    return self._primary(index + 1, depth)
                if token.text == "function":
                    return self._function_expression(index, depth)
            if self.at(index + 1, "=>"):
                return self._arrow_single(index, depth)
            if token.text == "class":
                body = index + 1
                while body < len(tokens) and not self.at(body, "{"):
                    body += 1
                close = self.closing(body)
                return Opaque(self.span(index, close), "class", "a class built here"), close + 1
            value = self.resolve(token.text, index, depth)
            if isinstance(value, Opaque) and value.reason == "a value built at run time":
                return _Member(span, token.text, None, None), index + 1
            if isinstance(value, Ref | Call):
                return _Member(
                    span, value.symbol if isinstance(value, Ref) else f"{value.callee}()", value, value
                ), index + 1
            return value, index + 1
        raise ParseError(f"an expression this reader does not follow at {token.text!r}")

    def _arrow_after_type(self, index: int) -> bool:
        end = self.skip_type(index)
        return self.at(end, "=>")

    def _template(self, token: Token) -> Expr:
        raw = token.text[1:-1]
        parts: list[tuple[str, Span]] = []
        holes: list[Expr] = []
        position = 0
        base = token.start + 1
        while position <= len(raw):
            found = raw.find("${", position)
            while found > 0 and raw[found - 1] == "\\":
                found = raw.find("${", found + 2)
            chunk_end = len(raw) if found < 0 else found
            chunk = raw[position:chunk_end]
            if chunk:
                parts.append((_unquote("`" + chunk + "`"), self.char_span(base + position, base + chunk_end)))
            if found < 0:
                break
            depth = 0
            close = found + 2
            while close < len(raw):
                if raw[close] == "{":
                    depth += 1
                elif raw[close] == "}":
                    if depth == 0:
                        break
                    depth -= 1
                close += 1
            hole_text = raw[found + 2 : close]
            holes.append(self._hole(hole_text, base + found + 2, base + close))
            position = close + 1
        span = self.char_span(token.start, token.end)
        if not holes:
            return Lit(span, "".join(part for part, _ in parts))
        return Text(span, tuple(parts), tuple(holes))

    def _hole(self, text: str, start: int, end: int) -> Expr:
        name = text.strip()
        span = self.char_span(start, end)
        if _IDENT.fullmatch(name):
            index = next((i for i, token in enumerate(self.tokens) if token.start >= start), None)
            if index is not None:
                value = self.resolve(name, index, 1)
                if not isinstance(value, Opaque):
                    return value
        return Opaque(span, name[:200], "put into the text at run time")

    def _object(self, index: int, depth: int) -> tuple[Expr, int]:
        tokens = self.tokens
        close = self.closing(index)
        items: list[tuple[str | None, Expr]] = []
        position = index + 1
        while position < close:
            token = tokens[position]
            if self.at(position, ","):
                position += 1
                continue
            if self.at(position, "..."):
                value, position = self.expression(position + 1, depth + 1)
                items.append((None, value))
                continue
            if (
                token.kind == "name"
                and token.text in {"get", "set", "async", "static"}
                and position + 1 < close
                and not self.at(position + 1, ":")
                and not self.at(position + 1, "(")
                and not self.at(position + 1, ",")
            ):
                position += 1
                token = tokens[position]
            if self.at(position, "*"):
                position += 1
                token = tokens[position]
            if token.kind in {"name", "string", "number"}:
                key = _unquote(token.text) if token.kind == "string" else token.text
                after = position + 1
            elif self.at(position, "["):
                end = self.closing(position)
                key = f"<{self._text(position + 1, end)}>"
                after = end + 1
            else:
                raise ParseError("an object literal this reader does not follow")
            if self.at(after, "?"):
                after += 1
            if self.at(after, ":"):
                value, position = self.expression(after + 1, depth + 1)
                items.append((key, value))
            elif self.at(after, "(") or self.at(after, "<"):
                params_at = after if self.at(after, "(") else self.skip_type(after + 1) + 1
                value, position = self._method(position, params_at, key, depth)
                items.append((key, value))
            elif self.at(after, "="):  # a default in a destructuring pattern
                _, position = self.expression(after + 1, depth + 1)
                items.append((key, self.resolve(key, position - 1, depth)))
            else:
                items.append((key, self.resolve(key, position, depth)))
                position = after
            if position < close and not self.at(position, ","):
                raise ParseError("an object literal this reader does not follow")
        return Map(self.span(index, close), tuple(items)), close + 1

    def _method(self, name_index: int, params_at: int, name: str, depth: int) -> tuple[Expr, int]:
        close = self.closing(params_at)
        body = close + 1
        if self.at(body, ":"):
            body = self.skip_type(body + 1)
        if not self.at(body, "{"):
            raise ParseError("a method without a body")
        end = self.closing(body)
        func = Func(self.span(name_index, end), name, self._params(params_at, close), body=self._body_calls(body, end))
        return func, end + 1

    def _params(self, open_index: int, close: int) -> tuple[str, ...]:
        names: list[str] = []
        depth = 0
        expect_name = True
        for position in range(open_index + 1, close):
            token = self.tokens[position]
            if token.kind == "punct" and token.text in {"(", "[", "{", "<"}:
                depth += 1
                if token.text == "{" and depth == 1:
                    expect_name = True
                continue
            if token.kind == "punct" and token.text in {")", "]", "}", ">"}:
                depth -= 1
                continue
            if token.kind == "punct" and token.text in {",", "..."}:
                expect_name = True
                continue
            if token.kind == "punct" and token.text in {":", "="}:
                expect_name = False
                continue
            if token.kind == "name" and expect_name and depth <= 1:
                names.append(token.text)
                expect_name = False
        return tuple(names)

    def _arrow(self, open_index: int, close: int, depth: int) -> tuple[Expr, int]:
        arrow = close + 1
        if self.at(arrow, ":"):
            arrow = self.skip_type(arrow + 1)
        params = self._params(open_index, close)
        return self._arrow_body(open_index, arrow + 1, params, depth)

    def _arrow_single(self, index: int, depth: int) -> tuple[Expr, int]:
        return self._arrow_body(index, index + 2, (self.tokens[index].text,), depth)

    def _arrow_body(self, start: int, body: int, params: tuple[str, ...], depth: int) -> tuple[Expr, int]:
        if self.at(body, "{"):
            end = self.closing(body)
            return Func(self.span(start, end), None, params, body=self._body_calls(body, end)), end + 1
        value, after = self.expression(body, depth + 1)
        func = Func(self.span(start, after - 1), None, params, body=self._body_calls(body, after - 1), returns=value)
        return func, after

    def _function_expression(self, index: int, depth: int) -> tuple[Expr, int]:
        position = index + 1
        name: str | None = None
        if self.at(position, "*"):
            position += 1
        if position < len(self.tokens) and self.tokens[position].kind == "name":
            name = self.tokens[position].text
            position += 1
        if self.at(position, "<"):
            position = self.skip_type(position + 1) + 1
        if not self.at(position, "("):
            raise ParseError("a function without parameters")
        return self._function_at(index, position, name)

    def _function_from(self, params_at: int, name: str, depth: int) -> Func:
        func, _ = self._function_at(params_at, params_at, name)
        return func

    def _function_at(self, start: int, params_at: int, name: str | None) -> tuple[Func, int]:
        close = self.closing(params_at)
        body = close + 1
        if self.at(body, ":"):
            body = self.skip_type(body + 1)
        if not self.at(body, "{"):
            raise ParseError("a function without a body")
        end = self.closing(body)
        return Func(
            self.span(start, end), name, self._params(params_at, close), body=self._body_calls(body, end)
        ), end + 1

    def _new(self, index: int, depth: int) -> tuple[Expr, int]:
        position = index + 1
        if position >= len(self.tokens) or self.tokens[position].kind != "name":
            raise ParseError("new without a class name")
        callee: Expr = self.resolve(self.tokens[position].text, position, depth)
        if isinstance(callee, Opaque):
            callee = _Member(callee.span, self.tokens[position].text, None, None)
        elif isinstance(callee, Ref):
            callee = _Member(callee.span, callee.symbol, callee, None)
        position += 1
        while self.at(position, ".") and position + 1 < len(self.tokens):
            callee = _member(callee, self.tokens[position + 1].text, self.span(index, position + 1))
            position += 2
        if self.at(position, "<"):
            position = self.skip_type(position + 1) + 1
        if not self.at(position, "("):
            name = _callee_name(callee)
            return Call(self.span(index, position - 1), name), position
        value, after = self._call(callee, index, position, depth, new=True)
        return self._postfix(value, index, after, depth)

    def _body_calls(self, start: int, end: int) -> list[tuple[str, int, str]]:
        """The calls written between two tokens: ``(callee, line, text)``, for effect labels."""
        calls: list[tuple[str, int, str]] = []
        position = start
        while position < end and len(calls) < 500:
            token = self.tokens[position]
            if token.kind == "name" and self.at(position + 1, "(") and not self.at(position - 1, "."):
                head = self.module.imports.get(token.text, token.text)
                close = self._safe_closing(position + 1)
                calls.append(
                    (
                        head,
                        self.span(position, position).start_line,
                        self.text[token.start : self.tokens[close].end][:400],
                    )
                )
            elif token.kind == "name" and self.at(position + 1, "."):
                chain = [token.text]
                cursor = position + 1
                while self.at(cursor, ".") and cursor + 1 < end and self.tokens[cursor + 1].kind == "name":
                    chain.append(self.tokens[cursor + 1].text)
                    cursor += 2
                if self.at(cursor, "(") and not self.at(position - 1, "."):
                    head = self.module.imports.get(chain[0], chain[0])
                    close = self._safe_closing(cursor)
                    text = self.text[token.start : self.tokens[close].end][:400]
                    calls.append((".".join([head, *chain[1:]]), self.span(position, position).start_line, text))
                position = cursor
                continue
            position += 1
        return calls

    def _safe_closing(self, index: int) -> int:
        try:
            return self.closing(index)
        except ParseError:
            return index

    # Calls ------------------------------------------------------------------------------------

    def read(self) -> Module:
        self.collect()
        tokens = self.tokens
        unread = 0
        for index, token in enumerate(tokens):
            if token.kind != "name" or self.at(index - 1, ".") or self.at(index - 1, "?."):
                continue
            if token.text in {
                "function",
                "if",
                "for",
                "while",
                "switch",
                "catch",
                "return",
                "typeof",
                "import",
                "super",
                "this",
            }:
                continue
            if self.at(index - 1, "function") or self.at(index - 1, "class") or self.at(index - 1, "new"):
                continue
            starts_call = token.text == "new" or self._call_follows(index)
            if not starts_call:
                continue
            try:
                value, _ = self._unary(index, 0) if token.text != "new" else self._new(index, 0)
            except (ParseError, IndexError, KeyError):
                unread += 1
                continue
            for call in _calls_in_chain(value):
                self.module.calls.append(call)
        for name, starts in self.bindings.items():
            if len(starts) == 1:
                try:
                    value, _ = self.expression(starts[0], 1)
                except (ParseError, IndexError, KeyError):
                    continue
                self.module.assigned[name] = value
        for name, params_at in self.functions.items():
            try:
                self.module.functions[name] = self._function_from(params_at, name, 0)
            except (ParseError, IndexError, KeyError):
                continue
        if unread:
            self.module.problems.append(f"{unread} call(s) this reader does not follow")
        for token in tokens:
            if token.kind == "string" and len(token.text.split()) >= 3:
                self.module.strings.append((_unquote(token.text), self.char_span(token.start, token.end)))
        return self.module

    def _call_follows(self, index: int) -> bool:
        position = index + 1
        while self.at(position, ".") or self.at(position, "?."):
            if position + 1 >= len(self.tokens) or self.tokens[position + 1].kind != "name":
                return False
            position += 2
        if self.at(position, "<") and _generic_call(self, position):
            position = self.skip_type(position + 1) + 1
        return self.at(position, "(")


@dataclass(frozen=True)
class _Member(Expr):
    """A name or a member chain while it is being read: becomes a :class:`Ref` or a callee name."""

    path: str
    base: Ref | Call | None
    receiver: Expr | None


def _member(value: Expr, name: str, span: Span) -> Expr:
    if isinstance(value, _Member):
        return _Member(
            span,
            f"{value.path}.{name}" if value.base is None or not value.path.endswith("()") else f"{value.path}.{name}",
            value.base,
            value,
        )
    if isinstance(value, Ref):
        return _Member(
            span, f"{value.symbol}.{name}" if ":" in value.symbol else f"{value.symbol}:{name}", value, value
        )
    if isinstance(value, Call):
        return _Member(span, f"{value.callee}().{name}", value, value)
    return Opaque(span, name, "a member of a value built at run time")


def _callee_name(callee: Expr) -> str:
    if isinstance(callee, _Member):
        return callee.path
    if isinstance(callee, Ref):
        return callee.symbol
    if isinstance(callee, Call):
        return f"{callee.callee}()"
    if isinstance(callee, Opaque):
        return callee.text
    return type(callee).__name__


def _calls_in_chain(value: Expr) -> list[Call]:
    """The calls of a call chain read at one position, outermost last (``a().b()`` gives both)."""
    found: list[Call] = []
    current: Expr | None = value
    start = value.span.start_offset
    while isinstance(current, Call) and current.span.start_offset == start:
        # A receiver that resolved through a binding was read where it is written; only the
        # calls written at this position are this position's calls.
        found.append(_finish(current))
        receiver = current.receiver
        current = receiver.base if isinstance(receiver, _Member) else receiver
    return list(reversed(found))


def _finish(call: Call) -> Call:
    """A call with its member placeholders turned into references."""
    args = tuple(_plain(item) for item in call.args)
    receiver = call.receiver
    if isinstance(receiver, _Member):
        receiver = receiver.base
    return Call(call.span, call.callee, args, call.kwargs, receiver=receiver)


def _plain(expr: Expr) -> Expr:
    if isinstance(expr, _Member):
        if expr.base is not None and expr.path in {expr.base.symbol if isinstance(expr.base, Ref) else ""}:
            return expr.base
        if expr.base is not None and isinstance(expr.base, Call) and expr.path == f"{expr.base.callee}()":
            return expr.base
        return Ref(expr.span, expr.path, expr.base is not None)
    if isinstance(expr, Call):
        return _finish(expr)
    if isinstance(expr, Seq):
        return Seq(expr.span, tuple(_plain(item) for item in expr.items))
    if isinstance(expr, Map):
        return Map(expr.span, tuple((key, _plain(value)) for key, value in expr.items))
    if isinstance(expr, Func) and expr.returns is not None:
        return Func(expr.span, expr.name, expr.params, expr.doc, expr.doc_span, expr.body, _plain(expr.returns))
    if isinstance(expr, Text):
        return Text(expr.span, expr.parts, tuple(_plain(item) for item in expr.holes))
    return expr


def _generic_call(reader: TypeScriptFile, index: int) -> bool:
    end = reader.skip_type(index + 1)
    return reader.at(end, ">") and reader.at(end + 1, "(")


def _is_text(expr: Expr) -> bool:
    return (isinstance(expr, Lit) and isinstance(expr.value, str)) or isinstance(
        expr, Text | Opaque | _Member | Ref | Call
    )


def _concat(left: Expr, right: Expr, span: Span) -> Expr:
    if (
        isinstance(left, Lit)
        and isinstance(right, Lit)
        and isinstance(left.value, str)
        and isinstance(right.value, str)
    ):
        return Lit(span, left.value + right.value)
    parts: list[tuple[str, Span]] = []
    holes: list[Expr] = []
    for side in (left, right):
        if isinstance(side, Lit) and isinstance(side.value, str):
            parts.append((side.value, side.span))
        elif isinstance(side, Text):
            parts.extend(side.parts)
            holes.extend(side.holes)
        else:
            holes.append(_plain(side))
    return Text(span, tuple(parts), tuple(holes))


def describe_spread(expr: Expr) -> str:
    return f"...{getattr(expr, 'path', None) or getattr(expr, 'symbol', None) or 'value'}"


def read_typescript(source: SourceFile) -> Module:
    """The file as a :class:`Module`. A file the tokenizer cannot read is a module with the problem."""
    try:
        reader = TypeScriptFile(source)
    except TokenizeError as error:
        module = Module(source.path, _language(source.path))
        module.problems.append(f"the file could not be tokenized: {error}")
        return module
    reader.module.language = _language(source.path)
    try:
        return reader.read()
    except RecursionError:
        module = Module(source.path, reader.module.language)
        module.problems.append("the file is nested too deeply to read")
        return module
    except ParseError as error:
        # A bracket that does not close at the top level (an import that never ends): the reader cannot place
        # what follows, so the file is a module with the problem, as an untokenizable one is.
        module = Module(source.path, reader.module.language)
        module.problems.append(f"the file could not be read: {error}")
        return module


def _language(path: str) -> str:
    return "typescript" if path.lower().endswith((".ts", ".tsx", ".mts", ".cts")) else "javascript"
