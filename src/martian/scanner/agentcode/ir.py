"""The expression form both language readers produce, so the catalogue reads Python and TypeScript alike.

A reader turns each call it finds into a :class:`Call` whose callee is a qualified symbol
(``agents.Agent``, ``@openai/agents:Agent``) and whose arguments are expressions. Names are
resolved to the value they are bound to when that value is a literal, a list or a mapping written
in the same file (constant resolution). Anything else is an :class:`Opaque` expression: a value
built at run time, which the catalogue reports as not resolvable rather than guessing.

Every expression carries a :class:`~martian.scanner.artifacts.Span` into the original bytes, so a
fact or a finding built from it cites the file and the line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from martian.scanner.artifacts import Span


@dataclass(frozen=True)
class Expr:
    span: Span


@dataclass(frozen=True)
class Lit(Expr):
    """A literal: text, a number, a boolean or ``None`` (``null``, ``undefined``)."""

    value: str | int | float | bool | None


@dataclass(frozen=True)
class Text(Expr):
    """Text with parts built at run time (an f-string or a template literal).

    ``parts`` holds the literal pieces with their spans; ``holes`` holds the expressions put in
    between. The text is not resolvable as a whole, but its literal pieces are what a model reads.
    """

    parts: tuple[tuple[str, Span], ...]
    holes: tuple[Expr, ...]

    @property
    def literal(self) -> str:
        return "{…}".join(part for part, _ in self.parts)


@dataclass(frozen=True)
class Ref(Expr):
    """A name that does not resolve to a literal: an imported symbol, a function or a run-time value.

    ``symbol`` is the qualified name when the name comes from an import (``strands.tool``), the
    local name of a function or class defined in the file (``local:fetch_page``), or the dotted
    expression as written otherwise.
    """

    symbol: str
    imported: bool = False


@dataclass(frozen=True)
class Seq(Expr):
    """A list, tuple or array literal."""

    items: tuple[Expr, ...]


@dataclass(frozen=True)
class Map(Expr):
    """A dict or object literal. ``None`` as a key marks a spread (``**x``, ``...x``)."""

    items: tuple[tuple[str | None, Expr], ...]

    def get(self, key: str) -> Expr | None:
        for name, value in self.items:
            if name == key:
                return value
        return None

    @property
    def has_spread(self) -> bool:
        return any(name is None for name, _ in self.items)


@dataclass(frozen=True)
class Func(Expr):
    """A function: a ``def``, a lambda, an arrow function or a function expression.

    ``name`` is ``None`` for an anonymous one. ``params`` are the parameter names a caller (or a
    model, for a tool) fills. ``doc`` is a Python docstring. ``body`` is a handle the language
    reader keeps for the analyses that read the body (taint, effects); it is not part of the JSON.
    """

    name: str | None
    params: tuple[str, ...]
    doc: str | None = None
    doc_span: Span | None = None
    body: Any = field(default=None, compare=False, repr=False)
    returns: Expr | None = None
    """For a lambda or an arrow function with an expression body, that expression."""


@dataclass(frozen=True)
class Call(Expr):
    """A call or a ``new`` expression, or a decorator applied to a function.

    ``callee`` is the qualified symbol called. For a method of a value built by another call, the
    callee is that call's symbol followed by ``()`` and the method (``mcp.server.mcpserver.MCPServer().tool``).
    A decorator is a call whose first argument is the decorated :class:`Func` (``decorator`` true).
    """

    callee: str
    args: tuple[Expr, ...] = ()
    kwargs: tuple[tuple[str, Expr], ...] = ()
    decorator: bool = False
    star_args: bool = False
    """The call passes ``*args`` or ``**kwargs`` (or a spread): arguments may be missing from the view."""
    scope: str | None = field(default=None, compare=False)
    """The function the call is written in (``None`` at module level)."""
    receiver: Expr | None = field(default=None, compare=False)
    """For a method call, the value the method is called on when it resolves (``agent`` in
    ``agent.as_tool()``)."""

    def kw(self, name: str) -> Expr | None:
        for key, value in self.kwargs:
            if key == name:
                return value
        return None


@dataclass(frozen=True)
class Opaque(Expr):
    """A value built at run time: not resolvable from the file. ``text`` is the expression as written."""

    text: str
    reason: str


def literal(expr: Expr | None) -> Any:
    """The plain value of a literal expression, a list or a mapping of literals; ``Ellipsis`` otherwise."""
    if isinstance(expr, Lit):
        return expr.value
    if isinstance(expr, Seq):
        values = [literal(item) for item in expr.items]
        return Ellipsis if any(value is Ellipsis for value in values) else values
    if isinstance(expr, Map):
        if expr.has_spread:
            return Ellipsis
        mapped = {key: literal(value) for key, value in expr.items if key is not None}
        return Ellipsis if any(value is Ellipsis for value in mapped.values()) else mapped
    return Ellipsis


def describe(expr: Expr) -> str:
    """A short description of an expression for a fact: what it is, never scanned prose beyond a name."""
    if isinstance(expr, Lit):
        return repr(expr.value)
    if isinstance(expr, Text):
        return "text built at run time"
    if isinstance(expr, Ref):
        return expr.symbol
    if isinstance(expr, Call):
        return f"{expr.callee}(...)"
    if isinstance(expr, Func):
        return f"function {expr.name}" if expr.name else "anonymous function"
    if isinstance(expr, Seq):
        return "list"
    if isinstance(expr, Map):
        return "mapping"
    if isinstance(expr, Opaque):
        return expr.text[:120]
    return type(expr).__name__


@dataclass
class Module:
    """One source file as a reader sees it: what the catalogue needs from it.

    - ``language``: ``python``, ``typescript`` or ``javascript``.
    - ``imports``: local name to qualified symbol.
    - ``calls``: every call in the file, with constant resolution applied to its arguments.
    - ``functions``: every named function, by name, so a tool handler or a returned prompt is found.
    - ``assigned``: the call each module-level name is bound to, by name, so a tool or an agent
      passed by name is found (``tools=[search]``).
    - ``problems``: why the file could not be read, if so.
    """

    path: str
    language: str
    imports: dict[str, str] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)
    functions: dict[str, Func] = field(default_factory=dict)
    assigned: dict[str, Expr] = field(default_factory=dict)
    strings: list[tuple[str, Span]] = field(default_factory=list)
    """Every string literal of three or more words, for prompt discovery."""
    problems: list[str] = field(default_factory=list)
