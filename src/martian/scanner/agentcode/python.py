"""Read a Python source file into the shared expression form, with the standard library's ``ast``.

``ast.parse`` only builds a syntax tree: the scanned file is never imported, compiled to bytecode
or run. Names are resolved through the file's imports and its own assignments:

- an imported name becomes its qualified symbol (``from agents import function_tool as ft`` makes
  ``ft`` the symbol ``agents.function_tool``);
- a name bound exactly once in its scope (the function it is used in, then the module) to a literal,
  a list, a mapping, a call or a function is replaced by that value; a name bound more than once, a
  parameter or anything computed is an :class:`~martian.scanner.agentcode.ir.Opaque` value, which the
  catalogue reports as not resolvable.

A decorator applied to a function is read as a call of the decorator with the function as its first
argument, so ``@function_tool(needs_approval=True)`` and ``function_tool(fn, needs_approval=True)``
look the same. A class whose base is an imported symbol is read as a call of ``<base>.__subclass__``
with the class's methods, so class-based tools are found.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass, field

from martian.scanner.agentcode.ir import Call, Expr, Func, Lit, Map, Module, Opaque, Ref, Seq, Text
from martian.scanner.artifacts import SourceFile, Span

MAX_DEPTH = 40
"""How deep constant resolution and expression nesting are followed before a value is opaque."""


class Part:
    """A binding that takes a part of a value: a tuple target, a loop variable or a starred name."""

    def __init__(self, value: ast.AST | Part) -> None:
        self.value: ast.AST = value.value if isinstance(value, Part) else value


@dataclass
class Scope:
    name: str | None
    bindings: dict[str, list[ast.AST | Part]] = field(default_factory=dict)
    params: set[str] = field(default_factory=set)
    parent: Scope | None = None


class PythonFile:
    def __init__(self, source: SourceFile, tree: ast.Module) -> None:
        self.source = source
        self.tree = tree
        self.module = Module(source.path, "python")
        starts = [0]
        for index, byte in enumerate(source.data):
            if byte == 0x0A:
                starts.append(index + 1)
        self.line_starts = starts
        self.scopes: dict[int, Scope] = {}
        self.scope_nodes: dict[int, ast.AST] = {}
        """``id`` of a scope to the function node that opens it."""
        self.module_scope = Scope(None)
        self.classes: set[str] = set()
        self._node_parents: dict[ast.AST, ast.AST] | None = None

    # Spans -------------------------------------------------------------------------------------

    def span(self, node: ast.AST) -> Span:
        lineno = getattr(node, "lineno", 1)
        end_lineno = getattr(node, "end_lineno", None) or lineno
        start = self._offset(lineno, getattr(node, "col_offset", 0))
        end = self._offset(end_lineno, getattr(node, "end_col_offset", None) or 0)
        return self.source.span(start, max(start, end))

    def _offset(self, line: int, column: int) -> int:
        if line - 1 >= len(self.line_starts):
            return len(self.source.data)
        return min(self.line_starts[line - 1] + column, len(self.source.data))

    # Scopes ------------------------------------------------------------------------------------

    def collect(self) -> None:
        self._bind_block(self.tree.body, self.module_scope)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        self.module.imports[alias.asname] = alias.name
                    else:
                        top = alias.name.split(".", 1)[0]
                        self.module.imports.setdefault(top, top)
            elif isinstance(node, ast.ImportFrom):
                base = ("." * node.level) + (node.module or "")
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    self.module.imports[alias.asname or alias.name] = f"{base}.{alias.name}" if base else alias.name
        self._scope_functions(self.tree, self.module_scope, None)

    def _scope_functions(self, node: ast.AST, parent: Scope, owner: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
                name = child.name if not isinstance(child, ast.Lambda) else None
                qualified = f"{owner}.{name}" if owner and name else name
                scope = Scope(qualified or owner, parent=parent)
                arguments = child.args
                for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                    scope.params.add(argument.arg)
                for extra in (arguments.vararg, arguments.kwarg):
                    if extra is not None:
                        scope.params.add(extra.arg)
                if not isinstance(child, ast.Lambda):
                    self._bind_block(child.body, scope)
                self.scopes[id(child)] = scope
                self.scope_nodes[id(scope)] = child
                self._scope_functions(child, scope, qualified or owner)
            elif isinstance(child, ast.ClassDef):
                self.classes.add(child.name)
                self._scope_functions(child, parent, child.name if owner is None else f"{owner}.{child.name}")
            else:
                self._scope_functions(child, parent, owner)

    def _bind_block(self, body: list[ast.stmt], scope: Scope) -> None:
        for statement in body:
            for node in _statements(statement):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        self._bind_target(target, node.value, scope)
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    self._bind_target(node.target, node.value, scope)
                elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                    scope.bindings.setdefault(node.target.id, []).append(node)
                elif isinstance(node, ast.For | ast.AsyncFor):
                    self._bind_target(node.target, Part(node.iter), scope)
                elif isinstance(node, ast.With | ast.AsyncWith):
                    for item in node.items:
                        if item.optional_vars is not None:
                            self._bind_target(item.optional_vars, item.context_expr, scope)
                elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    scope.bindings.setdefault(node.name, []).append(node)
                elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                    scope.bindings.setdefault(node.target.id, []).append(node.value)

    def _bind_target(self, target: ast.AST, value: ast.AST | Part, scope: Scope) -> None:
        if isinstance(target, ast.Name):
            scope.bindings.setdefault(target.id, []).append(value)
        elif isinstance(target, ast.Tuple | ast.List):
            for element in target.elts:
                # A tuple target takes a part of the value: not resolvable as a whole.
                self._bind_target(element, Part(value), scope)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value, Part(value), scope)

    # Expressions -------------------------------------------------------------------------------

    def expr(self, node: ast.AST, scope: Scope, depth: int = 0) -> Expr:
        span = self.span(node)
        if depth > MAX_DEPTH:
            return Opaque(span, _text(node), "nested too deeply to follow")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str | int | float | bool) or node.value is None:
                return Lit(span, node.value)
            return Opaque(span, _text(node), "not text or a number")
        if isinstance(node, ast.JoinedStr):
            return self._joined(node, scope, depth)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self._concat(node, scope, depth)
        if isinstance(node, ast.Name):
            return self._name(node, scope, depth)
        if isinstance(node, ast.Attribute):
            base = self.expr(node.value, scope, depth + 1)
            if isinstance(base, Ref):
                return Ref(span, f"{base.symbol}.{node.attr}", base.imported)
            if isinstance(base, Call):
                return Ref(span, f"{base.callee}().{node.attr}", False)
            return Opaque(span, _text(node), "an attribute of a value built at run time")
        if isinstance(node, ast.Call):
            return self.call(node, scope, depth)
        if isinstance(node, ast.List | ast.Tuple | ast.Set):
            return Seq(span, tuple(self.expr(item, scope, depth + 1) for item in node.elts))
        if isinstance(node, ast.Dict):
            items: list[tuple[str | None, Expr]] = []
            for key, value in zip(node.keys, node.values, strict=True):
                converted = self.expr(value, scope, depth + 1)
                if key is None:
                    resolved = converted
                    if isinstance(resolved, Map):
                        items.extend(resolved.items)
                    else:
                        items.append((None, converted))
                    continue
                key_value = self.expr(key, scope, depth + 1)
                name = key_value.value if isinstance(key_value, Lit) and isinstance(key_value.value, str) else None
                items.append((name if name is not None else f"<{_text(key)}>", converted))
            return Map(span, tuple(items))
        if isinstance(node, ast.Lambda):
            inner = self.scopes.get(id(node), scope)
            return Func(span, None, _params(node.args), body=node, returns=self.expr(node.body, inner, depth + 1))
        if isinstance(node, ast.Starred):
            return Opaque(span, _text(node), "unpacked at run time")
        return Opaque(span, _text(node), "built at run time")

    def _joined(self, node: ast.JoinedStr, scope: Scope, depth: int) -> Expr:
        parts: list[tuple[str, Span]] = []
        holes: list[Expr] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append((value.value, self.span(value)))
            elif isinstance(value, ast.FormattedValue):
                inner = self.expr(value.value, scope, depth + 1)
                if isinstance(inner, Lit) and isinstance(inner.value, str):
                    parts.append((inner.value, inner.span))
                elif isinstance(inner, Text):
                    parts.extend(inner.parts)
                    holes.extend(inner.holes)
                else:
                    holes.append(inner)
        if not holes:
            return Lit(self.span(node), "".join(part for part, _ in parts))
        return Text(self.span(node), tuple(parts), tuple(holes))

    def _concat(self, node: ast.BinOp, scope: Scope, depth: int) -> Expr:
        left = self.expr(node.left, scope, depth + 1)
        right = self.expr(node.right, scope, depth + 1)
        if isinstance(left, Lit) and isinstance(right, Lit):
            if isinstance(left.value, str) and isinstance(right.value, str):
                return Lit(self.span(node), left.value + right.value)
            return Opaque(self.span(node), _text(node), "computed at run time")
        if _textual(left) and _textual(right):
            parts: list[tuple[str, Span]] = []
            holes: list[Expr] = []
            for side in (left, right):
                if isinstance(side, Lit) and isinstance(side.value, str):
                    parts.append((side.value, side.span))
                elif isinstance(side, Text):
                    parts.extend(side.parts)
                    holes.extend(side.holes)
                else:
                    holes.append(side)
            return Text(self.span(node), tuple(parts), tuple(holes))
        if isinstance(left, Seq) and isinstance(right, Seq):
            return Seq(self.span(node), left.items + right.items)
        return Opaque(self.span(node), _text(node), "computed at run time")

    def _name(self, node: ast.Name, scope: Scope, depth: int) -> Expr:
        span = self.span(node)
        name = node.id
        current: Scope | None = scope
        while current is not None:
            if name in current.params:
                return Opaque(span, name, "a parameter, set by the caller")
            bound = current.bindings.get(name)
            if bound:
                if len(bound) > 1:
                    return Opaque(span, name, "assigned more than once")
                value = bound[0]
                if isinstance(value, ast.FunctionDef | ast.AsyncFunctionDef):
                    return self.function(value)
                if isinstance(value, ast.ClassDef):
                    return Ref(span, f"local:{value.name}")
                if isinstance(value, ast.AugAssign | Part):
                    return Opaque(span, name, "assigned in a loop or from a part of another value")
                resolved = self.expr(value, current if current is not scope else scope, depth + 1)
                if isinstance(resolved, Opaque):
                    return Opaque(span, name, resolved.reason)
                return resolved
            current = current.parent
        if name in self.module.imports:
            return Ref(span, self.module.imports[name], True)
        return Ref(span, name)

    def call(self, node: ast.Call, scope: Scope, depth: int) -> Call:
        callee = self.callee(node.func, scope, depth)
        receiver: Expr | None = None
        if isinstance(node.func, ast.Attribute):
            base = self.expr(node.func.value, scope, depth + 1)
            receiver = base if isinstance(base, Call | Ref) else None
        args: list[Expr] = []
        kwargs: list[tuple[str, Expr]] = []
        star = False
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                star = True
                continue
            args.append(self.expr(argument, scope, depth + 1))
        for keyword in node.keywords:
            value = self.expr(keyword.value, scope, depth + 1)
            if keyword.arg is None:
                if isinstance(value, Map) and not value.has_spread:
                    kwargs.extend((key, item) for key, item in value.items if key is not None)
                else:
                    star = True
                continue
            kwargs.append((keyword.arg, value))
        return Call(
            self.span(node), callee, tuple(args), tuple(kwargs), star_args=star, scope=scope.name, receiver=receiver
        )

    def callee(self, node: ast.AST, scope: Scope, depth: int = 0) -> str:
        if isinstance(node, ast.Name):
            value = self._name(node, scope, depth + 1)
            if isinstance(value, Ref):
                return value.symbol
            if isinstance(value, Func):
                return f"local:{value.name}"
            if isinstance(value, Call):
                return f"{value.callee}()"
            return node.id
        if isinstance(node, ast.Attribute):
            base = self.expr(node.value, scope, depth + 1)
            if isinstance(base, Ref):
                return f"{base.symbol}.{node.attr}"
            if isinstance(base, Call):
                return f"{base.callee}().{node.attr}"
            return f"{_text(node.value)}.{node.attr}"
        if isinstance(node, ast.Call):
            return f"{self.callee(node.func, scope, depth + 1)}()"
        return _text(node)

    def function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> Func:
        doc = ast.get_docstring(node, clean=True)
        doc_span = self.span(node.body[0]) if doc is not None and node.body else None
        return Func(self.span(node), node.name, _params(node.args), doc, doc_span, body=node)

    def callee_in(self, node: ast.Call, within: ast.AST) -> str:
        """The qualified callee of a call written inside the function ``within``."""
        scope = self.scope_of(within)
        callee = self.callee(node.func, scope)
        if callee in {"open", "builtins.open", "io.open"} and isinstance(node.func, ast.Name):
            if self._comprehension_binds(node, node.func.id):
                return f"local:{node.func.id}"
            if callee == "open":
                binding = self._name(node.func, scope, 0)
                if isinstance(binding, Ref) and not binding.imported:
                    return "builtins.open"
        return callee

    def _comprehension_binds(self, node: ast.AST, name: str) -> bool:
        """Whether a surrounding comprehension supplies this name."""
        if self._node_parents is None:
            self._node_parents = {
                child: parent for parent in ast.walk(self.tree) for child in ast.iter_child_nodes(parent)
            }
        child: ast.AST | None = None
        while (parent := self._node_parents.get(node)) is not None:
            if isinstance(parent, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
                first = parent.generators[0]
                # Python evaluates the first iterable in the enclosing scope.
                if not (node is first and child is first.iter) and any(
                    isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store) and target.id == name
                    for generator in parent.generators
                    for target in ast.walk(generator.target)
                ):
                    return True
            child, node = node, parent
        return False

    def local_functions(self) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        """Every function defined in the file, by its own name (the last definition wins)."""
        found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                found[node.name] = node
        return found

    def scope_of(self, function: ast.AST | None) -> Scope:
        """The scope of a function node, or the module's for ``None``."""
        if function is None:
            return self.module_scope
        return self.scopes.get(id(function), self.module_scope)

    # Calls -------------------------------------------------------------------------------------

    def read(self) -> Module:
        self.collect()
        module = self.module
        for name, bound in self.module_scope.bindings.items():
            if len(bound) == 1 and not isinstance(bound[0], ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                value = bound[0]
                if isinstance(value, ast.expr):
                    module.assigned[name] = self.expr(value, self.module_scope)
        for node, scope in self._walk(self.tree, self.module_scope):
            if isinstance(node, ast.Call):
                module.calls.append(self.call(node, scope, 0))
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                func = self.function(node)
                owner = self.scopes[id(node)].name or node.name
                module.functions[owner] = func
                for decorator in node.decorator_list:
                    module.calls.append(self._decorated(decorator, func, scope))
            elif isinstance(node, ast.ClassDef):
                self._class(node, scope)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value.split()) >= 3:
                module.strings.append((node.value, self.span(node)))
        return module

    def _decorated(self, decorator: ast.expr, func: Func, scope: Scope) -> Call:
        if isinstance(decorator, ast.Call):
            made = self.call(decorator, scope, 0)
            return Call(
                self.span(decorator),
                made.callee,
                (func, *made.args),
                made.kwargs,
                True,
                made.star_args,
                scope.name,
                receiver=made.receiver,
            )
        receiver: Expr | None = None
        if isinstance(decorator, ast.Attribute):
            base = self.expr(decorator.value, scope, 1)
            receiver = base if isinstance(base, Call | Ref) else None
        return Call(
            self.span(decorator),
            self.callee(decorator, scope, 0),
            (func,),
            (),
            True,
            scope=scope.name,
            receiver=receiver,
        )

    def _class(self, node: ast.ClassDef, scope: Scope) -> None:
        methods = {
            item.name: self.function(item)
            for item in node.body
            if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
        }
        attributes: list[tuple[str, Expr]] = []
        for item in node.body:
            if isinstance(item, ast.Assign | ast.AnnAssign):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                if item.value is None:
                    continue
                for target in targets:
                    if isinstance(target, ast.Name):
                        attributes.append((target.id, self.expr(item.value, scope)))
        for base in node.bases:
            symbol = self.callee(base, scope, 0)
            if symbol.startswith("local:") or symbol in self.classes:
                continue
            body = Func(self.span(node), node.name, (), ast.get_docstring(node), None, body=node)
            kwargs = tuple(attributes) + tuple((f"def:{name}", func) for name, func in methods.items())
            self.module.calls.append(Call(self.span(node), f"{symbol}.__subclass__", (body,), kwargs, scope=scope.name))

    def _walk(self, node: ast.AST, scope: Scope) -> Iterator[tuple[ast.AST, Scope]]:
        decorators = {
            id(item)
            for child in ast.walk(node)
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            for item in child.decorator_list
        }
        yield from self._walk_from(node, scope, decorators)

    def _walk_from(self, node: ast.AST, scope: Scope, decorators: set[int]) -> Iterator[tuple[ast.AST, Scope]]:
        for child in ast.iter_child_nodes(node):
            if id(child) in decorators:
                # Read as a decorated call (``_decorated``); its arguments are still walked.
                yield from self._walk_from(child, scope, decorators)
                continue
            yield child, scope
            yield from self._walk_from(child, self.scopes.get(id(child), scope), decorators)


def _statements(statement: ast.stmt) -> Iterator[ast.AST]:
    """A statement and the statements nested in its blocks, not entering functions or classes."""
    yield statement
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return
    for name in ("body", "orelse", "finalbody", "handlers"):
        for child in getattr(statement, name, []) or []:
            if isinstance(child, ast.ExceptHandler):
                for inner in child.body:
                    yield from _statements(inner)
            elif isinstance(child, ast.stmt):
                yield from _statements(child)
    if isinstance(statement, ast.Match):
        for case in statement.cases:
            for inner in case.body:
                yield from _statements(inner)
    for node in ast.walk(statement):
        if isinstance(node, ast.NamedExpr):
            yield node


def _params(arguments: ast.arguments) -> tuple[str, ...]:
    names = [item.arg for item in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)]
    return tuple(name for name in names if name not in {"self", "cls"})


def _textual(expr: Expr) -> bool:
    return (isinstance(expr, Lit) and isinstance(expr.value, str)) or isinstance(expr, Text | Opaque | Ref | Call)


def _text(node: ast.AST) -> str:
    try:
        return ast.unparse(node)[:200]
    except (ValueError, RecursionError):  # an expression ast cannot print back
        return type(node).__name__


def read_python(source: SourceFile) -> tuple[Module, PythonFile | None]:
    """The file as a :class:`Module`, and the reader that keeps its syntax tree for the analyses that
    read bodies (taint, effects, prompts).

    A file that does not parse is a module with the problem and no calls; it is reported, never
    treated as clean.
    """
    try:
        tree = ast.parse(source.data, filename=source.path)
    except (SyntaxError, ValueError) as error:
        module = Module(source.path, "python")
        module.problems.append(f"the file is not valid Python: {type(error).__name__}")
        return module, None
    except (RecursionError, MemoryError):
        module = Module(source.path, "python")
        module.problems.append("the file is nested too deeply to parse")
        return module, None
    reader = PythonFile(source, tree)
    try:
        return reader.read(), reader
    except RecursionError:
        module = Module(source.path, "python")
        module.problems.append("the file is nested too deeply to read")
        return module, None
