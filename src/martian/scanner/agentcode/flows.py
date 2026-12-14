"""Where a value in Python code comes from: a backward slice through one file.

A value written at a call (a system prompt, the argument of ``subprocess.run``) is traced back
through the file's assignments, f-strings, concatenations, containers, function returns and calls to
the places it is made of:

- **pieces**: string literals, each with its span and its origin (the function or module constant
  that holds it), which is how a prompt is found when it is built from several functions;
- **leaves**: what is not a literal: a function parameter, the result of a model call, content
  fetched over the network, data from an incoming request, an imported value, or something unknown.

The slice may over-approximate: every assignment to a name counts, and a call to a function of the
file contributes every value it returns. It stops at a call whose name says it checks or escapes its
argument (``shlex.quote``, ``int``, a function named ``validate_*``), and at an element chosen from a
literal container by a run-time key, which can only be one of the literal values.

Nothing is evaluated or run: the slice reads the syntax tree ``ast.parse`` built.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from martian.scanner.agentcode.python import Part, PythonFile, Scope
from martian.scanner.artifacts import Span

MAX_STEPS = 4000
"""How many nodes one slice visits before it stops (and says so)."""

_SANITIZER = re.compile(
    r"(?i)(?:^|[._])(?:quote|escape|sanitize|sanitise|validate|validated|allow\w*|is_safe\w*|safe_\w+|check\w*|"
    r"basename|normpath_within|int|float|bool|len|hash\w*|sha\d+|uuid\d?)$"
)
_GUARD = re.compile(r"(?i)(?:allow|valid|check|safe|permit|trusted|whitelist|allowlist)")
_MODEL_CALL = re.compile(
    r"(?:^|\.)(?:chat\.completions\.create|completions\.create|responses\.create|messages\.create|"
    r"converse|converse_stream|invoke_model|generate_content|generate_text|complete|completion|acompletion|"
    r"chat|achat|invoke|ainvoke|predict|run_sync|run|arun|kickoff|query|stream)$"
)
_MODEL_ROOTS = (
    "openai",
    "anthropic",
    "litellm",
    "boto3",
    "google.genai",
    "google.generativeai",
    "mistralai",
    "cohere",
    "ollama",
    "agents",
    "claude_agent_sdk",
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langchain_anthropic",
    "langgraph",
    "pydantic_ai",
    "strands",
    "smolagents",
    "crewai",
    "llama_index",
    "google.adk",
    "autogen_agentchat",
    "agent_framework",
)
_FETCH_CALL = re.compile(
    r"^(?:requests|httpx)\.(?:get|post|put|patch|delete|request|head)$|^urllib\.request\.urlopen$|^urlopen$|"
    r"^httpx\.(?:Client|AsyncClient)\(\)\.(?:get|post|request)$|^aiohttp\.ClientSession\(\)\.(?:get|post)$|"
    r"^requests\.Session\(\)\.(?:get|post)$"
)
_REQUEST_SOURCES = re.compile(
    r"^(?:flask\.request|request|req)\.(?:json|form|args|values|data|get_json|body|query_params|path_params|headers|cookies)"
)
UNTRUSTED = frozenset({"request", "network", "user_input", "model_output"})
"""Leaves whose value someone outside the code chooses: a request, fetched content, typed input, a model."""
_ROUTE_DECORATOR = re.compile(r"\.(?:get|post|put|patch|delete|route|api_route|websocket)$")


@dataclass(frozen=True)
class Piece:
    text: str
    span: Span
    origin: str
    """``function:<qualified name>``, ``constant:<name>`` or ``inline``."""


@dataclass(frozen=True)
class Leaf:
    kind: str
    """``param``, ``model_output``, ``network``, ``request``, ``user_input``, ``import`` or ``unknown``."""
    span: Span
    detail: str
    function: str | None = None
    """For a parameter, the function it belongs to."""


@dataclass
class Slice:
    pieces: list[Piece] = field(default_factory=list)
    leaves: list[Leaf] = field(default_factory=list)
    truncated: bool = False


class Slicer:
    """Backward slices in one Python file."""

    def __init__(self, reader: PythonFile) -> None:
        self.reader = reader
        self.tree = reader.tree
        self.parents: dict[int, ast.AST] = {}
        self.functions: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        self.routes: set[int] = set()
        self._calls: dict[int, ast.Call] | None = None
        for node in ast.walk(self.tree):
            for child in ast.iter_child_nodes(node):
                self.parents[id(child)] = node
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                self.functions.setdefault(node.name, []).append(node)
                if any(_ROUTE_DECORATOR.search(_decorator_name(item)) for item in node.decorator_list):
                    self.routes.add(id(node))

    def call_at(self, start_offset: int) -> ast.Call | None:
        """The call that starts at a byte offset (a decorator's call starts at its name)."""
        if self._calls is None:
            self._calls = {}
            for node in ast.walk(self.tree):
                if isinstance(node, ast.Call):
                    self._calls.setdefault(self.reader.span(node).start_offset, node)
        return self._calls.get(start_offset)

    # Where a node is -------------------------------------------------------------------------

    def function_of(self, node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | None:
        current = self.parents.get(id(node))
        while current is not None:
            if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
                return current
            current = self.parents.get(id(current))
        return None

    def scope_for(self, node: ast.AST) -> Scope:
        return self.reader.scope_of(self.function_of(node))

    def origin(self, node: ast.AST) -> str:
        function = self.function_of(node)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            return f"function:{self.reader.scope_of(function).name or function.name}"
        current: ast.AST | None = node
        while current is not None:
            parent = self.parents.get(id(current))
            if isinstance(parent, ast.Assign) and parent.value is current:
                names = [target.id for target in parent.targets if isinstance(target, ast.Name)]
                if names and self.parents.get(id(parent)) is self.tree:
                    return f"constant:{names[0]}"
            if isinstance(parent, ast.Module) or parent is None:
                break
            current = parent
        return "inline"

    def callee(self, node: ast.Call) -> str:
        function = self.function_of(node)
        return self.reader.callee(node.func, self.reader.scope_of(function))

    # Slicing ---------------------------------------------------------------------------------

    def slice(self, node: ast.AST) -> Slice:
        result = Slice()
        self._visit(node, result, set(), [0])
        return result

    def _visit(self, node: ast.AST, out: Slice, seen: set[int], steps: list[int]) -> None:
        steps[0] += 1
        if steps[0] > MAX_STEPS:
            out.truncated = True
            return
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                out.pieces.append(Piece(node.value, self.reader.span(node), self.origin(node)))
            return
        if isinstance(node, ast.JoinedStr):
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    out.pieces.append(Piece(value.value, self.reader.span(value), self.origin(node)))
                elif isinstance(value, ast.FormattedValue):
                    self._visit(value.value, out, seen, steps)
            return
        if isinstance(node, ast.Name):
            self._name(node, out, seen, steps)
            return
        if isinstance(node, ast.Call):
            self._call(node, out, seen, steps)
            return
        if isinstance(node, ast.Attribute):
            text = _dotted(node)
            if text and _REQUEST_SOURCES.match(text):
                out.leaves.append(Leaf("request", self.reader.span(node), text))
                return
            if text in {"sys.argv"}:
                out.leaves.append(Leaf("user_input", self.reader.span(node), text))
                return
            self._visit(node.value, out, seen, steps)
            return
        if isinstance(node, ast.Subscript):
            # The element comes from the container, whatever the key: an element chosen from literal
            # values by a run-time key is one of those values. The key is not followed.
            self._visit(node.value, out, seen, steps)
            return
        if isinstance(node, ast.BinOp):
            self._visit(node.left, out, seen, steps)
            self._visit(node.right, out, seen, steps)
            return
        if isinstance(node, ast.IfExp):
            self._visit(node.body, out, seen, steps)
            self._visit(node.orelse, out, seen, steps)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                self._visit(value, out, seen, steps)
            return
        if isinstance(node, ast.Dict):
            for value in node.values:
                self._visit(value, out, seen, steps)
            return
        if isinstance(node, ast.List | ast.Tuple | ast.Set):
            for item in node.elts:
                self._visit(item, out, seen, steps)
            return
        if isinstance(node, ast.Await | ast.Starred | ast.FormattedValue | ast.NamedExpr):
            self._visit(node.value, out, seen, steps)
            return
        if isinstance(node, ast.ListComp | ast.GeneratorExp | ast.SetComp):
            self._visit(node.elt, out, seen, steps)
            for generator in node.generators:
                self._visit(generator.iter, out, seen, steps)
            return
        if isinstance(node, ast.Lambda):
            self._visit(node.body, out, seen, steps)
            return
        # Comparisons, unary operators and the like do not carry text or data into a sink.

    def _name(self, node: ast.Name, out: Slice, seen: set[int], steps: list[int]) -> None:
        scope: Scope | None = self.scope_for(node)
        while scope is not None:
            if node.id in scope.params:
                function = self._function_named(scope)
                kind = "request" if self.is_route(function) else "param"
                out.leaves.append(Leaf(kind, self._param_span(function, node), node.id, scope.name))
                return
            if node.id in scope.bindings:
                for value in scope.bindings[node.id]:
                    if isinstance(value, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                        continue
                    if isinstance(value, Part | ast.AugAssign):
                        self._visit(value.value, out, seen, steps)
                    else:
                        self._visit(value, out, seen, steps)
                return
            scope = scope.parent
        if node.id in self.reader.module.imports:
            out.leaves.append(Leaf("import", self.reader.span(node), self.reader.module.imports[node.id]))
            return
        if node.id == "input":
            return
        out.leaves.append(Leaf("unknown", self.reader.span(node), node.id))

    def _function_named(self, scope: Scope) -> ast.AST | None:
        return self.reader.scope_nodes.get(id(scope))

    def _param_span(self, function: ast.AST | None, fallback: ast.AST) -> Span:
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            name = fallback.id if isinstance(fallback, ast.Name) else ""
            arguments = function.args
            for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                if argument.arg == name:
                    return self.reader.span(argument)
        return self.reader.span(fallback)

    def _call(self, node: ast.Call, out: Slice, seen: set[int], steps: list[int]) -> None:
        name = self.callee(node)
        if name in {"input", "builtins.input"}:
            out.leaves.append(Leaf("user_input", self.reader.span(node), name))
            return
        if _FETCH_CALL.match(name):
            out.leaves.append(Leaf("network", self.reader.span(node), name))
            return
        if self.is_model_call(name):
            out.leaves.append(Leaf("model_output", self.reader.span(node), name))
            return
        if _SANITIZER.search(name):
            return
        functions = self.functions_called(node.func)
        if functions:
            for function in functions:
                for returned in _returns(function):
                    self._visit(returned, out, seen, steps)
            return
        if isinstance(node.func, ast.Attribute):
            self._visit(node.func.value, out, seen, steps)
        for argument in node.args:
            self._visit(argument, out, seen, steps)
        for keyword in node.keywords:
            self._visit(keyword.value, out, seen, steps)

    def is_model_call(self, name: str) -> bool:
        if not _MODEL_CALL.search(name):
            return False
        return any(name == root or name.startswith(root + ".") for root in _MODEL_ROOTS) or bool(
            re.search(r"(?:client|llm|model|agent|chain|bedrock|runtime|crew|runner)\w{0,64}(?:\(\))?\.", name, re.I)
        )

    def functions_called(self, func: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
        """The functions of this file a call may run, following names through containers."""
        found: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self._functions_in(func, found, set(), 0)
        return found

    def _functions_in(
        self, node: ast.AST, found: list[ast.FunctionDef | ast.AsyncFunctionDef], seen: set[int], depth: int
    ) -> None:
        if depth > 12 or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, ast.Name):
            scope: Scope | None = self.scope_for(node)
            while scope is not None:
                if node.id in scope.params:
                    return
                if node.id in scope.bindings:
                    for value in scope.bindings[node.id]:
                        if isinstance(value, ast.FunctionDef | ast.AsyncFunctionDef):
                            found.append(value)
                        elif isinstance(value, Part):
                            self._functions_in(value.value, found, seen, depth + 1)
                        elif not isinstance(value, ast.ClassDef | ast.AugAssign):
                            self._functions_in(value, found, seen, depth + 1)
                    return
                scope = scope.parent
            return
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            found.extend(self.functions.get(node.attr, []))
            return
        if isinstance(node, ast.Subscript):
            self._functions_in(node.value, found, seen, depth + 1)
        elif isinstance(node, ast.Dict):
            for value in node.values:
                self._functions_in(value, found, seen, depth + 1)
        elif isinstance(node, ast.List | ast.Tuple):
            for item in node.elts:
                self._functions_in(item, found, seen, depth + 1)
        elif isinstance(node, ast.IfExp):
            self._functions_in(node.body, found, seen, depth + 1)
            self._functions_in(node.orelse, found, seen, depth + 1)

    def is_route(self, function: ast.AST | None) -> bool:
        return function is not None and id(function) in self.routes


def _returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    for node in ast.walk(function):
        if isinstance(node, ast.Return) and node.value is not None:
            # A return inside a nested function belongs to that function.
            yield node.value


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return ""


def _decorator_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    return _dotted(node)


# Sinks and flows (MartianSecurity/martian-notes#496) ------------------------------------------------

_SHELL_SINK = re.compile(
    r"^(?:os\.(?:system|popen)|asyncio\.create_subprocess_shell|commands\.getoutput|subprocess\.getoutput|"
    r"subprocess\.getstatusoutput|pty\.spawn)$"
)
_PROCESS_SINK = re.compile(
    r"^(?:subprocess\.(?:run|call|check_call|check_output|Popen)|asyncio\.create_subprocess_exec|os\.exec\w*|os\.spawn\w*)$"
)
_CODE_SINK = re.compile(
    r"^(?:builtins\.)?(?:eval|exec|compile)$|^(?:pickle|cPickle|marshal|dill|cloudpickle)\.loads?$|^yaml\.(?:load|unsafe_load|load_all)$"
)
_SQL_SINK = re.compile(r"(?:^|\.)(?:execute|executemany|executescript|raw)$|^sqlalchemy\.text$")
_PATH_SINK = re.compile(
    r"^(?:builtins\.)?open$|^io\.open$|^os\.(?:remove|unlink|rmdir|removedirs|rename|replace|makedirs|mkdir|chmod|chown|listdir|scandir)$|"
    r"^shutil\.(?:rmtree|copy\w*|move)$|^pathlib\.Path$|^(?:aiofiles)\.open$"
)
_URL_SINK = re.compile(
    r"^(?:requests|httpx)\.(?:get|post|put|patch|delete|request|head|stream)$|^urllib\.request\.(?:urlopen|Request)$|^urlopen$|"
    r"^httpx\.(?:Client|AsyncClient)\(\)\.(?:get|post|put|patch|delete|request|stream)$|^aiohttp\.ClientSession\(\)\.(?:get|post|request)$|"
    r"^requests\.Session\(\)\.(?:get|post|request)$"
)


@dataclass(frozen=True)
class Sink:
    kind: str
    """``shell``, ``code``, ``sql``, ``path`` or ``url``."""
    symbol: str
    node: ast.Call
    value: ast.AST
    """The argument that reaches the sink."""


def sink_of(slicer: Slicer, node: ast.Call) -> Sink | None:
    """The sink a call is, with the argument that matters, or ``None``."""
    name = slicer.callee(node)
    keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
    first = node.args[0] if node.args else None
    if _SHELL_SINK.match(name) and first is not None:
        return Sink("shell", name, node, first)
    if _PROCESS_SINK.match(name):
        target = first if first is not None else keywords.get("args")
        if target is None:
            return None
        shell = keywords.get("shell")
        if isinstance(shell, ast.Constant) and shell.value is True:
            return Sink("shell", name, node, target)
        if isinstance(target, ast.List | ast.Tuple):
            # Without a shell the arguments are separate words; the program chosen is what matters.
            return Sink("shell", name, node, target.elts[0]) if target.elts else None
        return Sink("shell", name, node, target)
    if _CODE_SINK.match(name) and first is not None:
        if name.startswith("yaml.") and "Loader" in keywords and "Safe" in ast.unparse(keywords["Loader"]):
            return None
        return Sink("code", name, node, first)
    if _SQL_SINK.search(name) and first is not None and not name.startswith(("subprocess.", "os.")):
        if isinstance(first, ast.Constant):
            return None
        return Sink("sql", name, node, first)
    if _PATH_SINK.match(name) and first is not None:
        return Sink("path", name, node, first)
    if _URL_SINK.match(name):
        target = first if first is not None else keywords.get("url")
        if target is not None:
            return Sink("url", name, node, target)
    return None


def sinks_in(slicer: Slicer, root: ast.AST) -> list[Sink]:
    found = []
    for node in ast.walk(root):
        if isinstance(node, ast.Call):
            sink = sink_of(slicer, node)
            if sink is not None:
                found.append(sink)
    return found


@dataclass(frozen=True)
class Flow:
    source_kind: str
    source_line: int
    source: str
    """What the source is: a parameter name or the call that made the value (from the catalogue's words)."""
    sink_kind: str
    sink_line: int
    sink: str

    def to_json(self) -> dict[str, object]:
        return {
            "source_kind": self.source_kind,
            "source_line": self.source_line,
            "source": self.source,
            "sink_kind": self.sink_kind,
            "sink_line": self.sink_line,
            "sink": self.sink,
        }


def handler_flows(slicer: Slicer, handler: ast.FunctionDef | ast.AsyncFunctionDef, params: Sequence[str]) -> list[Flow]:
    """Tool or MCP handler parameters that reach a sink in the handler, or in a function of the file
    the handler passes them to (one call deep)."""
    flows: list[Flow] = []
    wanted = set(params) - guarded_params(slicer, handler)
    handler_name = slicer.reader.scope_of(handler).name
    for sink in sinks_in(slicer, handler):
        for leaf in slicer.slice(sink.value).leaves:
            if leaf.kind == "param" and leaf.function == handler_name and leaf.detail in wanted:
                flows.append(_flow("tool_input", leaf, sink, slicer))
    for node in ast.walk(handler):
        if not isinstance(node, ast.Call):
            continue
        for helper in slicer.functions_called(node.func):
            if helper is handler:
                continue
            helper_name = slicer.reader.scope_of(helper).name
            positional = [
                item.arg for item in (*helper.args.posonlyargs, *helper.args.args) if item.arg not in {"self", "cls"}
            ]
            passed: dict[str, ast.AST] = dict(zip(positional, node.args, strict=False))
            passed.update({keyword.arg: keyword.value for keyword in node.keywords if keyword.arg})
            for sink in sinks_in(slicer, helper):
                for leaf in slicer.slice(sink.value).leaves:
                    if leaf.kind != "param" or leaf.function != helper_name or leaf.detail not in passed:
                        continue
                    for outer in slicer.slice(passed[leaf.detail]).leaves:
                        if outer.kind == "param" and outer.function == handler_name and outer.detail in wanted:
                            flows.append(_flow("tool_input", outer, sink, slicer))
    return _unique_flows(flows)


def guarded_params(slicer: Slicer, function: ast.AST) -> set[str]:
    """Parameters an ``if`` checks with a function named like a check before use
    (``if not is_allowed(url): raise``): treated as checked, like a value passed through a sanitizer."""
    guarded: set[str] = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.If | ast.Assert):
            continue
        for call in ast.walk(node.test):
            if isinstance(call, ast.Call) and _GUARD.search(slicer.callee(call)):
                guarded.update(arg.id for arg in call.args if isinstance(arg, ast.Name))
    return guarded


def model_output_flows(slicer: Slicer) -> list[Flow]:
    """Model output that reaches a shell, code or SQL sink anywhere in the file."""
    flows = []
    for sink in sinks_in(slicer, slicer.tree):
        if sink.kind not in {"shell", "code", "sql"}:
            continue
        for leaf in slicer.slice(sink.value).leaves:
            if leaf.kind == "model_output":
                flows.append(_flow("model_output", leaf, sink, slicer))
    return _unique_flows(flows)


def _flow(kind: str, leaf: Leaf, sink: Sink, slicer: Slicer) -> Flow:
    source = leaf.detail if kind == "tool_input" else _short(leaf.detail)
    return Flow(
        kind, leaf.span.start_line, source, sink.kind, slicer.reader.span(sink.node).start_line, _short(sink.symbol)
    )


def _short(symbol: str) -> str:
    return symbol.rsplit("().", 1)[-1] if "()." in symbol else symbol


def _unique_flows(flows: list[Flow]) -> list[Flow]:
    seen: dict[tuple[object, ...], Flow] = {}
    for flow in flows:
        seen.setdefault((flow.source_kind, flow.source_line, flow.source, flow.sink_kind, flow.sink_line), flow)
    return sorted(seen.values(), key=lambda item: (item.sink_line, item.source_line))
