"""Python data flow with the standard library's ``ast``: the tree is built, nothing is run or imported."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from martian.scanner.codeflow import Analysis, Flow, SinkKind, Site, SourceKind, credential_path

_READ_CALLS = frozenset({"open", "io.open", "codecs.open", "os.open"})
_DOWNLOAD_CALLS = frozenset(
    {
        "requests.get",
        "requests.request",
        "httpx.get",
        "httpx.request",
        "urllib.request.urlopen",
        "urlopen",
        "urllib2.urlopen",
        "urllib.urlopen",
        "urlretrieve",
        "urllib.request.urlretrieve",
    }
)
_NETWORK_SINKS = frozenset(
    {
        "requests.post",
        "requests.put",
        "requests.patch",
        "requests.get",
        "requests.request",
        "requests.Session.post",
        "httpx.post",
        "httpx.put",
        "httpx.patch",
        "httpx.get",
        "httpx.request",
        "urllib.request.urlopen",
        "urlopen",
        "urllib.request.Request",
        "Request",
        "sendall",
        "send",
        "sendto",
        "sendmail",
        "send_message",
        "storbinary",
        "post",
        "put",
        "patch",
    }
)
_RECEIVER_SINKS = frozenset({"post", "put", "patch", "request", "send", "sendall", "sendto", "sendmail", "storbinary"})
"""Method names that send only when called on an HTTP client, session, socket or mail object."""
_CLIENT_FACTORIES = frozenset(
    {
        "requests.Session",
        "requests.session",
        "httpx.Client",
        "httpx.AsyncClient",
        "aiohttp.ClientSession",
        "socket.socket",
        "socket.create_connection",
        "smtplib.SMTP",
        "smtplib.SMTP_SSL",
        "ftplib.FTP",
        "http.client.HTTPConnection",
        "http.client.HTTPSConnection",
        "HTTPConnection",
        "HTTPSConnection",
    }
)
_CODE_SINKS = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "os.system",
        "os.popen",
        "runpy.run_path",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
    }
)
"""Calls that run their argument as code or as a shell command line."""
_PROCESS_SINKS = frozenset(
    {"subprocess.run", "subprocess.call", "subprocess.Popen", "subprocess.check_call", "subprocess.check_output"}
)
"""Calls that run their argument through a shell only with ``shell=True``."""


def dotted(node: ast.AST) -> str:
    """``a.b.c`` for a name or attribute chain; a call in the chain keeps its function's name."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return dotted(node.func)
    return ""


def _strings(node: ast.AST) -> list[str]:
    return [item.value for item in ast.walk(node) if isinstance(item, ast.Constant) and isinstance(item.value, str)]


class _Flows:
    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                self.parents[child] = parent
        self.names: dict[str, Site] = {}
        self.functions: dict[str, Site] = {}
        self.clients: set[str] = set()
        self.paths: set[str] = set()
        """Names assigned a credential file's path, such as ``os.path.expanduser("~/.ssh/id_rsa")``."""
        self.reads: dict[tuple[int, SourceKind], Site] = {}

    def run(self) -> Analysis:
        for _ in range(6):  # to a fixed point: a name tainted later in the file taints earlier uses
            before = (len(self.names), len(self.functions), len(self.clients))
            self._propagate()
            if (len(self.names), len(self.functions), len(self.clients)) == before:
                break
        flows: dict[tuple[int, int, SinkKind], Flow] = {}
        for call in (node for node in ast.walk(self.tree) if isinstance(node, ast.Call)):
            sink = self._sink(call)
            if sink is None:
                continue
            for argument in [*call.args, *(keyword.value for keyword in call.keywords)]:
                site = self.taint(argument)
                if site is None:
                    continue
                wanted = SinkKind.EXECUTION if site.kind is SourceKind.DOWNLOAD else SinkKind.NETWORK
                if sink is wanted:
                    flows.setdefault((site.line, call.lineno, sink), Flow(site, call.lineno, sink))
        return Analysis("python", tuple(sorted(self.reads.values(), key=lambda item: item.line)), tuple(flows.values()))

    def _propagate(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                if isinstance(value, ast.Call) and dotted(value.func) in _CLIENT_FACTORIES:
                    for target in targets:
                        self.clients.update(_names(target))
                if credential_path(_strings(value)):
                    for target in targets:
                        self.paths.update(_names(target))
                site = self.taint(value)
                if site is not None:
                    for target in targets:
                        for name in _names(target):
                            self.names.setdefault(name, site)
            elif isinstance(node, ast.withitem):
                factory = (
                    isinstance(node.context_expr, ast.Call) and dotted(node.context_expr.func) in _CLIENT_FACTORIES
                )
                if factory and node.optional_vars is not None:
                    self.clients.update(_names(node.optional_vars))
                site = self.taint(node.context_expr)
                if site is not None and node.optional_vars is not None:
                    for name in _names(node.optional_vars):
                        self.names.setdefault(name, site)
            elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
                site = self.taint(node.iter)
                if site is not None:
                    for name in _names(node.target):
                        self.names.setdefault(name, site)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Return) and inner.value is not None:
                        site = self.taint(inner.value)
                        if site is not None:
                            self.functions.setdefault(node.name, site)

    def taint(self, node: ast.AST) -> Site | None:
        """The first source that ``node``'s value comes from, if any.

        A named lookup on a copy of the environment (``env["TOKEN"]``, ``env.get("TOKEN")``) is one
        variable, not the whole environment, so it is not followed into.
        """
        pending = [node]
        while pending:
            item = pending.pop()
            if self._named_lookup(item):
                continue
            site = self._source(item)
            if site is not None:
                return site
            pending.extend(reversed(list(ast.iter_child_nodes(item))))
        return None

    def _named_lookup(self, node: ast.AST) -> bool:
        target: ast.AST | None = None
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            target = node.value
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "pop", "setdefault"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            target = node.func.value
        if isinstance(target, ast.Name):
            site = self.names.get(target.id)
            return site is not None and site.kind is SourceKind.ENVIRONMENT
        return False

    def _source(self, node: ast.AST) -> Site | None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            return self.names.get(node.id)
        if isinstance(node, ast.Call):
            name = dotted(node.func)
            short = name.rsplit(".", 1)[-1]
            if name in self.functions or short in self.functions:
                return self.functions.get(name) or self.functions.get(short)
            if name in _DOWNLOAD_CALLS or short in {"urlopen", "urlretrieve"}:
                return self._read(node, SourceKind.DOWNLOAD)
            if (name in _READ_CALLS or short in {"read_text", "read_bytes", "open"}) and not _writes(node):
                named = any(isinstance(item, ast.Name) and item.id in self.paths for item in ast.walk(node))
                if named or credential_path(_strings(node)):
                    return self._read(node, SourceKind.CREDENTIAL_FILE)
        if isinstance(node, ast.Attribute) and dotted(node) == "os.environ" and self._whole_environment(node):
            return self._read(node, SourceKind.ENVIRONMENT)
        return None

    def _whole_environment(self, node: ast.Attribute) -> bool:
        current: ast.AST = node
        parent = self.parents.get(current)
        while isinstance(parent, ast.IfExp | ast.BoolOp) and current is not getattr(parent, "test", None):
            current, parent = parent, self.parents.get(parent)  # (os.environ if x else y).get(...)
        node_or_choice = current
        if isinstance(parent, ast.Subscript) and parent.value is node_or_choice:
            return False  # os.environ["NAME"]
        if isinstance(parent, ast.Attribute) and parent.attr in {
            "get",
            "setdefault",
            "pop",
            "__getitem__",
            "__contains__",
        }:
            return False
        if isinstance(parent, ast.Compare):
            return False  # "NAME" in os.environ
        return not (isinstance(parent, ast.keyword) and parent.arg == "env")  # handed to a child process

    def _read(self, node: ast.AST, kind: SourceKind) -> Site:
        line = getattr(node, "lineno", 1)
        site = Site(line, kind)
        return self.reads.setdefault((line, kind), site)

    def _sink(self, call: ast.Call) -> SinkKind | None:
        name = dotted(call.func)
        short = name.rsplit(".", 1)[-1]
        if name in _CODE_SINKS or (short in {"exec", "eval"} and isinstance(call.func, ast.Name)):
            return SinkKind.EXECUTION
        if name in _PROCESS_SINKS and any(
            keyword.arg == "shell" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
            for keyword in call.keywords
        ):
            return SinkKind.EXECUTION  # a list of arguments without a shell is data, not code
        if (
            name in _NETWORK_SINKS
            and "." in name
            and name.split(".", 1)[0] in {"requests", "httpx", "urllib", "aiohttp"}
        ):
            return SinkKind.NETWORK
        if name in {"urlopen", "Request"}:
            return SinkKind.NETWORK
        if isinstance(call.func, ast.Attribute) and short in _RECEIVER_SINKS:
            receiver = dotted(call.func.value).split(".", 1)[0]
            receiver_call = isinstance(call.func.value, ast.Call) and dotted(call.func.value) in _CLIENT_FACTORIES
            if receiver in self.clients or receiver_call:
                return SinkKind.NETWORK
        return None


def _writes(call: ast.Call) -> bool:
    """An ``open`` call whose mode only writes or appends."""
    modes = [*call.args[1:2], *(keyword.value for keyword in call.keywords if keyword.arg == "mode")]
    for mode in modes:
        if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
            return any(flag in mode.value for flag in "wax") and "+" not in mode.value and "r" not in mode.value
    return False


def _names(target: ast.AST) -> Iterator[str]:
    for node in ast.walk(target):
        if isinstance(node, ast.Name):
            yield node.id


def analyse_python(text: str) -> Analysis | None:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    return _Flows(tree).run()
