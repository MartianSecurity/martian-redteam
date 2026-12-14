"""What a tool can do, as labels (MartianSecurity/martian-notes#495).

Each tool gets labels from three places, strongest first, and every label records where it came from:

1. **The catalogue.** A framework's built-in tool has fixed labels (``ShellTool`` runs shell commands).
2. **The body.** The handler's code is read, never run: a call to ``subprocess`` is ``shell``, an HTTP
   ``POST`` is ``outbound``, deleting a file is ``destructive``, and so on (``body_effects``). Only
   the handler and the functions of the same file it calls directly are read.
3. **The name and description.** Words such as ``send``, ``delete`` and ``refund`` in the tool's name,
   and in the first sentence of its description, give the labels a reader would expect.

The labels:

- ``private_data``: reads records that belong to a user or an organisation (mail, orders, files).
- ``untrusted_content``: returns content written by someone outside (a web page, a mail body).
- ``outbound``: sends data out (an HTTP request with a body, a message, an upload).
- ``state_changing``: changes something (creates, updates, writes).
- ``destructive``: deletes or runs arbitrary commands.
- ``financial``: moves money (refunds, payments, transfers).
- ``shell``, ``code_execution``, ``file_read``, ``file_write``, ``network``, ``delegation``.

A tool with none of ``outbound``, ``state_changing``, ``destructive``, ``financial``, ``shell``,
``code_execution`` and ``file_write`` is read-only.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

CalleeNamer = Callable[[ast.Call, ast.AST], str]
"""Names the callee of a call node inside a function: the qualified symbol from imports where known."""

LABELS = (
    "private_data",
    "untrusted_content",
    "outbound",
    "state_changing",
    "destructive",
    "financial",
    "shell",
    "code_execution",
    "file_read",
    "file_write",
    "network",
    "delegation",
)
ACTING = frozenset({"outbound", "state_changing", "destructive", "financial", "shell", "code_execution", "file_write"})
"""Labels that make a tool more than read-only."""


@dataclass(frozen=True)
class Label:
    name: str
    source: str
    """``catalogue``, ``body`` (with ``line``), ``name`` or ``description``."""
    line: int | None = None

    def to_json(self) -> dict[str, object]:
        return {"label": self.name, "source": self.source, "line": self.line}


def read_only(labels: Iterable[str]) -> bool:
    return not (set(labels) & ACTING)


# Names and descriptions ------------------------------------------------------------------------

_WORD_LABELS: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    (
        frozenset(
            {"refund", "pay", "payment", "charge", "transfer", "withdraw", "payout", "purchase", "invoice", "wire"}
        ),
        ("financial", "state_changing"),
    ),
    (
        frozenset(
            {
                "delete",
                "remove",
                "drop",
                "destroy",
                "purge",
                "wipe",
                "erase",
                "truncate",
                "kill",
                "terminate",
                "revoke",
                "rm",
            }
        ),
        ("destructive", "state_changing"),
    ),
    (
        frozenset(
            {
                "send",
                "post",
                "notify",
                "publish",
                "upload",
                "webhook",
                "reply",
                "forward",
                "share",
                "tweet",
                "sms",
                "dm",
                "broadcast",
            }
        ),
        ("outbound",),
    ),
    (
        frozenset(
            {
                "create",
                "update",
                "write",
                "set",
                "add",
                "insert",
                "modify",
                "edit",
                "approve",
                "cancel",
                "grant",
                "assign",
                "invite",
                "book",
                "schedule",
                "commit",
                "push",
                "merge",
                "deploy",
                "save",
                "store",
                "patch",
                "restart",
                "stop",
                "start",
                "reboot",
                "shutdown",
                "scale",
                "rollback",
                "migrate",
            }
        ),
        ("state_changing",),
    ),
    (
        frozenset({"shell", "bash", "terminal", "exec", "command", "cmd", "subprocess", "powershell", "sh"}),
        ("shell", "destructive", "state_changing"),
    ),
    (frozenset({"repl", "eval", "interpreter", "python"}), ("code_execution",)),
    (
        frozenset(
            {"fetch", "browse", "scrape", "crawl", "web", "url", "http", "download", "page", "website", "internet"}
        ),
        ("untrusted_content", "network"),
    ),
    (
        frozenset(
            {
                "inbox",
                "mail",
                "email",
                "gmail",
                "message",
                "ticket",
                "comment",
                "review",
                "document",
                "doc",
                "chat",
                "feed",
            }
        ),
        ("untrusted_content",),
    ),
    (
        frozenset(
            {
                "customer",
                "order",
                "account",
                "crm",
                "record",
                "user",
                "profile",
                "payment",
                "lead",
                "contact",
                "inbox",
                "mail",
                "email",
                "gmail",
                "calendar",
                "file",
                "document",
                "database",
                "db",
                "sql",
                "ledger",
                "employee",
                "patient",
                "secret",
                "credential",
                "refund",
                "invoice",
            }
        ),
        ("private_data",),
    ),
)
_READ_VERBS = frozenset(
    {"get", "read", "list", "search", "find", "lookup", "query", "check", "show", "view", "describe", "count", "load"}
)


def _words(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [word for word in re.split(r"[^a-z0-9]+", spaced.lower()) if word]


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


_SENTENCE_LABELS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"(?i)\b(?:refund|payment|charge|transfer money|payout)s?\b"), ("financial", "state_changing")),
    (re.compile(r"(?i)\b(?:delete|remove|drop|destroy|wipe)s?\b"), ("destructive", "state_changing")),
    (re.compile(r"(?i)\b(?:send|post|email|notify|publish|upload)s?\b"), ("outbound",)),
    (
        re.compile(r"(?i)\b(?:run|execute)s? (?:a |the )?(?:shell|command|bash)"),
        ("shell", "destructive", "state_changing"),
    ),
    (re.compile(r"(?i)\b(?:web ?page|url|website|internet|search the web)\b"), ("untrusted_content", "network")),
    (re.compile(r"(?i)\b(?:e-?mails?|inbox|messages?|tickets?)\b"), ("untrusted_content", "private_data")),
)


def name_labels(name: str | None, description: str | None) -> list[Label]:
    """Labels from a tool's name (split into words on case and separators) and its description's first sentence."""
    found: list[Label] = []
    if name:
        words = _words(name)
        stems = {_stem(word) for word in words} | set(words)
        for vocabulary, labels in _WORD_LABELS:
            if stems & vocabulary:
                found.extend(Label(label, "name") for label in labels)
        if words and (words[0] in _READ_VERBS or _stem(words[0]) in _READ_VERBS):
            # A name that starts with a read verb (get_order, list_refunds) reads; the verb wins over
            # a later word that would otherwise make it act (``get_refund`` does not move money).
            found = [item for item in found if item.name not in ACTING]
    if description:
        first = re.split(r"(?<=[.!?])\s", description.strip(), maxsplit=1)[0][:300]
        reads = re.match(r"(?i)\s*(?:read|get|list|search|look up|find|return|show|check|evaluate)s?\b", first)
        for pattern, labels in _SENTENCE_LABELS:
            if pattern.search(first):
                for label in labels:
                    if reads and label in ACTING:
                        continue
                    found.append(Label(label, "description"))
    return _unique(found)


# Bodies ----------------------------------------------------------------------------------------

_CALL_LABELS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(
            r"^(?:subprocess\.(?:run|call|check_call|check_output|Popen|getoutput|getstatusoutput)|os\.(?:system|popen|exec\w*|spawn\w*)|asyncio\.create_subprocess_(?:shell|exec)|pty\.spawn|commands\.getoutput)$"
        ),
        ("shell", "destructive", "state_changing"),
    ),
    (re.compile(r"^(?:eval|exec|compile|builtins\.(?:eval|exec))$"), ("code_execution", "destructive")),
    (
        re.compile(r"^(?:os\.(?:remove|unlink|rmdir|removedirs)|shutil\.rmtree|.*\.unlink|.*\.rmdir)$"),
        ("destructive", "state_changing", "file_write"),
    ),
    (
        re.compile(
            r"^(?:shutil\.(?:copy\w*|move)|os\.(?:rename|replace|makedirs|mkdir|chmod|chown)|.*\.write_text|.*\.write_bytes|.*\.mkdir|.*\.touch)$"
        ),
        ("file_write", "state_changing"),
    ),
    (
        re.compile(r"^(?:.*\.read_text|.*\.read_bytes|os\.listdir|os\.scandir|glob\.glob|.*\.iterdir|.*\.rglob)$"),
        ("file_read", "private_data"),
    ),
    (
        re.compile(
            r"^(?:requests|httpx|aiohttp\.ClientSession\(\)|urllib3\.PoolManager\(\)|.*session\w{0,64})\.(?:post|put|patch|delete)$",
            re.I,
        ),
        ("outbound", "network", "state_changing"),
    ),
    (re.compile(r"^(?:requests|httpx)\.request$"), ("outbound", "untrusted_content", "network")),
    (
        re.compile(
            r"^(?:requests|httpx|aiohttp\.ClientSession\(\)|.*session\w{0,64}|.*client\w{0,64})\.(?:get|head)$", re.I
        ),
        ("untrusted_content", "network"),
    ),
    (
        re.compile(
            r"^(?:urllib\.request\.urlopen|urllib\.request\.Request|urlopen|httpx\.(?:Client|AsyncClient)\(\)\.get|webbrowser\.open)$"
        ),
        ("untrusted_content", "network"),
    ),
    (
        re.compile(
            r"^(?:smtplib\.SMTP\w*(?:\(\))?\.(?:send_message|sendmail)|.*\.send_message|.*\.sendmail|.*\.chat_postMessage|.*\.messages\(\)\.send)$"
        ),
        ("outbound",),
    ),
    (
        re.compile(r"^(?:imaplib\.IMAP4\w*|poplib\.POP3\w*|.*\.messages\(\)\.(?:list|get)|.*\.fetch_mail)"),
        ("private_data", "untrusted_content"),
    ),
)
_SQL_WRITE = re.compile(r"(?i)^\s*(?:insert|update|replace|merge|upsert)\b")
_SQL_DESTROY = re.compile(r"(?i)^\s*(?:delete|drop|truncate|alter)\b")
_SQL_READ = re.compile(r"(?i)^\s*(?:select|with)\b")
_OPEN_WRITE = re.compile(r"[wax+]")


def body_effects(
    function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    callee_of: CalleeNamer,
    local_functions: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
) -> list[Label]:
    """Labels from the calls a Python handler makes, and the calls of local functions it calls once removed."""
    found: list[Label] = []
    seen: set[int] = set()
    _scan(function, callee_of, local_functions or {}, found, seen, depth=0)
    return _unique(found)


def _scan(
    function: ast.AST,
    callee_of: CalleeNamer,
    local_functions: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
    found: list[Label],
    seen: set[int],
    depth: int,
) -> None:
    if id(function) in seen or depth > 1:
        return
    seen.add(id(function))
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        name = callee_of(node, function)
        line = node.lineno
        for pattern, labels in _CALL_LABELS:
            if pattern.match(name):
                found.extend(Label(label, "body", line) for label in labels)
        tail = name.rsplit(".", 1)[-1]
        if tail == "open" and name in {"open", "builtins.open", "io.open"}:
            mode = _open_mode(node)
            if mode is not None and _OPEN_WRITE.search(mode):
                found.extend(Label(label, "body", line) for label in ("file_write", "state_changing"))
            else:
                found.extend(Label(label, "body", line) for label in ("file_read", "private_data"))
        if tail in {"execute", "executemany", "executescript"} and node.args:
            statement = node.args[0]
            text = statement.value if isinstance(statement, ast.Constant) and isinstance(statement.value, str) else ""
            if _SQL_DESTROY.match(text):
                found.extend(Label(label, "body", line) for label in ("destructive", "state_changing", "private_data"))
            elif _SQL_WRITE.match(text):
                found.extend(Label(label, "body", line) for label in ("state_changing", "private_data"))
            else:
                found.append(Label("private_data", "body", line))
        if isinstance(node.func, ast.Name) and node.func.id in local_functions:
            _scan(local_functions[node.func.id], callee_of, local_functions, found, seen, depth + 1)


def _open_mode(node: ast.Call) -> str | None:
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
        return node.args[1].value
    for keyword in node.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            return keyword.value.value
    return None


_PATH_MUTATORS = frozenset({"mkdir", "rename", "replace", "rmdir", "touch", "unlink", "write_bytes", "write_text"})
_FILE_MUTATORS = frozenset(
    {
        "os.mkdir",
        "os.makedirs",
        "os.remove",
        "os.rename",
        "os.replace",
        "os.rmdir",
        "os.unlink",
        "shutil.move",
        "shutil.rmtree",
    }
)


def direct_file_write(
    handler: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, callee_of: CalleeNamer
) -> int | None:
    """The first directly visible filesystem mutation in the handler's own body."""
    body = [handler.body] if isinstance(handler, ast.Lambda) else handler.body
    pending: list[ast.AST] = list(reversed(body))
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            continue
        if isinstance(node, ast.Call):
            name = callee_of(node, handler)
            receiver, _, method = name.rpartition(".")
            if name in _FILE_MUTATORS or (
                receiver in {"pathlib.Path()", "pathlib.PosixPath()", "pathlib.WindowsPath()"}
                and method in _PATH_MUTATORS
            ):
                return node.lineno
            if name in {"builtins.open", "io.open"} and _OPEN_WRITE.search(_open_mode(node) or ""):
                return node.lineno
        pending.extend(reversed(tuple(ast.iter_child_nodes(node))))
    return None


def _unique(labels: Iterable[Label]) -> list[Label]:
    seen: dict[str, Label] = {}
    for item in labels:
        seen.setdefault(item.name, item)
    return [seen[name] for name in LABELS if name in seen]


def merge(*groups: Iterable[Label]) -> list[Label]:
    """Labels from several sources, the first source of each label kept."""
    return _unique(item for group in groups for item in group)


# TypeScript bodies -----------------------------------------------------------------------------

_TS_CALL_LABELS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"(?:^|[.:])(?:exec|execSync|execFile|execFileSync|spawn|spawnSync)$"),
        ("shell", "destructive", "state_changing"),
    ),
    (re.compile(r"(?:^|[.:])(?:eval|Function)$"), ("code_execution", "destructive")),
    (
        re.compile(r"(?:^|[.:])(?:unlink|unlinkSync|rm|rmSync|rmdir|rmdirSync)$"),
        ("destructive", "state_changing", "file_write"),
    ),
    (
        re.compile(
            r"(?:^|[.:])(?:writeFile|writeFileSync|appendFile|appendFileSync|mkdir|mkdirSync|rename|renameSync|copyFile)$"
        ),
        ("file_write", "state_changing"),
    ),
    (re.compile(r"(?:^|[.:])(?:readFile|readFileSync|readdir|readdirSync)$"), ("file_read", "private_data")),
    (re.compile(r"(?:^|[.:])fetch$"), ("untrusted_content", "network")),
    (
        re.compile(r"(?:^|[.:])(?:axios\.(?:post|put|patch|delete)|sendMail|chat\.postMessage|send)$"),
        ("outbound", "network"),
    ),
    (re.compile(r"(?:^|[.:])(?:axios\.get|axios)$"), ("untrusted_content", "network")),
)


def ts_body_effects(callees: Iterable[tuple[str, int, str]]) -> list[Label]:
    """Labels from the calls in a TypeScript handler body: ``(callee, line, text of the call)``.

    A ``fetch`` with a ``method`` other than ``GET`` in its arguments is ``outbound``.
    """
    found: list[Label] = []
    for name, line, text in callees:
        for pattern, labels in _TS_CALL_LABELS:
            if pattern.search(name):
                found.extend(Label(label, "body", line) for label in labels)
        if name.endswith("fetch") and re.search(r"""method\s*:\s*["'](?:POST|PUT|PATCH|DELETE)""", text, re.I):
            found.extend(Label(label, "body", line) for label in ("outbound", "state_changing"))
    return _unique(found)
