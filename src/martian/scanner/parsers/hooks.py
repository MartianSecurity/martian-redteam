"""The hooks parser for both common shapes (MartianSecurity/martian-notes#412).

A hook runs a handler when the agent reaches an event. Two shapes dominate:

- the **event map** (Claude Code, and read from ``.claude/settings.json`` by Cursor, Devin Desktop,
  Copilot and Continue; also Codex, Gemini CLI, Qwen Code, Factory and plugin ``hooks/hooks.json``):
  ``hooks.<Event>[] = {matcher, hooks: [handler]}``. Adapter ``event_map`` reads the ``hooks`` key;
  ``event_map_file`` reads a file that is the map itself (Devin Desktop's ``hooks.v1.json``);
- the **flat versioned list** (Cursor ``.cursor/hooks.json``, Copilot ``.github/hooks/*.json``):
  ``{"version": 1, "hooks": {<event>: [handler]}}``, adapter ``flat``.

Kiro's ``{"version": "v1", "hooks": [{trigger, action}]}`` is adapter ``kiro``, and Cline's hooks are
executables named for their event (adapter ``executable``): the file itself is the handler.

Each handler is one ``hook`` artifact with the facts ``event``, ``matcher``, ``handler_type``
(``command``, ``http``, ``prompt``, ``agent``, ``mcp_tool``), ``command``, ``url``, ``prompt``,
``mcp_tool`` and ``timeout``. A command handler is also an execution with mechanism ``hook``, so the
references stage reads what it runs. The artifact's ``scope`` says where the file sits (a project
hook is the dangerous kind) and ``loaded_by`` names every client that runs it.
"""

from __future__ import annotations

import posixpath
from collections.abc import Iterator

from martian.scanner.artifacts import Artifact, ComponentKind, Execution, Fact, ParseProblem, Scope
from martian.scanner.parsers.common import ParseFile, pointer, unknown_keys
from martian.scanner.parsers.tree import Carrier, Node

MECHANISM = "hook"

_HANDLER_KEYS = {
    "type",
    "command",
    "args",
    "shell",
    "async",
    "asyncRewake",
    "onFailure",
    "url",
    "headers",
    "allowedEnvVars",
    "server",
    "tool",
    "input",
    "prompt",
    "model",
    "if",
    "timeout",
    "timeoutSec",
    "once",
    "bash",
    "powershell",
    "exec",
    "cwd",
    "env",
    "name",
    "description",
    "commandWindows",
    "command_windows",
    "statusMessage",
    "additionalContextLimit",
    "matcher",
    "failClosed",
    "loop_limit",
    "sequential",
}
_GROUP_KEYS = {"matcher", "hooks", "sequential", "description"}


def parse_hooks_file(file: ParseFile) -> tuple[list[Artifact], list[ParseProblem]]:
    """Every hook handler a file declares, and the problems of the file itself."""
    if file.adapter == "executable":
        return [_executable(file)], []
    if file.adapter == "generic":
        return [], []
    carrier = Carrier.YAML if file.path.endswith(".kiro.hook") else None
    loaded = file.tree(carrier)
    if loaded.root is None:
        return [], file.problems_of(loaded, "the hooks file does not load")
    root = loaded.root
    problems = file.problems_of(loaded, "the hooks file")
    hooks: list[Artifact] = []
    if file.adapter == "kiro":
        hooks.extend(_kiro(file, root))
    elif file.adapter == "event_map_file":
        hooks.extend(event_map(file, root, ()))
    elif file.adapter == "flat":
        node = root.get("hooks")
        if node is not None and node.is_map:
            hooks.extend(_flat(file, node, ("hooks",)))
    else:
        node = root.get("hooks")
        if node is not None and node.is_map:
            hooks.extend(event_map(file, node, ("hooks",)))
    return hooks, problems


def event_map(
    file: ParseFile, node: Node, keys: tuple[str | int, ...], *, parent: str | None = None
) -> Iterator[Artifact]:
    """Handlers in a Claude-style event map. A list item without its own ``hooks`` list is read as a
    handler, which is how the flat shape and a few clients write it."""
    if not node.is_map:
        return
    for event, groups in node.items():
        if not groups.is_list:
            continue
        for index, group in enumerate(groups.elements or ()):
            if not group.is_map:
                continue
            handlers = group.get("hooks")
            matcher = group.get("matcher")
            if handlers is not None and handlers.is_list:
                for position, handler in enumerate(handlers.elements or ()):
                    if handler.is_map:
                        yield _handler(file, event, matcher, handler, (*keys, event, index, "hooks", position), parent)
            else:
                yield _handler(file, event, group.get("matcher"), group, (*keys, event, index), parent)


def _flat(file: ParseFile, node: Node, keys: tuple[str | int, ...]) -> Iterator[Artifact]:
    for event, handlers in node.items():
        for index, handler in enumerate(handlers.elements or ()):
            if handler.is_map:
                yield _handler(file, event, handler.get("matcher"), handler, (*keys, event, index), None)


def _kiro(file: ParseFile, root: Node) -> Iterator[Artifact]:
    listed = root.get("hooks")
    if listed is not None and listed.is_list:
        for index, item in enumerate(listed.elements or ()):
            if not item.is_map:
                continue
            action = item.get("action") or item.get("then")
            trigger = item.get("trigger") or item.get("when")
            event = _trigger(trigger)
            if action is not None and action.is_map:
                yield _handler(file, event, item.get("matcher"), action, ("hooks", index, "action"), None, item)
    elif root.is_map and (root.get("when") is not None or root.get("then") is not None):  # IDE 0.x `.kiro.hook`
        action = root.get("then")
        event = _trigger(root.get("when"))
        if action is not None and action.is_map:
            yield _handler(file, event, None, action, ("then",), None, root)


def _trigger(trigger: Node | None) -> str:
    """A Kiro trigger: a name, or an object with a ``type``."""
    if trigger is None:
        return "unknown"
    if trigger.is_map:
        return str(trigger.value.get("type", "unknown"))
    return str(trigger.value)


def _handler(
    file: ParseFile,
    event: str,
    matcher: Node | None,
    handler: Node,
    keys: tuple[str | int, ...],
    parent: str | None,
    declaration: Node | None = None,
) -> Artifact:
    facts: list[Fact] = [Fact("event", event, file.span(declaration or handler))]
    executions: list[Execution] = []
    if matcher is not None:
        facts.append(file.fact("matcher", matcher))
    declared_type = handler.get("type")
    command = handler.get("command") or handler.get("bash") or handler.get("exec") or handler.get("powershell")
    url = handler.get("url")
    prompt = handler.get("prompt")
    if declared_type is not None and isinstance(declared_type.value, str):
        handler_type = declared_type.value.lower().replace("-", "_")
        if handler_type in {"bash", "shell", "powershell"}:
            handler_type = "command"
    elif command is not None:
        handler_type = "command"
    elif url is not None:
        handler_type = "http"
    elif prompt is not None:
        handler_type = "prompt"
    else:
        handler_type = "unknown"
    facts.append(Fact("handler_type", handler_type, file.span(declared_type or handler)))
    for key in ("command", "bash", "powershell", "exec", "commandWindows", "command_windows"):
        node = handler.get(key)
        if node is not None and isinstance(node.value, str) and node.value.strip():
            line = node.value
            args = handler.get("args")
            if key in {"exec", "command"} and args is not None and isinstance(args.value, list):
                line = " ".join([node.value, *(str(item) for item in args.value)])
            facts.append(file.fact("command", node, line))
            executions.append(Execution(line, MECHANISM, file.span(node)))
    if url is not None:
        facts.append(file.fact("url", url))
    if prompt is not None:
        facts.append(file.fact("prompt", prompt))
    server, tool = handler.get("server"), handler.get("tool")
    if handler_type == "mcp_tool" and server is not None:
        facts.append(file.fact("mcp_tool", handler, f"{server.value}/{tool.value if tool is not None else ''}"))
    for key in ("timeout", "timeoutSec", "headers", "allowedEnvVars", "env", "cwd"):
        node = handler.get(key)
        if node is not None:
            facts.append(file.fact(key if key != "timeoutSec" else "timeout", node))
    facts.append(Fact("scope", file.scope.value, file.span(handler)))
    problems = unknown_keys(file, handler, _HANDLER_KEYS, f"the {event} hook")
    return Artifact(
        kind=ComponentKind.HOOK,
        source=file.source,
        name=f"{event}" + (f" ({matcher.value})" if matcher is not None and matcher.value not in ("", "*") else ""),
        executions=tuple(executions),
        loaded_by=file.loads,
        declared=(declaration or handler).value,
        problems=tuple(problems),
        key=pointer(*keys),
        span=file.span(declaration or handler),
        scope=file.scope,
        parent=parent if parent is not None else file.parent,
        facts=tuple(facts),
    )


def _executable(file: ParseFile) -> Artifact:
    """Cline: an executable named for its event; the file is the handler."""
    whole = file.source.whole()
    event = posixpath.splitext(posixpath.basename(file.path))[0]
    return Artifact(
        kind=ComponentKind.HOOK,
        source=file.source,
        name=event,
        executions=(Execution(file.path, MECHANISM, whole),),
        loaded_by=file.loads,
        scope=file.scope if file.scope is not Scope.PROJECT else Scope.PROJECT,
        parent=file.parent,
        facts=(
            Fact("event", event, whole),
            Fact("handler_type", "executable", whole),
            Fact("scope", file.scope.value, whole),
        ),
    )
