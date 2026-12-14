"""Turn the calls a reader found into agent-code artifacts, through the construct catalogue.

Each call that names a catalogued construct becomes an artifact: an agent, a tool, an MCP server the
code connects to, an MCP server the code implements, or another component (a backend, a sandbox, a
middleware, a runner, a team). Every artifact keeps every keyword argument of its call as the fact
``settings``, each with its value or, when it is built at run time, ``not_resolvable`` with the
expression; the role-specific facts below are read from them:

- **agent**: ``construct``, ``framework``, ``model``, ``prompt``, ``tools``, ``mcp_servers``,
  ``delegates_to``, ``approval`` (agent-wide), ``tool_approval_map``, ``allowed_tools``,
  ``step_limit``, ``backend`` (the execution backend and its isolation), ``middleware``,
  ``not_resolvable``.
- **tool**: ``construct``, ``framework``, ``tool_name``, ``description``, ``approval``, ``effects``
  (``martian.scanner.agentcode.effects``), ``parameters``, ``handler``.
- **MCP server (connected)**: ``transport``, ``command``, ``args``, ``url``, ``env``, ``approval``,
  ``tool_filter``, and an execution with mechanism ``mcp_server`` for a launched server, so the
  references stage reads its package and pin like any MCP configuration.
- **component**: ``construct``, ``component``, ``isolation``.

Links between artifacts are made after every file is read: a tool passed to an agent by name, by
value or from another file; an agent handed off to; a server the agent connects to. A plain
function passed as a tool to a framework that wraps it (Pydantic AI, Google ADK, LangChain) becomes a
tool of that framework with the framework's default approval.
"""

from __future__ import annotations

import ast
import posixpath
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from martian.scanner.agentcode import effects as fx
from martian.scanner.agentcode.constructs import Construct, constructs, ends_with_symbol, match, match_reference
from martian.scanner.agentcode.frameworks import FrameworkUse
from martian.scanner.agentcode.ir import Call, Expr, Func, Lit, Map, Module, Opaque, Ref, Seq, Text, describe, literal
from martian.scanner.artifacts import Artifact, ComponentKind, Execution, Fact, SourceFile, Span
from martian.scanner.artifacts import Text as ArtifactText

MAX_ITEMS = 200
"""The most tools, servers or delegates one agent lists before the rest are left out and counted."""


@dataclass
class FileUnit:
    """One source file with what was read from it."""

    source: SourceFile
    module: Module
    uses: dict[str, FrameworkUse]
    """Framework id to the version in use for this file."""
    declared: frozenset[str]
    reader: Any = None
    """The Python reader (``PythonFile``) when the file is Python, for the analyses that read bodies."""
    parent: str | None = None
    """The id of the file's ``agent_code`` artifact."""

    @property
    def path(self) -> str:
        return self.source.path


@dataclass
class Draft:
    """An artifact being built: links are added after every file is read."""

    kind: ComponentKind
    unit: FileUnit
    construct: Construct | None
    span: Span
    key: str
    name: str | None = None
    call: Call | None = None
    facts: dict[str, tuple[Any, Span]] = field(default_factory=dict)
    instructions: tuple[str, Span] | None = None
    executions: list[Execution] = field(default_factory=list)
    handler: Func | None = None
    parent: str | None = None
    # Links, resolved after all files are read.
    tool_exprs: list[tuple[str | None, Expr]] = field(default_factory=list)
    delegate_exprs: list[Expr] = field(default_factory=list)
    mcp_exprs: list[Expr] = field(default_factory=list)
    links: dict[str, list[Draft]] = field(default_factory=dict)
    anchors: set[tuple[Any, ...]] = field(default_factory=set)

    def fact(self, name: str, value: Any, span: Span | None = None) -> None:
        self.facts[name] = (value, span or self.span)

    def link(self, relation: str, other: Draft) -> None:
        bucket = self.links.setdefault(relation, [])
        if all(item is not other for item in bucket):
            bucket.append(other)

    @property
    def id(self) -> str:
        return self.artifact_stub().id

    def artifact_stub(self) -> Artifact:
        return Artifact(kind=self.kind, source=self.unit.source, key=self.key)


# Settings ---------------------------------------------------------------------------------------


def _arg(call: Call, construct: Construct, name: str) -> Expr | None:
    """The argument ``name``: a keyword, a positional argument the construct names, or a key of an
    object literal passed as the first argument (the TypeScript style ``tool({ ... })``)."""
    found = call.kw(name)
    if found is not None:
        return found
    if call.args and not call.decorator and isinstance(call.args[0], Map):
        keyed = call.args[0].get(name)
        if keyed is not None:
            return keyed
    for params_key in ("params", "alt_params"):
        params = construct.list(params_key)
        if name in params:
            index = params.index(name)
            offset = 1 if call.decorator else 0
            if index + offset < len(call.args):
                return call.args[index + offset]
    if name == "arg0" and call.args:
        return call.args[0]
    if name == "last" and call.args:
        return call.args[-1]
    if call.args and isinstance(call.args[-1 if call.decorator else 0], Map):
        first = call.args[-1 if call.decorator else 0]
        if isinstance(first, Map):
            return first.get(name)
    return None


def setting(call: Call, construct: Construct, path: str) -> Expr | None:
    """The value at a dotted path of keyword arguments and mappings (``options.permissionMode``)."""
    head, _, rest = path.partition(".")
    value = _arg(call, construct, head)
    while rest and value is not None:
        head, _, rest = rest.partition(".")
        value = value.get(head) if isinstance(value, Map) else None
    return value


def setting_json(expr: Expr) -> dict[str, Any]:
    """A setting as a fact: its literal value, or ``not_resolvable`` with the expression."""
    value = literal(expr)
    if value is not Ellipsis:
        return {"value": value, "line": expr.span.start_line}
    if isinstance(expr, Func):
        return {"function": expr.name or "anonymous", "line": expr.span.start_line}
    if isinstance(expr, Ref | Call):
        return {"symbol": describe(expr), "line": expr.span.start_line}
    reason = expr.reason if isinstance(expr, Opaque) else "built at run time"
    return {"not_resolvable": reason, "expression": describe(expr), "line": expr.span.start_line}


def _settings(call: Call, construct: Construct) -> dict[str, Any]:
    entries: dict[str, Any] = {}

    def add(prefix: str, expr: Expr, depth: int) -> None:
        if len(entries) >= 200:
            return
        if isinstance(expr, Map) and depth < 3:
            entries[prefix] = setting_json(expr) if literal(expr) is not Ellipsis else {"mapping": True}
            for key, value in expr.items:
                if key is not None:
                    add(f"{prefix}.{key}", value, depth + 1)
            return
        entries[prefix] = setting_json(expr)

    for key, value in call.kwargs:
        if not key.startswith("def:"):
            add(key, value, 0)
    params = construct.list("params")
    offset = 1 if call.decorator else 0
    for index, value in enumerate(call.args[offset:]):
        if index < len(params) and params[index] not in entries:
            add(params[index], value, 0)
        elif index == 0 and isinstance(value, Map):
            for member, item in value.items:
                if member is not None and member not in entries:
                    add(member, item, 0)
    if call.star_args:
        entries["**"] = {"not_resolvable": "arguments are passed by unpacking", "line": call.span.start_line}
    return entries


def _text_of(expr: Expr | None) -> tuple[str, Span] | None:
    if isinstance(expr, Lit) and isinstance(expr.value, str):
        return expr.value, expr.span
    if isinstance(expr, Text):
        return expr.literal, expr.span
    return None


def _items(expr: Expr | None) -> Iterator[tuple[str | None, Expr]]:
    if expr is None:
        return
    if isinstance(expr, Seq):
        for item in expr.items[:MAX_ITEMS]:
            yield None, item
    elif isinstance(expr, Map):
        for key, item in expr.items[:MAX_ITEMS]:
            yield key, item
    else:
        yield None, expr


# Reading one file -------------------------------------------------------------------------------


class FileReader:
    """Makes the drafts of one file."""

    def __init__(self, unit: FileUnit) -> None:
        self.unit = unit
        self.drafts: list[Draft] = []
        self.counters: dict[str, int] = {}
        self.names: dict[tuple[int, int], str] = {}
        """Names given to a call by the mapping key it is written under (``agents={"reviewer": ...}``)."""

    def key(self, role: str, name: str | None) -> str:
        base = f"/{role}/{name}" if name else f"/{role}"
        count = self.counters.get(base, 0)
        self.counters[base] = count + 1
        return base if count == 0 and name else f"{base}#{count}"

    def read(self) -> list[Draft]:
        module = self.unit.module
        for call in module.calls:
            construct = match(call.callee, module.language, self.unit.declared)
            if construct is not None:
                self._construct(call, construct)
                continue
            self._server_parts(call)
        return self.drafts

    def framework_fact(self, draft: Draft, construct: Construct) -> None:
        use = self.unit.uses.get(construct.framework)
        draft.fact("construct", construct.id)
        draft.fact("framework", short_use(use, construct.framework))
        rule_set = use.rule_set.id if use and use.rule_set else None
        deprecated = construct.list("deprecated")
        if rule_set and rule_set in deprecated:
            draft.fact("deprecated", {"rule_set": rule_set, "note": construct.get("note", "")})
        limited = construct.list("rule_sets")
        if rule_set and limited and rule_set not in limited:
            draft.fact("not_in_version", {"rule_set": rule_set, "construct_rule_sets": limited})

    def _construct(self, call: Call, construct: Construct) -> None:
        role = construct.role
        if role == "agent":
            self._agent(call, construct)
        elif role == "tool":
            self._tool(call, construct)
        elif role == "mcp_client":
            self._mcp_client(call, construct)
        elif role == "mcp_server":
            self._mcp_server(call, construct)
        else:
            self._component(call, construct)

    def _new(self, kind: ComponentKind, construct: Construct | None, call: Call, role: str, name: str | None) -> Draft:
        draft = Draft(kind, self.unit, construct, call.span, self.key(role, name), name=name, call=call)
        draft.parent = self.unit.parent
        draft.anchors.add(("call", self.unit.path, call.span.start_offset, call.span.end_offset))
        if construct is not None:
            self.framework_fact(draft, construct)
            draft.fact("settings", _settings(call, construct))
        self.drafts.append(draft)
        return draft

    def _name(self, call: Call, construct: Construct, handler: Func | None = None) -> str | None:
        spec = construct.get("name")
        given_first = self.names.get((call.span.start_offset, call.span.end_offset))
        if given_first:
            return given_first
        if spec:
            value = setting(call, construct, spec)
            if isinstance(value, Lit) and isinstance(value.value, str):
                return value.value
        given = self.names.get((call.span.start_offset, call.span.end_offset))
        if given:
            return given
        if handler is not None and handler.name:
            return handler.name
        default = construct.get("name_default")
        return str(default) if default else None

    # Agents ---------------------------------------------------------------------------------

    def _agent(self, call: Call, construct: Construct) -> None:
        name = self._name(call, construct)
        draft = self._new(ComponentKind.AGENT, construct, call, "agents", name)
        not_resolvable: list[dict[str, Any]] = []

        prompts = []
        for spec in construct.list("prompt"):
            value = setting(call, construct, spec)
            if value is None:
                continue
            text = _text_of(value)
            if text is not None:
                prompts.append(text)
            prompts_state = (
                "literal"
                if isinstance(value, Lit)
                else "text_with_parts_built_at_run_time"
                if isinstance(value, Text)
                else "not_resolvable"
            )
            draft.fact("prompt", {"setting": spec, "state": prompts_state, "line": value.span.start_line}, value.span)
            if prompts_state == "not_resolvable":
                not_resolvable.append({"field": spec, **setting_json(value)})
            draft.fact("prompt_expr", value)
        if prompts:
            draft.instructions = ("\n\n".join(text for text, _ in prompts), prompts[0][1])

        for spec in (*construct.list("tools"), *construct.list("tools_map")):
            value = setting(call, construct, spec)
            if value is None:
                continue
            if isinstance(value, Seq | Map):
                draft.tool_exprs.extend(_items(value))
            else:
                draft.tool_exprs.append((None, value))
        for spec in construct.list("mcp"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.mcp_exprs.extend(item for _, item in _items(value))
        for spec in construct.list("mcp_map"):
            value = setting(call, construct, spec)
            if isinstance(value, Map):
                for server_name, config in value.items[:MAX_ITEMS]:
                    self._mcp_from_config(draft, server_name, config, construct)
            elif value is not None and not isinstance(value, Seq):
                not_resolvable.append({"field": spec, **setting_json(value)})
        for spec in construct.list("delegates"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.delegate_exprs.extend(item for _, item in _items(value))
        for spec in construct.list("delegates_map"):
            value = setting(call, construct, spec)
            if isinstance(value, Map):
                for key, item in value.items[:MAX_ITEMS]:
                    draft.delegate_exprs.append(item)
                    if key and isinstance(item, Call):
                        self.names[(item.span.start_offset, item.span.end_offset)] = key

        for spec in construct.list("model"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.fact("model", setting_json(value), value.span)
                break

        approval = construct.get("approval")
        if isinstance(approval, Mapping):
            value = setting(call, construct, approval["kw"])
            if value is not None:
                draft.fact("approval", {"setting": approval["kw"], **setting_json(value), "default": False}, value.span)
            else:
                draft.fact("approval", {"setting": approval["kw"], "value": approval.get("default"), "default": True})
        for spec in construct.list("approval_map"):
            value = setting(call, construct, spec)
            if value is not None:
                state = setting_json(value)
                use = self.unit.uses.get(construct.framework)
                allowed = construct.list("approval_map_rule_sets")
                if allowed and use is not None and use.rule_set is not None and use.rule_set.id not in allowed:
                    state = {**state, "ignored_in_version": use.rule_set.id}
                draft.fact("tool_approval_map", {"setting": spec, **state}, value.span)
        for spec in construct.list("allowed_tools"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.fact("allowed_tools", {"setting": spec, **setting_json(value)}, value.span)
        for spec in construct.list("builtin_tools"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.fact("builtin_tools", {"setting": spec, **setting_json(value)}, value.span)
        if construct.get("inherits_mode"):
            draft.fact("inherits_mode", True)

        limit = construct.get("step_limit")
        if isinstance(limit, Mapping):
            value = setting(call, construct, limit["kw"])
            if value is not None:
                state = setting_json(value)
                draft.fact("step_limit", {"setting": limit["kw"], **state, "default": False}, value.span)
            else:
                draft.fact("step_limit", {"setting": limit["kw"], "value": limit.get("default"), "default": True})

        self._backend(draft, call, construct)
        for spec in construct.list("middleware"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.fact("middleware_expr", value)
        for spec in construct.list("hooks"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.fact("hooks", setting_json(value), value.span)
        flag = construct.get("delegation_flag")
        if flag:
            value = setting(call, construct, flag)
            draft.fact("allows_delegation", literal(value) is True if value is not None else False)
        if construct.get("executes_code"):
            draft.fact("executes_code", True)
        imports = construct.get("imports_allowed")
        if imports:
            value = setting(call, construct, imports)
            if value is not None:
                draft.fact("authorized_imports", setting_json(value), value.span)
        for spec in construct.list("guardrails"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.fact("guardrails", setting_json(value), value.span)
        if not_resolvable:
            draft.fact("not_resolvable", not_resolvable)

    def _backend(self, draft: Draft, call: Call, construct: Construct) -> None:
        spec = construct.get("backend")
        if isinstance(spec, Mapping):
            value = setting(call, construct, spec["kw"])
            if value is not None:
                draft.fact("backend", backend_of(value, self.unit), value.span)
            elif spec.get("default"):
                default = spec["default"]
                found = next(
                    (
                        item
                        for item in constructs().constructs
                        if item.framework == construct.framework and item.symbol == default
                    ),
                    None,
                )
                isolation = found.get("isolation") if found else None
                draft.fact("backend", {"class": default, "isolation": isolation, "default": True})
        setting_spec = construct.get("backend_setting")
        if isinstance(setting_spec, Mapping):
            value = setting(call, construct, setting_spec["kw"])
            chosen = literal(value) if value is not None else setting_spec.get("default")
            isolation_map = setting_spec.get("isolation", {})
            if chosen is Ellipsis:
                assert value is not None
                draft.fact(
                    "backend", {"setting": setting_spec["kw"], **setting_json(value), "isolation": None}, value.span
                )
            else:
                draft.fact(
                    "backend",
                    {
                        "setting": setting_spec["kw"],
                        "value": chosen,
                        "isolation": isolation_map.get(str(chosen)),
                        "default": value is None,
                    },
                    value.span if value is not None else None,
                )

    # Tools ----------------------------------------------------------------------------------

    def _tool(self, call: Call, construct: Construct) -> Draft:
        handler_spec = construct.get("handler")
        handler_expr = _arg(call, construct, handler_spec) if handler_spec else None
        handler = handler_expr if isinstance(handler_expr, Func) else None
        name = self._name(call, construct, handler)
        draft = self._new(ComponentKind.AGENT_TOOL, construct, call, "tools", name)
        draft.handler = handler
        if handler is not None:
            draft.anchors.add(("func", self.unit.path, handler.span.start_offset, handler.span.end_offset))
            if handler.name:
                draft.anchors.add(("handler", handler.name))
        if construct.symbol.endswith("__subclass__") and call.args and isinstance(call.args[0], Func):
            draft.anchors.add(("class", self.unit.path, call.args[0].name))
            draft.anchors.add(("handler", call.args[0].name))
        _tool_facts(draft, call, construct, name, handler)
        receiver = call.receiver
        if construct.get("delegates_to_receiver") and isinstance(receiver, Call):
            draft.delegate_exprs.append(receiver)
        target = construct.get("delegates_to")
        if target:
            value = setting(call, construct, target)
            if value is not None:
                draft.delegate_exprs.append(value)
        if construct.get("attach_to_receiver") and isinstance(receiver, Call):
            draft.fact("attach_to", receiver)
        remote = construct.get("remote")
        if isinstance(remote, Mapping):
            _remote_facts(draft, call, construct, remote)
        return draft

    # MCP servers the code connects to ------------------------------------------------------------

    def _mcp_client(self, call: Call, construct: Construct) -> None:
        servers_map = construct.get("servers_map")
        if servers_map:
            value = setting(call, construct, servers_map)
            component = self._new(ComponentKind.AGENT_COMPONENT, construct, call, "components", None)
            component.fact("component", "mcp_client")
            if isinstance(value, Map):
                for server_name, config in value.items[:MAX_ITEMS]:
                    made = self._mcp_from_config(component, server_name, config, construct)
                    if made is not None:
                        component.link("provides_server", made)
            return
        name_expr = call.kw("name")
        name = name_expr.value if isinstance(name_expr, Lit) and isinstance(name_expr.value, str) else None
        draft = self._new(ComponentKind.MCP_SERVER, construct, call, "mcp_servers", name)
        config_spec = construct.get("config")
        config_expr = setting(call, construct, config_spec) if config_spec else None
        _connection_facts(draft, config_expr if config_expr is not None else call, construct)
        approval = construct.get("approval")
        if isinstance(approval, Mapping):
            approval_value = setting(call, construct, approval["kw"])
            draft.fact(
                "approval",
                {"setting": approval["kw"], **setting_json(approval_value), "default": False}
                if approval_value is not None
                else {"setting": approval["kw"], "value": approval.get("default"), "default": True},
            )
        filters = [setting(call, construct, spec) for spec in construct.list("filter")]
        present = [item for item in filters if item is not None]
        if construct.list("filter"):
            draft.fact("tool_filter", setting_json(present[0]) if present else None)
        remote = construct.get("remote")
        if isinstance(remote, Mapping):
            _remote_facts(draft, call, construct, remote)

    def _mcp_from_config(self, owner: Draft, name: str | None, config: Expr, construct: Construct) -> Draft | None:
        if isinstance(config, Call):
            # A server built by a call (``create_sdk_mcp_server``) is linked when that call is read.
            owner.mcp_exprs.append(config)
            return None
        draft = Draft(
            ComponentKind.MCP_SERVER,
            self.unit,
            construct,
            config.span,
            self.key("mcp_servers", name),
            name=name,
        )
        draft.parent = self.unit.parent
        draft.anchors.add(("call", self.unit.path, config.span.start_offset, config.span.end_offset))
        self.framework_fact(draft, construct)
        draft.fact("declared_in", "code")
        _connection_facts(draft, config, construct)
        self.drafts.append(draft)
        owner.link("mcp_servers", draft)
        return draft

    # MCP servers the code implements ------------------------------------------------------------

    def _mcp_server(self, call: Call, construct: Construct) -> None:
        name = self._name(call, construct)
        draft = self._new(ComponentKind.MCP_SERVER_CODE, construct, call, "mcp_server_code", name)
        draft.fact("sdk_symbol", construct.symbol)
        host = construct.get("host")
        if isinstance(host, Mapping):
            value = setting(call, construct, host["kw"])
            draft.fact(
                "host",
                {**setting_json(value), "setting": host["kw"]}
                if value is not None
                else {"value": host.get("default"), "default": True},
            )
        auth = [(spec, setting(call, construct, spec)) for spec in construct.list("auth")]
        configured = [(spec, value) for spec, value in auth if value is not None and literal(value) is not None]
        if configured:
            spec, value = configured[0]
            draft.fact("auth", {"kind": "sdk_setting", "setting": spec, "line": value.span.start_line}, value.span)
        security = construct.get("security")
        if isinstance(security, Mapping):
            value = setting(call, construct, security["kw"])
            if value is not None:
                draft.fact("transport_security", transport_security(value), value.span)
        if construct.get("lowlevel"):
            draft.fact("lowlevel", True)

    def _server_parts(self, call: Call) -> None:
        """Tool registrations, transports and run calls on a server built in this file."""
        catalogue = constructs()
        for item in catalogue.server_tools:
            if any(ends_with_symbol(call.callee, f"{server}().{item.method}") for server in item.servers):
                if _framework_root(call.callee) is None:
                    continue
                pseudo = Construct(
                    _framework_root(call.callee) or "", f"{item.servers[0]}().{item.method}", "tool", item.raw
                )
                draft = self._tool(call, pseudo)
                draft.fact("server_tool", True)
                draft.fact("server_symbol", next(s for s in item.servers if f"{s}()." in call.callee))
                hint = _read_only_annotation(call, pseudo)
                if hint is not None:
                    draft.fact("read_only_hint", True, hint.span)
                return
        root = _framework_root(call.callee)
        if root is not None and call.callee.endswith(".add_middleware") and call.args:
            server = next(
                (name for run in catalogue.server_runs for name in run.servers if f"{name}()." in call.callee), None
            )
            if server is not None:
                pseudo = Construct(root, f"{server}().add_middleware", "component", {})
                draft = self._new(ComponentKind.AGENT_COMPONENT, pseudo, call, "components", None)
                draft.fact("component", "mcp_server_middleware")
                draft.fact("server_symbol", server)
                draft.fact("middleware_class", call.args[0])
                return
        for run in catalogue.server_runs:
            for server in run.servers:
                for method in run.methods:
                    if root is None or not ends_with_symbol(call.callee, f"{server}().{method}"):
                        continue
                    pseudo = Construct(root, f"{server}().{method}", "component", run.raw)
                    draft = self._new(ComponentKind.AGENT_COMPONENT, pseudo, call, "components", None)
                    draft.fact("component", "mcp_server_run")
                    draft.fact("server_symbol", server)
                    draft.fact("method", method)
                    for part in ("host", "transport"):
                        spec = run.raw.get(part)
                        if isinstance(spec, Mapping):
                            value = call.kw(spec["kw"])
                            if value is not None:
                                draft.fact(part, setting_json(value), value.span)
                    security_spec = run.raw.get("security")
                    if isinstance(security_spec, Mapping):
                        value = call.kw(security_spec["kw"])
                        draft.fact(
                            "transport_security",
                            transport_security(value) if value is not None else {"state": "not_set"},
                        )
                    return
        for transport in catalogue.transports:
            if any(ends_with_symbol(call.callee, symbol) for symbol in transport.symbols):
                if _framework_root(call.callee) is None:
                    continue
                pseudo = Construct(
                    _framework_root(call.callee) or "", call.callee.rsplit(":", 1)[-1], "component", transport.raw
                )
                draft = self._new(ComponentKind.AGENT_COMPONENT, pseudo, call, "components", None)
                draft.fact("component", "mcp_http_transport")
                spec = transport.raw["dns_rebinding"]
                value = setting(call, pseudo, spec["kw"])
                draft.fact(
                    "dns_rebinding_protection",
                    {**setting_json(value), "setting": spec["kw"]}
                    if value is not None
                    else {"value": spec.get("default"), "default": True, "setting": spec["kw"]},
                )
                return

    # Other components --------------------------------------------------------------------------

    def _component(self, call: Call, construct: Construct) -> None:
        draft = self._new(ComponentKind.AGENT_COMPONENT, construct, call, "components", None)
        draft.fact("component", construct.get("kind", "component"))
        if construct.get("isolation"):
            draft.fact("isolation", {"value": construct.get("isolation"), "note": construct.get("note", "")})
        isolation_setting = construct.get("isolation_setting")
        if isinstance(isolation_setting, Mapping):
            value = setting(call, construct, isolation_setting["kw"])
            chosen = literal(value) if value is not None else isolation_setting.get("default")
            host = chosen in isolation_setting.get("host", [])
            draft.fact(
                "isolation",
                {
                    "value": "host" if host else (None if chosen is Ellipsis else "declared"),
                    "setting": isolation_setting["kw"],
                    "set_to": None if chosen is Ellipsis else chosen,
                    "default": value is None,
                    "note": construct.get("note", ""),
                },
                value.span if value is not None else None,
            )
        for spec in construct.list("members"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.delegate_exprs.extend(item for _, item in _items(value))
        if construct.get("all_delegate"):
            draft.fact("all_delegate", True)
        for spec in construct.list("provides_tools"):
            value = setting(call, construct, spec)
            if value is not None:
                draft.tool_exprs.extend(_items(value))
        runs = construct.get("runs")
        if runs:
            value = setting(call, construct, runs)
            if value is not None:
                draft.delegate_exprs.append(value)
        limit = construct.get("step_limit")
        if isinstance(limit, Mapping):
            value = setting(call, construct, limit["kw"])
            draft.fact(
                "step_limit",
                {"setting": limit["kw"], **setting_json(value), "default": False}
                if value is not None
                else {"setting": limit["kw"], "value": limit.get("default"), "default": True},
            )
        gate_map = construct.get("gate_map")
        if gate_map:
            value = setting(call, construct, gate_map)
            if value is not None:
                draft.fact("gate_map", setting_json(value), value.span)
        backend = construct.get("backend")
        if isinstance(backend, Mapping):
            value = setting(call, construct, backend["kw"])
            if value is not None:
                draft.fact("backend", backend_of(value, self.unit), value.span)
            elif backend.get("default"):
                found = next(
                    (
                        item
                        for item in constructs().constructs
                        if item.framework == construct.framework and item.symbol == backend["default"]
                    ),
                    None,
                )
                draft.fact(
                    "backend",
                    {
                        "class": backend["default"],
                        "isolation": found.get("isolation") if found else None,
                        "default": True,
                    },
                )
        if construct.get("provides_shell"):
            draft.fact("provides_shell", True)
        allow_list = construct.get("allow_list")
        if isinstance(allow_list, Mapping):
            value = setting(call, construct, allow_list["kw"])
            draft.fact(
                "allow_list",
                {"setting": allow_list["kw"], **setting_json(value), "default": False}
                if value is not None
                else {"setting": allow_list["kw"], "value": allow_list.get("default"), "default": True},
            )
        remote = construct.get("remote")
        if isinstance(remote, Mapping):
            _remote_facts(draft, call, construct, remote)


def short_use(use: FrameworkUse | None, framework: str) -> dict[str, Any]:
    """The framework, version and rule set an artifact was read under."""
    if use is None:
        return {"framework": framework, "version": None, "rule_set": None}
    return {"framework": framework, "version": use.version, "rule_set": use.rule_set.id if use.rule_set else None}


def _framework_root(callee: str) -> str | None:
    from martian.scanner.agentcode.frameworks import catalogue

    found = catalogue().for_import(callee)
    return found.id if found else None


def _read_only_annotation(call: Call, construct: Construct) -> Lit | None:
    annotations = setting(call, construct, "annotations")
    if isinstance(annotations, Call) and annotations.callee in {"mcp.types.ToolAnnotations", "mcp.ToolAnnotations"}:
        hint = annotations.kw("readOnlyHint") if not annotations.star_args else None
    elif isinstance(annotations, Map) and not annotations.has_spread:
        matches = [value for key, value in annotations.items if key == "readOnlyHint"]
        hint = matches[0] if len(matches) == 1 else None
    else:
        hint = None
    return hint if isinstance(hint, Lit) and hint.value is True else None


def _tool_facts(draft: Draft, call: Call, construct: Construct, name: str | None, handler: Func | None) -> None:
    draft.fact("tool_name", name)
    description_spec = construct.get("description")
    description_expr = setting(call, construct, description_spec) if description_spec else None
    description: str | None = None
    if description_expr is not None:
        text = _text_of(description_expr)
        draft.fact(
            "description",
            {
                "source": "setting",
                "setting": description_spec,
                "constant": isinstance(description_expr, Lit),
                **({"not_resolvable": describe(description_expr)} if text is None else {}),
                "line": description_expr.span.start_line,
            },
            description_expr.span,
        )
        description = text[0] if text else None
    elif handler is not None and handler.doc:
        description = handler.doc
        draft.fact(
            "description",
            {"source": "docstring", "constant": True, "line": (handler.doc_span or handler.span).start_line},
            handler.doc_span or handler.span,
        )
    elif call.args and isinstance(call.args[0], Func) and call.args[0].doc:
        description = call.args[0].doc
        draft.fact("description", {"source": "docstring", "constant": True, "line": call.span.start_line})
    if description is not None:
        draft.fact("description_text", description[:2000])
    approval = construct.get("approval")
    if not isinstance(approval, Mapping):
        draft.fact(
            "approval", {"state": "not_required", "setting": None, "value": None, "default": True, "no_setting": True}
        )
    if isinstance(approval, Mapping):
        value = setting(call, construct, approval["kw"])
        draft.fact("approval", tool_approval(approval, value), value.span if value is not None else None)
        deprecated = construct.get("deprecated_setting")
        if isinstance(deprecated, Mapping) and value is not None and deprecated["kw"] == approval["kw"]:
            use = draft.unit.uses.get(construct.framework)
            if use is not None and use.rule_set is not None and use.rule_set.id in deprecated["rule_sets"]:
                draft.fact("deprecated_setting", {"setting": deprecated["kw"], "note": deprecated["note"]}, value.span)
    if construct.get("effects"):
        draft.fact("catalogue_effects", list(construct.list("effects")))
    if construct.get("isolation"):
        draft.fact("isolation", {"value": construct.get("isolation"), "note": construct.get("note", "")})
    if construct.get("consent_variable"):
        draft.fact("consent_variable", construct.get("consent_variable"))
    backend = construct.get("backend")
    if isinstance(backend, Mapping):
        value = setting(call, construct, backend["kw"])
        draft.fact("backend", backend_of(value, draft.unit) if value is not None else {"class": None, "default": True})
    policy = construct.get("policy")
    if isinstance(policy, Mapping):
        value = setting(call, construct, policy["kw"])
        draft.fact("policy", value if value is not None else None)
    if handler is not None:
        draft.fact("parameters", [param for param in handler.params if param not in {"ctx", "context", "run_context"}])
        draft.fact("handler", {"function": handler.name, "line": handler.span.start_line}, handler.span)


def tool_approval(spec: Mapping[str, Any], value: Expr | None) -> dict[str, Any]:
    """Whether a tool asks a person first: ``required``, ``not_required``, ``conditional`` or ``not_resolvable``."""
    required_values = spec.get("required", [True])
    if value is None:
        default = spec.get("default")
        state = "required" if default in required_values else "not_required"
        return {"state": state, "setting": spec["kw"], "value": default, "default": True}
    if isinstance(value, Func | Ref) or (isinstance(value, Call) and not value.callee.endswith("()")):
        return {"state": "conditional", "setting": spec["kw"], **setting_json(value), "default": False}
    plain = literal(value)
    if plain is Ellipsis:
        return {"state": "not_resolvable", "setting": spec["kw"], **setting_json(value), "default": False}
    state = "required" if plain in required_values else "not_required"
    return {"state": state, "setting": spec["kw"], "value": plain, "default": False, "line": value.span.start_line}


def transport_security(value: Expr) -> dict[str, Any]:
    """DNS-rebinding protection from a ``TransportSecuritySettings(...)`` value (on unless switched off)."""
    if isinstance(value, Lit) and value.value is None:
        return {"state": "not_set", "line": value.span.start_line}
    if isinstance(value, Call):
        flag = value.kw("enable_dns_rebinding_protection")
        if flag is None:
            return {"state": "on", "default": True, "line": value.span.start_line}
        plain = literal(flag)
        if plain is False:
            return {"state": "off", "line": flag.span.start_line}
        if plain is True:
            return {"state": "on", "line": flag.span.start_line}
    return {"state": "not_resolvable", **setting_json(value)}


def backend_of(value: Expr, unit: FileUnit) -> dict[str, Any]:
    """The execution backend a value names, with what it isolates."""
    if isinstance(value, Call):
        found = match(value.callee, unit.module.language, unit.declared)
        if found is not None:
            isolation = found.get("isolation")
            spec = found.get("isolation_setting")
            if isinstance(spec, Mapping):
                chosen_expr = setting(value, found, spec["kw"])
                chosen = literal(chosen_expr) if chosen_expr is not None else spec.get("default")
                isolation = "host" if chosen in spec.get("host", []) else (None if chosen is Ellipsis else "declared")
            inner = found.get("backend")
            if isinstance(inner, Mapping) and isolation is None:
                nested = setting(value, found, inner["kw"])
                if nested is not None:
                    return backend_of(nested, unit)
            return {
                "class": found.symbol,
                "isolation": isolation,
                "default": False,
                "line": value.span.start_line,
                "note": found.get("note", ""),
            }
        return {"class": value.callee, "isolation": None, "default": False, "line": value.span.start_line}
    return {"class": None, "isolation": None, **setting_json(value), "default": False}


def _remote_facts(draft: Draft, call: Call, construct: Construct, remote: Mapping[str, Any]) -> None:
    source = remote.get("source")
    if source:
        value = setting(call, construct, source)
        if value is not None:
            draft.fact("remote_source", setting_json(value), value.span)
    trust = remote.get("trust")
    if trust:
        value = setting(call, construct, trust)
        draft.fact(
            "trust_remote_code",
            {**setting_json(value), "setting": trust} if value is not None else {"value": False, "default": True},
            value.span if value is not None else None,
        )


def _find(expr: Expr, keys: Iterable[str], depth: int = 0) -> dict[str, Expr]:
    """The first value of each key found in a configuration: keyword arguments, mappings, nested calls
    and the bodies of lambdas (``MCPClient(lambda: stdio_client(StdioServerParameters(command=...)))``)."""
    wanted = set(keys)
    found: dict[str, Expr] = {}
    if depth > 6:
        return found
    if isinstance(expr, Map):
        for key, value in expr.items:
            if key in wanted and key not in found:
                found[key] = value
        children: list[Expr] = [value for _, value in expr.items]
    elif isinstance(expr, Call):
        for key, value in expr.kwargs:
            if key in wanted and key not in found:
                found[key] = value
        children = [*expr.args, *(value for _, value in expr.kwargs)]
    elif isinstance(expr, Func) and expr.returns is not None:
        children = [expr.returns]
    elif isinstance(expr, Seq):
        children = list(expr.items)
    else:
        children = []
    for child in children:
        for key, value in _find(child, wanted - set(found), depth + 1).items():
            found.setdefault(key, value)
    return found


def _connection_facts(draft: Draft, config: Expr, construct: Construct) -> None:
    found = _find(config, ("command", "args", "url", "env", "headers", "type", "transport", "cwd"))
    if isinstance(config, Lit) and isinstance(config.value, str):
        found["url" if config.value.lower().startswith(("http://", "https://")) else "command"] = config
    if isinstance(config, Call) and config.callee.endswith(
        ("StdioServerParameters", "StdioServerParams", "StdioConnectionParams")
    ):
        found.setdefault("type", Lit(config.span, "stdio"))
    transport = construct.get("transport", "auto")
    command = literal(found.get("command"))
    url = literal(found.get("url"))
    if transport in {"auto", "map"}:
        transport = "stdio" if "command" in found else "http" if "url" in found else "unknown"
    draft.fact("transport", transport)
    draft.fact("declared_in", "code")
    for key in ("command", "args", "url", "cwd"):
        if key in found:
            draft.fact(key, setting_json(found[key]), found[key].span)
    for key in ("env", "headers"):
        if key in found:
            value = found[key]
            names = [name for name, _ in value.items if name] if isinstance(value, Map) else None
            draft.fact(key, {"keys": names} if names is not None else setting_json(value), value.span)
    args = literal(found.get("args"))
    if isinstance(command, str) and command.strip():
        parts = [command, *(str(item) for item in args)] if isinstance(args, list) else [command]
        span = found["command"].span
        draft.executions.append(Execution(" ".join(parts), "mcp_server", span))
    if isinstance(url, str):
        draft.fact("url_value", url)


# Linking ----------------------------------------------------------------------------------------


@dataclass
class Linked:
    drafts: list[Draft]


class Linker:
    """Links agents to their tools, servers and delegates across every file read."""

    def __init__(self, drafts: list[Draft]) -> None:
        self.drafts = drafts
        self.by_anchor: dict[tuple[Any, ...], Draft] = {}
        for draft in drafts:
            for anchor in draft.anchors:
                self.by_anchor.setdefault(anchor, draft)

    def find(self, expr: Expr, unit: FileUnit) -> Draft | None:
        if isinstance(expr, Call):
            return self.by_anchor.get(("call", unit.path, expr.span.start_offset, expr.span.end_offset))
        if isinstance(expr, Func):
            return self.by_anchor.get(("func", unit.path, expr.span.start_offset, expr.span.end_offset))
        if isinstance(expr, Ref):
            if expr.symbol.startswith("local:"):
                return self.by_anchor.get(("class", unit.path, expr.symbol[6:]))
            tail = expr.symbol.rsplit(".", 1)[-1].rsplit(":", 1)[-1]
            candidates = [
                d for d in self.drafts if ("handler", tail) in d.anchors and d.kind is ComponentKind.AGENT_TOOL
            ]
            return _nearest(candidates, unit.path)
        return None

    def link(self) -> list[Draft]:
        for draft in list(self.drafts):
            self._tools(draft)
            for expr in draft.delegate_exprs:
                other = self.find(expr, draft.unit)
                if other is not None and other is not draft and other.kind is ComponentKind.AGENT:
                    relation = (
                        "runs"
                        if draft.kind is ComponentKind.AGENT_COMPONENT
                        and draft.facts.get("component", ("",))[0] == "runner"
                        else "delegates_to"
                    )
                    draft.link(relation, other)
            for expr in draft.mcp_exprs:
                other = self.find(expr, draft.unit)
                if other is not None and other.kind in {ComponentKind.MCP_SERVER, ComponentKind.AGENT_COMPONENT}:
                    draft.link("mcp_servers", other)
            attach = draft.facts.get("attach_to")
            if attach is not None:
                owner = self.find(attach[0], draft.unit)
                if owner is not None and owner.kind is ComponentKind.AGENT:
                    owner.link("tools", draft)
        self._components()
        return self.drafts

    def _tools(self, draft: Draft) -> None:
        unresolved: list[dict[str, Any]] = []
        for key, expr in draft.tool_exprs:
            other = self.find(expr, draft.unit)
            if other is not None and other.kind is ComponentKind.AGENT_TOOL:
                if other.name is None and key:
                    other.name = key
                    other.fact("tool_name", key)
                draft.link("tools", other)
                continue
            if other is not None and other.kind in {ComponentKind.MCP_SERVER, ComponentKind.AGENT_COMPONENT}:
                draft.link("mcp_servers", other)
                continue
            if other is not None and other.kind is ComponentKind.AGENT:
                draft.link("delegates_to", other)
                continue
            if isinstance(expr, Ref):
                construct = match_reference(expr.symbol, draft.unit.declared)
                if construct is not None:
                    draft.link("tools", self._reference_tool(draft, expr, construct))
                    continue
            if isinstance(expr, Func) and draft.construct is not None and draft.kind is ComponentKind.AGENT:
                draft.link("tools", self._implicit_tool(draft, expr, key))
                continue
            unresolved.append({"field": "tools", **setting_json(expr)})
        if unresolved and draft.kind is ComponentKind.AGENT:
            existing = draft.facts.get("not_resolvable", ([], draft.span))[0]
            draft.fact("not_resolvable", [*existing, *unresolved])

    def _reference_tool(self, owner: Draft, expr: Ref, construct: Construct) -> Draft:
        anchor = ("reference", owner.unit.path, expr.symbol)
        if anchor in self.by_anchor:
            return self.by_anchor[anchor]
        name = str(construct.get("name_default") or expr.symbol.rsplit(".", 1)[-1])
        draft = Draft(ComponentKind.AGENT_TOOL, owner.unit, construct, expr.span, f"/tools/{name}", name=name)
        draft.parent = owner.unit.parent
        draft.anchors.add(anchor)
        draft.fact("construct", construct.id)
        draft.fact("framework", short_use(owner.unit.uses.get(construct.framework), construct.framework))
        draft.fact("tool_name", name)
        draft.fact("approval", {"state": "not_required", "value": None, "default": True, "setting": None})
        draft.fact("catalogue_effects", list(construct.list("effects")))
        if construct.get("isolation"):
            draft.fact("isolation", {"value": construct.get("isolation"), "note": construct.get("note", "")})
        if construct.get("consent_variable"):
            draft.fact("consent_variable", construct.get("consent_variable"))
        self.drafts.append(draft)
        self.by_anchor[anchor] = draft
        return draft

    def _implicit_tool(self, owner: Draft, func: Func, key: str | None) -> Draft:
        anchor = ("func", owner.unit.path, func.span.start_offset, func.span.end_offset)
        if anchor in self.by_anchor:
            return self.by_anchor[anchor]
        assert owner.construct is not None
        name = key or func.name
        draft = Draft(ComponentKind.AGENT_TOOL, owner.unit, owner.construct, func.span, f"/tools/{name}", name=name)
        draft.parent = owner.unit.parent
        draft.anchors.add(anchor)
        draft.handler = func
        draft.fact("construct", f"{owner.construct.framework}:<function passed as a tool>")
        draft.fact("framework", owner.facts["framework"][0])
        draft.fact("tool_name", name)
        spec = owner.construct.get("implicit_tool_approval") or {"kw": None, "default": False}
        draft.fact(
            "approval",
            {
                "state": "not_required",
                "setting": spec.get("kw"),
                "value": spec.get("default"),
                "default": True,
                "implicit": True,
            },
        )
        if func.doc:
            draft.fact(
                "description",
                {"source": "docstring", "constant": True, "line": (func.doc_span or func.span).start_line},
            )
            draft.fact("description_text", func.doc[:2000])
        draft.fact("parameters", list(func.params))
        draft.fact("handler", {"function": func.name, "line": func.span.start_line}, func.span)
        self.drafts.append(draft)
        self.by_anchor[anchor] = draft
        return draft

    def _components(self) -> None:
        """Middleware, runners, teams and SDK servers change the agents they are attached to."""
        for draft in self.drafts:
            if draft.kind is not ComponentKind.AGENT:
                continue
            middleware = draft.facts.get("middleware_expr")
            if middleware is not None:
                for _, item in _items(middleware[0]):
                    other = self.find(item, draft.unit)
                    if other is not None and other.kind is ComponentKind.AGENT_COMPONENT:
                        draft.link("middleware", other)
            for server in draft.links.get("mcp_servers", []):
                for tool in server.links.get("tools", []):
                    draft.link("tools", tool)
        for draft in self.drafts:
            if draft.kind is not ComponentKind.AGENT_COMPONENT:
                continue
            kind = draft.facts.get("component", (None,))[0]
            if kind == "runner":
                for agent in draft.links.get("runs", []):
                    if "step_limit" in draft.facts:
                        agent.fact(
                            "step_limit",
                            {**draft.facts["step_limit"][0], "set_by_runner": True},
                            draft.facts["step_limit"][1],
                        )
            if kind == "team":
                members = [item for item in draft.links.get("delegates_to", [])]
                for member in members:
                    allows = (
                        draft.facts.get("all_delegate", (False,))[0]
                        or member.facts.get("allows_delegation", (False,))[0]
                    )
                    if allows:
                        for other in members:
                            if other is not member:
                                member.link("delegates_to", other)


def _nearest(candidates: list[Draft], path: str) -> Draft | None:
    if not candidates:
        return None
    folder = posixpath.dirname(path)
    candidates.sort(key=lambda item: (posixpath.dirname(item.unit.path) != folder, item.unit.path))
    return candidates[0]


# Finishing --------------------------------------------------------------------------------------


def finish(drafts: list[Draft]) -> list[Artifact]:
    """Each draft as an artifact, with its links as facts and its tool labels computed."""
    ids = {id(draft): draft.id for draft in drafts}
    artifacts: list[Artifact] = []
    for draft in drafts:
        if draft.kind is ComponentKind.AGENT_TOOL:
            _label(draft)
        facts: list[Fact] = []
        for name, (value, span) in draft.facts.items():
            if name in {"prompt_expr", "middleware_expr", "attach_to", "policy", "middleware_class"}:
                continue
            facts.append(Fact(name, value, span))
        for relation, others in draft.links.items():
            listed = [
                {"id": ids[id(other)], "name": other.name, "kind": other.kind.value, "path": other.unit.path}
                for other in others
            ]
            facts.append(Fact(relation, listed, draft.span))
        instructions = ArtifactText(draft.instructions[0], draft.instructions[1]) if draft.instructions else None
        artifacts.append(
            Artifact(
                kind=draft.kind,
                source=draft.unit.source,
                name=draft.name,
                instructions=instructions,
                executions=tuple(draft.executions),
                key=draft.key,
                span=draft.span,
                parent=draft.parent,
                facts=tuple(facts),
            )
        )
    return artifacts


def _label(draft: Draft) -> None:
    fixed: list[str] = draft.facts.get("catalogue_effects", ([], None))[0]
    labels = [fx.Label(name, "catalogue") for name in fixed]
    body: list[fx.Label] = []
    handler = draft.handler
    if handler is not None and isinstance(handler.body, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
        reader = draft.unit.reader
        if reader is not None:
            body = fx.body_effects(handler.body, reader.callee_in, reader.local_functions())
            if "read_only_hint" in draft.facts:
                write_line = fx.direct_file_write(handler.body, reader.callee_in)
                if write_line is not None:
                    draft.fact("read_only_write", write_line)
    elif handler is not None and isinstance(handler.body, list):
        body = fx.ts_body_effects(handler.body)
    if draft.links.get("delegates_to"):
        labels.append(fx.Label("delegation", "catalogue"))
    description = draft.facts.get("description_text", (None,))[0]
    named = fx.name_labels(draft.name, description) if not fixed else []
    merged = fx.merge(labels, body, named)
    draft.fact("effects", [item.to_json() for item in merged])
    draft.fact("read_only", fx.read_only(item.name for item in merged))
