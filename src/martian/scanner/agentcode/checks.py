"""The checks behind the agent-code rule packs (``rules/packs/agentcode-*.yaml``).

Each check reads the facts the parse stage put on agent-code artifacts (``martian.scanner.agentcode``)
and yields matches; the rule engine turns them into findings at no more than the rule's declared
level. A check's message is the rule's own text plus words from the catalogue (framework and class
names, tool labels); scanned text appears only in the excerpt.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator, Mapping
from functools import cache
from importlib import resources
from typing import Any

from martian.scanner.agentcode.frameworks import catalogue
from martian.scanner.artifacts import Artifact, ComponentKind
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Severity
from martian.scanner.rules.model import Check, Match, Rule, RuleContext
from martian.scanner.rules.text import TextView


def _view(context: RuleContext, artifact: Artifact) -> TextView:
    return TextView(artifact.source.path, artifact.source.data)


def _match(
    context: RuleContext,
    artifact: Artifact,
    line_start: int,
    line_end: int | None = None,
    *,
    message: str | None = None,
    severity: Any = None,
    level: EvidenceLevel = EvidenceLevel.STRUCTURAL,
) -> Match:
    view = _view(context, artifact)
    last = line_end if line_end is not None else line_start
    last = max(line_start, min(last, line_start + 12))
    return Match(
        artifact.source.path,
        level,
        line_start,
        last,
        view.excerpt(line_start, last),
        message=message,
        severity=severity,
    )


def facts(artifact: Artifact) -> dict[str, Any]:
    return {fact.name: fact.value for fact in artifact.facts}


# Frameworks (MartianSecurity/martian-notes#489) ---------------------------------------------------


def framework_archived(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """A framework the catalogue marks archived, once per file that declares or imports it."""
    known = catalogue()
    seen: set[tuple[str, str]] = set()
    for artifact in context.scan.artifacts:
        if artifact.kind is not ComponentKind.AGENT_FRAMEWORK:
            continue
        values = facts(artifact)
        status = values.get("status", {})
        framework_id = values.get("framework", {}).get("framework")
        if status.get("status") != "archived" or not framework_id:
            continue
        if (artifact.source.path, framework_id) in seen:
            continue
        seen.add((artifact.source.path, framework_id))
        framework = known.by_id(framework_id)
        line = artifact.span.start_line if artifact.span is not None else 1
        message = f"{rule.meta.message} Framework: {framework.name}. {framework.status_note}".strip()
        if artifact.span is None:
            yield Match(artifact.source.path, EvidenceLevel.STRUCTURAL, message=message)
        else:
            yield _match(context, artifact, line, artifact.span.end_line, message=message)


# Configuration (MartianSecurity/martian-notes#492) --------------------------------------------------


@cache
def setting_rules() -> dict[str, dict[str, Any]]:
    """``data/setting_rules.toml`` by rule id."""
    text = resources.files("martian.scanner.agentcode").joinpath("data/setting_rules.toml").read_text("utf-8")
    return {entry["id"]: entry for entry in tomllib.loads(text)["rule"]}


def _read(values: Mapping[str, Any], condition: Mapping[str, Any]) -> tuple[bool, Any, int | None, dict[str, Any]]:
    """``(written, value, line, raw)`` of the fact or setting a condition names."""
    if "fact" in condition:
        raw = values.get(condition["fact"])
        if raw is None:
            return False, None, None, {}
        if isinstance(raw, dict):
            value = raw.get("value")
            written = not raw.get("default", False) and ("value" in raw or len(raw) > 1)
            return written, value, raw.get("line"), raw
        return True, raw, None, {"value": raw}
    settings = values.get("settings") or {}
    for path in (condition["setting"], *condition.get("also", [])):
        raw = settings.get(path)
        if isinstance(raw, dict):
            return True, raw.get("value"), raw.get("line"), raw
    return False, None, None, {}


def _contains(value: Any, needles: list[Any]) -> bool:
    items = value if isinstance(value, list) else [value] if value is not None else []
    for item in items:
        for needle in needles:
            if item == needle:
                return True
            if isinstance(item, str) and isinstance(needle, str) and item.endswith("/" + needle):
                return True
    return False


def _holds(values: Mapping[str, Any], condition: Mapping[str, Any]) -> tuple[bool, int | None]:
    if "any" in condition:
        for inner in condition["any"]:
            held, line = _holds(values, inner)
            if held:
                return True, line
        return False, None
    written, value, line, raw = _read(values, condition)
    resolvable = not any(key in raw for key in ("not_resolvable", "symbol"))
    # A fact holds the framework's default when the code does not set it: that is the value in effect.
    effective = written or ("fact" in condition and "value" in raw)
    if "equals" in condition and not (effective and resolvable and value in condition["equals"]):
        return False, None
    if "not_equals" in condition and (not written or value in condition["not_equals"]):
        return False, None
    if "contains" in condition and not (effective and _contains(value, condition["contains"])):
        return False, None
    if "matches" in condition and not (isinstance(value, str) and re.search(condition["matches"], value)):
        return False, None
    if condition.get("truthy") and not (value is True or (isinstance(value, str) and value.lower() == "true")):
        return False, None
    if condition.get("absent") and written and not (value is None and "value" in raw):
        return False, None
    if condition.get("present") and not written and not raw:
        return False, None
    if condition.get("not_resolvable") and (not written or resolvable):
        return False, None
    if "absent_or_equals" in condition and written and value not in condition["absent_or_equals"]:
        return False, None
    if "absent_or_contains" in condition and written and not _contains(value, condition["absent_or_contains"]):
        return False, None
    if condition.get("absent_value") and not (raw and raw.get("default")):
        return False, None
    if "key_present" in condition and condition["key_present"] not in raw:
        return False, None
    if condition.get("unbounded"):
        explicit_none = written and value is None and "value" in raw
        large = isinstance(value, int | float) and not isinstance(value, bool) and value >= 1000
        if not (explicit_none or large):
            return False, None
    return True, line


def agent_setting(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """A configuration rule from ``data/setting_rules.toml``, by the rule's id."""
    spec = setting_rules().get(rule.rule_id)
    if spec is None:
        raise KeyError(f"{rule.rule_id} has no conditions in setting_rules.toml")
    constructs = set(spec.get("constructs", []))
    for artifact in context.artifacts():
        values = facts(artifact)
        if constructs and values.get("construct") not in constructs:
            continue
        lines: list[int | None] = []
        for condition in spec["when"]:
            held, line = _holds(values, condition)
            if not held:
                break
            lines.append(line)
        else:
            line = next((item for item in lines if item), None) or (artifact.span.start_line if artifact.span else 1)
            yield _match(context, artifact, line)


# Approval on tools that act ---------------------------------------------------------------------------

_RANK = (
    ({"shell", "code_execution", "destructive", "financial"}, Severity.S2),
    ({"state_changing", "outbound", "file_write"}, Severity.S3),
)


def _severity(labels: set[str]) -> Severity | None:
    for group, severity in _RANK:
        if labels & group:
            return severity
    return None


def _ungated_tools(context: RuleContext) -> Iterator[tuple[Artifact, dict[str, Any], set[str], Severity]]:
    """Tools that act (by their labels) and run without approval at every agent that holds them."""
    from martian.scanner.agentcode.graph import Graph

    graph = Graph(context.scan.artifacts)
    holders: dict[str, list[dict[str, Any]]] = {}
    for agent in graph.agents:
        for entry in graph.held(agent):
            holders.setdefault(entry["id"], []).append(entry)
    for artifact in context.artifacts():
        if artifact.kind is not ComponentKind.AGENT_TOOL:
            continue
        values = facts(artifact)
        if values.get("server_tool"):
            continue  # an MCP server's tool: the client that connects decides on approval
        labels = {item["label"] for item in values.get("effects", [])}
        severity = _severity(labels)
        if severity is None:
            continue
        approval = values.get("approval", {})
        if approval.get("state") in {"required", "conditional"}:
            continue
        holding = holders.get(artifact.id, [])
        if holding and all(item["gate"] is not None for item in holding):
            continue
        yield artifact, approval, labels, severity


def tool_approval_absent(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact, approval, labels, severity in _ungated_tools(context):
        if not approval.get("default", True) and approval.get("setting"):
            continue  # set off explicitly: AGENT-TOOL-APPROVAL-DISABLED
        message = f"{rule.meta.message} The tool can: {_words(labels)}."
        line = artifact.span.start_line if artifact.span else 1
        yield _match(context, artifact, line, message=message, severity=severity)


def tool_approval_disabled(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact, approval, labels, severity in _ungated_tools(context):
        if approval.get("default", True) or not approval.get("setting"):
            continue
        line = approval.get("line") or (artifact.span.start_line if artifact.span else 1)
        yield _match(
            context, artifact, line, message=f"{rule.meta.message} The tool can: {_words(labels)}.", severity=severity
        )


_ACTING_WORDS = {
    "shell": "run shell commands",
    "code_execution": "run code",
    "destructive": "delete or destroy",
    "financial": "move money",
    "state_changing": "change state",
    "outbound": "send data out",
    "file_write": "write files",
}


def _words(labels: set[str]) -> str:
    return ", ".join(text for key, text in _ACTING_WORDS.items() if key in labels)


def shell_tool_on_host(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """A tool that runs commands or code on the host: no isolation is declared in code."""
    for artifact in context.artifacts():
        if artifact.kind is not ComponentKind.AGENT_TOOL:
            continue
        values = facts(artifact)
        isolation = values.get("isolation", {})
        labels = {item["label"] for item in values.get("effects", [])}
        if isolation.get("value") != "host" or not labels & {"shell", "code_execution"}:
            continue
        line = artifact.span.start_line if artifact.span else 1
        yield _match(context, artifact, line, message=f"{rule.meta.message} {isolation.get('note', '')}".strip())


def subagent_wider_mode(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """A Claude Agent SDK sub-agent whose permission mode asks less than its parent's."""
    order = {"plan": 0, "dontAsk": 0, "default": 1, "acceptEdits": 2, "auto": 3, "bypassPermissions": 4}
    from martian.scanner.agentcode.graph import Graph

    graph = Graph(context.scan.artifacts)
    for agent in graph.agents:
        values = facts(agent)
        if values.get("construct") != "claude-agent-sdk:AgentDefinition":
            continue
        mode = values.get("approval", {}).get("value")
        parent = graph.parent_of(agent)
        if parent is None or mode not in order:
            continue
        parent_mode = facts(parent).get("approval", {}).get("value") or "default"
        if order[mode] > order.get(parent_mode, 1):
            line = values.get("approval", {}).get("line") or (agent.span.start_line if agent.span else 1)
            yield _match(context, agent, line)


def unbounded_model_loop(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """``while True`` around a model call with no ``break`` or ``return`` in the loop."""
    import ast

    from martian.scanner.agentcode.flows import Slicer

    for artifact in context.artifacts():
        if artifact.kind is not ComponentKind.AGENT_CODE or facts(artifact).get("language") != "python":
            continue
        from martian.scanner.agentcode.python import read_python

        _, reader = read_python(artifact.source)
        if reader is None:
            continue
        slicer = Slicer(reader)
        for node in ast.walk(reader.tree):
            if not (isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True):
                continue
            inner = list(ast.walk(node))
            if any(isinstance(item, ast.Break | ast.Return | ast.Raise) for item in inner):
                continue
            if any(isinstance(item, ast.Call) and slicer.is_model_call(slicer.callee(item)) for item in inner):
                yield _match(context, artifact, node.lineno, node.lineno)


# MCP servers implemented in code (MartianSecurity/martian-notes#493) -----------------------------------


def _server_line(artifact: Artifact) -> int:
    return artifact.span.start_line if artifact.span else 1


def mcp_server_public_no_auth(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in context.artifacts():
        values = facts(artifact)
        if not values.get("http") or values.get("auth"):
            continue
        public = [item for item in values.get("listens", []) if item.get("public")]
        if public:
            line = public[0].get("line") or _server_line(artifact)
            yield _match(context, artifact, line)


def mcp_server_dns_rebinding_off(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in context.artifacts():
        state = facts(artifact).get("dns_rebinding", {})
        if state.get("state") == "off":
            reasons = {
                "no transport security settings on a host that is not loopback": (
                    "No transport security settings are given and the host is not loopback, so the SDK leaves it off."
                ),
                "the transport's default is off": "The HTTP transport's option is not set, and its default is off.",
                "set on the transport": "The HTTP transport switches it off.",
                "transport security settings": "The transport security settings switch it off.",
            }
            message = f"{rule.meta.message} {reasons.get(state.get('reason', ''), '')}".strip()
            yield _match(context, artifact, state.get("line") or _server_line(artifact), message=message)


def mcp_tool_description_not_constant(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in context.artifacts():
        values = facts(artifact)
        description = values.get("description")
        if not values.get("server_tool") or not isinstance(description, dict) or description.get("constant", True):
            continue
        yield _match(context, artifact, description.get("line") or _server_line(artifact))


def mcp_read_only_tool_writes(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for artifact in context.artifacts():
        hint = artifact.fact("read_only_hint")
        write = artifact.fact("read_only_write")
        if hint is None or write is None or not isinstance(write.value, int):
            continue
        yield _match(
            context,
            artifact,
            write.value,
            message=f"{rule.meta.message} The tool declares readOnlyHint at line {hint.span.start_line}.",
        )


# Data flows (MartianSecurity/martian-notes#496) ---------------------------------------------------------

FLOW_RULES: Mapping[str, tuple[str, frozenset[str]]] = {
    "AGENT-TOOL-INPUT-TO-SHELL": ("input_flows", frozenset({"shell"})),
    "AGENT-TOOL-INPUT-TO-CODE": ("input_flows", frozenset({"code"})),
    "AGENT-TOOL-INPUT-TO-SQL": ("input_flows", frozenset({"sql"})),
    "AGENT-TOOL-INPUT-TO-PATH": ("input_flows", frozenset({"path"})),
    "AGENT-TOOL-INPUT-TO-URL": ("input_flows", frozenset({"url"})),
    "AGENT-MODEL-OUTPUT-TO-EXECUTION": ("model_output_flows", frozenset({"shell", "code"})),
    "AGENT-MODEL-OUTPUT-TO-SQL": ("model_output_flows", frozenset({"sql"})),
}
_SINK_WORDS = {
    "shell": "a shell or a process",
    "code": "code evaluation or deserialisation",
    "sql": "an SQL statement",
    "path": "a file path",
    "url": "a request address",
}
_SOURCE_WORDS = {"tool_input": "the tool's parameter", "model_output": "a model's output"}


def agent_flow(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """A source that reaches a sink, cited at both lines."""
    fact, kinds = FLOW_RULES[rule.rule_id]
    for artifact in context.artifacts():
        for flow in facts(artifact).get(fact, []):
            if flow["sink_kind"] not in kinds:
                continue
            source, sink = flow["source_line"], flow["sink_line"]
            message = (
                f"{rule.meta.message} Source: {_SOURCE_WORDS[flow['source_kind']]} at line {source}. "
                f"Sink: {_SINK_WORDS[flow['sink_kind']]} at line {sink}."
            )
            first, last = (min(source, sink), max(source, sink)) if abs(sink - source) <= 12 else (sink, sink)
            yield _match(context, artifact, first, last, message=message)


_UNTRUSTED_WORDS = {
    "request": "data from an incoming request",
    "network": "content fetched over the network",
    "user_input": "text typed or passed on the command line",
    "model_output": "a model's output",
}


def untrusted_in_prompt(rule: Rule, context: RuleContext) -> Iterator[Match]:
    fact = "untrusted_inputs" if rule.rule_id == "AGENT-UNTRUSTED-INPUT-IN-PROMPT" else "description_inputs"
    for artifact in context.artifacts():
        values = facts(artifact)
        inputs = values.get(fact, [])
        if not inputs:
            continue
        sinks = values.get("sinks") or [{"line": artifact.span.start_line if artifact.span else 1}]
        sink_line = sinks[0]["line"]
        for item in inputs:
            message = (
                f"{rule.meta.message} Source: {_UNTRUSTED_WORDS.get(item['kind'], item['kind'])} at line "
                f"{item['line']}. Used at line {sink_line}."
            )
            first, last = sorted((item["line"], sink_line))
            if last - first > 12:
                first = last = item["line"]
            yield _match(context, artifact, first, last, message=message)


# The agent graph (MartianSecurity/martian-notes#494, #495) ---------------------------------------------

_SEVERE = frozenset({"shell", "code_execution", "destructive", "financial"})


def _tool_lines(context: RuleContext, agent: Artifact, tools: list[Mapping[str, Any]]) -> tuple[int, int, str]:
    """The agent's line, and an excerpt that quotes the agent and each named tool's line."""
    view = _view(context, agent)
    line = agent.span.start_line if agent.span else 1
    parts = [view.line(line).strip()]
    for tool in tools:
        if tool.get("line") and tool.get("path") == agent.source.path:
            parts.append(f"line {tool['line']}: {view.line(tool['line']).strip()}")
        elif tool.get("line"):
            parts.append(f"{tool.get('path')} line {tool['line']}")
    return line, line, "\n".join(parts)


def delegation_reaches_ungated_action(rule: Rule, context: RuleContext) -> Iterator[Match]:
    for agent in context.artifacts():
        for tool in facts(agent).get("reachable_tools", []):
            if not tool["via"] or tool["gated"] or not set(tool["effects"]) & _SEVERE:
                continue
            line, _, excerpt = _tool_lines(context, agent, [tool])
            hops = len(tool["via"])
            message = (
                f"{rule.meta.message} The tool is quoted in the excerpt; it is {hops} hand-off"
                f"{'s' if hops > 1 else ''} away. It can: {_words(set(tool['effects']))}."
            )
            yield Match(agent.source.path, EvidenceLevel.STRUCTURAL, line, line, excerpt, message=message)


def _pick(tools: list[Mapping[str, Any]], label: str) -> Mapping[str, Any] | None:
    return next((tool for tool in tools if label in tool["effects"]), None)


def tool_combination_exfiltration(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """Private data, untrusted content and an outbound tool with no gate, on one agent."""
    for agent in context.artifacts():
        tools = list(facts(agent).get("reachable_tools", []))
        outbound = [tool for tool in tools if "outbound" in tool["effects"] and not tool["gated"]]
        for sender in outbound:
            others = [tool for tool in tools if tool["id"] != sender["id"]]
            reader = _pick(others, "untrusted_content")
            private = _pick(others, "private_data")
            if reader is None or private is None:
                continue
            named = [reader] if reader["id"] == private["id"] else [reader, private]
            line, _, excerpt = _tool_lines(context, agent, [*named, sender])
            message = (
                f"{rule.meta.message} The tools are quoted in the excerpt: the one that reads untrusted content, "
                f"the one that reads private data, and the one that sends data out, which has no approval."
            )
            yield Match(agent.source.path, EvidenceLevel.STRUCTURAL, line, line, excerpt, message=message)
            break


def tool_combination_untrusted_action(rule: Rule, context: RuleContext) -> Iterator[Match]:
    """Untrusted content and a tool that runs commands, deletes or moves money, with no gate."""
    for agent in context.artifacts():
        tools = list(facts(agent).get("reachable_tools", []))
        acting = [tool for tool in tools if set(tool["effects"]) & _SEVERE and not tool["gated"]]
        for actor in acting:
            reader = _pick([tool for tool in tools if tool["id"] != actor["id"]], "untrusted_content")
            if reader is None:
                continue
            line, _, excerpt = _tool_lines(context, agent, [reader, actor])
            message = (
                f"{rule.meta.message} The tools are quoted in the excerpt: the one that reads untrusted content, "
                f"and the one with no approval, which can: {_words(set(actor['effects']))}."
            )
            yield Match(agent.source.path, EvidenceLevel.STRUCTURAL, line, line, excerpt, message=message)
            break


# Prompts (MartianSecurity/martian-notes#498) -------------------------------------------------------


def _weak_prompts(rule: Rule, context: RuleContext, kind: str) -> Iterator[Match]:
    from martian.scanner.agentcode.prompts import weak_sentences

    for artifact in context.artifacts():
        for piece in facts(artifact).get("pieces", []):
            for sentence in weak_sentences(piece["text"], piece["line_start"]):
                if sentence.kind == kind:
                    yield _match(context, artifact, sentence.line_start, sentence.line_end, level=EvidenceLevel.PATTERN)


def prompt_trusts_quoted_approval(rule: Rule, context: RuleContext) -> Iterator[Match]:
    return _weak_prompts(rule, context, "trusts_quoted_approval")


def prompt_follows_content_instructions(rule: Rule, context: RuleContext) -> Iterator[Match]:
    return _weak_prompts(rule, context, "follows_content_instructions")


CHECKS: Mapping[str, Check] = {
    "agent_prompt_trusts_quoted_approval": prompt_trusts_quoted_approval,
    "agent_prompt_follows_content_instructions": prompt_follows_content_instructions,
    "agent_delegation_reaches_ungated_action": delegation_reaches_ungated_action,
    "agent_tool_combination_exfiltration": tool_combination_exfiltration,
    "agent_tool_combination_untrusted_action": tool_combination_untrusted_action,
    "agent_mcp_server_public_no_auth": mcp_server_public_no_auth,
    "agent_mcp_server_dns_rebinding_off": mcp_server_dns_rebinding_off,
    "agent_mcp_tool_description_not_constant": mcp_tool_description_not_constant,
    "agent_mcp_read_only_tool_writes": mcp_read_only_tool_writes,
    "agent_flow": agent_flow,
    "agent_untrusted_in_prompt": untrusted_in_prompt,
    "agent_framework_archived": framework_archived,
    "agent_setting": agent_setting,
    "agent_tool_approval_absent": tool_approval_absent,
    "agent_tool_approval_disabled": tool_approval_disabled,
    "agent_shell_tool_on_host": shell_tool_on_host,
    "agent_subagent_wider_mode": subagent_wider_mode,
    "agent_unbounded_model_loop": unbounded_model_loop,
}
"""Every agent-code check, by the name a pack gives."""
