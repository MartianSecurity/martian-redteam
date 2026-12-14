"""The agent graph with approval gates, and what each agent can do (MartianSecurity/martian-notes#494, #497).

Nodes are agents, tools, MCP servers the agents connect to, models, the kinds of data tools read
(private data, untrusted content) and where they send it (outbound, state changes), and approval
gates. Edges: ``has_tool``, ``delegates_to``, ``connects_to``, ``uses_model``, ``reads``, ``writes``
and ``guards``.

**Gates.** A tool is gated at an agent when a person must approve each call there and nothing can
approve it automatically:

- the tool's own approval setting is on (``needs_approval=True``, ``approval_mode="always_require"``);
- the agent's approval map covers it (LangChain ``HumanInTheLoopMiddleware(interrupt_on=...)``,
  Deep Agents ``interrupt_on``, AI SDK 7 ``toolApproval`` with ``"user-approval"``), or the agent asks
  for every tool (Mastra ``requireToolApproval``);
- for the Claude Agent SDK, a permission mode that asks (``default``, ``plan``) for a tool that is not
  pre-approved in ``allowed_tools``; ``bypassPermissions`` and ``auto`` ask for nothing.

An approval function is ``conditional``: it is a gate only as good as its code, which this analysis
does not judge, so it is counted as a gate and named as conditional. A hook that may cancel a call is
not counted.

**Delegation.** An agent inherits, for what it can cause, the tools of every agent it can hand off
to, transitively. A tool is gated for an agent only if it is gated on every path from that agent to
an agent that holds it.

**Capabilities.** Each agent gets ``reachable_tools`` (every tool it can cause to run, the path to it
and its gate) and ``capabilities``, the same in plain terms: which tools, which data, which outbound
paths, which need approval. ``agent_graph`` returns the whole graph as JSON.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from martian.scanner.agentcode.effects import ACTING
from martian.scanner.artifacts import Artifact, ComponentKind, Fact

CLAUDE_BUILTIN_EFFECTS: Mapping[str, tuple[str, ...]] = {
    "Bash": ("shell", "destructive", "state_changing"),
    "Write": ("file_write", "state_changing"),
    "Edit": ("file_write", "state_changing"),
    "MultiEdit": ("file_write", "state_changing"),
    "NotebookEdit": ("file_write", "state_changing"),
    "WebFetch": ("untrusted_content", "network"),
    "WebSearch": ("untrusted_content", "network"),
    "Read": ("file_read", "private_data"),
    "Grep": ("file_read", "private_data"),
    "Glob": ("file_read",),
}
"""Claude Code's own tools, which a Claude Agent SDK agent has unless ``tools`` narrows them."""
CLAUDE_ASKING_MODES = {"default", "plan", "dontAsk"}
"""Permission modes in which a tool that is not pre-approved does not run without a person."""


def _facts(artifact: Artifact) -> dict[str, Any]:
    return {fact.name: fact.value for fact in artifact.facts}


def _labels(tool: Mapping[str, Any]) -> list[str]:
    return [item["label"] for item in tool.get("effects", [])]


class Graph:
    def __init__(self, artifacts: Sequence[Artifact]) -> None:
        self.by_id = {artifact.id: artifact for artifact in artifacts}
        self.agents = [item for item in artifacts if item.kind is ComponentKind.AGENT]
        self.tools = {item.id: item for item in artifacts if item.kind is ComponentKind.AGENT_TOOL}
        self.components = {item.id: item for item in artifacts if item.kind is ComponentKind.AGENT_COMPONENT}
        self.servers = {item.id: item for item in artifacts if item.kind is ComponentKind.MCP_SERVER}

    # Tools an agent holds, with the gate the agent puts on each -----------------------------------

    def held(self, agent: Artifact) -> list[dict[str, Any]]:
        values = _facts(agent)
        held: list[dict[str, Any]] = []
        for item in values.get("tools", []):
            tool = self.tools.get(item["id"])
            if tool is None:
                continue
            tool_facts = _facts(tool)
            held.append(
                {
                    "id": tool.id,
                    "name": tool.name,
                    "path": tool.source.path,
                    "line": (tool_facts.get("handler") or {}).get("line")
                    or (tool.span.start_line if tool.span else None),
                    "effects": _labels(tool_facts),
                    "gate": self.gate(agent, values, tool.name, tool_facts.get("approval", {})),
                }
            )
        held.extend(self._builtin(agent, values))
        for item in values.get("mcp_servers", []):
            server = self.servers.get(item["id"])
            if server is None:
                continue
            server_facts = _facts(server)
            approval = server_facts.get("approval", {})
            value = approval.get("value") if isinstance(approval, dict) else None
            gate = (
                {"kind": "server_approval", "setting": approval.get("setting"), "value": value}
                if value == "always"
                else None
            )
            held.append(
                {
                    "id": server.id,
                    "name": f"MCP server {server.name}" if server.name else "MCP server",
                    "path": server.source.path,
                    "line": server.span.start_line if server.span else None,
                    "effects": [],
                    "not_enumerable": True,
                    "gate": gate or self._agent_gate(agent, values, None),
                }
            )
        return held

    def _builtin(self, agent: Artifact, values: Mapping[str, Any]) -> list[dict[str, Any]]:
        construct = str(values.get("construct", ""))
        if not construct.startswith("claude-agent-sdk:"):
            return []
        approval = values.get("approval", {})
        mode = approval.get("value") if isinstance(approval, dict) else None
        if mode is None and values.get("inherits_mode"):
            parent = self.parent_of(agent)
            if parent is not None:
                parent_approval = _facts(parent).get("approval", {})
                if isinstance(parent_approval, dict):
                    approval = parent_approval
                    mode = parent_approval.get("value")
        available = values.get("builtin_tools", {})
        available_list = available.get("value") if isinstance(available, dict) else None
        allowed = values.get("allowed_tools", {})
        allowed_list = allowed.get("value") if isinstance(allowed, dict) else None
        pre_approved = {str(item) for item in allowed_list} if isinstance(allowed_list, list) else set()
        tools: list[dict[str, Any]] = []
        for name, effects in CLAUDE_BUILTIN_EFFECTS.items():
            if isinstance(available_list, list) and name not in {str(item) for item in available_list}:
                continue
            whole = name in pre_approved
            restricted = any(item.startswith(f"{name}(") for item in pre_approved)
            if whole:
                gate = None
            elif mode in CLAUDE_ASKING_MODES or (mode == "acceptEdits" and "file_write" not in effects):
                gate = {"kind": "permission_mode", "setting": approval.get("setting"), "value": mode}
            else:
                gate = None
            if not whole and not restricted and gate is not None and mode == "dontAsk":
                continue  # dontAsk refuses a tool that is not pre-approved: the agent cannot use it
            tools.append(
                {
                    "id": f"{agent.id}:builtin:{name}",
                    "name": name,
                    "path": agent.source.path,
                    "line": approval.get("line") or (agent.span.start_line if agent.span else None),
                    "effects": list(effects),
                    "builtin": True,
                    "pre_approved": whole,
                    "gate": gate,
                }
            )
        return tools

    def parent_of(self, agent: Artifact) -> Artifact | None:
        for other in self.agents:
            if any(item["id"] == agent.id for item in _facts(other).get("delegates_to", [])):
                return other
        return None

    def gate(
        self, agent: Artifact, values: Mapping[str, Any], tool_name: str | None, approval: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        state = approval.get("state")
        if state == "required":
            return {"kind": "tool_approval", "setting": approval.get("setting"), "value": approval.get("value")}
        if state == "conditional":
            return {"kind": "tool_approval", "setting": approval.get("setting"), "conditional": True}
        return self._agent_gate(agent, values, tool_name)

    def _agent_gate(self, agent: Artifact, values: Mapping[str, Any], tool_name: str | None) -> dict[str, Any] | None:
        approval = values.get("approval")
        construct = str(values.get("construct", ""))
        if isinstance(approval, dict) and not construct.startswith("claude-agent-sdk:"):
            value = approval.get("value")
            if value is True or value == "always":
                return {"kind": "agent_approval", "setting": approval.get("setting"), "value": value}
            if "function" in approval:
                return {"kind": "agent_approval", "setting": approval.get("setting"), "conditional": True}
        mapping = values.get("tool_approval_map")
        if isinstance(mapping, dict) and "ignored_in_version" not in mapping:
            found = _gate_in_map(mapping, tool_name)
            if found is not None:
                return found
        for item in values.get("middleware", []):
            component = self.components.get(item["id"])
            if component is None:
                continue
            gate_map = _facts(component).get("gate_map")
            if isinstance(gate_map, dict):
                found = _gate_in_map({**gate_map, "setting": "interrupt_on"}, tool_name)
                if found is not None:
                    return found
        return None

    # Delegation -------------------------------------------------------------------------------

    def reachable(self, agent: Artifact) -> list[dict[str, Any]]:
        """Every tool the agent can cause to run, with the path and whether every path is gated."""
        by_tool: dict[str, dict[str, Any]] = {}
        stack: list[tuple[Artifact, list[str]]] = [(agent, [agent.name or agent.id])]
        visited: set[str] = set()
        while stack:
            current, path = stack.pop()
            if current.id in visited:
                continue
            visited.add(current.id)
            for tool in self.held(current):
                entry = by_tool.get(tool["id"])
                via = path[1:]
                if entry is None:
                    by_tool[tool["id"]] = {**tool, "via": via, "gated": tool["gate"] is not None}
                else:
                    entry["gated"] = entry["gated"] and tool["gate"] is not None
                    if tool["gate"] is None:
                        entry["gate"] = None
                        entry["via"] = via
            for item in _facts(current).get("delegates_to", []):
                other = self.by_id.get(item["id"])
                if other is not None and other.kind is ComponentKind.AGENT:
                    stack.append((other, [*path, other.name or other.id]))
        return sorted(by_tool.values(), key=lambda item: (len(item["via"]), item["name"] or ""))

    # The graph as JSON ------------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        data_nodes = {
            "private_data": ("data:private", "data_source", "private data"),
            "untrusted_content": ("data:untrusted", "data_source", "untrusted content"),
            "outbound": ("sink:outbound", "sink", "outbound"),
            "state_changing": ("sink:state", "sink", "state change"),
            "destructive": ("sink:destructive", "sink", "destructive action"),
            "financial": ("sink:money", "sink", "money movement"),
            "shell": ("sink:shell", "sink", "shell command"),
            "code_execution": ("sink:code", "sink", "code execution"),
        }
        for agent in self.agents:
            values = _facts(agent)
            nodes[agent.id] = {
                "id": agent.id,
                "type": "agent",
                "name": agent.name,
                "path": agent.source.path,
                "line": agent.span.start_line if agent.span else None,
            }
            model = values.get("model")
            if isinstance(model, dict) and isinstance(model.get("value"), str):
                model_id = f"model:{model['value']}"
                nodes.setdefault(model_id, {"id": model_id, "type": "model", "name": model["value"]})
                edges.append({"from": agent.id, "to": model_id, "type": "uses_model"})
            for item in values.get("delegates_to", []):
                edges.append({"from": agent.id, "to": item["id"], "type": "delegates_to"})
            for tool in self.held(agent):
                tool_type = "mcp_server" if tool.get("not_enumerable") else "tool"
                nodes.setdefault(
                    tool["id"],
                    {
                        "id": tool["id"],
                        "type": tool_type,
                        "name": tool["name"],
                        "path": tool["path"],
                        "line": tool["line"],
                        "effects": tool["effects"],
                    },
                )
                edges.append(
                    {
                        "from": agent.id,
                        "to": tool["id"],
                        "type": "connects_to" if tool_type == "mcp_server" else "has_tool",
                    }
                )
                if tool["gate"] is not None:
                    gate_id = f"gate:{agent.id}:{tool['id']}"
                    nodes[gate_id] = {"id": gate_id, "type": "approval_gate", **tool["gate"]}
                    edges.append({"from": gate_id, "to": tool["id"], "type": "guards", "at": agent.id})
                for label in tool["effects"]:
                    if label in data_nodes:
                        node_id, node_type, name = data_nodes[label]
                        nodes.setdefault(node_id, {"id": node_id, "type": node_type, "name": name})
                        edge = "reads" if node_type == "data_source" else "writes"
                        edges.append({"from": tool["id"], "to": node_id, "type": edge})
        unique_edges = list({tuple(sorted(edge.items())): edge for edge in edges}.values())
        return {"nodes": list(nodes.values()), "edges": unique_edges}


def _gate_in_map(mapping: Mapping[str, Any], tool_name: str | None) -> dict[str, Any] | None:
    value = mapping.get("value")
    if "function" in mapping:
        return {"kind": "approval_map", "setting": mapping.get("setting"), "conditional": True}
    if not isinstance(value, dict) or tool_name is None:
        return None
    entry = value.get(tool_name)
    if entry is True or entry == "user-approval" or isinstance(entry, dict):
        return {"kind": "approval_map", "setting": mapping.get("setting"), "value": entry}
    return None


def capabilities(reachable: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """What an agent can do, in plain terms (#497)."""
    tools = list(reachable)

    def names(*labels: str) -> list[str]:
        return sorted({str(item["name"]) for item in tools if set(labels) & set(item["effects"])})

    return {
        "tools": sorted({str(item["name"]) for item in tools}),
        "runs_commands": names("shell", "code_execution"),
        "reads_private_data": names("private_data"),
        "reads_untrusted_content": names("untrusted_content"),
        "sends_data_out": names("outbound"),
        "changes_state": names("state_changing", "destructive", "financial", "file_write"),
        "moves_money": names("financial"),
        "need_approval": sorted({str(item["name"]) for item in tools if item["gated"]}),
        "act_without_approval": sorted(
            {str(item["name"]) for item in tools if not item["gated"] and set(item["effects"]) & ACTING}
        ),
        "through_delegation": sorted({str(item["name"]) for item in tools if item["via"]}),
        "not_enumerable": sorted({str(item["name"]) for item in tools if item.get("not_enumerable")}),
    }


def analyse(artifacts: list[Artifact]) -> list[Artifact]:
    """Each agent with ``reachable_tools`` and ``capabilities``."""
    graph = Graph(artifacts)
    updated: dict[str, Artifact] = {}
    for agent in graph.agents:
        reachable = graph.reachable(agent)
        span = agent.span or agent.source.whole()
        updated[agent.id] = replace(
            agent,
            facts=(
                *agent.facts,
                Fact("reachable_tools", reachable, span),
                Fact("capabilities", capabilities(reachable), span),
            ),
        )
    return [updated.get(item.id, item) for item in artifacts]


def agent_graph(artifacts: Sequence[Artifact]) -> dict[str, Any]:
    """The agent graph of a scan's artifacts, as JSON."""
    return Graph(artifacts).to_json()
