"""What the agents in a scan can do, and what a change adds (MartianSecurity/martian-notes#497).

``capability_report`` turns the agent-code artifacts into plain terms: per agent, which tools it can
cause to run (its own and those of agents it hands off to), which data they read, which paths send
data out or change state, and which need approval. It also lists the MCP servers the code
implements with their transport and authentication, and the frameworks in use.

``capability_diff`` compares the report of a base revision with the head of a pull request and says
what the change lets an agent do that it could not do before: a tool added, approval removed from a
tool that acts, a new outbound path, a new agent. Agents and tools are matched by their artifact id,
which is stable across scans (kind, file and name, not the line).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from martian.scanner.agentcode.effects import ACTING
from martian.scanner.agentcode.graph import agent_graph
from martian.scanner.artifacts import Artifact, ComponentKind

REPORT_VERSION = 1


def _facts(artifact: Artifact) -> dict[str, Any]:
    return {fact.name: fact.value for fact in artifact.facts}


def capability_report(artifacts: Sequence[Artifact], *, graph: bool = False) -> dict[str, Any]:
    agents = []
    for agent in artifacts:
        if agent.kind is not ComponentKind.AGENT:
            continue
        values = _facts(agent)
        reachable = values.get("reachable_tools", [])
        agents.append(
            {
                "id": agent.id,
                "name": agent.name,
                "path": agent.source.path,
                "line": agent.span.start_line if agent.span else None,
                "construct": values.get("construct"),
                "framework": values.get("framework"),
                "capabilities": values.get("capabilities", {}),
                "tools": [
                    {
                        "id": tool["id"],
                        "name": tool["name"],
                        "path": tool["path"],
                        "line": tool["line"],
                        "effects": tool["effects"],
                        "needs_approval": tool["gated"],
                        "gate": tool["gate"],
                        "through": tool["via"],
                    }
                    for tool in reachable
                ],
                "not_resolvable": values.get("not_resolvable", []),
            }
        )
    servers = []
    for server in artifacts:
        if server.kind is not ComponentKind.MCP_SERVER_CODE:
            continue
        values = _facts(server)
        servers.append(
            {
                "id": server.id,
                "name": server.name,
                "path": server.source.path,
                "line": server.span.start_line if server.span else None,
                "http": values.get("http"),
                "listens": values.get("listens", []),
                "authentication": values.get("auth"),
                "dns_rebinding": values.get("dns_rebinding"),
                "tools": [item["name"] for item in values.get("tools", [])],
            }
        )
    frameworks = [
        {**_facts(item)["framework"], "path": item.source.path}
        for item in artifacts
        if item.kind is ComponentKind.AGENT_FRAMEWORK
    ]
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "agents": agents,
        "mcp_servers": servers,
        "frameworks": frameworks,
    }
    if graph:
        report["graph"] = agent_graph(artifacts)
    return report


_CAPABILITY_WORDS = {
    "runs_commands": "runs commands or code",
    "reads_private_data": "reads private data",
    "reads_untrusted_content": "reads untrusted content",
    "sends_data_out": "sends data out",
    "changes_state": "changes state",
    "moves_money": "moves money",
}


def capability_diff(base: Mapping[str, Any], head: Mapping[str, Any]) -> dict[str, Any]:
    """What the head lets each agent do that the base did not."""
    base_agents = {agent["id"]: agent for agent in base.get("agents", [])}
    changes: list[dict[str, Any]] = []
    for agent in head.get("agents", []):
        before = base_agents.get(agent["id"])
        where = {"agent": agent["name"], "agent_id": agent["id"], "path": agent["path"], "line": agent["line"]}
        if before is None:
            acting = [tool["name"] for tool in agent["tools"] if set(tool["effects"]) & ACTING]
            changes.append(
                {
                    **where,
                    "change": "agent_added",
                    "tools": [tool["name"] for tool in agent["tools"]],
                    "acting_tools": acting,
                }
            )
            continue
        old_tools = {tool["id"]: tool for tool in before["tools"]}
        for tool in agent["tools"]:
            old = old_tools.get(tool["id"])
            entry = {
                **where,
                "tool": tool["name"],
                "tool_path": tool["path"],
                "tool_line": tool["line"],
                "effects": tool["effects"],
            }
            if old is None:
                changes.append({**entry, "change": "tool_added", "needs_approval": tool["needs_approval"]})
                continue
            if old["needs_approval"] and not tool["needs_approval"] and set(tool["effects"]) & ACTING:
                changes.append({**entry, "change": "approval_removed", "gate_before": old["gate"]})
            gained = sorted(set(tool["effects"]) - set(old["effects"]))
            if gained:
                changes.append({**entry, "change": "effects_added", "added": gained})
        old_capabilities = before.get("capabilities", {})
        for key, words in _CAPABILITY_WORDS.items():
            if agent["capabilities"].get(key) and not old_capabilities.get(key):
                changes.append({**where, "change": "capability_added", "capability": key, "description": words})
    head_ids = {agent["id"] for agent in head.get("agents", [])}
    removed = [
        {"agent": agent["name"], "agent_id": agent["id"], "path": agent["path"], "change": "agent_removed"}
        for agent in base.get("agents", [])
        if agent["id"] not in head_ids
    ]
    return {
        "report_version": REPORT_VERSION,
        "added": changes,
        "removed": removed,
        "summary": {
            "tools_added": sum(1 for item in changes if item["change"] == "tool_added"),
            "approval_removed": sum(1 for item in changes if item["change"] == "approval_removed"),
            "capabilities_added": sum(1 for item in changes if item["change"] == "capability_added"),
            "agents_added": sum(1 for item in changes if item["change"] == "agent_added"),
        },
    }
