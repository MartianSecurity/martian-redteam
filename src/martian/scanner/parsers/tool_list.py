"""An MCP server's tool list, as captured, read into artifacts (MartianSecurity/martian-notes#418 and #417).

A remote MCP server's tools, prompts and resources exist only at run time. Two captures carry them:

- the backend's tool list for an onboarded MCP agent: ``{"tools": [{name, description, input_schema,
  schema_sha256}], "protocol": ...}``. The agent record keeps the first 2,000 characters of each
  description, so in that form a description of exactly that length is the fact
  ``description_may_be_truncated``. The capture the backend scans (``CAPTURED_TOOL_LIST`` in the
  bundle) says ``"descriptions": "full"``: each description as the server sent it, with its
  ``description_sha256``, cut only past the backend's own cap (the tool then says
  ``description_truncated``), and ``previous``, the hashes of the subject's last capture
  (``{"captured_at", "tools": [{name, description_sha256, schema_sha256}]}``);
- the listing a scan makes (``martian.scanner.servers``): the MCP shapes of ``tools/list``,
  ``prompts/list`` and ``resources/list`` with the server's ``instructions``.

Each tool, prompt and resource is one artifact (``mcp_tool``, ``mcp_prompt``, ``mcp_resource``) whose
``instructions`` are the description the model reads, with the fact ``sha256``: the hash of the
definition as captured, canonical JSON with sorted keys. A stored ``schema_sha256`` that does not
match the schema is a ``schema_hash_mismatch`` problem. The server itself is an ``mcp_server``
artifact of scope ``remote`` whose ``instructions`` are the server instructions and whose fact
``tool_list_sha256`` hashes the sorted tool hashes, so two captures can be compared by one value.

**Drift** (MartianSecurity/martian-notes#418). With ``previous``, each tool is compared with the tool
of the same name in the last capture, by the hashes the backend computed over the full description
and the schema: the facts ``drift_description``, ``drift_schema`` and ``drift_added`` on the tool, and
``drift_removed`` on the server for each tool the last capture had and this one does not, each on the
line it is about. The rule ``MCP-TOOL-DRIFT`` reports them.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from martian.scanner.artifacts import Artifact, ComponentKind, Fact, ParseProblem, Scope, SourceFile, Text
from martian.scanner.parsers.common import ParseFile, pointer
from martian.scanner.parsers.tree import Carrier, Node

BACKEND_DESCRIPTION_LIMIT = 2000
"""The agent record keeps this many characters of a tool description."""
CAPTURED_TOOL_LIST = ".martian/mcp-tool-list.json"
"""Where the backend puts an onboarded MCP agent's captured tool list in the bundle it scans; the parse
stage reads the file at this path, and only there, as a tool list."""


def canonical_sha256(value: Any) -> str:
    """The SHA-256 of a value as canonical JSON: sorted keys, no spaces, UTF-8."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_tool_list(
    source: SourceFile, *, server_name: str | None = None, parent: str | None = None
) -> tuple[Artifact, ...]:
    """The server and every tool, prompt and resource in a captured tool list."""
    file = ParseFile(source, "tool_list", (), Scope.REMOTE, parent)
    loaded = file.tree(Carrier.JSON)
    whole = source.whole()
    if loaded.root is None or not loaded.root.is_map:
        problems = tuple(file.problems_of(loaded, "the tool list does not load")) or (
            ParseProblem("tool_list_not_object", "the tool list is not a JSON object", source.path, whole),
        )
        return (
            Artifact(
                ComponentKind.MCP_SERVER,
                source,
                server_name,
                problems=problems,
                span=whole,
                scope=Scope.REMOTE,
                parent=parent,
                facts=(Fact("parse_failed", "tool_list", whole),),
            ),
        )
    root = loaded.root
    backend = root.get("protocol") is not None and root.get("handshake") is None
    descriptions = root.get("descriptions")
    full = descriptions is not None and descriptions.value == "full"
    server_facts: list[Fact] = [Fact("capture", "backend" if backend else "scanner", whole)]
    for key in (
        "server",
        "url",
        "protocol",
        "protocol_version",
        "handshake",
        "server_info",
        "capabilities",
        "captured_at",
    ):
        node = root.get(key)
        if node is not None:
            server_facts.append(file.fact(key if key != "server" else "url", node))
    instructions_node = root.get("instructions")
    info = root.get("server_info")
    name = server_name or (
        str(info.value.get("name"))
        if info is not None and isinstance(info.value, dict) and info.value.get("name")
        else None
    )
    server = Artifact(
        kind=ComponentKind.MCP_SERVER,
        source=source,
        name=name,
        instructions=Text(instructions_node.value, file.span(instructions_node))
        if instructions_node is not None and isinstance(instructions_node.value, str)
        else None,
        declared={
            key: value for key, value in root.value.items() if key not in {"tools", "prompts", "resources", "previous"}
        },
        problems=tuple(file.problems_of(loaded, "the tool list")),
        span=whole,
        scope=Scope.REMOTE,
        parent=parent,
        facts=tuple(server_facts),
    )
    previous = _previous(root)
    children: list[Artifact] = []
    hashes: list[str] = []
    names: set[str] = set()
    for kind, key in (
        (ComponentKind.MCP_TOOL, "tools"),
        (ComponentKind.MCP_PROMPT, "prompts"),
        (ComponentKind.MCP_RESOURCE, "resources"),
        (ComponentKind.MCP_RESOURCE, "resource_templates"),
    ):
        listed = root.get(key)
        for index, item in enumerate(listed.elements or () if listed is not None else ()):
            if not item.is_map:
                continue
            child = _item(file, kind, item, (key, index), server.id, backend and not full)
            if kind is ComponentKind.MCP_TOOL:
                hashes.append(canonical_sha256(child.declared))
                if child.name is not None:
                    names.add(child.name)
                if previous is not None:
                    child = _with_facts(child, *_drift(file, item, previous))
            children.append(child)
    tool_count = sum(1 for item in children if item.kind is ComponentKind.MCP_TOOL)
    server_facts_after = [
        Fact("tool_count", tool_count, whole),
        Fact("tool_list_sha256", canonical_sha256(sorted(hashes)), whole),
    ]
    if previous is not None:
        server_facts_after += [
            file.fact("drift_removed", node.get("name") or node, name)
            for name, (node, _) in previous.items()
            if name not in names
        ]
    server = _with_facts(server, *server_facts_after)
    return (server, *children)


def _previous(root: Node) -> dict[str, tuple[Node, dict[str, Any]]] | None:
    """The last capture's tools by name, each with its node and hashes; ``None`` without a last capture."""
    block = root.get("previous")
    if block is None or not block.is_map:
        return None
    listed = block.get("tools")
    found: dict[str, tuple[Node, dict[str, Any]]] = {}
    for item in listed.elements or () if listed is not None else ():
        if item.is_map and isinstance(item.value.get("name"), str):
            found[item.value["name"]] = (item, item.value)
    return found


def _drift(file: ParseFile, node: Node, previous: dict[str, tuple[Node, dict[str, Any]]]) -> list[Fact]:
    """How a tool differs from the tool of the same name in the last capture, by the backend's hashes."""
    name = node.value.get("name")
    if name not in previous:
        return [file.fact("drift_added", node.get("name") or node, name)]
    _, before = previous[name]
    facts: list[Fact] = []
    for key, fact_name, places in (
        ("description_sha256", "drift_description", ("description",)),
        ("schema_sha256", "drift_schema", ("input_schema", "inputSchema")),
    ):
        now = node.value.get(key)
        then = before.get(key)
        if now != then:
            at = next((found for place in (*places, key) if (found := node.get(place)) is not None), node)
            facts.append(file.fact(fact_name, at, {"before": then, "after": now}))
    return facts


def _item(
    file: ParseFile, kind: ComponentKind, node: Node, keys: tuple[str | int, ...], parent: str, backend: bool
) -> Artifact:
    value: dict[str, Any] = node.value
    facts: list[Fact] = [Fact("sha256", canonical_sha256(value), file.span(node))]
    problems: list[ParseProblem] = []
    description = node.get("description")
    text = description.value if description is not None and isinstance(description.value, str) else None
    if text is not None and description is not None:
        facts.append(Fact("description_length", len(text), file.span(description)))
        if backend and len(text) >= BACKEND_DESCRIPTION_LIMIT:
            facts.append(Fact("description_may_be_truncated", BACKEND_DESCRIPTION_LIMIT, file.span(description)))
    schema = node.get("inputSchema") or node.get("input_schema")
    if schema is not None:
        digest = canonical_sha256(schema.value)
        facts.append(file.fact("input_schema_sha256", schema, digest))
        stored = node.get("schema_sha256")
        if stored is not None and stored.value != digest:
            problems.append(
                file.at(
                    stored,
                    "schema_hash_mismatch",
                    f"the stored schema hash {stored.value!r} is not the hash of the schema, {digest!r}",
                )
            )
    if node.get("description_truncated") is not None and node.value.get("description_truncated") is True:
        facts.append(file.fact("description_truncated", node.get("description_truncated") or node, True))
    for key, name in (
        ("title", "title"),
        ("annotations", "annotations"),
        ("outputSchema", "output_schema"),
        ("uri", "uri"),
        ("uriTemplate", "uri_template"),
        ("mimeType", "mime_type"),
        ("arguments", "arguments"),
        ("icons", "icons"),
        ("_meta", "meta"),
    ):
        child = node.get(key)
        if child is not None:
            facts.append(file.fact(name, child))
    name_node = node.get("name")
    return Artifact(
        kind=kind,
        source=file.source,
        name=str(name_node.value) if name_node is not None else None,
        declared_purpose=Text(text, file.span(description)) if text is not None and description is not None else None,
        instructions=Text(text, file.span(description)) if text is not None and description is not None else None,
        declared=value,
        problems=tuple(problems),
        key=pointer(*keys),
        span=file.span(node),
        scope=Scope.REMOTE,
        parent=parent,
        facts=tuple(facts),
    )


def _with_facts(artifact: Artifact, *facts: Fact) -> Artifact:
    from dataclasses import replace

    return replace(artifact, facts=(*artifact.facts, *facts))
