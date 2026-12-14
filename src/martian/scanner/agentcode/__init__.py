"""Agent harness code: what an agent built in the scanned code can do (MartianSecurity/martian-notes#488).

The parse stage calls :func:`extract_agent_code` with the bytes the inventory read. It never
imports, compiles or runs a scanned file: Python is read with ``ast.parse``, TypeScript and
JavaScript with this package's own tokenizer (``typescript``).

1. **Frameworks** (``frameworks``, #489). Manifests and lockfiles give each framework's version and
   the rule set that version selects; an archived framework is marked.
2. **Extraction** (``python``, ``typescript``, ``interpret``, #490, #491). Each file that imports a
   framework, a model provider SDK or an MCP SDK is read into calls with constant resolution, and
   every call the catalogue (``data/catalogue.toml``) names becomes an artifact: agents, tools, MCP
   servers connected and implemented, prompts and other components. A value built at run time is
   reported as not resolvable.
3. **Analyses** that add facts the rules read: MCP server authentication and transport settings
   (``mcpserver``, #493), data flows (``flows``, #496), the agent graph with approval gates and
   each agent's capabilities (``graph``, #494, #497), and the system prompts (``prompts``, #498).

Artifacts: one ``agent_code`` per file read, ``agent_framework`` per framework in use, and
``agent``, ``agent_tool``, ``agent_prompt``, ``agent_component``, ``mcp_server`` and
``mcp_server_code`` for what the code declares.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

from martian.scanner.agentcode.flows import Slicer
from martian.scanner.agentcode.frameworks import (
    Declared,
    FrameworkUse,
    catalogue,
    declarations,
    use_for,
    use_of,
)
from martian.scanner.agentcode.interpret import FileReader, FileUnit, Linker, finish
from martian.scanner.agentcode.ir import Module
from martian.scanner.agentcode.python import read_python
from martian.scanner.artifacts import Artifact, ComponentKind, Fact, ParseProblem, SourceFile

PYTHON_SUFFIXES = (".py", ".pyi")
SCRIPT_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")


@cache
def _import_pattern() -> re.Pattern[bytes]:
    known = catalogue()
    roots = {root for item in known.frameworks for root in item.imports}
    roots |= {root for item in known.providers for root in item.imports}
    alternatives = "|".join(sorted((re.escape(root) for root in roots), key=len, reverse=True))
    return re.compile(
        rb"(?m)^\s*(?:from\s+(?:"
        + alternatives.encode()
        + rb")(?:[.\s])|import\s+(?:"
        + alternatives.encode()
        + rb")\b)"
        rb"|(?:from|require\(|import\()\s*[\"'](?:" + alternatives.encode() + rb")(?:[\"'/])"
    )


def is_candidate(path: str, data: bytes) -> bool:
    """Whether a file is source code that imports a framework, a provider SDK or an MCP SDK."""
    lower = path.lower()
    if not lower.endswith(PYTHON_SUFFIXES + SCRIPT_SUFFIXES):
        return False
    return _import_pattern().search(data) is not None


def read_module(source: SourceFile) -> tuple[Module, Any]:
    if source.path.lower().endswith(PYTHON_SUFFIXES):
        return read_python(source)
    from martian.scanner.agentcode.typescript import read_typescript

    return read_typescript(source), None


def extract_agent_code(contents: Mapping[str, bytes]) -> tuple[Artifact, ...]:
    """Every agent-code artifact in the files read (``contents``: relative path to bytes)."""
    declared = declarations(contents)
    known = catalogue()
    declared_ids = frozenset(
        framework.id for item in declared if (framework := known.for_package(item.target)) is not None
    )
    units: list[FileUnit] = []
    file_artifacts: list[Artifact] = []
    used: dict[str, list[tuple[str, FrameworkUse]]] = {}
    for path in sorted(contents):
        data = contents[path]
        if not is_candidate(path, data):
            continue
        source = SourceFile(path, data)
        module, reader = read_module(source)
        uses: dict[str, FrameworkUse] = {}
        providers: set[str] = set()
        for symbol in module.imports.values():
            framework = known.for_import(symbol)
            if framework is not None and framework.id not in uses:
                ambiguous = any(symbol == root or symbol.startswith(root + ".") for root in framework.ambiguous_imports)
                if ambiguous and framework.id not in declared_ids:
                    continue
                uses[framework.id] = use_for(framework, path, declared)
            provider = known.provider_for_import(symbol)
            if provider is not None and (provider.requires_text is None or provider.requires_text.encode() in data):
                providers.add(provider.id)
        for framework_id, use in uses.items():
            used.setdefault(framework_id, []).append((path, use))
        file_artifact = _file_artifact(source, module, uses, providers)
        file_artifacts.append(file_artifact)
        units.append(FileUnit(source, module, uses, declared_ids, reader, file_artifact.id))

    drafts = []
    for unit in units:
        drafts.extend(FileReader(unit).read())
    linked = Linker(drafts).link()
    slicers = {unit.path: Slicer(unit.reader) for unit in units if unit.reader is not None}
    _draft_flows(linked, slicers)
    artifacts = finish(linked)
    file_artifacts = _file_flows(file_artifacts, slicers)
    analysed = _analyse(units, artifacts, file_artifacts, slicers)
    return (*_framework_artifacts(declared, used, contents), *analysed)


def _draft_flows(drafts: Sequence[Any], slicers: Mapping[str, Slicer]) -> None:
    """Tool inputs that reach a sink, and untrusted values put into a tool's description (#493, #496)."""
    import ast

    from martian.scanner.agentcode.flows import UNTRUSTED, handler_flows

    for draft in drafts:
        if draft.kind is not ComponentKind.AGENT_TOOL:
            continue
        slicer = slicers.get(draft.unit.path)
        if slicer is None:
            continue
        handler = draft.handler
        if handler is not None and isinstance(handler.body, ast.FunctionDef | ast.AsyncFunctionDef):
            params = [param for param in handler.params if param not in {"ctx", "context", "run_context"}]
            flows = handler_flows(slicer, handler.body, params)
            if flows:
                draft.fact("input_flows", [flow.to_json() for flow in flows])
        if draft.call is not None:
            node = slicer.call_at(draft.call.span.start_offset)
            spec = draft.construct.get("description") if draft.construct is not None else None
            if node is not None and spec:
                value = next((keyword.value for keyword in node.keywords if keyword.arg == spec), None)
                if value is not None:
                    leaves = [leaf for leaf in slicer.slice(value).leaves if leaf.kind in UNTRUSTED]
                    if leaves:
                        draft.fact(
                            "description_inputs",
                            [
                                {"kind": leaf.kind, "detail": leaf.detail, "line": leaf.span.start_line}
                                for leaf in leaves
                            ],
                        )


def _file_flows(files: list[Artifact], slicers: Mapping[str, Slicer]) -> list[Artifact]:
    """Model output that reaches a shell, code or SQL sink in each file (#496)."""
    from dataclasses import replace

    from martian.scanner.agentcode.flows import model_output_flows

    updated = []
    for artifact in files:
        slicer = slicers.get(artifact.source.path)
        flows = model_output_flows(slicer) if slicer is not None else []
        if flows:
            artifact = replace(
                artifact,
                facts=(
                    *artifact.facts,
                    Fact("model_output_flows", [flow.to_json() for flow in flows], artifact.source.whole()),
                ),
            )
        updated.append(artifact)
    return updated


def _analyse(
    units: Sequence[FileUnit], artifacts: list[Artifact], files: list[Artifact], slicers: Mapping[str, Slicer]
) -> list[Artifact]:
    """The analyses that add artifacts and facts across what was extracted."""
    from martian.scanner.agentcode import graph, mcpserver
    from martian.scanner.agentcode.prompts import file_prompts

    artifacts = graph.analyse(mcpserver.analyse(units, artifacts))
    prompts: list[Artifact] = []
    for unit in units:
        prompts.extend(file_prompts(unit, slicers.get(unit.path)))
    return [*files, *artifacts, *prompts]


def _file_artifact(
    source: SourceFile, module: Module, uses: Mapping[str, FrameworkUse], providers: set[str]
) -> Artifact:
    whole = source.whole()
    facts = [
        Fact("language", module.language, whole),
        Fact("frameworks", [use.to_json() for use in uses.values()], whole),
        Fact("providers", sorted(providers), whole),
    ]
    problems = tuple(ParseProblem("agent_code_unread", problem, source.path, whole) for problem in module.problems)
    if problems:
        facts.append(Fact("parse_failed", True, whole))
    return Artifact(
        kind=ComponentKind.AGENT_CODE,
        source=source,
        name=posixpath.basename(source.path),
        facts=tuple(facts),
        problems=problems,
    )


def _framework_artifacts(
    declared: Sequence[Declared], used: Mapping[str, list[tuple[str, FrameworkUse]]], contents: Mapping[str, bytes]
) -> list[Artifact]:
    """One ``agent_framework`` artifact per framework package a manifest declares, and one per
    framework imported with no declaration (its version is not determined)."""
    known = catalogue()
    artifacts: list[Artifact] = []
    covered: set[str] = set()
    seen: set[tuple[str, str]] = set()
    for item in declared:
        framework = known.for_package(item.target)
        if framework is None or (item.path, item.target) in seen:
            continue
        seen.add((item.path, item.target))
        covered.add(framework.id)
        use = use_of(framework, item)
        source = SourceFile(item.path, contents[item.path])
        users = sorted({path for path, _ in used.get(framework.id, [])})
        artifacts.append(
            Artifact(
                kind=ComponentKind.AGENT_FRAMEWORK,
                source=source,
                name=framework.name,
                key=f"/frameworks/{item.target}",
                span=item.span,
                facts=(
                    Fact("framework", use.to_json(), item.span),
                    Fact("status", {"status": framework.status, "note": framework.status_note}, item.span),
                    Fact("used_by", users, item.span),
                ),
            )
        )
    for framework_id, uses in sorted(used.items()):
        if framework_id in covered:
            continue
        framework = known.by_id(framework_id)
        path, use = uses[0]
        source = SourceFile(path, contents[path])
        whole = source.whole()
        artifacts.append(
            Artifact(
                kind=ComponentKind.AGENT_FRAMEWORK,
                source=source,
                name=framework.name,
                key=f"/frameworks/{framework_id}",
                facts=(
                    Fact("framework", use.to_json(), whole),
                    Fact("status", {"status": framework.status, "note": framework.status_note}, whole),
                    Fact("used_by", sorted({item for item, _ in uses}), whole),
                ),
            )
        )
    return artifacts


__all__ = ["extract_agent_code", "is_candidate"]
