"""The scan inventory as an AI bill of materials in CycloneDX 1.6 JSON (MartianSecurity/martian-notes#419).

CycloneDX has no native type for an agent, a tool, an MCP server or a skill, so the export maps them
and names what it adds in the ``martian:scanner:`` property namespace (docs/how-it-works.md lists
every property):

- a remote MCP server is a **service** with its endpoint; a local one (started by a command) is an
  ``application`` component; plugins, marketplaces, sub-agents and hooks are ``application``
  components; skills, rules files, commands, settings and configuration that is code are ``file``
  components; a remote server's tools, prompts and resources are ``data`` components;
- a package an artifact installs or starts is a ``library`` component with its package URL, carrying
  the version only when it is pinned;
- every artifact keeps its id as its ``bom-ref``; ``dependencies`` say which component uses which: a
  plugin its skills, hooks and servers; a settings file its hooks; a server its launch package and,
  once listed, its tools; the scanned subject every component with no other parent;
- a file component carries the SHA-256 of the file; a tool its definition hash; a plugin or
  marketplace source its repository as a ``vcs`` external reference with its ref and commit.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from martian.scanner import __version__
from martian.scanner.artifacts import ARTIFACT_MODEL_VERSION, Artifact, ComponentKind, PinState, ReferenceKind
from martian.scanner.model import ScanResult

SPEC_VERSION = "1.6"
NAMESPACE = "martian:scanner"

_TYPES = {
    ComponentKind.SKILL: "file",
    ComponentKind.RULES_FILE: "file",
    ComponentKind.COMMAND: "file",
    ComponentKind.SETTINGS: "file",
    ComponentKind.CONFIG_CODE: "file",
    ComponentKind.PLUGIN: "application",
    ComponentKind.MARKETPLACE: "application",
    ComponentKind.SUB_AGENT: "application",
    ComponentKind.HOOK: "application",
    ComponentKind.MCP_SERVER: "application",
    ComponentKind.MCP_TOOL: "data",
    ComponentKind.MCP_PROMPT: "data",
    ComponentKind.MCP_RESOURCE: "data",
    ComponentKind.AGENT_CODE: "file",
    ComponentKind.AGENT_FRAMEWORK: "framework",
    ComponentKind.AGENT: "application",
    ComponentKind.AGENT_TOOL: "library",
    ComponentKind.AGENT_PROMPT: "data",
    ComponentKind.AGENT_COMPONENT: "library",
    ComponentKind.MCP_SERVER_CODE: "application",
}
_REMOTE_TRANSPORTS = frozenset({"http", "sse", "ws"})
_PURL_TYPES = {"npm": "npm", "pypi": "pypi"}


def is_service(artifact: Artifact) -> bool:
    """A remote MCP server: a service the agent calls, not software it runs."""
    if artifact.kind is not ComponentKind.MCP_SERVER:
        return False
    transport = artifact.fact("transport")
    url = artifact.fact("url")
    return (transport is not None and transport.value in _REMOTE_TRANSPORTS) or (transport is None and url is not None)


def to_cyclonedx(
    result: ScanResult,
    *,
    subject: str,
    serial: uuid.UUID | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """The bill of materials for one scan. ``subject`` names what was scanned (a folder or repository)."""
    components: list[dict[str, Any]] = []
    services: list[dict[str, Any]] = []
    depends: dict[str, list[str]] = {}
    packages: dict[str, dict[str, Any]] = {}
    ids = {artifact.id for artifact in result.artifacts}

    for artifact in result.artifacts:
        depends.setdefault(artifact.id, [])
        parent = artifact.parent if artifact.parent in ids else "subject"
        depends.setdefault(parent, []).append(artifact.id)
        if is_service(artifact):
            services.append(_service(artifact))
        else:
            components.append(_component(artifact))
        for reference in artifact.references:
            if reference.kind is not ReferenceKind.PACKAGE or not reference.direct:
                continue
            ref = f"pkg-{reference.id}"
            if ref not in packages:
                packages[ref] = _package(
                    ref,
                    reference.ecosystem,
                    reference.name,
                    reference.version,
                    reference.pin,
                    reference.via,
                    reference.role.value,
                )
            if ref not in depends[artifact.id]:
                depends[artifact.id].append(ref)
    components.extend(packages.values())
    for ref in packages:
        depends.setdefault(ref, [])

    metadata: dict[str, Any] = {
        "timestamp": (timestamp or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tools": {"components": [{"type": "application", "name": "martian-scanner", "version": __version__}]},
        "component": {
            "type": "application",
            "bom-ref": "subject",
            "name": subject,
            "properties": _properties([("digest", result.digest), ("files_read", str(result.coverage.files_read))]),
        },
        "properties": _properties([("artifact_model_version", str(ARTIFACT_MODEL_VERSION))]),
    }
    bom: dict[str, Any] = {
        "bomFormat": "CycloneDX",
        "specVersion": SPEC_VERSION,
        "serialNumber": (serial or uuid.uuid4()).urn,
        "version": 1,
        "metadata": metadata,
        "components": components,
        "dependencies": [{"ref": ref, "dependsOn": sorted(set(items))} for ref, items in sorted(depends.items())],
    }
    if services:
        bom["services"] = services
    if "subject" not in depends:
        bom["dependencies"].append({"ref": "subject", "dependsOn": []})
    return bom


def _common_properties(artifact: Artifact) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = [
        ("kind", artifact.kind.value),
        ("path", artifact.source.path),
        ("scope", artifact.scope.value),
    ]
    if artifact.key is not None:
        items.append(("key", artifact.key))
    if artifact.span is not None:
        items.append(("line", str(artifact.span.start_line)))
    for load in artifact.loaded_by:
        items.append(("loaded_by", load.client))
        if load.without_approval:
            items.append(("loaded_without_approval", load.client))
        if load.legacy:
            items.append(("legacy_path_for", load.client))
    for name in (
        "transport",
        "command",
        "url",
        "event",
        "handler_type",
        "manifest_format",
        "version",
        "permission_mode",
        "language",
        "sha256",
        "tool_list_sha256",
        "listing",
    ):
        fact = artifact.fact(name)
        if fact is not None:
            value = (
                fact.value.get("normalised")
                if name == "permission_mode" and isinstance(fact.value, dict)
                else (fact.value.get("state") if name == "listing" and isinstance(fact.value, dict) else fact.value)
            )
            items.append((name, value if isinstance(value, str) else _text(value)))
    for fact in artifact.facts:
        if fact.name in {
            "auto_approve",
            "trust",
            "wider_than_settings",
            "import_outside_root",
            "import_remote",
            "executes_at_expansion",
            "file_substitution",
            "auth_helper",
        }:
            items.append((fact.name, _text(fact.value)))
    items.extend(_agent_code_properties(artifact))
    for setting in artifact.permissions:
        if setting.effect.value == "widens":
            items.append(("widens", f"{setting.key}={setting.normalised}"))
    source = artifact.fact("source")
    if source is not None and isinstance(source.value, dict):
        items.append(("pin", str(source.value.get("pin"))))
        for key in ("ref", "sha", "sha256"):
            if source.value.get(key):
                items.append((f"source_{key}", str(source.value[key])))
    if artifact.problems:
        items.append(("problems", str(len(artifact.problems))))
    return items


def _agent_code_properties(artifact: Artifact) -> list[tuple[str, str]]:
    """What an agent, a tool or an MCP server built in code can do (MartianSecurity/martian-notes#497)."""
    items: list[tuple[str, str]] = []
    construct = artifact.fact("construct")
    if construct is not None and isinstance(construct.value, str):
        items.append(("construct", construct.value))
    framework = artifact.fact("framework")
    if framework is not None and isinstance(framework.value, dict) and framework.value.get("framework"):
        items.append(("framework", str(framework.value["framework"])))
        if framework.value.get("version"):
            items.append(("framework_version", str(framework.value["version"])))
    effects = artifact.fact("effects")
    if effects is not None and isinstance(effects.value, list):
        items.extend(("effect", str(item["label"])) for item in effects.value)
    approval = artifact.fact("approval")
    if artifact.kind is ComponentKind.AGENT_TOOL and approval is not None and isinstance(approval.value, dict):
        items.append(("approval", str(approval.value.get("state"))))
    reachable = artifact.fact("reachable_tools")
    if reachable is not None and isinstance(reachable.value, list):
        for tool in reachable.value:
            items.append(("reaches", str(tool["name"])))
            if not tool["gated"] and any(
                label in tool["effects"]
                for label in (
                    "outbound",
                    "state_changing",
                    "destructive",
                    "financial",
                    "shell",
                    "code_execution",
                    "file_write",
                )
            ):
                items.append(("acts_without_approval", str(tool["name"])))
    auth = artifact.fact("auth")
    if artifact.kind is ComponentKind.MCP_SERVER_CODE:
        items.append(
            (
                "authentication",
                str(auth.value.get("kind")) if auth is not None and isinstance(auth.value, dict) else "none",
            )
        )
    return items


def _component(artifact: Artifact) -> dict[str, Any]:
    component: dict[str, Any] = {
        "type": _TYPES.get(artifact.kind, "file"),
        "bom-ref": artifact.id,
        "name": artifact.name or artifact.source.path,
    }
    version = artifact.fact("version")
    if version is not None and isinstance(version.value, str):
        component["version"] = version.value
    if artifact.declared_purpose is not None:
        component["description"] = artifact.declared_purpose.value[:1000]
    tool_hash = artifact.fact("sha256")
    if tool_hash is not None:
        component["hashes"] = [{"alg": "SHA-256", "content": str(tool_hash.value)}]
    elif artifact.key is None and artifact.scope.value != "remote":
        component["hashes"] = [{"alg": "SHA-256", "content": artifact.source.sha256}]
    externals = _vcs(artifact)
    if externals:
        component["externalReferences"] = externals
    component["properties"] = _properties(_common_properties(artifact))
    return component


def _service(artifact: Artifact) -> dict[str, Any]:
    url = artifact.fact("url")
    service: dict[str, Any] = {
        "bom-ref": artifact.id,
        "name": artifact.name or artifact.source.path,
        "x-trust-boundary": True,
        "properties": _properties(_common_properties(artifact)),
    }
    if url is not None and isinstance(url.value, str):
        service["endpoints"] = [url.value]
    service["authenticated"] = any(artifact.fact(name) is not None for name in ("headers", "oauth", "token_from_env"))
    return service


def _package(
    ref: str, ecosystem: str | None, name: str | None, version: str | None, pin: PinState | None, via: str, role: str
) -> dict[str, Any]:
    component: dict[str, Any] = {"type": "library", "bom-ref": ref, "name": name or ref}
    purl_type = _PURL_TYPES.get(ecosystem or "")
    pinned = pin is PinState.PINNED and version
    if pinned:
        component["version"] = str(version)
    if purl_type is not None and name:
        purl_name = name.replace("@", "%40") if purl_type == "npm" else name
        component["purl"] = f"pkg:{purl_type}/{purl_name}" + (f"@{version}" if pinned else "")
    component["properties"] = _properties(
        [
            ("kind", "package"),
            ("ecosystem", ecosystem or "unknown"),
            ("pin", pin.value if pin is not None else "unknown"),
            ("version_as_written", version or ""),
            ("via", via),
            ("role", role),
        ]
    )
    return component


def _vcs(artifact: Artifact) -> list[dict[str, Any]]:
    externals = []
    for reference in artifact.references:
        if reference.kind is ReferenceKind.GIT_REPOSITORY and reference.via in {"marketplace_source", "plugin_source"}:
            url = reference.value if "://" in reference.value else f"https://{reference.target}"
            entry: dict[str, Any] = {"type": "vcs", "url": url}
            if reference.version:
                entry["comment"] = f"ref {reference.version}, {reference.pin.value if reference.pin else 'unknown'}"
            externals.append(entry)
    return externals


def _properties(items: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": f"{NAMESPACE}:{name}", "value": value} for name, value in items if value != ""]


def _text(value: Any) -> str:
    import json

    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)


__all__ = ["NAMESPACE", "SPEC_VERSION", "is_service", "to_cyclonedx"]
