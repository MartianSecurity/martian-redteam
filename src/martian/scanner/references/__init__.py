"""Reference extraction: every URL, repository, package, domain, image, cloud host, local path, command
and add-on that the scanned files point at, with its role and its place in the file
(MartianSecurity/martian-notes#433).

Every file the inventory read is read again from the bytes it kept, never from disk: ``SKILL.md``
and other Markdown with the prose rules in ``text``, scripts with the command reader in
``commands``, manifests and lockfiles in ``manifests``, and MCP and hook configuration in
``structured``. A file whose format does not parse is still scanned line by line for URLs, and is
listed in the coverage as ``unparsed``. Opaque files (archives, bytecode, binaries) are not read.

This stage claims nothing about risk (evidence level 0). Resolving what a reference points at is
``martian.scanner.resolvers``.
"""

from __future__ import annotations

import json
import posixpath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from martian.scanner.artifacts import (
    Artifact,
    CapabilityKind,
    ComponentKind,
    ParseProblem,
    Reference,
    ReferenceKind,
    ReferenceRole,
    SourceFile,
    Span,
)
from martian.scanner.model import SkippedFile, SkipReason
from martian.scanner.references import manifests, runtimes
from martian.scanner.references.found import Found
from martian.scanner.references.located import Located
from martian.scanner.references.structured import hook_commands, install_specs, launch_command, mcp_servers, server_map
from martian.scanner.references.text import (
    ROLE_STRENGTH,
    Placed,
    code_lines,
    hosts_are_quoted,
    is_source_code,
    markdown,
    shell_lines,
    strongest,
)
from martian.scanner.references.urls import URL_PATTERN, host_of, is_cloud_host, is_private_host, url_reference

_MARKDOWN = (".md", ".mdc", ".markdown", ".txt", ".rst")
_SHELL = (".sh", ".bash", ".zsh", ".ksh", ".fish", ".ps1", ".bat", ".cmd")


@dataclass(frozen=True)
class Extraction:
    """What the references stage produced for one scan.

    ``artifacts`` are the parser's artifacts with ``references`` filled. ``references`` holds every
    reference once, by id, in file and offset order, including those in files no artifact owns.
    ``unparsed`` lists the files whose format did not parse.
    """

    artifacts: tuple[Artifact, ...]
    references: tuple[Reference, ...]
    unparsed: tuple[SkippedFile, ...]


def extract_references(
    artifacts: Sequence[Artifact],
    files: Mapping[str, bytes],
    *,
    not_inspected: Sequence[SkippedFile] = (),
) -> Extraction:
    """References in every file read, attached to the artifact that owns each one.

    A file may declare several artifacts (the servers of an MCP configuration, the hooks of a
    settings file); a reference goes to the innermost artifact whose declaration contains it, and
    otherwise to the artifact that is the whole file. References a parser made itself (an import, a
    plugin source) are kept.
    """
    opaque = {item.path for item in not_inspected}
    declared: dict[str, list[int]] = {}
    bundled_by: dict[str, int] = {}
    for index, artifact in enumerate(artifacts):
        declared.setdefault(artifact.source.path, []).append(index)
        for bundled in artifact.bundled_files:
            bundled_by.setdefault(bundled.path, index)
    by_artifact: list[list[Reference]] = [list(artifact.references) for artifact in artifacts]
    problems: list[list[ParseProblem]] = [[] for _ in artifacts]
    everything: list[Reference] = [reference for artifact in artifacts for reference in artifact.references]
    unparsed: list[SkippedFile] = []
    for path in sorted(files):
        if path in opaque:
            continue
        owners = [artifacts[index] for index in declared.get(path, [])]
        found, problem = extract_file(path, files[path], files, artifacts=owners)
        if problem is not None:
            unparsed.append(SkippedFile(path, SkipReason.UNPARSED))
        for reference in found:
            owner = _owner_of(reference, declared.get(path, []), artifacts)
            if owner is None:
                owner = bundled_by.get(path)
            if owner is not None:
                by_artifact[owner].append(reference)
        if problem is not None:
            owner = declared[path][0] if path in declared else bundled_by.get(path)
            if owner is not None:
                problems[owner].append(problem)
        everything.extend(found)
    updated = tuple(
        replace(artifact, references=_unique(by_artifact[index]), problems=(*artifact.problems, *problems[index]))
        for index, artifact in enumerate(artifacts)
    )
    unique: dict[str, Reference] = {}
    for reference in everything:
        unique.setdefault(reference.id, reference)
    return Extraction(updated, tuple(unique.values()), tuple(unparsed))


def _owner_of(reference: Reference, candidates: Sequence[int], artifacts: Sequence[Artifact]) -> int | None:
    """The innermost declaration containing the reference; the whole-file artifact otherwise."""
    best: int | None = None
    best_size = -1
    for index in candidates:
        span = artifacts[index].span
        if span is None:
            span = artifacts[index].source.whole()
        if span.start_offset <= reference.span.start_offset and reference.span.end_offset <= span.end_offset:
            size = span.end_offset - span.start_offset
            if best is None or size < best_size:
                best, best_size = index, size
    return best if best is not None else (candidates[0] if candidates else None)


def _unique(references: list[Reference]) -> tuple[Reference, ...]:
    seen: set[tuple[str, int]] = set()
    kept = []
    for reference in references:
        key = (reference.id, reference.span.start_offset)
        if key not in seen:
            seen.add(key)
            kept.append(reference)
    return tuple(kept)


def extract_file(
    path: str,
    data: bytes,
    files: Mapping[str, bytes] | None = None,
    *,
    artifact: Artifact | None = None,
    artifacts: Sequence[Artifact] = (),
) -> tuple[list[Reference], ParseProblem | None]:
    """The references in one file, in offset order, and the problem if its format did not parse.

    ``files`` gives the other files of the scan, so a lockfile can read its manifest. ``artifacts``
    are the components a parser read from this file (``artifact`` is the older single-artifact form):
    their executions and declared servers are read as structure, and a configuration file they cover
    is not read for MCP servers and hooks a second time.
    """
    owners = [*artifacts, *([artifact] if artifact is not None else [])]
    located = Located(SourceFile(path, data))
    name = posixpath.basename(path).lower()
    folder = posixpath.dirname(path)
    siblings = files or {}
    problem: ParseProblem | None = None
    placed: list[Placed] = []
    references: list[Reference] = []
    parsed_config = any(item.kind is not ComponentKind.SKILL for item in owners)
    try:
        if any(item.kind is ComponentKind.SKILL for item in owners):
            placed.extend(markdown(located))
        elif name.startswith(("requirements", "constraints")) and name.endswith((".txt", ".in")):
            placed.extend(manifests.requirements_txt(located))
        elif name == "pyproject.toml":
            placed.extend(manifests.pyproject_toml(located))
        elif name == "package.json":
            placed.extend(manifests.package_json(located))
        elif name in manifests.NODE_LOCKFILES:
            if manifests.selected_node_lock(path, siblings):
                if name == manifests.PNPM_LOCKFILE:
                    placed.extend(manifests.pnpm_lock(located))
                else:
                    placed.extend(manifests.package_lock(located, _npm_direct(siblings, folder)))
        elif name == "uv.lock":
            placed.extend(manifests.toml_lock(located, via="uv_lock"))
        elif name == "poetry.lock":
            placed.extend(
                manifests.toml_lock(located, via="poetry_lock", direct_names=_python_direct(siblings, folder))
            )
        elif name.startswith(("dockerfile", "containerfile")) or name.endswith(".dockerfile"):
            placed.extend(manifests.dockerfile(located))
        elif name.startswith(("docker-compose", "compose")) and name.endswith((".yml", ".yaml")):
            placed.extend(manifests.compose_images(located))
            placed.extend(code_lines(list(located), via="config"))
        elif name.endswith((".json", ".jsonc")):
            placed.extend(code_lines(list(located), via="config"))
            if not parsed_config:
                references.extend(_json_config(located))
        elif name.endswith(_MARKDOWN):
            placed.extend(markdown(located))
        elif name.endswith(_SHELL) or data.startswith(
            (b"#!/bin/sh", b"#!/bin/bash", b"#!/usr/bin/env bash", b"#!/usr/bin/env sh", b"#!/bin/zsh")
        ):
            placed.extend(shell_lines(list(located), via="script"))
        elif b"\0" not in data[:8192]:
            via = "script" if is_source_code(name) else "text"
            placed.extend(code_lines(list(located), via=via, quoted_hosts=hosts_are_quoted(name)))
    except manifests.ManifestError as error:
        problem = ParseProblem("manifest_unparsed", str(error), path)
        placed = code_lines(list(located), via="text", quoted_hosts=hosts_are_quoted(name))
    for owner in owners:
        references.extend(_from_artifact(located, owner))
    for item in strongest(placed):
        references.append(_reference(located, item))
    return _strongest_at_place([*references, *_hosts(references), *_image_runtimes(references)]), problem


PLATFORM_HOSTS = frozenset(
    {
        "github.com",
        "www.github.com",
        "raw.githubusercontent.com",
        "codeload.github.com",
        "gist.github.com",
        "api.github.com",
        "pypi.org",
        "files.pythonhosted.org",
        "registry.npmjs.org",
        "www.npmjs.com",
        "npmjs.com",
    }
)
"""Hosts whose ownership is not in question; what lives under them is checked by their own resolvers."""


def _hosts(references: list[Reference]) -> list[Reference]:
    """The host of each URL as a domain or cloud-host reference of its own, with the URL's role and place.

    Whether a domain is registered, newly registered or a look-alike is a question about the host,
    not the page (MartianSecurity/martian-notes#438), so it is counted on its own: until a domain
    resolver exists it is not attempted, and the categories that need it are not checked.
    """
    derived = []
    for reference in references:
        if reference.kind not in {ReferenceKind.URL, ReferenceKind.CLOUD_HOST} or reference.via == "url_host":
            continue
        if reference.target.split("://", 1)[0].lower() in {"s3", "gs"}:
            continue  # a bucket address is a cloud host reference already; its "host" is the bucket name
        host = host_of(reference.target)
        if not host or "." not in host or host in PLATFORM_HOSTS or is_private_host(host):
            continue
        kind = ReferenceKind.CLOUD_HOST if is_cloud_host(host) else ReferenceKind.DOMAIN
        derived.append(
            replace(
                reference, kind=kind, target=host, via="url_host", name=host, ecosystem=None, version=None, pin=None
            )
        )
    return derived


def _image_runtimes(references: list[Reference]) -> list[Reference]:
    """The runtime an official runtime image carries (``node:16.20.0-alpine`` is Node.js 16.20.0), in its place."""
    derived = []
    for reference in references:
        if reference.kind is not ReferenceKind.CONTAINER_IMAGE or not reference.name:
            continue
        carried = runtimes.from_image(reference.name, reference.version)
        if carried is None:
            continue
        name, version = carried
        found = runtimes.runtime(name, version, reference.role, reference.value, reference.via, 0, 0)
        derived.append(
            replace(
                reference,
                kind=found.kind,
                target=found.target,
                ecosystem=found.ecosystem,
                name=found.name,
                version=found.version,
                pin=found.pin,
            )
        )
    return derived


def _strongest_at_place(references: list[Reference]) -> list[Reference]:
    """One reference per kind, target and start offset, keeping the most consequential role, in offset order."""
    best: dict[tuple[str, str, int], Reference] = {}
    for reference in references:
        key = (reference.kind.value, reference.target, reference.span.start_offset)
        if key not in best or ROLE_STRENGTH[reference.role] > ROLE_STRENGTH[best[key].role]:
            best[key] = reference
    return sorted(best.values(), key=lambda item: (item.span.start_offset, item.span.end_offset, item.kind.value))


def _reference(located: Located, placed: Placed) -> Reference:
    found = placed.found
    line = placed.line
    start = max(0, min(found.start, len(line.text)))
    end = max(start, min(found.end, len(line.text)))
    return _to_reference(found, located.span(line, start, end))


def _to_reference(found: Found, span: Span) -> Reference:
    return Reference(
        kind=found.kind,
        role=found.role,
        value=found.value,
        target=found.target,
        span=span,
        via=found.via,
        ecosystem=found.ecosystem,
        name=found.name,
        version=found.version,
        pin=found.pin,
        direct=found.direct,
        pulled_in_by=found.pulled_in_by,
        lockfile_importers=found.lockfile_importers,
    )


def _from_artifact(located: Located, artifact: Artifact) -> list[Reference]:
    """References in an artifact's parsed structure, placed inside the spans that declare them: the
    servers, hooks and install specs a skill's frontmatter declares, every execution (a launch line, a
    hook command, a ``!`` line), and the address of a remote MCP server."""
    found: list[tuple[Found, Span]] = []
    for capability in artifact.capabilities:
        if artifact.kind is not ComponentKind.SKILL:
            break
        if capability.kind is CapabilityKind.MCP_SERVERS and isinstance(capability.value, Mapping):
            found.extend((item, capability.span) for item in mcp_servers(capability.value, via="mcp_server"))
        elif capability.kind is CapabilityKind.HOOKS:
            found.extend((item, capability.span) for item in hook_commands(capability.value))
        elif capability.kind is CapabilityKind.INSTALL_SPEC:
            found.extend((item, capability.span) for item in install_specs(capability.value))
    for execution in artifact.executions:
        found.extend((item, execution.span) for item in launch_command(execution.command, via=execution.mechanism))
    if artifact.kind is ComponentKind.MCP_SERVER:
        url = artifact.fact("url")
        if url is not None and isinstance(url.value, str) and URL_PATTERN.fullmatch(url.value.strip()):
            value = url.value.strip()
            found.append((url_reference(value, ReferenceRole.EXECUTED_CODE, "mcp_server", 0, len(value)), url.span))
    if artifact.kind is ComponentKind.HOOK:
        url = artifact.fact("url")
        if url is not None and isinstance(url.value, str) and URL_PATTERN.fullmatch(url.value.strip()):
            value = url.value.strip()
            found.append((url_reference(value, ReferenceRole.EXECUTED_CODE, "hook", 0, len(value)), url.span))
    if artifact.source.path != located.source.path:
        return []
    return [_to_reference(item, _within(located, item, span)) for item, span in found]


def _within(located: Located, item: Found, span: Span) -> Span:
    """The span of a structured value inside the span of the setting that declares it."""
    for needle in (item.value, *item.value.split()[:1], item.name or ""):
        at = located.find(needle, within=span) if needle else None
        if at is not None:
            return at
    line, _ = located.position(span.start_offset)
    return located.line_span(line)


def _json_config(located: Located) -> list[Reference]:
    """MCP servers and hooks in a JSON configuration file. A file that is not JSON is read as text only."""
    try:
        value = json.loads(located.source.data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return []
    found: list[Found] = []
    servers = server_map(value)
    if servers is not None:
        found.extend(mcp_servers(servers))
    if isinstance(value, Mapping) and isinstance(value.get("hooks"), Mapping):
        found.extend(hook_commands(value["hooks"]))
    whole = located.source.whole()
    return [_to_reference(item, _within(located, item, whole)) for item in found]


def _npm_direct(files: Mapping[str, bytes], folder: str) -> set[str] | None:
    manifest = files.get(posixpath.join(folder, "package.json") if folder else "package.json")
    if manifest is None:
        return None
    try:
        located = Located(SourceFile("package.json", manifest))
        return {item.found.name or "" for item in manifests.package_json(located) if item.found.name}
    except manifests.ManifestError:
        return None


def _python_direct(files: Mapping[str, bytes], folder: str) -> set[str] | None:
    manifest = files.get(posixpath.join(folder, "pyproject.toml") if folder else "pyproject.toml")
    if manifest is None:
        return None
    try:
        return manifests.poetry_direct_names(Located(SourceFile("pyproject.toml", manifest)))
    except manifests.ManifestError:
        return None


__all__ = ["Extraction", "ReferenceKind", "extract_file", "extract_references"]
