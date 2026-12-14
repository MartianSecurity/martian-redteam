"""Pinning: a direct dependency or launch package that does not name one version (MartianSecurity/martian-notes#437).

A parse fact (level 0), so it runs offline with the references stage. It covers packages on PyPI
and npm that a client installs or launches by itself: MCP server entries, hooks, commands a skill
runs before the model sees it, install specs and package lifecycle scripts, and the dependencies a
manifest declares. A dependency that a lockfile in the same folder pins is not reported. An install
command written in prose or a code block is a reference with its pin state, not a finding: a person
or the agent reads it and chooses what to run, and the labelled corpus counts such documentation
as benign. Transitive
dependencies are listed with their pin state on the reference and are not findings: their ranges
are their own packages' choice. Repository refs and image tags that can move are
MartianSecurity/martian-notes#439 and #441.
"""

from __future__ import annotations

import posixpath
from collections.abc import Mapping, Sequence

from martian.scanner.artifacts import PinState, Reference, ReferenceKind, ReferenceRole
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Finding
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.model import LOCKFILE_VIAS, pnpm_manifest_pins

_ECOSYSTEMS = {"pypi", "npm"}
CLIENT_RUN = frozenset(
    {
        "mcp_server",
        "hook",
        "claude_code_inline_bang",
        "claude_code_fenced_bang",
        "opencode_inline_bang",
        "gemini_shell_injection",
        "settings_helper",
        "mcp_auth_helper",
        "plugin_headers_helper",
        "install_spec",
        "package_script",
        "requirements_txt",
        "pyproject_toml",
        "package_json",
    }
)
"""Where a package is installed or started by a client or an installer, not by a reader's choice: MCP
entries and hooks; commands a client runs when it expands a skill or command file (Claude Code ``!``,
OpenCode ``!``, Gemini CLI ``!{}``); helper commands a client runs for credentials or headers (settings
helpers, MCP and plugin header helpers); install specs, lifecycle scripts and manifests."""


def unpinned_findings(references: Sequence[Reference], files: Mapping[str, bytes]) -> tuple[Finding, ...]:
    locked = {
        (posixpath.dirname(reference.span.path), reference.ecosystem, reference.name)
        for reference in references
        if reference.via in LOCKFILE_VIAS and reference.via != "pnpm_lock"
    }
    pnpm_pins = pnpm_manifest_pins(references)
    findings: list[Finding] = []
    seen: set[str] = set()
    for reference in references:
        folder = posixpath.dirname(reference.span.path)
        if (
            reference.kind is not ReferenceKind.PACKAGE
            or reference.ecosystem not in _ECOSYSTEMS
            or not reference.direct
            or reference.via not in CLIENT_RUN
            or reference.pin not in {PinState.UNPINNED, PinState.RANGE}
            or reference.role not in {ReferenceRole.DEPENDENCY, ReferenceRole.EXECUTED_CODE}
            or (folder, reference.ecosystem, reference.name) in locked
            or (reference.via == "package_json" and (folder, reference.name) in pnpm_pins)
            or reference.id in seen
        ):
            continue
        seen.add(reference.id)
        launched = reference.role is ReferenceRole.EXECUTED_CODE
        what = "This launch package" if launched else "This dependency"
        if reference.via == "mcp_server":
            what = "This MCP server's launch package"
        how = (
            f"is pinned only to the range {reference.version}"
            if reference.pin is PinState.RANGE
            else f"names a tag, {reference.version}, not a version"
            if reference.version
            else "names no version"
        )
        runs = "every start runs" if launched else "every install gets"
        message = (
            f"{what}, {reference.ecosystem}:{reference.name}, {how}: {runs} whatever version is newest on the day."
        )
        findings.append(
            rules.reference_finding(
                rules.DEPENDENCY_UNPINNED,
                reference,
                files,
                level=EvidenceLevel.INVENTORY,
                message=message,
            )
        )
    return tuple(findings)
