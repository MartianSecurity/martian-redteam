"""Inventory, parse, extract references and apply the Scanner checks.

The default path reads local files. Reference resolution, listing, fetching and model analysis
require explicit inputs. See docs/scanner.md for coverage and gate semantics.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from martian.scanner.artifacts import Artifact, ComponentKind, Fact, Reference, Scope, SourceFile
from martian.scanner.capabilities import extract_capabilities
from martian.scanner.findings.coverage import (
    AnalysisCoverage,
    AnalysisReason,
    AnalysisState,
    CoverageStatement,
    FetchCoverage,
)
from martian.scanner.findings.levels import Stage
from martian.scanner.findings.model import Finding
from martian.scanner.findings.report import ReferenceResult, RulePackRun, ScanReport
from martian.scanner.findings.severity import raise_unapproved, unapproved_files
from martian.scanner.model import (
    Coverage,
    FileKind,
    InventoryEntry,
    ScanResult,
    SkippedFile,
    SkipReason,
)
from martian.scanner.parsers import parse_files
from martian.scanner.parsers.common import configuration_diagnostics
from martian.scanner.parsers.skill import manifest_findings
from martian.scanner.references import extract_references
from martian.scanner.resolvers import (
    PriorState,
    Resolution,
    ResolveContext,
    Session,
    resolve_references,
)
from martian.scanner.resolvers.allowed import AllowedSources
from martian.scanner.resolvers.credibility import Credibility, CredibilityPolicy
from martian.scanner.resolvers.offline import offline_findings
from martian.scanner.secrets import Redactor, find_secrets

if TYPE_CHECKING:
    from martian.scanner.assess.client import Analyst
    from martian.scanner.assess.stage import AssessSettings
    from martian.scanner.bundle.nested import NestedLimits
    from martian.scanner.fetch.http import Fetcher
    from martian.scanner.rules import RuleSet
    from martian.scanner.rules.model import Maturity

MAX_FILE_BYTES = 10 * 1024 * 1024
"""A file larger than this is skipped and reported, not truncated: a partial read is not a clean read."""

_SCRIPT_SUFFIXES = {".py", ".sh", ".bash", ".zsh", ".js", ".mjs", ".cjs", ".ts", ".ps1", ".rb", ".pl"}
_CONFIG_SUFFIXES = {".json", ".jsonc", ".yaml", ".yml", ".toml"}
_INSTRUCTION_SUFFIXES = {".md", ".mdc", ".markdown", ".txt"}
_MCP_CONFIG_NAMES = {"mcp.json", ".mcp.json", "mcp_config.json"}


def classify(relative_path: str) -> FileKind:
    """The kind of a file from its name. Content is not consulted."""
    name = relative_path.rsplit("/", 1)[-1]
    lower = name.lower()
    if name == "SKILL.md":
        return FileKind.SKILL_MANIFEST
    if lower in _MCP_CONFIG_NAMES:
        return FileKind.MCP_CONFIG
    suffix = os.path.splitext(lower)[1]
    if suffix in _SCRIPT_SUFFIXES:
        return FileKind.SCRIPT
    if suffix in _CONFIG_SUFFIXES:
        return FileKind.CONFIG
    if suffix in _INSTRUCTION_SUFFIXES:
        return FileKind.INSTRUCTIONS
    return FileKind.OTHER


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def content_digest(entries: tuple[InventoryEntry, ...]) -> str:
    """A digest over every file read: its relative path and its hash, in path order.

    Renaming, adding, removing or editing a file changes it; the order files were walked in does not.
    """
    hasher = hashlib.sha256()
    for entry in sorted(entries, key=lambda item: item.path):
        hasher.update(entry.path.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(entry.sha256.encode("ascii"))
        hasher.update(b"\n")
    return f"sha256:{hasher.hexdigest()}"


@dataclass(frozen=True)
class Walked:
    """The inventory of a folder, with what the parse stage needs from it."""

    result: ScanResult
    """The digest, entries and coverage; no artifacts yet."""
    manifests: Mapping[str, bytes]
    """The bytes of every ``SKILL.md`` read, by path."""
    link_targets: Mapping[str, str]
    """The target of every skipped symbolic link, read without following it."""
    contents: Mapping[str, bytes] = field(default_factory=dict)
    """The bytes of every file read, by path. Later stages read these bytes, never the disk again, so
    they see exactly what was hashed."""


def run_inventory(root: Path, *, max_file_bytes: int = MAX_FILE_BYTES) -> ScanResult:
    """Inventory every file under ``root`` without following symbolic links, and parse what was read.

    The capabilities of each artifact are extracted with its references. The secret values in the
    files read are kept on the result, so its JSON form redacts them.
    """
    result, files = read_inventory(root, max_file_bytes=max_file_bytes)
    secrets = find_secrets(files.items(), result.artifacts)
    extraction = extract_references(result.artifacts, files, not_inspected=result.coverage.not_inspected)
    return replace(
        result,
        capabilities=extract_capabilities(extraction.artifacts, files),
        redactions=tuple(secret.value for secret in secrets),
    )


def parse(walked: Walked) -> tuple[Artifact, ...]:
    """The parse stage: one artifact per add-on component the inventory read."""
    return parsed(walked).artifacts


def parsed(walked: Walked) -> ScanResult:
    """The inventory with its artifacts and its agent files."""
    result = walked.result
    artifacts, agent_files = parse_files(walked.contents, result.entries, result.coverage.skipped, walked.link_targets)
    return replace(result, artifacts=artifacts, agent_files=agent_files)


def read_inventory(root: Path, *, max_file_bytes: int = MAX_FILE_BYTES) -> tuple[ScanResult, dict[str, bytes]]:
    """The inventory with its artifacts, and the bytes of every file it read, by relative path."""
    walked = walk(root, max_file_bytes=max_file_bytes)
    return parsed(walked), dict(walked.contents)


def walk(root: Path, *, max_file_bytes: int = MAX_FILE_BYTES) -> Walked:
    """The inventory stage: hash and classify every file under ``root`` without following symbolic links,
    keeping the bytes of every file read for the stages after it."""
    if root.is_symlink():
        raise NotADirectoryError("the scan root must not be a symlink")
    root = root.resolve(strict=True)
    single = root.is_file()
    if not single and not root.is_dir():
        raise NotADirectoryError(str(root))

    entries: list[InventoryEntry] = []
    skipped: list[SkippedFile] = []
    not_inspected: list[SkippedFile] = []
    link_targets: dict[str, str] = {}
    manifests: dict[str, bytes] = {}
    contents: dict[str, bytes] = {}
    bytes_read = 0

    def unreadable(error: OSError) -> None:
        if not error.filename or Path(error.filename) == root:
            raise error
        skipped.append(SkippedFile(_relative(root, Path(error.filename)), SkipReason.UNREADABLE))

    if single:
        filename = root.name
        root = root.parent
        directories = iter([(str(root), list[str](), [filename])])
    else:
        directories = os.walk(root, followlinks=False, onerror=unreadable)
    for directory, dirnames, filenames in directories:
        dirnames.sort()
        base = Path(directory)
        for dirname in list(dirnames):
            if (base / dirname).is_symlink():
                dirnames.remove(dirname)
                skipped.append(SkippedFile(_relative(root, base / dirname), SkipReason.SYMLINK))
                _record_link(base / dirname, _relative(root, base / dirname), link_targets)
        for filename in sorted(filenames):
            path = base / filename
            relative = _relative(root, path)
            if _LONE_SURROGATE.search(relative):
                # A name that is not UTF-8 (a tar member, an npm package file) cannot be posted or hashed into the
                # digest the backend recomputes: the file is not read, and the coverage names it with U+FFFD.
                skipped.append(SkippedFile(_LONE_SURROGATE.sub("\ufffd", relative), SkipReason.UNSAFE_NAME))
                continue
            try:
                info = path.lstat()
            except OSError:
                skipped.append(SkippedFile(relative, SkipReason.UNREADABLE))
                continue
            if stat.S_ISLNK(info.st_mode):
                skipped.append(SkippedFile(relative, SkipReason.SYMLINK))
                _record_link(path, relative, link_targets)
                continue
            if not stat.S_ISREG(info.st_mode):
                skipped.append(SkippedFile(relative, SkipReason.NOT_REGULAR))
                continue
            if info.st_size > max_file_bytes:
                skipped.append(SkippedFile(relative, SkipReason.TOO_LARGE))
                continue
            try:
                data = path.read_bytes()
            except OSError:
                skipped.append(SkippedFile(relative, SkipReason.UNREADABLE))
                continue
            bytes_read += len(data)
            opaque = opaque_reason(relative, data)
            if opaque is not None:
                not_inspected.append(SkippedFile(relative, opaque))
            kind = classify(relative)
            contents[relative] = data
            if kind is FileKind.SKILL_MANIFEST:
                manifests[relative] = data
            entries.append(
                InventoryEntry(
                    path=relative,
                    size=len(data),
                    sha256=hashlib.sha256(data).hexdigest(),
                    kind=kind,
                )
            )

    ordered = tuple(sorted(entries, key=lambda item: item.path))
    result = ScanResult(
        digest=content_digest(ordered),
        entries=ordered,
        coverage=Coverage(
            files_read=len(ordered),
            bytes_read=bytes_read,
            skipped=tuple(sorted(skipped, key=lambda item: item.path)),
            not_inspected=tuple(sorted(not_inspected, key=lambda item: item.path)),
        ),
    )
    return Walked(result=result, manifests=manifests, link_targets=link_targets, contents=contents)


@dataclass(frozen=True)
class Scan:
    """A scan through the references and rules stages, and the resolve stage when it ran.

    ``result`` is the inventory with each artifact's ``references`` filled; ``report`` is what the
    worker posts.
    """

    result: ScanResult
    report: ScanReport


def run_scan(
    root: Path,
    *,
    session: Session | None = None,
    prior: Mapping[str, PriorState] | None = None,
    max_file_bytes: int = MAX_FILE_BYTES,
    rules: RuleSet | None = None,
    min_maturity: Maturity | None = None,
    nested: NestedLimits | None = None,
    client_versions: Mapping[str, str] | None = None,
    credibility_policy: CredibilityPolicy | None = None,
    allowed: AllowedSources | None = None,
    servers: Session | None = None,
    agent_in_ci: bool = False,
    fetcher: Fetcher | None = None,
    analyst: Analyst | None = None,
    assess: AssessSettings | None = None,
    analysis_not_run: AnalysisReason | None = None,
    scratch: Path | None = None,
) -> Scan:
    """Inventory, parse, extract references, with a resolver ``session`` resolve them, and run the rules.

    Without a session the scan is offline: nothing outside is asked, every external reference is
    not attempted, the resolve stage is not in the coverage, and the categories that need it are
    not checked. ``prior`` is what earlier scans stored about each reference target. The rules
    stage (``martian.scanner.pipeline.scan``) runs the shipped packs, or ``rules``, at or above
    ``min_maturity`` (warn by default), with ``nested`` as the caps for archives inside the scan.
    ``client_versions`` names the client versions that load the add-on, where the caller knows them
    (``{"claude-code": "2.1.150"}``); pin findings that depend on the client use it.
    ``credibility_policy`` is the organisation's credibility thresholds; the defaults otherwise.
    ``allowed`` is its allowed domains and registries (``martian.scanner.resolvers.allowed``).
    With a ``servers`` session, every remote MCP server the configuration names is asked for its
    tools, prompts and resources (``martian.scanner.servers``); without one nothing is asked.
    ``agent_in_ci`` marks the repository as one a coding agent runs in headless, in CI. Every secret
    value the scan finds is redacted from the report and from the result's JSON form.

    With a ``fetcher`` as well as a ``session``, the fetch stage fetches what the add-on tells the agent
    to follow or run, to the fetcher's depth (``martian.scanner.fetch``), in a folder under ``scratch``.
    The assess stage always checks for text addressed to a reviewer; with an ``analyst`` it also asks
    the model passes (``martian.scanner.assess``). Without one, the coverage says model analysis did not
    run, with ``analysis_not_run`` as the reason (``not_requested`` by default).
    """
    # Imported here: the rules, the fetcher and the nested-archive opener import this module.
    from martian.scanner.assess.rules import OWN_TEXT_MATURITY
    from martian.scanner.assess.stage import AssessSettings, assess_stage
    from martian.scanner.fetch.stage import fetch_stage
    from martian.scanner.pipeline.scan import rules_stage
    from martian.scanner.rules.model import Maturity

    result, files = read_inventory(root, max_file_bytes=max_file_bytes)
    referenced = references_stage(result, files, client_versions=client_versions)
    if servers is not None:
        referenced = replace(referenced, artifacts=list_remote_servers(referenced.artifacts, servers))
    resolved = resolve_references(
        referenced.references,
        session=session,
        context=ResolveContext(
            files=files,
            prior=prior or {},
            client_versions=dict(client_versions or {}),
            allowed=allowed or AllowedSources(),
        ),
        credibility_policy=credibility_policy,
    )
    result = referenced.applied(result)
    ruled = rules_stage(result, files, rules=rules, min_maturity=min_maturity, nested=nested, agent_in_ci=agent_in_ci)
    stages = {Stage.INVENTORY, Stage.PARSE, Stage.REFERENCES, Stage.RULES}
    findings: list[Finding] = [*referenced.findings, *resolved.findings, *ruled.findings]
    references, resolutions, hops = resolved.references, resolved.resolutions, resolved.hops_followed
    fetched = None
    if session is not None:
        stages.add(Stage.RESOLVE)
        if fetcher is not None:
            with tempfile.TemporaryDirectory(prefix="fetch-", dir=scratch) as folder:
                fetched = fetch_stage(
                    references,
                    resolutions,
                    fetcher=fetcher,
                    session=session,
                    scratch=Path(folder),
                    files=files,
                    prior=prior,
                    allowed=allowed,
                )
            stages.add(Stage.FETCH)
            findings.extend(fetched.findings)
            references, resolutions = fetched.references, fetched.resolutions
            hops = max(hops, fetched.hops_followed)
    if assess is None:
        # Own-text and agent-prompt analysis run at warn maturity, like a hunt rule.
        assess = AssessSettings(own_text=(min_maturity or Maturity.WARN).rank <= OWN_TEXT_MATURITY.rank)
    assessed = assess_stage(
        result, files, references, fetched, analyst, settings=assess, not_run_reason=analysis_not_run
    )
    findings.extend(assessed.findings)
    if assessed.coverage.state is not AnalysisState.NOT_RUN:
        stages.add(Stage.ASSESS)
    return assemble(
        replace(result, coverage=ruled.coverage),
        stages,
        findings,
        references,
        resolutions,
        files,
        hops_followed=hops,
        fetch=fetched.coverage if fetched is not None else None,
        analysis=assessed.coverage,
        credibility=resolved.credibility,
        allowed=allowed,
        rule_packs=ruled.rule_packs,
    )


@dataclass(frozen=True)
class Referenced:
    """What the references stage produced: the artifacts with their references, and its findings."""

    artifacts: tuple[Artifact, ...]
    """The parse stage's artifacts with ``references`` filled."""
    references: tuple[Reference, ...]
    """Every reference once, by id."""
    unparsed: tuple[SkippedFile, ...]
    """Files whose format did not parse; they join ``not_inspected``."""
    findings: tuple[Finding, ...]
    """The manifest findings of each artifact, and the reference findings that need no request."""

    def applied(self, result: ScanResult) -> ScanResult:
        """``result`` with these artifacts, and the unparsed files in its coverage's ``not_inspected``."""
        not_inspected = tuple(sorted((*result.coverage.not_inspected, *self.unparsed), key=lambda item: item.path))
        return replace(result, artifacts=self.artifacts, coverage=replace(result.coverage, not_inspected=not_inspected))


def references_stage(
    result: ScanResult, files: Mapping[str, bytes], *, client_versions: Mapping[str, str] | None = None
) -> Referenced:
    """The references stage: every reference in the files read, with its role, and the findings it gives.

    Its findings are the manifest findings and the reference findings that need no request
    (``martian.scanner.resolvers.offline``); ``client_versions`` are the client versions known to load
    the add-on, for the pin findings that depend on them.
    """
    extraction = extract_references(result.artifacts, files, not_inspected=result.coverage.not_inspected)
    findings = [finding for artifact in extraction.artifacts for finding in manifest_findings(artifact)]
    findings.extend(offline_findings(extraction.references, files, client_versions=client_versions))
    return Referenced(extraction.artifacts, extraction.references, extraction.unparsed, tuple(findings))


def assemble(
    result: ScanResult,
    stages: set[Stage] | frozenset[Stage],
    findings: Sequence[Finding],
    references: Sequence[Reference],
    resolutions: Mapping[str, Resolution],
    files: Mapping[str, bytes],
    *,
    hops_followed: int = 0,
    fetch: FetchCoverage | None = None,
    analysis: AnalysisCoverage | None = None,
    credibility: Credibility | None = None,
    allowed: AllowedSources | None = None,
    observation: Mapping[str, Any] | None = None,
    rule_packs: tuple[RulePackRun, ...] = (),
) -> Scan:
    """The scan from the stages that ran: ``result`` holds the final file coverage, ``stages`` what ran.

    The coverage statement's reference counts are the references' counts by state; ``model_passes`` is
    the number of analysis passes that ran. ``files`` are the
    bytes the inventory read: each artifact's capabilities are extracted from them, and every secret
    value in them is found here, whatever stages completed, and redacted from the report and from
    the result's JSON form (``martian.scanner.secrets``). ``credibility`` is
    the resolve stage's rating of each reference and of the subject, when it ran. ``allowed`` is the
    organisation's allowed domains and registries: each reference under one names it. ``rule_packs`` are
    the packs the rules stage ran, when it completed.
    """
    analysis = analysis or AnalysisCoverage()
    # A finding in a file a client loads without asking is raised one step (the severity policy, #405).
    unapproved = unapproved_files(result.agent_files)
    raised = (raise_unapproved(finding, unapproved) for finding in findings)
    ordered = sorted(raised, key=lambda item: (item.path, item.line_start or 0, item.rule_id, item.fingerprint))
    records = reference_results(references, resolutions, credibility, allowed)
    states = [record.state for record in records]
    ambiguous = {
        SkippedFile(artifact.source.path, SkipReason.UNPARSED)
        for artifact in result.artifacts
        if configuration_diagnostics(artifact)
    }
    if ambiguous:
        not_inspected = sorted(
            ambiguous | set(result.coverage.not_inspected), key=lambda item: (item.path, item.reason.value)
        )
        result = replace(result, coverage=replace(result.coverage, not_inspected=tuple(not_inspected)))
    coverage = CoverageStatement(
        files=result.coverage,
        stages_run=frozenset(stages),
        references_resolved=states.count("resolved") + states.count("does_not_exist"),
        references_unresolved=states.count("unresolved"),
        references_not_attempted=states.count("not_attempted"),
        hops_followed=hops_followed,
        model_passes=analysis.passes_run,
        fetch=fetch,
        analysis=analysis,
    )
    redactor = Redactor(secret.value for secret in find_secrets(files.items(), result.artifacts))
    result = replace(
        result,
        capabilities=extract_capabilities(result.artifacts, files),
        redactions=redactor.values,
    )
    subject = credibility.subject_json() if credibility is not None else None
    if observation is not None and redactor:
        observation = redactor.json(dict(observation))
    report = ScanReport.build(
        result.digest,
        coverage,
        tuple(ordered),
        references=records,
        credibility=subject,
        observation=observation,
        rule_packs=rule_packs,
    )
    return Scan(result, redact_report(report, redactor))


def redact_report(report: ScanReport, redactor: Redactor) -> ScanReport:
    """``report`` with every secret value removed from its findings and references."""
    # Imported here: the rules stage imports this module.
    from martian.scanner.pipeline.scan import redact_finding

    if not redactor:
        return report
    findings = tuple(redact_finding(finding, redactor) for finding in report.findings)
    references = tuple(
        replace(
            redactor.dataclass(record, "value", "target", "name", "version", "detail"),
            facts={
                key: redactor.text(value) if isinstance(value, str) else value for key, value in record.facts.items()
            },
            receipts=tuple(
                redactor.dataclass(item, "summary", "query", "source", "answer") for item in record.receipts
            ),
        )
        for record in report.references
    )
    return replace(report, findings=findings, references=references)


def list_remote_servers(artifacts: Sequence[Artifact], session: Session) -> tuple[Artifact, ...]:
    """Each remote MCP server with the fact ``listing``, followed by its tools, prompts and resources.

    Each address is asked once. A server that is not listed (refused, not MCP, behind a sign-in) has
    the state and the reason in its ``listing`` fact and no children: it is reported, not treated as
    having no tools.
    """
    from martian.scanner.bom import is_service
    from martian.scanner.parsers.tool_list import parse_tool_list
    from martian.scanner.servers import list_server

    listings: dict[str, Any] = {}
    listed: list[Artifact] = []
    for artifact in artifacts:
        url = artifact.fact("url")
        if not is_service(artifact) or artifact.scope is Scope.REMOTE or url is None or not isinstance(url.value, str):
            listed.append(artifact)
            continue
        address = url.value.strip()
        if not address.lower().startswith(("https://", "http://")):
            listed.append(artifact)
            continue
        if address not in listings:
            listings[address] = list_server(address, session)
        listing = listings[address]
        children: tuple[Artifact, ...] = ()
        if listing.capture is not None:
            children = parse_tool_list(
                SourceFile(f"mcp-listing:{address}", listing.capture_bytes()),
                server_name=artifact.name,
                parent=artifact.id,
            )
        tools = sum(1 for item in children if item.kind is ComponentKind.MCP_TOOL)
        value = {
            "state": listing.state.value,
            "detail": listing.detail,
            "handshake": listing.handshake,
            "protocol_version": listing.protocol_version,
            "tools": tools,
            "receipts": [receipt.to_json() for receipt in listing.receipts],
        }
        listed.append(replace(artifact, facts=(*artifact.facts, Fact("listing", value, url.span))))
        listed.extend(children)
    return tuple(listed)


def reference_results(
    references: Sequence[Reference],
    resolutions: Mapping[str, Resolution],
    credibility: Credibility | None = None,
    allowed: AllowedSources | None = None,
) -> tuple[ReferenceResult, ...]:
    """One report entry per reference id, with its resolution when it is external, and the allowed entry
    it points under."""
    records: dict[str, ReferenceResult] = {}
    for reference in references:
        if reference.id in records:
            continue
        resolution = resolutions.get(reference.id)
        records[reference.id] = ReferenceResult(
            id=reference.id,
            kind=reference.kind.value,
            role=reference.role.value,
            value=reference.value,
            target=reference.target,
            via=reference.via,
            path=reference.span.path,
            line_start=reference.span.start_line,
            line_end=reference.span.end_line,
            ecosystem=reference.ecosystem,
            name=reference.name,
            version=reference.version,
            pin=reference.pin.value if reference.pin is not None else None,
            direct=reference.direct,
            pulled_in_by=reference.pulled_in_by,
            state=resolution.state.value if resolution is not None else None,
            resolver=resolution.resolver if resolution is not None else None,
            reason=resolution.reason.value if resolution is not None and resolution.reason is not None else None,
            detail=resolution.detail if resolution is not None else None,
            checked_at=resolution.checked_at if resolution is not None else None,
            next_check_at=resolution.next_check_at if resolution is not None else None,
            facts=dict(resolution.facts) if resolution is not None else {},
            receipts=resolution.receipts if resolution is not None else (),
            credibility=_rated(credibility, reference.id),
            allowed=allowed.match(reference) if allowed else None,
        )
    return tuple(records.values())


def _rated(credibility: Credibility | None, reference_id: str) -> Mapping[str, Any] | None:
    if credibility is None or reference_id not in credibility.by_reference:
        return None
    return credibility.by_reference[reference_id].to_json()


_ARCHIVE_MAGIC = (
    b"PK\x03\x04",  # zip, and the formats built on it: jar, whl, mcpb, dxt, vsix
    b"PK\x05\x06",  # empty zip
    b"\x1f\x8b",  # gzip
    b"BZh",  # bzip2
    b"\xfd7zXZ\x00",  # xz
    b"\x28\xb5\x2f\xfd",  # zstandard
    b"7z\xbc\xaf\x27\x1c",  # 7-Zip
    b"Rar!\x1a\x07",  # RAR
)
_BINARY_MAGIC = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",  # Mach-O
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
)


_DOCUMENT_MAGIC = (
    b"%PDF-",
    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",  # OLE2 compound file: legacy Word, Excel, PowerPoint, MSI
)


def opaque_reason(relative_path: str, data: bytes) -> SkipReason | None:
    """Whether a file's content is opaque to every stage: a nested archive, bytecode, a binary or a document.

    Judged from the content's leading bytes, and the name only where two formats share a magic
    number. Such a file is still hashed and in the digest; it is reported as not inspected.
    """
    lower = relative_path.lower()
    if data.startswith(_ARCHIVE_MAGIC) or data[257:262] == b"ustar":
        return SkipReason.NESTED_ARCHIVE
    if data.startswith(b"\x00asm") or (lower.endswith((".pyc", ".pyo")) and data[2:4] == b"\r\n"):
        return SkipReason.BYTECODE
    if data.startswith(b"\xca\xfe\xba\xbe"):  # a Java class file or a universal Mach-O binary
        return SkipReason.BYTECODE if lower.endswith(".class") else SkipReason.BINARY
    if data.startswith(_BINARY_MAGIC) or _is_portable_executable(data):
        return SkipReason.BINARY
    if data.startswith(_DOCUMENT_MAGIC):
        return SkipReason.DOCUMENT
    return None


def _is_portable_executable(data: bytes) -> bool:
    if not data.startswith(b"MZ") or len(data) < 0x40:
        return False
    header = int.from_bytes(data[0x3C:0x40], "little")
    return data[header : header + 4] == b"PE\x00\x00"


def _record_link(path: Path, relative: str, link_targets: dict[str, str]) -> None:
    """Keep a symbolic link's target, read without following it, for the parsers to report."""
    with contextlib.suppress(OSError):  # an unreadable link is still reported, without its target
        link_targets[relative] = os.readlink(path)


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()
