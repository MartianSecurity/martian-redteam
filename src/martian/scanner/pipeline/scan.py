"""The rules stage: open the archives inside a scan, list binary data, run the rule packs.

``run_scan`` (``martian.scanner.pipeline``) and the worker call ``rules_stage`` with the inventory,
its artifacts and the bytes the inventory read. The rules read those bytes, never the disk again,
so the findings are about exactly the content the digest names.

- A file of no recognised kind whose content is not text (an image, a font) is listed in
  ``not_inspected`` as ``data``, since no rule reads it.
- Archives inside the scan are opened in memory one level deep (``martian.scanner.bundle.nested``).
  An archive opened completely leaves ``not_inspected``, its refused members join ``skipped`` and
  its opaque members join ``not_inspected``, each named ``<archive>!/<member>``.
- The rule engine runs every rule at or above the minimum maturity over the files and artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from martian.scanner.bundle.nested import DEFAULT_NESTED_LIMITS, NestedLimits, open_archives
from martian.scanner.findings.model import Finding
from martian.scanner.findings.report import RulePackRun
from martian.scanner.model import Coverage, FileKind, ScanResult, SkippedFile, SkipReason
from martian.scanner.pipeline import classify, opaque_reason
from martian.scanner.rules import RuleSet, default_rule_set
from martian.scanner.rules.engine import run_rules
from martian.scanner.rules.model import Maturity, RuleInput, ScanFile
from martian.scanner.secrets import Redactor, Secret, find_secrets


@dataclass(frozen=True)
class RulesOutcome:
    coverage: Coverage
    """The file coverage after nested archives were opened and binary data was listed."""
    findings: tuple[Finding, ...]
    """The rules' findings, ordered by path, line and rule, with every secret value redacted."""
    secrets: tuple[Secret, ...] = ()
    """The hard-coded secrets found, whatever rules ran, so the caller can redact them elsewhere."""
    rule_packs: tuple[RulePackRun, ...] = ()
    """Each pack's released version and content hash, with the ids of its rules that ran; empty for a
    rule set loaded without versions."""


def rules_stage(
    result: ScanResult,
    contents: Mapping[str, bytes],
    *,
    coverage: Coverage | None = None,
    rules: RuleSet | None = None,
    min_maturity: Maturity | None = None,
    nested: NestedLimits | None = None,
    agent_in_ci: bool = False,
) -> RulesOutcome:
    """Run the rules over an inventory, its artifacts and its bytes.

    ``coverage`` is the file coverage the earlier stages left (the inventory's by default). The
    shipped packs run at ``warn`` maturity and above unless ``rules`` or ``min_maturity`` say otherwise.
    ``agent_in_ci`` marks the repository as one a coding agent runs in headless, in CI.
    """
    files_coverage = coverage if coverage is not None else result.coverage
    opaque = {item.path: item.reason for item in files_coverage.not_inspected}
    data_files = [
        SkippedFile(entry.path, SkipReason.DATA)
        for entry in result.entries
        if entry.kind is FileKind.OTHER and entry.path not in opaque and not is_text(contents[entry.path])
    ]
    opaque.update((item.path, item.reason) for item in data_files)
    files = [ScanFile(entry.path, contents[entry.path], entry.kind, opaque.get(entry.path)) for entry in result.entries]

    archives = [(path, contents[path]) for path, reason in opaque.items() if reason is SkipReason.NESTED_ARCHIVE]
    outcome = open_archives(archives, nested or DEFAULT_NESTED_LIMITS)
    opened = set(outcome.opened)
    not_inspected = [item for item in files_coverage.not_inspected if item.path not in opened] + data_files
    for member in outcome.members:
        inner = member.path.split("!/", 1)[1]
        kind = classify(inner)
        reason = opaque_reason(inner, member.data)
        if reason is None and kind is FileKind.OTHER and not is_text(member.data):
            reason = SkipReason.DATA
        files.append(ScanFile(member.path, member.data, kind, reason, member.container))
        if reason is not None:
            not_inspected.append(SkippedFile(member.path, reason))
    updated = replace(
        files_coverage,
        skipped=tuple(sorted(files_coverage.skipped + outcome.skipped, key=lambda item: item.path)),
        not_inspected=tuple(sorted(not_inspected, key=lambda item: item.path)),
    )

    rule_set = rules if rules is not None else default_rule_set()
    readable = [(item.path, item.data) for item in files if item.opaque is None]
    secrets = find_secrets(readable, result.artifacts)
    scan_input = RuleInput(tuple(files), result.artifacts, updated, secrets, agent_in_ci=agent_in_ci)
    threshold = min_maturity or Maturity.WARN
    findings = run_rules(rule_set.rules, scan_input, min_maturity=threshold)
    redactor = Redactor(secret.value for secret in secrets)
    return RulesOutcome(
        updated,
        tuple(redact_finding(finding, redactor) for finding in findings),
        secrets,
        rule_packs_run(rule_set, threshold),
    )


def rule_packs_run(rule_set: RuleSet, min_maturity: Maturity) -> tuple[RulePackRun, ...]:
    """Every pack of a versioned rule set with the rules of it that run at ``min_maturity`` and above."""
    runs = []
    for pack in rule_set.packs:
        version = rule_set.version_of(pack.pack_id)
        if version is None:
            continue
        ran = tuple(rule.rule_id for rule in pack.rules if rule.maturity.rank >= min_maturity.rank)
        runs.append(RulePackRun(pack.pack_id, version.version, version.sha256, ran))
    return tuple(runs)


def redact_finding(finding: Finding, redactor: Redactor) -> Finding:
    """``finding`` with every secret value removed from the text it quotes or reports."""
    if not redactor:
        return finding
    evidence = tuple(redactor.dataclass(item, "summary", "query", "source", "answer") for item in finding.evidence)
    redacted = redactor.dataclass(finding, "excerpt", "message")
    if evidence != finding.evidence:
        redacted = replace(redacted, evidence=evidence)
    return redacted


def is_text(data: bytes) -> bool:
    """Whether a file of no recognised kind reads as text: no NUL byte, and valid UTF-8.

    Files of a recognised kind (scripts, manifests, configuration, Markdown) are always read as
    text, whatever they hold, so a stray byte cannot hide a script from the rules.
    """
    if b"\0" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True
