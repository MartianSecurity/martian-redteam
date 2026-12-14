"""Local MCP, skill and plugin analysis. The default scan reads files only."""

from pathlib import Path

from martian import __version__ as __version__
from martian.scanner.assess import Analyst, AssessSettings
from martian.scanner.findings.model import Finding, Severity
from martian.scanner.findings.report import ScanReport
from martian.scanner.pipeline import run_inventory, run_scan
from martian.scanner.resolvers import Session
from martian.scanner.rules.model import Maturity

__all__ = [
    "Analyst",
    "AssessSettings",
    "Finding",
    "ScanReport",
    "Severity",
    "Maturity",
    "gate",
    "run_inventory",
    "run_scan",
    "scan",
]


def scan(
    path: str | Path,
    *,
    min_maturity: Maturity = Maturity.WARN,
    agent_in_ci: bool = False,
    session: Session | None = None,
    analyst: Analyst | None = None,
    assess: AssessSettings | None = None,
) -> ScanReport:
    """Inspect a file or folder. Pass a session or analyst only for approved external work."""
    return run_scan(
        Path(path),
        min_maturity=min_maturity,
        agent_in_ci=agent_in_ci,
        session=session,
        analyst=analyst,
        assess=assess,
    ).report


def gate(report: ScanReport, fail_on: Severity | str = Severity.S2, *, require_references: bool = False) -> int:
    """0 passes, 1 reaches the severity threshold, 2 indicates insufficient coverage."""
    threshold = Severity(fail_on)
    coverage = report.coverage
    files = coverage.files
    if not files.files_read or not files.complete or files.skipped or files.not_inspected:
        return 2
    if coverage.analysis.not_run or coverage.analysis.not_fully_read or (coverage.fetch and coverage.fetch.incomplete):
        return 2
    if require_references and (coverage.references_unresolved or coverage.references_not_attempted):
        return 2
    return int(any(finding.gating and finding.severity <= threshold for finding in report.findings))
