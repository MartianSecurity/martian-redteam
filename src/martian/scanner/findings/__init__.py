"""Findings, evidence levels, categories and coverage: what a scan may claim and how it says it.

- ``levels``: evidence levels 0 to 6 and the stages that reach them (docs/evidence-levels.md).
- ``model``: the finding record and its evidence receipts (MartianSecurity/martian-notes#398).
- ``rule_meta``: what a rule declares, including its maximum level (#399).
- ``categories``: finding categories and their OWASP, ATLAS and CWE mapping (#401).
- ``coverage``: the coverage statement and per-category results (#400).
- ``report``: the scan report the worker posts, published as ``contracts/scan-result.schema.json``.
"""

from martian.scanner.findings.categories import Category, Taxonomy, load_taxonomy, taxonomy
from martian.scanner.findings.coverage import (
    CategoryResult,
    CategoryState,
    CoverageMinimum,
    CoverageStatement,
    category_results,
    coverage_shortfalls,
)
from martian.scanner.findings.levels import EvidenceLevel, Stage
from martian.scanner.findings.model import (
    Evidence,
    EvidenceKind,
    Finding,
    FindingRefused,
    FindingStatus,
    Severity,
    fingerprint,
)
from martian.scanner.findings.report import REFERENCE_STATES, ReferenceResult, ScanReport
from martian.scanner.findings.rule_meta import LevelAboveDeclared, RuleMeta, check_rule_pack

__all__ = [
    "Category",
    "CategoryResult",
    "CategoryState",
    "CoverageMinimum",
    "CoverageStatement",
    "Evidence",
    "EvidenceKind",
    "EvidenceLevel",
    "Finding",
    "FindingRefused",
    "FindingStatus",
    "LevelAboveDeclared",
    "RuleMeta",
    "REFERENCE_STATES",
    "ReferenceResult",
    "ScanReport",
    "Severity",
    "Stage",
    "Taxonomy",
    "category_results",
    "check_rule_pack",
    "coverage_shortfalls",
    "fingerprint",
    "load_taxonomy",
    "taxonomy",
]
