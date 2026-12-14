"""The coverage statement every scan returns, and what it lets a result claim (MartianSecurity/martian-notes#400).

Every published bypass of a scanner by padding or truncation ended in a clean result, because the
scanner did not say what it had not read. So a scan states its coverage: which files it read and
skipped (``martian.scanner.model.Coverage``, from the inventory), which stages ran, how many
references were resolved, left unresolved or not attempted, how many hops it followed and how many
model passes it made.

A clean result means "no findings at the levels reached, with this coverage" (decision A5). A
category is shown as clear only when every stage it needs has run; otherwise it is not checked.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import Enum, StrEnum
from typing import Any

from martian.scanner.findings.categories import Category, Taxonomy, taxonomy
from martian.scanner.findings.levels import EvidenceLevel, Stage, levels_reached
from martian.scanner.findings.model import Finding
from martian.scanner.model import Coverage, ScanResult, SkipReason


class CoverageRefused(ValueError):
    """A coverage statement that contradicts itself."""


@dataclass(frozen=True)
class IncompleteFetch:
    """A fetch that did not read everything, or a reference that was not followed, and why
    (MartianSecurity/martian-notes#445, #447)."""

    reference_id: str
    target: str
    state: str
    """``partial``, ``failed`` or ``not_followed``."""
    reason: str

    def to_json(self) -> dict[str, Any]:
        return {"reference_id": self.reference_id, "target": self.target, "state": self.state, "reason": self.reason}


@dataclass(frozen=True)
class FetchCoverage:
    """What the fetch stage read. A partial or failed fetch, or a reference not followed, is listed."""

    fetched: int = 0
    complete: int = 0
    max_depth: int = 0
    """The depth the scan was set to follow."""
    incomplete: tuple[IncompleteFetch, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "fetched": self.fetched,
            "complete": self.complete,
            "max_depth": self.max_depth,
            "incomplete": [item.to_json() for item in self.incomplete],
        }


class AnalysisState(StrEnum):
    RAN = "ran"
    """Every pass over fetched content ran and it was read whole. Gaps in the add-on's own text are listed."""
    PARTIAL = "partial"
    """A pass over fetched content did not run, or fetched content was too large to be read whole."""
    NOT_RUN = "not_run"


class AnalysisReason(StrEnum):
    """Why model analysis did not run at all."""

    NOT_REQUESTED = "not_requested"
    """The scan was run without it (a local scan, or no stage after the rules)."""
    NOT_ALLOWED = "not_allowed"
    """The organisation's setting or the scan's option does not allow sending content to a model (decision S10)."""
    BUDGET = "budget"
    """A re-scan the backend queued on its own clock was claimed with the organisation's model calls a day for
    those spent (the claim's ``model_analysis_off`` ``budget``, MartianSecurity/martian-notes#566)."""
    NOT_CONFIGURED = "not_configured"
    """This scanner has no route to the analysis engine."""
    STAGE_FAILED = "stage_failed"
    NOTHING_TO_READ = "nothing_to_read"
    """No fetched content to judge, and no own text or agent prompts analysed (``enforce`` maturity, or no
    stated purpose to judge the own text against); listed in ``not_run``."""


@dataclass(frozen=True)
class AnalysisGap:
    """A part of the content model analysis did not read, or a pass that did not run, and why."""

    subject: str
    kind: str
    """``own_text`` or ``fetched_content``."""
    reason: str
    """``budget``, ``engine_error``, ``context_limit``, ``not_text``."""

    def to_json(self) -> dict[str, Any]:
        return {"subject": self.subject, "kind": self.kind, "reason": self.reason}


@dataclass(frozen=True)
class Disagreement:
    """A concern some passes raised and others did not (MartianSecurity/martian-notes#453)."""

    subject: str
    concern: str
    passes_flagged: int
    passes_run: int

    def to_json(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "concern": self.concern,
            "passes_flagged": self.passes_flagged,
            "passes_run": self.passes_run,
        }


@dataclass(frozen=True)
class AnalysisCoverage:
    """Whether model analysis ran, how many passes, and what it did not read (MartianSecurity/martian-notes#454)."""

    state: AnalysisState = AnalysisState.NOT_RUN
    reason: AnalysisReason | None = AnalysisReason.NOT_REQUESTED
    passes_planned: int = 0
    passes_run: int = 0
    not_run: tuple[AnalysisGap, ...] = ()
    not_fully_read: tuple[AnalysisGap, ...] = ()
    disagreements: tuple[Disagreement, ...] = ()

    def __post_init__(self) -> None:
        if (self.state is AnalysisState.NOT_RUN) != (self.reason is not None):
            raise CoverageRefused("analysis that did not run states a reason, and only then")
        if self.state is AnalysisState.NOT_RUN and self.passes_run:
            raise CoverageRefused("analysis that did not run made no passes")
        if self.state is AnalysisState.RAN and any(
            gap.kind == "fetched_content" for gap in (*self.not_run, *self.not_fully_read)
        ):
            raise CoverageRefused("analysis that left fetched content unjudged is partial")

    def to_json(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "reason": self.reason.value if self.reason is not None else None,
            "passes_planned": self.passes_planned,
            "passes_run": self.passes_run,
            "not_run": [item.to_json() for item in self.not_run],
            "not_fully_read": [item.to_json() for item in self.not_fully_read],
            "disagreements": [item.to_json() for item in self.disagreements],
        }


@dataclass(frozen=True)
class CoverageStatement:
    """What one scan read, ran and could not do.

    The inventory skips a file it cannot read whole and lists it; it never truncates one, so
    ``files.skipped`` with reason ``too_large`` is where a truncated read would otherwise hide.
    """

    files: Coverage
    stages_run: frozenset[Stage]
    references_resolved: int = 0
    references_unresolved: int = 0
    """Looked up but not answered: sign-in required, private address, timeout, size cap."""
    references_not_attempted: int = 0
    """Not looked up: offline mode, a policy that forbids outside requests, or a stage that did not run."""
    hops_followed: int = 0
    """The deepest reference chain followed."""
    model_passes: int = 0
    fetch: FetchCoverage | None = None
    """What the fetch stage read; ``None`` when it did not run."""
    analysis: AnalysisCoverage = field(default_factory=AnalysisCoverage)
    """Whether model analysis ran, and what it did not read."""

    def __post_init__(self) -> None:
        if not isinstance(self.stages_run, frozenset) or not all(isinstance(s, Stage) for s in self.stages_run):
            raise CoverageRefused("stages_run must be a frozenset of Stage")
        if Stage.INVENTORY not in self.stages_run:
            raise CoverageRefused("every scan runs the inventory")
        for name in (
            "references_resolved",
            "references_unresolved",
            "references_not_attempted",
            "hops_followed",
            "model_passes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise CoverageRefused(f"{name} must be a count from 0")
        if (self.references_resolved or self.references_unresolved or self.hops_followed) and (
            Stage.RESOLVE not in self.stages_run
        ):
            raise CoverageRefused("references were resolved or followed but the resolve stage did not run")
        if self.model_passes and Stage.ASSESS not in self.stages_run:
            raise CoverageRefused("model passes were made but the assess stage did not run")
        if self.fetch is not None and Stage.FETCH not in self.stages_run:
            raise CoverageRefused("a fetch coverage is given but the fetch stage did not run")
        if self.analysis.state is not AnalysisState.NOT_RUN:
            if Stage.ASSESS not in self.stages_run:
                raise CoverageRefused("model analysis ran but the assess stage did not")
            if self.analysis.passes_run != self.model_passes:
                raise CoverageRefused("model_passes counts the analysis passes run")

    @classmethod
    def from_inventory(cls, result: ScanResult) -> CoverageStatement:
        """The statement for a scan that ran the inventory and nothing else."""
        return cls(files=result.coverage, stages_run=frozenset({Stage.INVENTORY}))

    @property
    def levels_reached(self) -> EvidenceLevel | None:
        return levels_reached(self.stages_run)

    @property
    def incomplete_stages(self) -> frozenset[Stage]:
        """Stages that ran without complete input, answers or analysis."""
        incomplete: set[Stage] = set()
        if any(item.reason is SkipReason.UNPARSED for item in self.files.not_inspected):
            incomplete.update(self.stages_run & {Stage.PARSE, Stage.REFERENCES})
        if Stage.RESOLVE in self.stages_run and (self.references_unresolved or self.references_not_attempted):
            incomplete.add(Stage.RESOLVE)
        if self.fetch is not None and self.fetch.incomplete:
            incomplete.add(Stage.FETCH)
        if self.analysis.state is AnalysisState.PARTIAL:
            incomplete.add(Stage.ASSESS)
        return frozenset(incomplete)

    def to_json(self) -> dict[str, Any]:
        reached = self.levels_reached
        return {
            "files": _plain(asdict(self.files)),
            "stages_run": sorted(stage.value for stage in self.stages_run),
            "references_resolved": self.references_resolved,
            "references_unresolved": self.references_unresolved,
            "references_not_attempted": self.references_not_attempted,
            "hops_followed": self.hops_followed,
            "model_passes": self.model_passes,
            "levels_reached": int(reached) if reached is not None else None,
            "fetch": self.fetch.to_json() if self.fetch is not None else None,
            "analysis": self.analysis.to_json(),
        }


class CategoryState(StrEnum):
    CLEAR = "clear"
    """Every stage the category needs ran, and nothing was found, with this coverage."""
    FLAGGED = "flagged"
    """At least one finding in the category."""
    NOT_CHECKED = "not_checked"
    """A stage the category needs did not run. Never shown as clear."""


@dataclass(frozen=True)
class CategoryResult:
    category: Category
    state: CategoryState
    missing_stages: tuple[Stage, ...] = ()
    """Why a category was not checked: the stages it needs that did not run."""
    incomplete_stages: tuple[Stage, ...] = ()
    """Why a category was not checked: stages it needs that ran without covering everything, such as
    the resolve stage when some references were not attempted or got no answer."""

    def to_json(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "state": self.state.value,
            "missing_stages": [stage.value for stage in self.missing_stages],
            "incomplete_stages": [stage.value for stage in self.incomplete_stages],
        }


def category_results(
    findings: Iterable[Finding], coverage: CoverageStatement, source: Taxonomy | None = None
) -> tuple[CategoryResult, ...]:
    """One result per category, in the order the categories are declared.

    A finding flags its category whatever else ran. Without findings, a category is clear only
    when every stage it needs ran and covered everything; otherwise it is not checked, with the
    missing and incomplete stages named. The resolve stage is incomplete when any reference was not
    attempted or got no answer (MartianSecurity/martian-notes#443).
    """
    known = source or taxonomy()
    flagged = {finding.category for finding in findings}
    partial = coverage.incomplete_stages
    results: list[CategoryResult] = []
    for category in Category:
        if category in flagged:
            results.append(CategoryResult(category, CategoryState.FLAGGED))
            continue
        needed = known.categories[category].requires_stages
        missing = tuple(stage for stage in Stage if stage in needed - coverage.stages_run)
        incomplete = tuple(stage for stage in Stage if stage in needed & partial)
        if missing or incomplete:
            results.append(CategoryResult(category, CategoryState.NOT_CHECKED, missing, incomplete))
        else:
            results.append(CategoryResult(category, CategoryState.CLEAR))
    return tuple(results)


@dataclass(frozen=True)
class CoverageMinimum:
    """The least coverage a gate accepts. ``None`` means no limit on that measure."""

    required_stages: frozenset[Stage] = frozenset()
    min_level_reached: EvidenceLevel | None = None
    max_skipped_files: int | None = None
    max_not_inspected_files: int | None = None
    max_unresolved_references: int | None = None
    max_not_attempted_references: int | None = None


def coverage_shortfalls(coverage: CoverageStatement, minimum: CoverageMinimum) -> tuple[str, ...]:
    """Each way ``coverage`` falls short of ``minimum``, one line each; empty when it meets it."""
    shortfalls: list[str] = []
    if not coverage.files.complete:
        # Not a limit a gate can relax: the members after the stop were never seen, so nothing
        # about them, including their count, is known.
        shortfalls.append("unpacking stopped before the end of the bundle; later members were not read")
    missing = minimum.required_stages - coverage.stages_run
    if missing:
        names = ", ".join(stage.value for stage in Stage if stage in missing)
        shortfalls.append(f"stages required but not run: {names}")
    reached = coverage.levels_reached
    if minimum.min_level_reached is not None and (reached is None or reached < minimum.min_level_reached):
        shortfalls.append(
            f"evidence levels reached up to {int(reached) if reached is not None else 'none'}; "
            f"{int(minimum.min_level_reached)} required"
        )
    _at_most(shortfalls, "skipped files", len(coverage.files.skipped), minimum.max_skipped_files)
    _at_most(shortfalls, "files not inspected", len(coverage.files.not_inspected), minimum.max_not_inspected_files)
    _at_most(shortfalls, "unresolved references", coverage.references_unresolved, minimum.max_unresolved_references)
    _at_most(
        shortfalls,
        "references not attempted",
        coverage.references_not_attempted,
        minimum.max_not_attempted_references,
    )
    return tuple(shortfalls)


def _at_most(shortfalls: list[str], what: str, count: int, limit: int | None) -> None:
    if limit is not None and count > limit:
        shortfalls.append(f"{count} {what}; at most {limit} allowed")


def _plain(value: Any) -> Any:
    """Tuples as lists and enum members as their values, so the shape is plain JSON."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value
