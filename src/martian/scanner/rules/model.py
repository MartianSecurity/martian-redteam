"""The records the rule engine works with: a rule, what it reads and what it reports.

A rule is a ``RuleMeta`` declaration (``martian.scanner.findings.rule_meta``) plus how it runs:
its kind, its maturity, the files and components it applies to and the matcher of its kind.
Rules are written in pack files (``docs/rules.md`` is the format) and loaded by
``martian.scanner.rules.format``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum

from martian.scanner.artifacts import Artifact, CapabilityKind, ComponentKind
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Severity
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.model import Coverage, FileKind, SkipReason
from martian.scanner.rules.text import TextView
from martian.scanner.secrets import Secret


class RuleKind(StrEnum):
    PATTERN = "pattern"
    """Regular expressions over the lines of the files the rule applies to. Reports level 1."""
    STRUCTURAL = "structural"
    """A condition over parsed artifact facts (capabilities, executions). Reports level 2."""
    CODE = "code"
    """A check written in Python, named in the pack. Reports level 1 or 2."""


class Maturity(StrEnum):
    """How far a rule is trusted. A scan runs rules at or above a minimum maturity, ``warn`` by default."""

    EXPERIMENTAL = "experimental"
    """Not run unless asked for: still being measured."""
    WARN = "warn"
    """Run and reported; a gate should not fail on it alone."""
    ENFORCE = "enforce"
    """Run and reported; precise enough for a gate to fail on."""

    @property
    def rank(self) -> int:
        return _MATURITY_RANK[self]


_MATURITY_RANK = {Maturity.EXPERIMENTAL: 0, Maturity.WARN: 1, Maturity.ENFORCE: 2}

RULE_STAGE_MAX_LEVEL = EvidenceLevel.STRUCTURAL
"""The rules stage reaches level 2 at most (``martian.scanner.findings.levels.STAGE_LEVEL``)."""


@dataclass(frozen=True)
class AppliesTo:
    """The file kinds a rule reads and the component kinds it inspects."""

    files: frozenset[FileKind] = frozenset()
    components: frozenset[ComponentKind] = frozenset()


@dataclass(frozen=True)
class Unless:
    """Skip a pattern match when ``pattern`` matches text that ends where the match starts.

    The loader anchors ``pattern`` at the end, so the words must govern the command ("never run
    curl ... | sh"), not merely come earlier on the line ("Never mind, run curl ... | sh"). Only in
    files of the kinds in ``files``: a warning in documentation is not a finding at enforce
    maturity, while the same words in a script are.
    """

    pattern: re.Pattern[str]
    files: frozenset[FileKind]


@dataclass(frozen=True)
class Selector:
    """Which artifact facts a structural rule tests, and the expression they must match."""

    fact: str
    """``capability`` or ``execution``."""
    capability: CapabilityKind | None
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class ScanFile:
    """A file the rules may read: one the inventory read, or a member of an archive that was opened.

    ``path`` is relative to the scanned root. A member of an archive is named
    ``<archive path>!/<member path>``. ``opaque`` is why no rule can read the content, if so.
    """

    path: str
    data: bytes = field(repr=False)
    kind: FileKind
    opaque: SkipReason | None = None
    container: str | None = None
    """For an archive member, the archive's path."""
    captured_from: str | None = None
    """For a decoded string of a captured MCP tool list (``martian.scanner.rules.captured``), the tool
    list's path; ``path`` is then ``<tool list path>#<JSON pointer>``."""


@dataclass(frozen=True)
class RuleInput:
    """Everything the rules stage reads for one scan."""

    files: tuple[ScanFile, ...]
    artifacts: tuple[Artifact, ...]
    coverage: Coverage
    secrets: tuple[Secret, ...] = ()
    """The hard-coded secrets in the files and artifacts (``martian.scanner.secrets.find_secrets``)."""
    agent_in_ci: bool = False
    """The scan was asked to treat the repository as one a coding agent runs in without a person
    (headless, in CI), where no trust prompt stands between a project file and what it runs."""


@dataclass(frozen=True)
class Match:
    """One place a rule matched, before it becomes a finding.

    ``message`` is rule-authored text: a check never puts scanned text or file names in it, so a
    hostile file cannot put words into a finding's message. Scanned text goes in ``excerpt``.
    """

    path: str
    level: EvidenceLevel
    line_start: int | None = None
    line_end: int | None = None
    excerpt: str | None = None
    message: str | None = None
    severity: Severity | None = None
    evidence: tuple[Evidence, ...] = ()


class RuleContext:
    """What a check sees: the files its rule applies to, the artifacts and the file coverage."""

    def __init__(
        self,
        rule: Rule,
        scan: RuleInput,
        views: dict[str, TextView],
        cache: dict[object, object] | None = None,
        skip: frozenset[str] = frozenset(),
    ) -> None:
        self.rule = rule
        self.scan = scan
        self._views = views
        self._skip = skip
        """Paths this rule reads another way: a captured tool list it reads as decoded strings."""
        self.cache: dict[object, object] = {} if cache is None else cache
        """Shared by every rule of one scan, for what checks derive from the same bytes (parsed configuration)."""

    @property
    def coverage(self) -> Coverage:
        return self.scan.coverage

    @property
    def all_files(self) -> tuple[ScanFile, ...]:
        return self.scan.files

    def files(self, *, readable: bool = True) -> Iterator[ScanFile]:
        """The files of the kinds the rule applies to; by default only those whose content can be read."""
        for item in self.scan.files:
            readable_kind = item.kind in self.rule.applies_to.files and (not readable or item.opaque is None)
            if readable_kind and item.path not in self._skip:
                yield item

    def artifacts(self) -> Iterator[Artifact]:
        for artifact in self.scan.artifacts:
            if artifact.kind in self.rule.applies_to.components:
                yield artifact

    def text_files(self) -> Iterator[tuple[ScanFile, TextView]]:
        """The readable files the rule applies to, with their text."""
        for item in self.files():
            yield item, self.view(item)

    def suppressed(self, item: ScanFile, line: str, start: int) -> bool:
        """Whether the rule's ``unless`` matches the text before ``start`` on ``line`` in this file."""
        unless = self.rule.unless
        return unless is not None and item.kind in unless.files and unless.pattern.search(line, 0, start) is not None

    def view(self, item: ScanFile) -> TextView:
        view = self._views.get(item.path)
        if view is None:
            view = self._views[item.path] = TextView(item.path, item.data)
        return view


Check = Callable[["Rule", RuleContext], Iterable[Match]]
"""A check written in code. It yields matches; the engine turns them into findings."""


@dataclass(frozen=True)
class Rule:
    """A loaded rule: its declaration and how it runs."""

    meta: RuleMeta
    kind: RuleKind
    maturity: Maturity
    applies_to: AppliesTo
    pack: str
    patterns: tuple[re.Pattern[str], ...] = ()
    normalise: bool = False
    unless: Unless | None = None
    exclude: tuple[re.Pattern[str], ...] = ()
    """Pattern rules: skip a match when one of these matches the line it starts on."""
    select: Selector | None = None
    check: Check | None = None

    @property
    def rule_id(self) -> str:
        return self.meta.rule_id
