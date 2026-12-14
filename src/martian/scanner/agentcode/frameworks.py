"""Which agent frameworks a repository uses, at which version, and with which rule set.

MartianSecurity/martian-notes#489.

Six frameworks changed the API the rules read in recent months, and one is archived. A rule written
for last year's names says nothing about this year's code, so the version decides the rule set.

- **Declarations.** Manifests and lockfiles are read with the references stage's readers
  (``requirements*.txt``, ``pyproject.toml``, ``package.json``, ``package-lock.json``, ``uv.lock``,
  ``poetry.lock``). A lockfile gives the version installed (``locked``); a manifest gives an exact pin
  (``pinned``), a range (``range``) or nothing (``not_determined``).
- **Use.** A source file that imports a framework uses it. Its version is the one the nearest
  folder above the file declares, a lockfile before a manifest. A framework imported with no
  declaration anywhere above the file is used at a version that is not determined.
- **Rule set.** ``data/frameworks.toml`` lists, per framework, the version ranges in which the API
  changed. An exact version picks one; a range picks by its lower bound, and says so; an unknown
  version picks none (``rule_set`` is ``None``), and every version-specific check then applies in its
  version-agnostic form.
- **Status.** A framework the catalogue marks archived is reported (``AGENT-FRAMEWORK-ARCHIVED``).
"""

from __future__ import annotations

import posixpath
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

from martian.scanner.artifacts import SourceFile, Span
from martian.scanner.references import manifests
from martian.scanner.references.located import Located
from martian.scanner.references.specs import pypi_normalise


@dataclass(frozen=True)
class RuleSet:
    id: str
    versions: str
    note: str


@dataclass(frozen=True)
class Framework:
    id: str
    name: str
    packages: tuple[str, ...]
    """``ecosystem:name``."""
    imports: tuple[str, ...]
    ambiguous_imports: tuple[str, ...]
    status: str
    status_note: str
    rule_sets: tuple[RuleSet, ...]
    version_package: str | None

    def rule_set(self, version: str | None) -> RuleSet | None:
        """The first rule set whose range holds ``version``; ``None`` when the version is unknown."""
        if version is None:
            return None
        parsed = parse_version(version)
        if parsed is None:
            return None
        return next((item for item in self.rule_sets if satisfies(parsed, item.versions)), None)


@dataclass(frozen=True)
class Provider:
    id: str
    imports: tuple[str, ...]
    requires_text: str | None


@dataclass(frozen=True)
class Catalogue:
    frameworks: tuple[Framework, ...]
    providers: tuple[Provider, ...]

    def by_id(self, framework_id: str) -> Framework:
        for item in self.frameworks:
            if item.id == framework_id:
                return item
        raise KeyError(framework_id)

    def for_package(self, target: str) -> Framework | None:
        for item in self.frameworks:
            if target in item.packages:
                return item
        return None

    def for_import(self, symbol: str) -> Framework | None:
        """The framework whose import root starts ``symbol`` (the longest root wins)."""
        best: tuple[int, Framework] | None = None
        for item in self.frameworks:
            for root in item.imports:
                if _under(symbol, root) and (best is None or len(root) > best[0]):
                    best = (len(root), item)
        return best[1] if best else None

    def provider_for_import(self, symbol: str) -> Provider | None:
        for item in self.providers:
            if any(_under(symbol, root) for root in item.imports):
                return item
        return None


def _under(symbol: str, root: str) -> bool:
    """Whether ``symbol`` (``agents.tool.function_tool``, ``@openai/agents:tool``) is in module ``root``."""
    module = symbol.split(":", 1)[0] if ":" in symbol else symbol
    if module == root:
        return True
    return module.startswith(root + ".") or module.startswith(root + "/")


@cache
def catalogue() -> Catalogue:
    """``data/frameworks.toml``, loaded once."""
    raw = tomllib.loads(
        resources.files("martian.scanner.agentcode").joinpath("data/frameworks.toml").read_text("utf-8")
    )
    frameworks = tuple(
        Framework(
            id=item["id"],
            name=item["name"],
            packages=tuple(item["packages"]),
            imports=tuple(item["imports"]),
            ambiguous_imports=tuple(item.get("ambiguous_imports", ())),
            status=item["status"],
            status_note=item.get("status_note", ""),
            rule_sets=tuple(RuleSet(rs["id"], rs["versions"], rs["note"]) for rs in item.get("rule_sets", ())),
            version_package=item.get("version_package"),
        )
        for item in raw["framework"]
    )
    providers = tuple(
        Provider(item["id"], tuple(item["imports"]), item.get("requires_text")) for item in raw.get("provider", ())
    )
    return Catalogue(frameworks, providers)


# Versions -------------------------------------------------------------------------------------

_VERSION = re.compile(r"^\s*v?(\d+(?:\.\d+)*)")
_SPECIFIER = re.compile(r"^\s*(?:(>=|<=|==|!=|~=|>|<|\^|~|=)\s*)?v?(\d+(?:\.\d+)*)(?:\.\*)?")


def parse_version(text: str) -> tuple[int, ...] | None:
    match = _VERSION.match(text)
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _cmp(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    width = max(len(left), len(right))
    a = left + (0,) * (width - len(left))
    b = right + (0,) * (width - len(right))
    return (a > b) - (a < b)


def satisfies(version: tuple[int, ...], specifiers: str) -> bool:
    """Whether ``version`` meets every comma-separated ``>=``, ``<``, ``==`` ... in ``specifiers``."""
    for part in specifiers.split(","):
        match = _SPECIFIER.match(part)
        if match is None:
            return False
        op = match.group(1) or "=="
        bound = tuple(int(item) for item in match.group(2).split("."))
        order = _cmp(version, bound)
        if op == "=":
            op = "=="
        if (
            (op == ">=" and order < 0)
            or (op == ">" and order <= 0)
            or (op == "<=" and order > 0)
            or (op == "<" and order >= 0)
            or (op == "==" and _cmp(version[: len(bound)], bound) != 0)
            or (op == "!=" and order == 0)
        ):
            return False
    return True


def lower_bound(text: str) -> str | None:
    """The lowest version a range allows when it states one (``>=1.15,<2``, ``^6.0.0``, ``~=2.1``)."""
    for part in re.split(r"[,\s]+", text.strip()):
        match = _SPECIFIER.match(part)
        if match is not None and (match.group(1) or "==") in {">=", "~=", "^", "~", "==", "="}:
            return match.group(2)
    return None


# Declarations ---------------------------------------------------------------------------------

LOCKFILES = {"uv.lock", "poetry.lock"} | manifests.NODE_LOCKFILES
MANIFESTS = {"pyproject.toml", "package.json"}


@dataclass(frozen=True)
class Declared:
    """One package a manifest or lockfile names, with the version it gives."""

    path: str
    target: str
    """``pypi:<normalised name>`` or ``npm:<name>``."""
    version: str | None
    state: str
    """``locked``, ``pinned``, ``range`` or ``not_determined``."""
    span: Span
    project_folders: tuple[str, ...] | None = None
    """The workspace folders a pnpm declaration pins. Other declarations use their file's folder."""


def declarations(contents: Mapping[str, bytes]) -> list[Declared]:
    """Every package the manifests and lockfiles in the scan declare, with their versions."""
    found: list[Declared] = []
    for path in sorted(contents):
        name = posixpath.basename(path).lower()
        lock = name in LOCKFILES
        is_requirements = name.startswith("requirements") and name.endswith((".txt", ".in"))
        if not (lock or name in MANIFESTS or is_requirements):
            continue
        if "/node_modules/" in f"/{path}" or "/site-packages/" in f"/{path}":
            continue
        located = Located(SourceFile(path, contents[path]))
        try:
            if name == "uv.lock":
                placed = manifests.toml_lock(located, via="uv_lock")
            elif name == "poetry.lock":
                placed = manifests.toml_lock(located, via="poetry_lock")
            elif name in manifests.NODE_LOCKFILES:
                if not manifests.selected_node_lock(path, contents):
                    continue
                placed = (
                    manifests.pnpm_lock(located) if name == manifests.PNPM_LOCKFILE else manifests.package_lock(located)
                )
            elif name == "pyproject.toml":
                placed = manifests.pyproject_toml(located)
            elif name == "package.json":
                placed = manifests.package_json(located)
            else:
                placed = manifests.requirements_txt(located)
        except manifests.ManifestError:
            continue  # the references stage reports an unparsed manifest in the coverage
        for item in placed:
            ref = item.found
            if ref.ecosystem not in {"pypi", "npm"} or not ref.name:
                continue
            target = f"{ref.ecosystem}:{pypi_normalise(ref.name) if ref.ecosystem == 'pypi' else ref.name}"
            if lock:
                state = "locked"
            elif ref.pin is not None and ref.pin.value == "pinned":
                state = "pinned"
            elif ref.version:
                state = "range"
            else:
                state = "not_determined"
            span = located.span(item.line, ref.start, max(ref.start, ref.end)) if ref.end else _line(located, item)
            folders = ref.lockfile_importers if ref.via == "pnpm_lock" else None
            found.append(Declared(path, target, ref.version, state, span, project_folders=folders))
    return found


def _line(located: Located, item: Any) -> Span:
    return located.span(item.line, 0, len(item.line.text))


# Use ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameworkUse:
    """A framework one source file uses, at the version the nearest declaration gives."""

    framework: Framework
    package: str | None
    version: str | None
    state: str
    """``locked``, ``pinned``, ``range`` or ``not_determined``."""
    declared: Declared | None
    rule_set: RuleSet | None
    rule_set_basis: str
    """``exact``, ``range_lower_bound`` or ``not_determined``."""

    def to_json(self) -> dict[str, Any]:
        return {
            "framework": self.framework.id,
            "name": self.framework.name,
            "package": self.package,
            "version": self.version,
            "version_state": self.state,
            "declared_in": (
                {"path": self.declared.path, "line": self.declared.span.start_line} if self.declared else None
            ),
            "status": self.framework.status,
            "rule_set": self.rule_set.id if self.rule_set else None,
            "rule_set_basis": self.rule_set_basis,
        }


def _ecosystem_of(path: str) -> str:
    return "pypi" if path.endswith((".py", ".pyi")) else "npm"


def use_for(framework: Framework, source_path: str, declared: Iterable[Declared]) -> FrameworkUse:
    """The version of ``framework`` that the folders above ``source_path`` declare."""
    ecosystem = _ecosystem_of(source_path)
    packages = [item for item in framework.packages if item.startswith(ecosystem + ":")]
    if framework.version_package in packages:
        packages = [framework.version_package, *[item for item in packages if item != framework.version_package]]
    candidates: list[Declared] = []
    folder = posixpath.dirname(source_path)
    by_folder: dict[str, list[Declared]] = {}
    for item in declared:
        if item.target in packages:
            folders = item.project_folders if item.project_folders is not None else (posixpath.dirname(item.path),)
            for project_folder in folders:
                by_folder.setdefault(project_folder, []).append(item)
    while True:
        here = by_folder.get(folder, [])
        if here:
            candidates = here
            break
        if not folder:
            break
        folder = posixpath.dirname(folder)
    if not candidates:
        return FrameworkUse(framework, None, None, "not_determined", None, None, "not_determined")
    rank = {"locked": 0, "pinned": 1, "range": 2, "not_determined": 3}
    candidates.sort(key=lambda item: (packages.index(item.target), rank[item.state], item.path))
    return use_of(framework, candidates[0])


def use_of(framework: Framework, chosen: Declared) -> FrameworkUse:
    """The framework at the version one declaration gives, with the rule set it selects."""
    if chosen.state in {"locked", "pinned"} and chosen.version:
        return FrameworkUse(
            framework, chosen.target, chosen.version, chosen.state, chosen, framework.rule_set(chosen.version), "exact"
        )
    if chosen.state == "range" and chosen.version:
        bound = lower_bound(chosen.version)
        rule_set = framework.rule_set(bound) if bound else None
        return FrameworkUse(
            framework,
            chosen.target,
            chosen.version,
            "range",
            chosen,
            rule_set,
            "range_lower_bound" if rule_set else "not_determined",
        )
    return FrameworkUse(framework, chosen.target, None, "not_determined", chosen, None, "not_determined")


def declared_framework_ids(declared: Iterable[Declared]) -> set[str]:
    known = catalogue()
    return {framework.id for item in declared if (framework := known.for_package(item.target)) is not None}
