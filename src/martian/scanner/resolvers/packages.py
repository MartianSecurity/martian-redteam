"""Package resolvers for PyPI and npm: existence, age, publisher change, look-alike names and the
unscoped twin of a scoped npm name (MartianSecurity/martian-notes#436).

Known vulnerabilities are looked up in one batch for the whole scan, in ``osv``.

- PyPI: ``GET https://pypi.org/pypi/{name}/json``. A 404 means no project of that name: anyone can
  publish it, subject to PyPI's own name rules, which this check does not see. The first upload
  time across all releases is the package's age. PyPI's JSON API does not expose maintainer history
  or download counts; the receipt says so rather than leaving it out.
- npm: ``GET https://registry.npmjs.org/{name}``. A 404 means no package of that name. A document
  with no versions and ``time.unpublished`` means it was unpublished; npm lets the name be published
  again once 24 hours have passed. ``time.created`` is the age, ``_npmUser`` of the last two
  releases shows a publisher change, and ``api.npmjs.org`` gives last week's downloads.

A look-alike name and a young package are signals (``S5``), never verdicts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from functools import cache
from importlib import resources
from typing import Any
from urllib.parse import quote

from martian.scanner.artifacts import PinState, Reference, ReferenceKind
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Finding
from martian.scanner.references.specs import NPM, PYPI, PackageSpec, parse_npm_spec, parse_pypi_requirement
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.base import Outcome, ResolveContext
from martian.scanner.resolvers.http import Reason
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState, add_receipts
from martian.scanner.resolvers.session import Exchange, Session, reason_for_status

NEW_PACKAGE_DAYS = 30
REGISTRY_NAMES = {PYPI: "PyPI", NPM: "npm"}


@cache
def popular_names() -> Mapping[str, frozenset[str]]:
    data = json.loads(
        resources.files("martian.scanner.resolvers").joinpath("data/popular-packages.json").read_text("utf-8")
    )
    return {ecosystem: frozenset(data[ecosystem]) for ecosystem in (PYPI, NPM)}


def lookalike(ecosystem: str, name: str) -> str | None:
    """The popular package this name is one edit or one confusable character away from, if any."""
    popular = popular_names().get(ecosystem, frozenset())
    if name in popular or len(name) < 4:
        return None
    squashed = _squash(name)
    for candidate in sorted(popular):
        if candidate == name:
            continue
        if _squash(candidate) == squashed:
            return candidate
        if len(name) >= 5 and abs(len(candidate) - len(name)) <= 1 and _edit_distance_at_most_one(name, candidate):
            return candidate
    return None


def _squash(name: str) -> str:
    """Separators dropped and look-alike characters folded: ``re-quests`` and ``requ3sts`` both give ``requests``."""
    folded = name.lower().translate(str.maketrans("0135", "oles", "_-."))
    return folded.replace("rn", "m")


def _edit_distance_at_most_one(left: str, right: str) -> bool:
    """One insertion, deletion, substitution or swap of two neighbouring characters."""
    if left == right:
        return False
    if len(left) == len(right):
        diffs = [index for index, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
        if len(diffs) == 1:
            return True
        return (
            len(diffs) == 2
            and diffs[1] == diffs[0] + 1
            and left[diffs[0]] == right[diffs[1]]
            and left[diffs[1]] == right[diffs[0]]
        )
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    return any(longer[:index] + longer[index + 1 :] == shorter for index in range(len(longer)))


class _Registry:
    name = ""
    ecosystem = ""

    def accepts(self, reference: Reference) -> bool:
        return (
            reference.kind is ReferenceKind.PACKAGE and reference.ecosystem == self.ecosystem and bool(reference.name)
        )

    def _missing(
        self, reference: Reference, context: ResolveContext, receipts: list[Evidence], extra: str = ""
    ) -> Outcome:
        registry = REGISTRY_NAMES[self.ecosystem]
        message = (
            f"This package name does not exist on {registry}. Anyone can publish it. {extra}"
            f"{rules.ROLE_WORDS[reference.role]}"
        ).replace("  ", " ")
        finding = rules.reference_finding(
            rules.PACKAGE_MISSING,
            reference,
            context.files,
            level=EvidenceLevel.RESOLVED,
            message=message,
            evidence=tuple(receipts),
        )
        resolution = _resolution(self.name, reference, ResolutionState.DOES_NOT_EXIST, receipts, {"exists": False})
        return Outcome(resolution, (finding,))

    def _signals(
        self,
        reference: Reference,
        context: ResolveContext,
        receipts: list[Evidence],
        created: datetime | None,
        now: datetime,
    ) -> list[Finding]:
        findings: list[Finding] = []
        assert reference.name is not None
        twin = lookalike(self.ecosystem, reference.name)
        if twin is not None:
            message = (
                f"The name {reference.name} is one edit from the popular package {twin}. "
                "A ranking signal, not a verdict."
            )
            findings.append(
                rules.reference_finding(
                    rules.PACKAGE_LOOKALIKE,
                    reference,
                    context.files,
                    level=EvidenceLevel.RESOLVED,
                    message=message,
                    evidence=tuple(receipts),
                )
            )
        if created is not None and now - created < timedelta(days=NEW_PACKAGE_DAYS):
            message = (
                f"{reference.name} was first published {created.date()}, within the last {NEW_PACKAGE_DAYS} days. "
                "A ranking signal, not a verdict."
            )
            findings.append(
                rules.reference_finding(
                    rules.PACKAGE_NEW,
                    reference,
                    context.files,
                    level=EvidenceLevel.RESOLVED,
                    message=message,
                    evidence=tuple(receipts),
                )
            )
        return findings


class PyPIResolver(_Registry):
    name = "pypi"
    ecosystem = PYPI

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        assert reference.name is not None
        recheck = session.settings.recheck
        exchange = session.ask(self.name, f"https://pypi.org/pypi/{quote(reference.name, safe='')}/json")
        receipts: list[Evidence] = []
        if exchange.error is not None:
            receipts.append(
                session.receipt(exchange, f"PyPI could not be asked about {reference.name}", recheck.unresolved)
            )
            return _unresolved(self.name, reference, receipts, exchange.error.reason, exchange.error.detail)
        if exchange.status == 404:
            receipts.append(session.receipt(exchange, f"PyPI has no project named {reference.name}", recheck.ownership))
            return self._missing(
                reference, context, receipts, "PyPI refuses some names, which this check does not see. "
            )
        if exchange.status != 200 or exchange.response is None:
            receipts.append(session.receipt(exchange, f"PyPI did not answer for {reference.name}", recheck.unresolved))
            return _unresolved(self.name, reference, receipts, reason_for_status(exchange))
        facts: dict[str, FactValue] = {"exists": True}
        if exchange.response.truncated:
            receipts.append(
                session.receipt(
                    exchange,
                    f"PyPI has {reference.name}; its metadata is over the size cap, so its age was not read",
                    recheck.ownership,
                )
            )
            facts["metadata_complete"] = False
            version = reference.version if reference.pin is PinState.PINNED else None
            return Outcome(
                _resolution(self.name, reference, ResolutionState.RESOLVED, receipts, facts), version=version
            )
        try:
            data = exchange.json()
            info = data["info"]
            latest = str(info["version"])
            releases: Mapping[str, Any] = data.get("releases") or {}
        except (ValueError, KeyError, TypeError):
            receipts.append(
                session.receipt(
                    exchange, f"PyPI answered for {reference.name} in an unexpected shape", recheck.unresolved
                )
            )
            return _unresolved(self.name, reference, receipts, Reason.UNEXPECTED_ANSWER)
        uploads = [
            _time(item.get("upload_time_iso_8601"))
            for files in releases.values()
            if isinstance(files, list)
            for item in files
            if isinstance(item, Mapping)
        ]
        created = min((item for item in uploads if item is not None), default=None)
        facts.update(
            {"latest_version": latest, "release_count": len(releases), "maintainer_history": "not exposed by PyPI"}
        )
        if created is not None:
            facts["first_published_at"] = created.isoformat()
        version, note = _choose_version(reference, latest)
        if reference.pin is PinState.PINNED and reference.version is not None:
            files = releases.get(reference.version)
            facts["pinned_version_exists"] = files is not None
            if (
                isinstance(files, list)
                and files
                and all(isinstance(item, Mapping) and item.get("yanked") for item in files)
            ):
                facts["pinned_version_yanked"] = True
        summary = f"PyPI has {reference.name}: latest {latest}" + (
            f", first published {created.date()}" if created else ""
        )
        receipts.append(
            session.receipt(
                exchange, summary, recheck.mutable if reference.pin is not PinState.PINNED else recheck.ownership
            )
        )
        dependencies: tuple[PackageSpec, ...] = ()
        if version == latest:
            dependencies = _requires_dist(info.get("requires_dist"))
        findings = self._signals(reference, context, receipts, created, exchange.observed_at)
        facts["lookalike_of"] = lookalike(self.ecosystem, reference.name)
        resolution = _resolution(self.name, reference, ResolutionState.RESOLVED, receipts, facts)
        return Outcome(resolution, tuple(findings), version=version, version_note=note, dependencies=dependencies)


class NpmResolver(_Registry):
    name = "npm"
    ecosystem = NPM

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        assert reference.name is not None
        recheck = session.settings.recheck
        url_name = quote(reference.name, safe="@")
        exchange = session.ask(self.name, f"https://registry.npmjs.org/{url_name}")
        receipts: list[Evidence] = []
        if exchange.error is not None:
            receipts.append(
                session.receipt(exchange, f"npm could not be asked about {reference.name}", recheck.unresolved)
            )
            return _unresolved(self.name, reference, receipts, exchange.error.reason, exchange.error.detail)
        if exchange.status == 404:
            receipts.append(session.receipt(exchange, f"npm has no package named {reference.name}", recheck.ownership))
            return self._missing(reference, context, receipts)
        if exchange.status != 200 or exchange.response is None:
            receipts.append(session.receipt(exchange, f"npm did not answer for {reference.name}", recheck.unresolved))
            return _unresolved(self.name, reference, receipts, reason_for_status(exchange))
        facts: dict[str, FactValue] = {"exists": True}
        if exchange.response.truncated:
            receipts.append(
                session.receipt(
                    exchange,
                    f"npm has {reference.name}; its document is over the size cap, so its age was not read",
                    recheck.ownership,
                )
            )
            facts["metadata_complete"] = False
            return self._latest_only(reference, session, receipts, facts)
        try:
            data = exchange.json()
            versions: Mapping[str, Any] = data.get("versions") or {}
            times: Mapping[str, Any] = data.get("time") or {}
            tags: Mapping[str, Any] = data.get("dist-tags") or {}
        except (ValueError, AttributeError):
            receipts.append(
                session.receipt(
                    exchange, f"npm answered for {reference.name} in an unexpected shape", recheck.unresolved
                )
            )
            return _unresolved(self.name, reference, receipts, Reason.UNEXPECTED_ANSWER)
        if not versions and isinstance(times.get("unpublished"), Mapping):
            when = _time(times["unpublished"].get("time"))
            summary = f"npm package {reference.name} was unpublished" + (f" on {when.date()}" if when else "")
            receipts.append(session.receipt(exchange, summary, recheck.ownership))
            return self._missing(
                reference,
                context,
                receipts,
                "It was unpublished; npm lets the name be published again once 24 hours have passed. ",
            )
        latest = str(tags.get("latest", "")) or None
        created = _time(times.get("created"))
        facts.update({"latest_version": latest, "version_count": len(versions)})
        if created is not None:
            facts["first_published_at"] = created.isoformat()
        version, note = _choose_version(reference, latest, tags)
        if reference.pin is PinState.PINNED and reference.version is not None:
            facts["pinned_version_exists"] = reference.version.lstrip("=v") in versions
        publisher_changed = _publisher_change(versions, times, latest)
        if publisher_changed is not None:
            facts["latest_publisher"], facts["previous_publisher"] = publisher_changed
        summary = f"npm has {reference.name}: latest {latest}" + (
            f", first published {created.date()}" if created else ""
        )
        receipts.append(
            session.receipt(
                exchange, summary, recheck.mutable if reference.pin is not PinState.PINNED else recheck.ownership
            )
        )
        findings = self._signals(reference, context, receipts, created, exchange.observed_at)
        facts["lookalike_of"] = lookalike(self.ecosystem, reference.name)
        if reference.direct:
            findings.extend(self._direct_checks(reference, session, context, receipts, facts))
        if publisher_changed is not None and publisher_changed[0] != publisher_changed[1]:
            message = (
                f"The latest release of {reference.name} ({latest}) was published by {publisher_changed[0]}; "
                f"the one before it by {publisher_changed[1]}. A ranking signal."
            )
            findings.append(
                rules.reference_finding(
                    rules.PACKAGE_PUBLISHER_CHANGED,
                    reference,
                    context.files,
                    level=EvidenceLevel.RESOLVED,
                    message=message,
                    evidence=tuple(receipts),
                )
            )
        manifest = versions.get(version) if version is not None else None
        dependencies = _npm_dependencies(manifest)
        resolution = _resolution(self.name, reference, ResolutionState.RESOLVED, receipts, facts)
        return Outcome(resolution, tuple(findings), version=version, version_note=note, dependencies=dependencies)

    def _latest_only(
        self, reference: Reference, session: Session, receipts: list[Evidence], facts: dict[str, FactValue]
    ) -> Outcome:
        """A document over the size cap: ask for the one version document instead."""
        recheck = session.settings.recheck
        wanted = reference.version if reference.pin is PinState.PINNED and reference.version else "latest"
        exchange = session.ask(
            self.name, f"https://registry.npmjs.org/{quote(reference.name or '', safe='@')}/{quote(wanted, safe='')}"
        )
        manifest: Any = None
        if exchange.status == 200:
            try:
                manifest = exchange.json()
            except ValueError:
                manifest = None
        version = str(manifest.get("version")) if isinstance(manifest, Mapping) and manifest.get("version") else None
        receipts.append(
            session.receipt(
                exchange, f"npm {reference.name}@{wanted}: version {version or 'not read'}", recheck.ownership
            )
        )
        note = None if wanted != "latest" else "the latest release; the range may select another"
        resolution = _resolution(self.name, reference, ResolutionState.RESOLVED, receipts, facts)
        return Outcome(resolution, version=version, version_note=note, dependencies=_npm_dependencies(manifest))

    def _direct_checks(
        self,
        reference: Reference,
        session: Session,
        context: ResolveContext,
        receipts: list[Evidence],
        facts: dict[str, FactValue],
    ) -> list[Finding]:
        """Downloads last week, and whether the unscoped twin of a scoped name is free."""
        assert reference.name is not None
        recheck = session.settings.recheck
        downloads = session.ask_if_allowed(
            "npm-downloads", f"https://api.npmjs.org/downloads/point/last-week/{quote(reference.name, safe='@')}"
        )
        try:
            count = int(downloads.json()["downloads"]) if downloads is not None and downloads.status == 200 else None
        except (ValueError, KeyError, TypeError):
            count = None
        facts["weekly_downloads"] = count
        if downloads is not None:
            receipts.append(
                session.receipt(
                    downloads,
                    f"{reference.name} downloads last week: {count if count is not None else 'not read'}",
                    recheck.ownership,
                )
            )
        if not reference.name.startswith("@") or reference.name.startswith("@types/"):
            return []
        unscoped = reference.name.split("/", 1)[1]
        twin = session.ask_if_allowed(
            self.name,
            f"https://registry.npmjs.org/{quote(unscoped, safe='')}",
            headers={"Accept": "application/vnd.npm.install-v1+json"},
        )
        if twin is None:
            facts["unscoped_twin_exists"] = None
            return []
        facts["unscoped_twin_exists"] = True if twin.status == 200 else (False if twin.status == 404 else None)
        if twin.status != 404:
            receipts.append(
                session.receipt(
                    twin,
                    f"The unscoped name {unscoped} is {'published' if twin.status == 200 else 'not read'}",
                    recheck.ownership,
                )
            )
            return []
        twin_receipt = session.receipt(twin, f"The unscoped name {unscoped} does not exist on npm", recheck.ownership)
        receipts.append(twin_receipt)
        message = (
            f"The unscoped name {unscoped} does not exist on npm. Anyone can publish it, and a command that drops the "
            "scope would install that instead. A ranking signal."
        )
        return [
            rules.reference_finding(
                rules.PACKAGE_UNSCOPED_TWIN,
                reference,
                context.files,
                level=EvidenceLevel.RESOLVED,
                message=message,
                evidence=(twin_receipt,),
            )
        ]


def _choose_version(
    reference: Reference, latest: str | None, tags: Mapping[str, Any] | None = None
) -> tuple[str | None, str | None]:
    """The version an install of this reference gets today, and how that was decided."""
    if reference.pin is PinState.PINNED and reference.version:
        return reference.version.lstrip("=v") if reference.ecosystem == NPM else reference.version, None
    if reference.version and tags and reference.version in tags:
        return str(tags[reference.version]), f"the {reference.version} tag today"
    if reference.pin is PinState.RANGE:
        return latest, "the latest release; the range may select another"
    return latest, "the latest release, which an unpinned install gets today"


def _requires_dist(value: Any) -> tuple[PackageSpec, ...]:
    specs: list[PackageSpec] = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, str):
            continue
        requirement, _, marker = item.partition(";")
        if "extra" in marker:
            continue
        spec = parse_pypi_requirement(requirement)
        if spec is not None:
            specs.append(spec)
    return tuple(specs)


def _npm_dependencies(manifest: Any) -> tuple[PackageSpec, ...]:
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("dependencies"), Mapping):
        return ()
    specs: list[PackageSpec] = []
    for name, version in manifest["dependencies"].items():
        spec = parse_npm_spec(f"{name}@{version}") if isinstance(version, str) else None
        if spec is not None:
            specs.append(spec)
    return tuple(specs)


def _publisher_change(
    versions: Mapping[str, Any], times: Mapping[str, Any], latest: str | None
) -> tuple[str, str] | None:
    """The publishers of the latest release and the release before it, by publish time."""
    if latest is None or latest not in versions:
        return None
    dated = sorted(
        (when, name)
        for name in versions
        if (when := _time(times.get(name))) is not None and isinstance(versions.get(name), Mapping)
    )
    names = [name for _when, name in dated]
    if latest not in names or names.index(latest) == 0:
        return None
    previous = names[names.index(latest) - 1]
    latest_user = _publisher(versions[latest])
    previous_user = _publisher(versions[previous])
    if latest_user is None or previous_user is None:
        return None
    return latest_user, previous_user


def _publisher(manifest: Any) -> str | None:
    user = manifest.get("_npmUser") if isinstance(manifest, Mapping) else None
    name = user.get("name") if isinstance(user, Mapping) else None
    return str(name) if name else None


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.utcoffset() is not None else None


def _resolution(
    resolver: str,
    reference: Reference,
    state: ResolutionState,
    receipts: list[Evidence],
    facts: Mapping[str, FactValue],
) -> Resolution:
    return Resolution(
        reference.id,
        state,
        resolver=resolver,
        receipts=tuple(receipts),
        facts=dict(facts),
        checked_at=receipts[0].observed_at,
        next_check_at=min(item.next_check_at for item in receipts if item.next_check_at is not None),
    )


def _unresolved(
    resolver: str, reference: Reference, receipts: list[Evidence], reason: Reason, detail: str | None = None
) -> Outcome:
    resolution = Resolution(
        reference.id,
        ResolutionState.UNRESOLVED,
        resolver=resolver,
        reason=reason,
        detail=detail,
        receipts=tuple(receipts),
        checked_at=receipts[0].observed_at,
        next_check_at=min(item.next_check_at for item in receipts if item.next_check_at is not None),
    )
    return Outcome(resolution)


def with_receipts(outcome: Outcome, receipts: tuple[Evidence, ...]) -> Outcome:
    """The outcome with more receipts, such as an advisory lookup, added to its resolution: as many as a
    reference carries, with the number left out as a fact (``add_receipts``)."""
    return replace(outcome, resolution=add_receipts(outcome.resolution, receipts))


__all__ = ["NpmResolver", "PyPIResolver", "lookalike", "popular_names", "with_receipts", "Exchange"]
