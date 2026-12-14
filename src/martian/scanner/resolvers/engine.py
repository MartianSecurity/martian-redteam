"""The resolve stage: every external reference ends in a state, with receipts and findings.

1. Offline (no session): every external reference is not attempted, reason ``offline``.
2. Each external reference goes to the first resolver that accepts it; with none it is not
   attempted, reason ``no_resolver``. When the request budget runs out, the rest are not attempted,
   reason ``budget``.
3. The dependency closure (MartianSecurity/martian-notes#437): a direct package resolved from its
   registry adds what its chosen version declares as transitive references, down to
   ``dependency_depth`` levels. A lockfile's packages already carry their chain and are not
   resolved one by one. Pnpm importer pins apply to dependencies in the project manifest.
4. Every package version that could be determined is checked for advisories in one OSV batch, or in the
   imported advisory database. For a manifest dependency pinned by a pnpm importer, the lockfile
   supplies the version. A package whose registry was not asked (the transport refused it: lookups off,
   or not on the allow-list) is still checked when its version is written exactly; it stays not attempted,
   with the advisory check's outcome as a fact. The lookup's receipts go on the package's reference after
   its own, as many as a reference carries (``add_receipts``): a version with more advisories than that
   states how many receipts were left out, and each advisory's receipt is on that advisory's own finding.
5. An unresolved instruction source or executed code is a finding (MartianSecurity/martian-notes#443).
6. Credibility signals are added up per place in a file, and a place whose signals add up under the
   policy is a finding (``credibility``, MartianSecurity/martian-notes#442).
7. A reference under one of the organisation's allowed domains or registries (``context.allowed``,
   MartianSecurity/martian-notes#464) is resolved as any other; only its familiarity signals weigh 0 and
   the findings that report them alone are left out (``martian.scanner.resolvers.allowed``).
"""

from __future__ import annotations

import posixpath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from martian.scanner.artifacts import PinState, Reference, ReferenceKind, ReferenceRole
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Finding
from martian.scanner.references.specs import PackageSpec
from martian.scanner.resolvers import credibility, osv, rules
from martian.scanner.resolvers.allowed import FAMILIARITY_RULES
from martian.scanner.resolvers.base import Outcome, ResolveContext, Resolver
from martian.scanner.resolvers.contexts import context_of
from martian.scanner.resolvers.credibility import Credibility, CredibilityPolicy
from martian.scanner.resolvers.domains import DomainResolver
from martian.scanner.resolvers.github import GitHubResolver
from martian.scanner.resolvers.http import Reason, RequestRefused
from martian.scanner.resolvers.images import ImageResolver
from martian.scanner.resolvers.mcp import McpServerResolver
from martian.scanner.resolvers.model import (
    LOCKFILE_VIAS,
    NOT_ATTEMPTED_REASONS,
    Resolution,
    ResolutionState,
    add_receipts,
    not_attempted,
    pnpm_manifest_pins,
)
from martian.scanner.resolvers.packages import NpmResolver, PyPIResolver, with_receipts
from martian.scanner.resolvers.runtimes import RuntimeResolver
from martian.scanner.resolvers.session import BudgetExhausted, Session
from martian.scanner.resolvers.web import UrlResolver

_LOCK_ECOSYSTEM = {"package_lock": "npm", "uv_lock": "pypi", "poetry_lock": "pypi"}


def default_resolvers() -> tuple[Resolver, ...]:
    return (
        GitHubResolver(),
        PyPIResolver(),
        NpmResolver(),
        McpServerResolver(),
        UrlResolver(),
        DomainResolver(),
        ImageResolver(),
        RuntimeResolver(),
    )


@dataclass(frozen=True)
class ResolveReport:
    references: tuple[Reference, ...]
    """The references given, followed by transitive ones the registry closure added."""
    resolutions: Mapping[str, Resolution]
    """By reference id, for every external reference."""
    findings: tuple[Finding, ...]
    hops_followed: int
    """The deepest level of the registry dependency closure that was followed."""
    credibility: Credibility | None = None
    """Credibility signals per reference and the subject's rating; ``None`` offline."""

    def count(self, *states: ResolutionState) -> int:
        return sum(1 for resolution in self.resolutions.values() if resolution.state in states)


def resolve_references(
    references: Sequence[Reference],
    *,
    session: Session | None,
    context: ResolveContext | None = None,
    resolvers: Sequence[Resolver] | None = None,
    credibility_policy: CredibilityPolicy | None = None,
) -> ResolveReport:
    context = context or ResolveContext()
    if not context.references:
        context = replace(context, references=tuple(references))
    external = [reference for reference in references if reference.external]
    if session is None:
        offline = {reference.id: not_attempted(reference.id, Reason.OFFLINE) for reference in external}
        return ResolveReport(tuple(references), offline, (), 0)
    chosen = tuple(resolvers) if resolvers is not None else default_resolvers()
    locked = _locked_folders(references)
    pnpm_pins = pnpm_manifest_pins(references)
    outcomes: dict[str, Outcome] = {}
    resolutions: dict[str, Resolution] = {}
    queries: list[osv.Query] = []
    added: list[Reference] = []
    seen_targets: dict[str, str] = {}
    exhausted = False
    hops = 0

    pending: list[tuple[Reference, int]] = [(reference, 0) for reference in external]
    index = 0
    while index < len(pending):
        reference, depth = pending[index]
        index += 1
        if reference.id in resolutions:
            continue
        if reference.via in LOCKFILE_VIAS:
            if reference.version:
                queries.append(osv.Query(reference, reference.version))
            continue
        uses_pnpm_lock = reference.via == "package_json" and (_folder(reference), reference.name) in pnpm_pins
        resolver = next((item for item in chosen if item.accepts(reference)), None)
        if resolver is None:
            resolutions[reference.id] = not_attempted(
                reference.id, Reason.NO_RESOLVER, f"no resolver for {_what(reference)}"
            )
            continue
        if exhausted:
            resolutions[reference.id] = not_attempted(reference.id, Reason.BUDGET)
            continue
        try:
            outcome = resolver.resolve(reference, session, context)
        except BudgetExhausted:
            exhausted = True
            resolutions[reference.id] = not_attempted(reference.id, Reason.BUDGET)
            continue
        except RequestRefused as refused:
            resolutions[reference.id] = not_attempted(reference.id, Reason.POLICY, str(refused))
            if (
                not uses_pnpm_lock
                and reference.kind is ReferenceKind.PACKAGE
                and reference.pin is PinState.PINNED
                and reference.version
            ):
                # The registry was not asked, but the version is written exactly: the advisory check
                # still runs for it (an imported advisory database answers it with lookups off).
                queries.append(osv.Query(reference, reference.version))
            continue
        outcomes[reference.id] = outcome
        resolutions[reference.id] = outcome.resolution
        if outcome.version is not None and not uses_pnpm_lock:
            queries.append(osv.Query(reference, outcome.version, outcome.version_note))
        elif reference.kind is ReferenceKind.PACKAGE and outcome.resolution.state is ResolutionState.RESOLVED:
            advisory_status = "see pnpm lockfile" if uses_pnpm_lock else "version not determined"
            resolutions[reference.id] = replace(
                outcome.resolution, facts={**outcome.resolution.facts, "advisories": advisory_status}
            )
        if (
            reference.kind is ReferenceKind.PACKAGE
            and outcome.dependencies
            and depth < session.settings.dependency_depth
            and not uses_pnpm_lock
            and (_folder(reference), reference.ecosystem) not in locked
        ):
            hops = max(hops, depth + 1)
            for spec in outcome.dependencies:
                if spec.target in seen_targets:
                    continue
                child = _transitive(reference, spec)
                seen_targets[spec.target] = child.id
                added.append(child)
                pending.append((child, depth + 1))

    findings: list[Finding] = [finding for outcome in outcomes.values() for finding in outcome.findings]
    if queries and not exhausted:
        lookup = osv.check(queries, session, context)
    else:
        lookup = {query.reference.id: osv.Advisories(reason=Reason.BUDGET) for query in queries}
    for query in queries:
        reference = query.reference
        result = lookup.get(reference.id, osv.Advisories(reason=Reason.BUDGET))
        findings.extend(result.findings)
        existing = resolutions.get(reference.id)
        if existing is None:
            resolutions[reference.id] = _lockfile_resolution(reference, result)
        elif existing.state is ResolutionState.NOT_ATTEMPTED:
            checked = "checked" if result.reason is None else f"not checked: {result.reason.value}"
            resolutions[reference.id] = replace(existing, facts={**existing.facts, "advisories": checked})
        elif reference.id in outcomes:
            merged = with_receipts(outcomes[reference.id], result.receipts).resolution
            facts = dict(merged.facts)
            facts["advisories"] = "checked" if result.reason is None else f"not checked: {result.reason.value}"
            resolutions[reference.id] = replace(merged, facts=facts)

    everything = (*references, *added)
    by_id = {reference.id: reference for reference in everything}
    for reference_id, resolution in resolutions.items():
        if resolution.state is ResolutionState.UNRESOLVED:
            finding = unresolved_finding(by_id[reference_id], resolution, context)
            if finding is not None:
                findings.append(finding)
    if context.allowed:
        allowed = {reference.id for reference in everything if context.allowed.match(reference) is not None}
        findings = [
            finding
            for finding in findings
            if not (finding.rule_id in FAMILIARITY_RULES and finding.reference_id in allowed)
        ]
    rated = credibility.assess(everything, resolutions, context, credibility_policy)
    findings.extend(rated.findings)
    return ResolveReport(everything, resolutions, tuple(findings), hops, rated)


def unresolved_finding(reference: Reference, resolution: Resolution, context: ResolveContext) -> Finding | None:
    """An instruction source or executed code that could not be checked is a finding; anything else is not.

    An image is the exception (plan section 4, step 7): an image that could not be checked is
    unresolved in the coverage, not a finding."""
    if reference.kind is ReferenceKind.CONTAINER_IMAGE:
        return None
    rule = {
        ReferenceRole.INSTRUCTION_SOURCE: rules.INSTRUCTION_SOURCE_UNRESOLVED,
        ReferenceRole.EXECUTED_CODE: rules.EXECUTED_CODE_UNRESOLVED,
    }.get(reference.role)
    if context_of(reference, context) is rules.Context.MCP:
        rule = rules.MCP_SERVER_UNREACHABLE
    if rule is None or not resolution.receipts or resolution.reason is None:
        return None
    last = resolution.receipts[-1]
    when = last.observed_at.isoformat() if last.observed_at is not None else "unknown time"
    detail = f" ({resolution.detail})" if resolution.detail else ""
    message = f"{rule.message} Reason: {resolution.reason.value}{detail}. Asked at {when} from {last.source}."
    return rules.reference_finding(
        rule, reference, context.files, level=EvidenceLevel.RESOLVED, message=message, evidence=resolution.receipts
    )


def _lockfile_resolution(reference: Reference, result: osv.Advisories) -> Resolution:
    """A locked package is resolved by its advisory lookup: answered, or unresolved with the reason."""
    if result.reason is None:
        # OSV's list first: the answer stands on it. Then each advisory read, as many as a reference carries.
        listed = Resolution(
            reference.id,
            ResolutionState.RESOLVED,
            resolver="osv",
            receipts=result.receipts[:1],
            facts={"advisories": "checked"},
            checked_at=result.receipts[0].observed_at,
            next_check_at=result.receipts[0].next_check_at,
        )
        return add_receipts(listed, result.receipts[1:])
    if result.reason in NOT_ATTEMPTED_REASONS or not result.receipts:
        return not_attempted(reference.id, result.reason or Reason.BUDGET, result.detail)
    return Resolution(
        reference.id,
        ResolutionState.UNRESOLVED,
        resolver="osv",
        reason=result.reason,
        detail=result.detail,
        receipts=result.receipts,
        checked_at=result.receipts[0].observed_at,
        next_check_at=min(
            (item.next_check_at for item in result.receipts if item.next_check_at is not None), default=None
        ),
    )


def _transitive(parent: Reference, spec: PackageSpec) -> Reference:
    return Reference(
        kind=ReferenceKind.PACKAGE,
        role=ReferenceRole.DEPENDENCY,
        value=f"{spec.name} {spec.version or ''}".strip(),
        target=spec.target,
        span=parent.span,
        via="registry_metadata",
        ecosystem=spec.ecosystem,
        name=spec.name,
        version=spec.version,
        pin=spec.pin,
        direct=False,
        pulled_in_by=(*parent.pulled_in_by, parent.target),
    )


def _locked_folders(references: Sequence[Reference]) -> set[tuple[str, str | None]]:
    return {
        (_folder(reference), _LOCK_ECOSYSTEM[reference.via])
        for reference in references
        if reference.via in _LOCK_ECOSYSTEM
    }


def _folder(reference: Reference) -> str:
    return posixpath.dirname(reference.span.path)


def _what(reference: Reference) -> str:
    if reference.kind is ReferenceKind.PACKAGE:
        return f"{reference.ecosystem} packages"
    return reference.kind.value.replace("_", " ") + "s"
