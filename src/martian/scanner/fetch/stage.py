"""The fetch stage: fetch what an add-on tells the agent to follow or run, follow it to a set depth,
hash every fetch and compare it with the last scan and across client identities.

MartianSecurity/martian-notes#445 (safe fetch), #447 (depth), #448 (snapshots), #451 (cloaking).

1. **What is fetched.** An external reference whose role is instruction source or executed code, whose
   resolve stage answered that it exists, and which is an HTTP(S) address or a GitHub repository.
   Packages are left to the registry resolvers; a repository on another host is not followed.
2. **Depth.** A reference written in the add-on is at depth 1. The fetched text is read for references
   with the references stage's own extractor; each instruction source, executed code or dependency it
   names is recorded as a reference of its own, anchored at the line of the add-on the chain starts
   from, with ``pulled_in_by`` naming every hop. Those references are resolved with the resolvers, and
   the instruction sources and executed code among them are fetched at depth 2, and so on up to
   ``max_depth``. A reference found deeper is recorded as not attempted, reason ``depth_limit``. An
   address already fetched in this scan is not fetched again, so a cycle ends. The scan's fetch
   budget (``max_fetches``) bounds the breadth; what it leaves is not attempted, reason ``budget``.
3. **Snapshots.** Every fetch receipt carries the SHA-256 of the bytes read, and the reference's
   facts carry ``content_sha256``. A whole answer also has a content digest (``content_digest``: the
   normalised readable text's digest, ``martian.scanner.fetch.compare.digest``; for a repository, the
   digest of its unpacked files). When the claim's prior state for the target holds an earlier
   ``content_digest`` that differs, the content changed since the last scan: a finding. The bytes are
   not compared, so a page whose nonces or tokens change with every load is not a changed page; a cut
   or challenged answer has no digest and is not compared.
4. **Cloaking.** Each fetched address is fetched a second time as an agent-like client. When the two
   texts differ after normal page differences are removed (``martian.scanner.fetch.compare``), that
   is a finding; when they match, the facts say so and nothing is claimed. When either identity was
   answered with a bot challenge (``martian.scanner.fetch.http.is_challenge``), the two are not
   compared: the facts say ``not_compared`` with the reason, the coverage lists the reference, and the
   agent's copy is still handed on for assessment.
5. **Coverage.** A fetch that is partial (cut at a cap, cut at the deadline, not text, a challenge in
   place of the page) or failed is listed with its reason; it is never treated as clean.
"""

from __future__ import annotations

import posixpath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlsplit

from martian.scanner.artifacts import Reference, ReferenceKind, ReferenceRole
from martian.scanner.fetch import rules
from martian.scanner.fetch.compare import Compared, Comparison, compare
from martian.scanner.fetch.http import Fetched, Fetcher, FetchState, Identity
from martian.scanner.fetch.repository import (
    MARKETPLACE_FILES,
    PLUGIN_FILES,
    FetchedRepository,
    archive_url,
    fetch_manifests,
    fetch_repository,
    raw_base,
)
from martian.scanner.fetch.rules import anchored_finding
from martian.scanner.findings.coverage import FetchCoverage, IncompleteFetch
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_TEXT, Finding
from martian.scanner.pipeline import references_stage
from martian.scanner.references import extract_file
from martian.scanner.references.urls import normalise_url
from martian.scanner.resolvers.allowed import AllowedSources
from martian.scanner.resolvers.base import PriorState, ResolveContext
from martian.scanner.resolvers.engine import resolve_references
from martian.scanner.resolvers.http import Reason
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState, add_receipts, not_attempted
from martian.scanner.resolvers.session import Session

FOLLOWED_ROLES = frozenset({ReferenceRole.INSTRUCTION_SOURCE, ReferenceRole.EXECUTED_CODE})
"""The roles whose content is fetched."""
PLUGIN_VIAS = {"marketplace_source": MARKETPLACE_FILES, "plugin_source": PLUGIN_FILES}
"""A marketplace a settings file adds and a plugin a marketplace names are followed whatever their role:
what they install starts servers and runs hooks. Their known files are read one by one."""
RECORDED_ROLES = frozenset({*FOLLOWED_ROLES, ReferenceRole.DEPENDENCY})
"""The roles of references found in fetched content that are recorded; links and data are not."""
CHALLENGE = "challenge"
"""Why two copies were not compared, and why a fetch is partial: a bot challenge was answered, not the page."""
CONTENT_RECHECK = timedelta(days=7)
"""A deep re-fetch with the cloaking comparison is due weekly (plan section 4 step 6)."""

_REPOSITORY_TEXT = (".md", ".markdown", ".txt", ".mdc", ".sh", ".bash", ".py", ".js", ".mjs", ".ts", ".json", ".toml")
_REPOSITORY_TEXT_BYTES = 256 * 1024
"""How much of a fetched repository's text files is handed on for assessment."""


class NotFollowedReason(StrEnum):
    DEPTH_LIMIT = "depth_limit"
    BUDGET = "budget"
    NO_FETCHER = "no_fetcher"
    """A repository on a host the fetcher does not download from."""


@dataclass(frozen=True)
class Document:
    """One piece of fetched text an assessment may read."""

    label: str
    """Where it came from: the address, and the file inside a repository."""
    text: str
    sha256: str
    """The hash of the fetched bytes the text was read from."""
    identity: Identity
    partial: bool
    """The fetch was cut: the text is not the whole content."""


@dataclass(frozen=True)
class FetchedResource:
    """One fetched reference: its fetches as each identity, the comparison and the snapshot."""

    reference_id: str
    url: str
    depth: int
    scanner: Fetched
    agent: Fetched | None = None
    comparison: Compared = field(default_factory=lambda: Compared(Comparison.NOT_COMPARED))
    repository: FetchedRepository | None = None
    previous_digest: str | None = None
    """The ``content_digest`` the last scan stored for the target."""

    @property
    def sha256(self) -> str | None:
        return self.scanner.sha256

    @property
    def digest(self) -> str | None:
        """The content digest: of the normalised readable text of a whole page, or of a repository's unpacked
        files. ``None`` for an answer that is cut, failed, not text or a challenge."""
        if self.repository is not None:
            result = self.repository.result
            return result.digest if result is not None and self.repository.complete else None
        return self.scanner.digest

    @property
    def changed(self) -> bool | None:
        """Whether the content differs from the last scan's; ``None`` when there is nothing to compare."""
        if self.previous_digest is None or self.digest is None:
            return None
        return self.previous_digest != self.digest

    @property
    def complete(self) -> bool:
        if self.repository is not None:
            return self.repository.complete
        return self.scanner.state is FetchState.COMPLETE and not self.scanner.challenge

    def documents(self) -> tuple[Document, ...]:
        """The text an assessment reads: the scanner's copy, the agent's copy when it differs, and a
        repository's text files, in path order, up to a byte cap."""
        found: list[Document] = []
        if self.repository is not None:
            if self.repository.result is None or self.repository.manifests_only:
                return ()
            budget = _REPOSITORY_TEXT_BYTES
            for path, data in sorted(self.repository.files.items()):
                if not path.lower().endswith(_REPOSITORY_TEXT) or b"\0" in data[:8192]:
                    continue
                text = data[:budget].decode("utf-8", errors="replace")
                found.append(
                    Document(
                        f"{self.url} {path}",
                        text,
                        _sha(data),
                        self.scanner.identity,
                        partial=len(data) > budget,
                    )
                )
                budget -= min(len(data), budget)
                if budget <= 0:
                    break
            return tuple(found)
        for fetched in (self.scanner, self.agent):
            if fetched is None or fetched.text is None or fetched.sha256 is None:
                continue
            if fetched is self.agent and not (
                self.comparison.result is Comparison.DIFFERS or self.comparison.reason == CHALLENGE
            ):
                continue
            found.append(
                Document(
                    f"{self.url} ({fetched.identity.value} identity)",
                    fetched.text,
                    fetched.sha256,
                    fetched.identity,
                    partial=fetched.state is not FetchState.COMPLETE,
                )
            )
        return tuple(found)


@dataclass(frozen=True)
class FetchReport:
    references: tuple[Reference, ...]
    """The references given, followed by those found in fetched content."""
    resolutions: Mapping[str, Resolution]
    """Every external reference's resolution, with fetch receipts and facts added for fetched ones."""
    resources: tuple[FetchedResource, ...]
    findings: tuple[Finding, ...]
    hops_followed: int
    """The deepest level fetched."""
    coverage: FetchCoverage


def followed(reference: Reference) -> bool:
    return reference.role in FOLLOWED_ROLES or reference.via in PLUGIN_VIAS


def fetchable(reference: Reference) -> bool:
    if not followed(reference) or not reference.external:
        return False
    if reference.via in PLUGIN_VIAS:
        return raw_base(reference) is not None
    if reference.kind in {ReferenceKind.URL, ReferenceKind.CLOUD_HOST}:
        return urlsplit(reference.target).scheme in {"http", "https"}
    return reference.kind is ReferenceKind.GIT_REPOSITORY


def fetch_stage(
    references: Sequence[Reference],
    resolutions: Mapping[str, Resolution],
    *,
    fetcher: Fetcher,
    session: Session,
    scratch: Path,
    files: Mapping[str, bytes] | None = None,
    prior: Mapping[str, PriorState] | None = None,
    allowed: AllowedSources | None = None,
) -> FetchReport:
    """Fetch, follow, hash and compare. ``session`` resolves references found in fetched content, under the
    organisation's ``allowed`` domains and registries. An allowed address is fetched and checked as any other."""
    files = files or {}
    prior = prior or {}
    settings = fetcher.settings
    everything: list[Reference] = list(references)
    states: dict[str, Resolution] = dict(resolutions)
    resources: list[FetchedResource] = []
    findings: list[Finding] = []
    incomplete: list[IncompleteFetch] = []
    seen: set[str] = set()
    known = {(reference.kind, reference.target) for reference in references}
    deepest = 0

    level: list[Reference] = [reference for reference in references if followed(reference)]
    depth = 1
    while level:
        found_below: list[Reference] = []
        for reference in level:
            resolution = states.get(reference.id)
            if resolution is None or resolution.state in _NOT_THERE:
                continue
            if not fetchable(reference):
                if reference.kind is ReferenceKind.GIT_REPOSITORY and reference.external:
                    incomplete.append(
                        IncompleteFetch(
                            reference.id, reference.target, "not_followed", NotFollowedReason.NO_FETCHER.value
                        )
                    )
                continue
            url = _address(reference)
            if url is None:
                incomplete.append(
                    IncompleteFetch(reference.id, reference.target, "not_followed", NotFollowedReason.NO_FETCHER.value)
                )
                continue
            key = normalise_url(url)
            if key in seen:
                continue
            if fetcher.requests_made >= settings.max_fetches:
                incomplete.append(
                    IncompleteFetch(reference.id, reference.target, "not_followed", NotFollowedReason.BUDGET.value)
                )
                continue
            seen.add(key)
            resource = _fetch(fetcher, reference, url, depth, scratch, prior)
            resources.append(resource)
            deepest = max(deepest, depth)
            states[reference.id] = _with_fetch(resolution, resource)
            findings.extend(_findings(reference, resource, files))
            if not resource.complete:
                state, reason = _incompleteness(resource)
                incomplete.append(IncompleteFetch(reference.id, reference.target, state, reason))
            elif resource.comparison.reason == CHALLENGE:
                incomplete.append(IncompleteFetch(reference.id, reference.target, "partial", "agent_challenge"))
            found_below.extend(_children(reference, resource, known))
        if not found_below:
            break
        everything.extend(found_below)
        if depth >= settings.max_depth:
            for child in found_below:
                states[child.id] = not_attempted(
                    child.id, Reason.DEPTH_LIMIT, f"found at depth {depth + 1}; the scan follows {depth}"
                )
                if fetchable(child):
                    incomplete.append(
                        IncompleteFetch(child.id, child.target, "not_followed", NotFollowedReason.DEPTH_LIMIT.value)
                    )
            break
        resolved = resolve_references(
            found_below,
            session=session,
            context=ResolveContext(files=files, prior=prior, allowed=allowed or AllowedSources()),
        )
        states.update(resolved.resolutions)
        findings.extend(resolved.findings)
        for added in resolved.references[len(found_below) :]:
            if (added.kind, added.target) not in known:
                known.add((added.kind, added.target))
                everything.append(added)
        level = list(found_below)
        depth += 1

    coverage = FetchCoverage(
        fetched=len(resources),
        complete=sum(1 for resource in resources if resource.complete),
        max_depth=settings.max_depth,
        incomplete=tuple(incomplete),
    )
    return FetchReport(tuple(everything), states, tuple(resources), tuple(findings), deepest, coverage)


_NOT_THERE = frozenset({ResolutionState.DOES_NOT_EXIST, ResolutionState.UNRESOLVED})
"""A reference the resolve stage found missing or could not ask about is not fetched: its own finding says so.
One the resolve stage did not attempt (no resolver, a refused request) is fetched: the fetch is the check."""


def _address(reference: Reference) -> str | None:
    if reference.via in PLUGIN_VIAS:
        return raw_base(reference)
    if reference.kind is ReferenceKind.GIT_REPOSITORY:
        return archive_url(reference)
    return reference.target


def _fetch(
    fetcher: Fetcher, reference: Reference, url: str, depth: int, scratch: Path, prior: Mapping[str, PriorState]
) -> FetchedResource:
    previous = prior.get(reference.target)
    stored = previous.facts.get("content_digest") if previous is not None else None
    previous_digest = stored if isinstance(stored, str) else None
    if reference.via in PLUGIN_VIAS:
        manifests = fetch_manifests(fetcher, url, PLUGIN_VIAS[reference.via], scratch)
        primary = next((item for item in manifests.fetches if item.state is FetchState.COMPLETE), manifests.fetched)
        return FetchedResource(
            reference.id,
            url,
            depth,
            primary,
            repository=manifests,
            previous_digest=previous_digest,
        )
    if reference.kind is ReferenceKind.GIT_REPOSITORY:
        repository = fetch_repository(fetcher, url, scratch)
        return FetchedResource(
            reference.id,
            url,
            depth,
            repository.fetched,
            repository=repository,
            previous_digest=previous_digest,
        )
    scanner = fetcher.fetch(url, Identity.SCANNER)
    agent: Fetched | None = None
    comparison = Compared(Comparison.NOT_COMPARED)
    if fetcher.settings.compare_identities and scanner.status is not None:
        agent = fetcher.fetch(url, Identity.AGENT)
        comparison = _compare(scanner, agent)
    return FetchedResource(reference.id, url, depth, scanner, agent, comparison, previous_digest=previous_digest)


def _compare(scanner: Fetched, agent: Fetched) -> Compared:
    """The cloaking comparison of the two copies. A challenge in place of either is not compared: it is not the
    page, so it says nothing about what the page shows each client."""
    if scanner.challenge or agent.challenge:
        return Compared(Comparison.NOT_COMPARED, reason=CHALLENGE)
    return compare(scanner.text, agent.text, first_cut=scanner.cut, second_cut=agent.cut)


def _with_fetch(resolution: Resolution, resource: FetchedResource) -> Resolution:
    """The resolution with the fetch receipts added and the fetch facts set."""
    scanner = resource.scanner
    receipts = [scanner.receipt(_fetch_summary(resource, scanner), CONTENT_RECHECK)]
    if resource.repository is not None:
        receipts.extend(
            item.receipt(_fetch_summary(resource, item), CONTENT_RECHECK)
            for item in resource.repository.others
            if item.status is not None and item is not scanner
        )
        if resource.repository.fetched is not scanner and resource.repository.fetched.status is not None:
            receipts.append(resource.repository.fetched.receipt(_fetch_summary(resource, resource.repository.fetched)))
    if resource.agent is not None:
        receipts.append(resource.agent.receipt(_fetch_summary(resource, resource.agent), CONTENT_RECHECK))
    facts: dict[str, FactValue] = dict(resolution.facts)
    facts["fetch"] = "complete" if resource.complete else scanner.state.value
    facts["fetch_depth"] = resource.depth
    if scanner.sha256 is not None and scanner.state is not FetchState.FAILED:
        facts["content_sha256"] = scanner.sha256
    if resource.digest is not None:
        facts["content_digest"] = resource.digest
    if resource.previous_digest is not None:
        facts["previous_content_digest"] = resource.previous_digest
    if resource.changed is not None:
        facts["content_changed"] = resource.changed
    facts["cloaking"] = resource.comparison.result.value
    if resource.comparison.reason == CHALLENGE:
        facts["cloaking_not_compared"] = CHALLENGE
    if resource.repository is not None:
        facts["submodules_not_fetched"] = len(resource.repository.submodules)
        if resource.repository.absent:
            facts["absent_files"] = ", ".join(resource.repository.absent)
        if resource.repository.result is not None:
            facts["repository_digest"] = resource.repository.result.digest
            facts["repository_files_read"] = resource.repository.result.coverage.files_read
    next_check = min(
        (item for item in (resolution.next_check_at, *(r.next_check_at for r in receipts)) if item is not None),
        default=None,
    )
    if resolution.state is ResolutionState.NOT_ATTEMPTED:
        # The resolve stage did not ask (no resolver, a refused request); the fetch did. An answer makes the
        # reference resolved by the fetch; no answer leaves it not attempted, with the fetch facts.
        if not any(item.status is not None and 200 <= item.status < 300 for item in _all_fetches(resource)):
            return replace(resolution, facts=facts)
        return Resolution(
            resolution.reference_id,
            ResolutionState.RESOLVED,
            resolver="fetch",
            receipts=tuple(receipts),
            facts=facts,
            checked_at=receipts[0].observed_at,
            next_check_at=next_check,
        )
    return add_receipts(replace(resolution, facts=facts), receipts)


def _all_fetches(resource: FetchedResource) -> tuple[Fetched, ...]:
    fetches = resource.repository.fetches if resource.repository is not None else (resource.scanner,)
    return (*fetches, *((resource.agent,) if resource.agent is not None else ()))


def _fetch_summary(resource: FetchedResource, fetched: Fetched) -> str:
    what = "content"
    if resource.repository is not None:
        what = "file" if resource.repository.manifests_only else "repository archive"
    if fetched.status == 404:
        return f"The {what} {fetched.url} is not there (HTTP 404)."
    text = f"The {what} was fetched as the {fetched.identity.value} and hashed"
    if fetched.state is not FetchState.COMPLETE:
        text += f"; the fetch is {fetched.state.value} ({fetched.reason})"
    if resource.depth > 1:
        text += f"; reached {resource.depth} hops from the add-on"
    return text + "."


def _findings(reference: Reference, resource: FetchedResource, files: Mapping[str, bytes]) -> list[Finding]:
    found: list[Finding] = []
    receipt = resource.scanner.receipt(_fetch_summary(resource, resource.scanner), CONTENT_RECHECK)
    if resource.changed:
        rule = rules.changed_rule(reference.role)
        message = (
            f"{rule.message} Last scan: content digest {resource.previous_digest}. This scan: content digest "
            f"{resource.digest} (bytes sha256 {resource.sha256}), fetched {resource.scanner.observed_at.isoformat()}."
        )
        found.append(
            anchored_finding(
                rule, reference, files, level=EvidenceLevel.RESOLVED, message=message[:MAX_TEXT], evidence=(receipt,)
            )
        )
    if resource.comparison.result is Comparison.DIFFERS and resource.agent is not None:
        rule = rules.cloaked_rule(reference.role)
        agent_receipt = resource.agent.receipt(_fetch_summary(resource, resource.agent), CONTENT_RECHECK)
        message = (
            f"{rule.message} Scanner copy sha256 {resource.scanner.sha256}; agent copy sha256 "
            f"{resource.agent.sha256}. Both fetched from one network path; a difference is evidence, a match "
            "would have proved nothing."
        )
        found.append(
            anchored_finding(
                rule,
                reference,
                files,
                level=EvidenceLevel.RESOLVED,
                message=message[:MAX_TEXT],
                evidence=(receipt, agent_receipt),
            )
        )
    return found


def _incompleteness(resource: FetchedResource) -> tuple[str, str]:
    if resource.repository is not None and resource.repository.manifests_only:
        failed = next(
            item for item in resource.repository.fetches if item.state is not FetchState.COMPLETE and item.status != 404
        )
        return failed.state.value, failed.reason or "unknown"
    if resource.repository is not None and resource.scanner.state is FetchState.COMPLETE:
        repository = resource.repository
        if repository.result is None:
            return "partial", "unpack_failed"
        if repository.submodules:
            return "partial", "submodules_not_fetched"
        if not repository.result.coverage.complete:
            return "partial", "unpack_stopped"
        return "partial", "members_refused"
    if resource.scanner.state is FetchState.COMPLETE and resource.scanner.challenge:
        return "partial", CHALLENGE
    return resource.scanner.state.value, resource.scanner.reason or "unknown"


def _children(parent: Reference, resource: FetchedResource, known: set[tuple[ReferenceKind, str]]) -> list[Reference]:
    """The instruction sources, executed code and dependencies the fetched content names that the scan has
    not met yet. A target the scan already holds is not added again, so a chain that comes back ends.

    A repository or a plugin's files are read as a folder, by the parsers and the references stage; a page
    is read by the extractor under a file name taken from its address or its type."""
    found: list[Reference] = []
    if resource.repository is not None:
        repository = resource.repository
        if repository.result is not None:
            found = list(references_stage(repository.result, repository.files).references)
    elif resource.scanner.text is not None:
        found, _ = extract_file(_virtual_name(resource.scanner), resource.scanner.text.encode("utf-8"))
    children: list[Reference] = []
    chain = (*parent.pulled_in_by, parent.target)
    for item in found:
        if not (item.role in RECORDED_ROLES or item.via in PLUGIN_VIAS) or not item.external:
            continue
        if (item.kind, item.target) in known:
            continue
        known.add((item.kind, item.target))
        children.append(replace(item, span=parent.span, direct=False, pulled_in_by=chain))
    return children


def _virtual_name(fetched: Fetched) -> str:
    """A file name the extractor reads the fetched text by: the address's own name, or one from its type."""
    name = posixpath.basename(urlsplit(fetched.final_url or fetched.url).path) or "index"
    if "." in name:
        return name
    content_type = fetched.content_type or ""
    if "json" in content_type:
        return f"{name}.json"
    if "sh" in content_type.rsplit("/", 1)[-1]:
        return f"{name}.sh"
    return f"{name}.md"


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()
