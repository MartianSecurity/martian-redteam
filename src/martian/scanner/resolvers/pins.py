"""Pin verification and mutable references (MartianSecurity/martian-notes#439).

A pin that is requested and never verified is not a pin: CVE-2026-86063 let a branch named like a
pinned commit id replace the commit, and release tags have been moved to other commits in real
incidents. For a GitHub repository reference that names a ref, and that the agent or a client acts
on (instruction source, executed code, dependency), the GitHub resolver calls :func:`verify`:

- A full commit id: the commit must exist in the repository (``/commits/{sha}``); no branch or tag may
  carry its name (``/git/matching-refs``); and it must be on the default branch (``/compare``) or a
  tagged commit, since a commit pushed to a fork is reachable through the parent's name. A commit that
  passes all three is reported as a verified pin.
- A tag or branch: read what it points at today (an annotated tag is followed to its commit). Both
  can move, so the reference is reported as mutable; a tag that points elsewhere than an earlier scan
  stored is reported as moved.

Every question is a supporting one (``Session.ask_if_allowed``): when it is not sent, the pin is "not
checked" in the facts, never verified.

Offline, :func:`offline_pin_findings` reports what needs no request: a repository a client runs at a
ref that is not a commit, a commit pin on a Git host not known to refuse branches named like commits,
and a client version known to check pins out without verifying them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from typing import Any
from urllib.parse import quote

from martian.scanner.artifacts import PinState, Reference, ReferenceKind, ReferenceRole
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, EvidenceKind, Finding
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.references.specs import is_commit
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.base import ResolveContext
from martian.scanner.resolvers.model import FactValue
from martian.scanner.resolvers.pinning import CLIENT_RUN
from martian.scanner.resolvers.session import Exchange, Session

API = "https://api.github.com"
ACTED_ON = frozenset({ReferenceRole.INSTRUCTION_SOURCE, ReferenceRole.EXECUTED_CODE, ReferenceRole.DEPENDENCY})
_ABBREVIATED = re.compile(r"^[0-9a-f]{7,39}$")


@dataclass
class PinCheck:
    receipts: list[Evidence] = field(default_factory=list)
    facts: dict[str, FactValue] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)


@cache
def _data() -> Mapping[str, Any]:
    loaded: Mapping[str, Any] = json.loads(
        resources.files("martian.scanner.resolvers").joinpath("data/pin-bypass.json").read_text("utf-8")
    )
    return loaded


def refusing_hosts() -> frozenset[str]:
    return frozenset(str(item["host"]) for item in _data()["hosts_refusing_commit_named_refs"])


def verify(
    reference: Reference, full_name: str, default_branch: str | None, session: Session, context: ResolveContext
) -> PinCheck:
    """Check the ref a GitHub repository reference names. Nothing is checked without a ref or for a link."""
    check = PinCheck()
    ref = reference.version
    if not ref or reference.role not in ACTED_ON:
        return check
    repo = "/".join(quote(part, safe="") for part in full_name.split("/", 1))
    if is_commit(ref):
        _commit(reference, repo, ref.lower(), default_branch, session, context, check)
    else:
        _named(reference, repo, ref, session, context, check)
    return check


def _ask(session: Session, url: str) -> Exchange | None:
    return session.ask_if_allowed("github", url)


def _json(exchange: Exchange) -> Any:
    try:
        return exchange.json() if exchange.status == 200 else None
    except ValueError:
        return None


def _commit(
    reference: Reference,
    repo: str,
    sha: str,
    default_branch: str | None,
    session: Session,
    context: ResolveContext,
    check: PinCheck,
) -> None:
    recheck = session.settings.recheck
    check.facts["ref_kind"] = "commit"
    found = _ask(session, f"{API}/repos/{repo}/commits/{sha}")
    if found is None or found.status not in {200, 404, 422}:
        if found is not None:
            check.receipts.append(session.receipt(found, f"Commit {sha[:12]} could not be read", recheck.unresolved))
        check.facts["pin_verified"] = None
        check.facts["pin"] = "not checked: the commit could not be read"
        return
    if found.status != 200:
        check.receipts.append(session.receipt(found, f"Commit {sha[:12]} is not in {repo}", recheck.ownership))
        check.facts["pin_verified"] = False
        message = f"{rules.PIN_COMMIT_MISSING.message} {repo} has no commit {sha}."
        check.findings.append(_finding(rules.PIN_COMMIT_MISSING, reference, context, message, check))
        return
    check.receipts.append(session.receipt(found, f"Commit {sha[:12]} exists in {repo}", recheck.ownership))
    shadows = []
    for kind in ("heads", "tags"):
        listed = _ask(session, f"{API}/repos/{repo}/git/matching-refs/{kind}/{sha}")
        refs = _json(listed) if listed is not None else None
        if listed is None or not isinstance(refs, list):
            check.facts["pin_verified"] = None
            check.facts["pin"] = f"not checked: the {kind} could not be listed"
            if listed is not None:
                check.receipts.append(session.receipt(listed, f"Refs named {sha[:12]} not read", recheck.unresolved))
            return
        named = [str(item.get("ref")) for item in refs if isinstance(item, Mapping)]
        exact = [name for name in named if name == f"refs/{kind}/{sha}"]
        summary = f"{'A ' + kind[:-1] if exact else 'No ' + kind[:-1]} named {sha[:12]}... in {repo}"
        check.receipts.append(session.receipt(listed, summary, recheck.mutable))
        shadows.extend(exact)
    if shadows:
        check.facts["pin_verified"] = False
        check.facts["shadowing_refs"] = ", ".join(shadows)
        message = f"{rules.PIN_SHADOWED.message} {repo} has {', '.join(shadows)}."
        check.findings.append(_finding(rules.PIN_SHADOWED, reference, context, message, check))
        return
    on_branch = None
    if default_branch:
        compared = _ask(session, f"{API}/repos/{repo}/compare/{quote(default_branch, safe='')}...{sha}")
        status = (_json(compared) or {}).get("status") if compared is not None else None
        if compared is not None:
            check.receipts.append(
                session.receipt(compared, f"{sha[:12]} against {default_branch}: {status}", recheck.mutable)
            )
        on_branch = status in {"identical", "behind"} if isinstance(status, str) else None
    check.facts["pin_on_default_branch"] = on_branch
    tagged = None
    if on_branch is False:
        tags = _ask(session, f"{API}/repos/{repo}/tags?per_page=100")
        listed_tags = _json(tags) if tags is not None else None
        if isinstance(listed_tags, list):
            tagged = any(
                isinstance(item, Mapping) and str((item.get("commit") or {}).get("sha", "")).lower() == sha
                for item in listed_tags
            )
            assert tags is not None
            check.receipts.append(
                session.receipt(tags, f"{sha[:12]} {'is' if tagged else 'is not'} a tagged commit", recheck.mutable)
            )
        check.facts["pin_tagged"] = tagged
    if on_branch is None or (on_branch is False and tagged is None):
        check.facts["pin_verified"] = None
        check.facts["pin"] = "not checked: whether the commit belongs to the repository could not be read"
        return
    if on_branch or tagged:
        check.facts["pin_verified"] = True
        check.facts["pin"] = (
            "verified: the commit exists, is on the default branch or a tag, and no ref carries its name"
        )
        return
    check.facts["pin_verified"] = False
    message = f"{rules.PIN_COMMIT_OUTSIDE.message} Default branch {default_branch}; the first 100 tags were listed."
    check.findings.append(_finding(rules.PIN_COMMIT_OUTSIDE, reference, context, message, check))


def _named(
    reference: Reference, repo: str, ref: str, session: Session, context: ResolveContext, check: PinCheck
) -> None:
    recheck = session.settings.recheck
    path = quote(ref, safe="/")
    for kind in ("tags", "heads"):
        listed = _ask(session, f"{API}/repos/{repo}/git/matching-refs/{kind}/{path}")
        refs = _json(listed) if listed is not None else None
        if listed is None or not isinstance(refs, list):
            check.facts["pin"] = f"not checked: the {kind} could not be listed"
            if listed is not None:
                check.receipts.append(session.receipt(listed, f"The ref {ref} could not be read", recheck.unresolved))
            return
        match = next(
            (item for item in refs if isinstance(item, Mapping) and item.get("ref") == f"refs/{kind}/{ref}"), None
        )
        if match is None:
            check.receipts.append(session.receipt(listed, f"No {kind[:-1]} named {ref}", recheck.mutable))
            continue
        target: Mapping[str, Any] = match["object"] if isinstance(match.get("object"), Mapping) else {}
        sha = str(target.get("sha", "")).lower()
        if kind == "tags" and target.get("type") == "tag":
            annotated = _ask(session, f"{API}/repos/{repo}/git/tags/{sha}")
            peeled = (_json(annotated) or {}).get("object") if annotated is not None else None
            if annotated is not None:
                check.receipts.append(session.receipt(annotated, f"Annotated tag {ref} read", recheck.mutable))
            sha = str(peeled.get("sha", "")).lower() if isinstance(peeled, Mapping) else ""
        what = "tag" if kind == "tags" else "branch"
        check.receipts.append(
            session.receipt(listed, f"{ref} is a {what} at {sha[:12] or 'an unread commit'}", recheck.mutable)
        )
        check.facts.update({"ref_kind": what, "ref_commit": sha or None, "pin_verified": False})
        check.facts["pin"] = f"mutable: a {what}"
        moves = "moves with every push to it" if what == "branch" else "can be moved to another commit by the owner"
        message = (
            f"{rules.PIN_MUTABLE.message} It names the {what} {ref}, at commit {sha or 'unknown'} today; a {what} "
            f"{moves}."
        )
        check.findings.append(_finding(rules.PIN_MUTABLE, reference, context, message, check))
        prior = context.prior.get(reference.target)
        if (
            what == "tag"
            and sha
            and prior is not None
            and prior.facts.get("ref") == ref
            and prior.facts.get("ref_kind") == "tag"
            and prior.facts.get("ref_commit") not in {None, sha}
        ):
            message = f"{rules.PIN_TAG_MOVED.message} {ref} pointed at {prior.facts['ref_commit']} then, {sha} now."
            check.findings.append(_finding(rules.PIN_TAG_MOVED, reference, context, message, check))
        check.facts["ref"] = ref
        return
    check.facts["ref"] = ref
    check.facts["ref_kind"] = "abbreviated commit" if _ABBREVIATED.match(ref.lower()) else "not found"
    check.facts["pin"] = "not checked: no tag or branch has this name"


def _finding(rule: RuleMeta, reference: Reference, context: ResolveContext, message: str, check: PinCheck) -> Finding:
    return rules.reference_finding(
        rule, reference, context.files, level=EvidenceLevel.RESOLVED, message=message, evidence=tuple(check.receipts)
    )


def offline_pin_findings(
    references: Sequence[Reference], files: Mapping[str, bytes], client_versions: Mapping[str, str] | None = None
) -> tuple[Finding, ...]:
    """Repository pins a client relies on, judged without a request (levels 0 and 2)."""
    findings: list[Finding] = []
    pinned_sources: list[Reference] = []
    seen: set[str] = set()
    for reference in references:
        if reference.kind is not ReferenceKind.GIT_REPOSITORY or reference.id in seen or reference.role not in ACTED_ON:
            continue
        seen.add(reference.id)
        client_run = reference.via in CLIENT_RUN
        if reference.pin is PinState.PINNED:
            pinned_sources.append(reference)
            host = reference.target.split("/", 1)[0].lower()
            if client_run and host not in refusing_hosts():
                receipt = Evidence(
                    kind=EvidenceKind.STRUCTURAL,
                    level=EvidenceLevel.STRUCTURAL,
                    summary=f"{host} is not on the list of Git hosts known to refuse branches named like commits.",
                )
                findings.append(
                    rules.reference_finding(
                        rules.PIN_HOST_ALLOWS_SHA_BRANCH,
                        reference,
                        files,
                        level=EvidenceLevel.STRUCTURAL,
                        message=f"{rules.PIN_HOST_ALLOWS_SHA_BRANCH.message} Host: {host}.",
                        evidence=(receipt,),
                    )
                )
        elif client_run:
            how = f"the ref {reference.version}" if reference.version else "no ref (the default branch)"
            findings.append(
                rules.reference_finding(
                    rules.REPOSITORY_UNPINNED,
                    reference,
                    files,
                    level=EvidenceLevel.INVENTORY,
                    message=f"{rules.REPOSITORY_UNPINNED.message} It names {how}.",
                )
            )
    for client in _data()["clients"]:
        version = (client_versions or {}).get(str(client["client"]))
        if version is None or not pinned_sources or not _older(version, str(client["fixed"])):
            continue
        receipt = Evidence(
            kind=EvidenceKind.STRUCTURAL,
            level=EvidenceLevel.STRUCTURAL,
            summary=f"{client['name']} {version} is older than {client['fixed']}, the first that verifies pins.",
            source=str(client["source"]),
        )
        for reference in pinned_sources:
            message = (
                f"{rules.PIN_CLIENT_UNVERIFIED.message} {client['name']} {version} is in use; {client['advisory']} is "
                f"fixed in {client['fixed']}."
            )
            findings.append(
                rules.reference_finding(
                    rules.PIN_CLIENT_UNVERIFIED,
                    reference,
                    files,
                    level=EvidenceLevel.STRUCTURAL,
                    message=message,
                    evidence=(receipt,),
                )
            )
    return tuple(findings)


def _older(version: str, fixed: str) -> bool:
    def parts(text: str) -> tuple[int, ...]:
        return tuple(int(item) for item in re.findall(r"\d+", text)[:4])

    return parts(version) < parts(fixed)
