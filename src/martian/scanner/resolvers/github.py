"""GitHub resolver: deleted, renamed and re-registered owners (MartianSecurity/martian-notes#435).

For a repository reference (``git clone``, a plugin source, a ``github.com`` or
``raw.githubusercontent.com`` URL) it asks the REST API, unauthenticated unless a token is
configured for ``github``:

1. ``GET /repos/{owner}/{repo}``. A redirect is a renamed or transferred repository; each hop is
   asked separately and gets a receipt, and only hops on ``api.github.com`` are followed.
2. ``GET /users/{owner}`` for the owner the repository has now, for its id and creation time.
3. When the repository was not found, or the URL redirected away from the owner it names,
   ``GET /users/{old owner}`` says whether that owner name is registered.

GitHub frees a username 90 days after the account is deleted and at once after a rename, and it
does not expose names it retired. So "unregistered" is reported as "can be claimed" with that
caveat.

Two identities are kept as facts, because after a transfer or a rename they are different accounts:

- ``owner_id`` (with ``repo_id``): the account that owns the repository the URL lands on;
- ``named_owner_id``, or ``named_owner_registered: false``: the account that holds the owner name written
  in the URL, or that no account holds it. Without a redirect it is the repository's owner.

A change is reported only from two successful answers about the same identity: this check's and the last
answered check's facts (``PriorState``). The repository's owner id against the stored repository owner id,
the repository id against the stored repository id, and the name's holder against the stored holder of
that name. A fact that is missing, not a positive whole number, or of the other identity is no basis for a
change; neither is the time a reference was first seen (it may never have been answered). A request that
got no answer, such as a rate-limited one, adds no fact (MartianSecurity/martian-notes#569).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any
from urllib.parse import quote, urlsplit

from martian.scanner.artifacts import Reference, ReferenceKind
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Finding
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.references.specs import GITHUB_SITE_PATHS, github_repository
from martian.scanner.resolvers import pins, rules
from martian.scanner.resolvers.base import Outcome, PriorState, ResolveContext
from martian.scanner.resolvers.http import Reason
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState
from martian.scanner.resolvers.session import Exchange, Session, reason_for_status

API = "https://api.github.com"
_HOSTS = {"github.com", "www.github.com", "raw.githubusercontent.com", "codeload.github.com"}


def owner_and_repo(reference: Reference) -> tuple[str, str] | None:
    if reference.kind is ReferenceKind.GIT_REPOSITORY and reference.target.startswith("github.com/"):
        owner, repo = reference.target.split("/", 2)[1:]
        # A page of the site is no account: nothing is asked about an owner that cannot exist.
        return None if owner.lower() in GITHUB_SITE_PATHS else (owner, repo)
    if reference.kind not in {ReferenceKind.URL, ReferenceKind.CLOUD_HOST}:
        return None
    try:
        parts = urlsplit(reference.target)
    except ValueError:
        return None
    if (parts.hostname or "").lower() not in _HOSTS:
        return None
    segments = [segment for segment in parts.path.split("/") if segment]
    if len(segments) < 2:
        return None
    spec = github_repository(f"https://github.com/{segments[0]}/{segments[1]}")
    return (spec.owner, spec.repo) if spec is not None else None


class GitHubResolver:
    name = "github"

    def accepts(self, reference: Reference) -> bool:
        return owner_and_repo(reference) is not None

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        located = owner_and_repo(reference)
        assert located is not None
        owner, repo = located
        recheck = session.settings.recheck
        receipts: list[Evidence] = []
        exchange = session.ask(self.name, f"{API}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}")
        hops = 0
        while exchange.status in {301, 302, 307, 308}:
            location = exchange.response.header("location") if exchange.response is not None else None
            receipts.append(session.receipt(exchange, f"{owner}/{repo} redirects, hop {hops + 1}", recheck.ownership))
            hops += 1
            if not location or not location.startswith(f"{API}/") or hops > session.settings.max_redirects:
                return _unresolved(
                    reference, receipts, Reason.TOO_MANY_REDIRECTS if location else Reason.UNEXPECTED_ANSWER
                )
            exchange = session.ask(self.name, location)

        if exchange.error is not None:
            receipts.append(session.receipt(exchange, f"{owner}/{repo} could not be asked about", recheck.unresolved))
            return _unresolved(reference, receipts, exchange.error.reason, exchange.error.detail)
        if exchange.status == 404:
            receipts.append(session.receipt(exchange, f"Repository {owner}/{repo} was not found", recheck.ownership))
            return self._not_found(reference, owner, repo, session, context, receipts)
        if exchange.status != 200:
            receipts.append(session.receipt(exchange, f"{owner}/{repo} did not answer", recheck.unresolved))
            return _unresolved(reference, receipts, reason_for_status(exchange))
        try:
            data = exchange.json()
            repo_id = _identity(data["id"])
            full_name = str(data["full_name"])
            current_owner = str(data["owner"]["login"])
            owner_id = _identity(data["owner"]["id"])
        except (ValueError, KeyError, TypeError):
            repo_id = owner_id = None
        if repo_id is None or owner_id is None:
            receipts.append(
                session.receipt(exchange, f"{owner}/{repo} answered in an unexpected shape", recheck.unresolved)
            )
            return _unresolved(reference, receipts, Reason.UNEXPECTED_ANSWER)
        receipts.append(session.receipt(exchange, f"Repository {full_name} exists (id {repo_id})", recheck.ownership))
        facts: dict[str, FactValue] = {
            "repo_id": repo_id,
            "full_name": full_name,
            "owner_login": current_owner,
            "owner_id": owner_id,
            "archived": bool(data.get("archived", False)),
        }
        user = session.ask_if_allowed(self.name, f"{API}/users/{quote(current_owner, safe='')}")
        owner_created = _created(user) if user is not None else None
        if user is None:
            facts["owner_created_at"] = None
        elif owner_created is not None:
            facts["owner_created_at"] = owner_created.isoformat()
            receipts.append(
                session.receipt(user, f"Owner {current_owner} was created {owner_created.date()}", recheck.ownership)
            )
        else:
            receipts.append(
                session.receipt(user, f"Owner {current_owner}'s creation time could not be read", recheck.unresolved)
            )

        findings: list[Finding] = []
        moved = hops > 0 or current_owner.lower() != owner.lower()
        if moved:
            facts["redirected_from"] = f"{owner}/{repo}"
        if current_owner.lower() != owner.lower():
            findings.extend(self._old_owner(reference, owner, full_name, facts, session, context, receipts))
        else:
            # The name in the URL is the repository owner's.
            facts["named_owner_registered"] = True
            facts["named_owner_id"] = owner_id
        if not findings:
            findings.extend(self._compare(reference, context, facts, owner_created, receipts))
        default_branch = data.get("default_branch")
        pin = pins.verify(reference, full_name, str(default_branch) if default_branch else None, session, context)
        receipts.extend(pin.receipts)
        facts.update(pin.facts)
        findings.extend(pin.findings)
        resolution = Resolution(
            reference.id,
            ResolutionState.RESOLVED,
            resolver=self.name,
            receipts=tuple(receipts),
            facts=facts,
            checked_at=receipts[0].observed_at,
            next_check_at=min(item.next_check_at for item in receipts if item.next_check_at is not None),
        )
        return Outcome(resolution, tuple(_refresh(findings, receipts)))

    def _not_found(
        self,
        reference: Reference,
        owner: str,
        repo: str,
        session: Session,
        context: ResolveContext,
        receipts: list[Evidence],
    ) -> Outcome:
        recheck = session.settings.recheck
        user = session.ask(self.name, f"{API}/users/{quote(owner, safe='')}")
        facts: dict[str, FactValue] = {"owner_login": owner}
        if user.status == 404:
            receipts.append(session.receipt(user, f"The owner name {owner} is not registered", recheck.ownership))
            facts["owner_registered"] = False
            facts["named_owner_registered"] = False
            message = (
                f"{rules.GITHUB_OWNER_MISSING.message} {rules.ROLE_WORDS[reference.role]} {rules.RETIRED_NAME_CAVEAT}"
            )
            finding = rules.reference_finding(
                rules.GITHUB_OWNER_MISSING,
                reference,
                context.files,
                level=EvidenceLevel.RESOLVED,
                message=message,
                evidence=tuple(receipts),
            )
        else:
            created = _created(user)
            holder = _user_id(user)
            if user.status == 200:
                facts["owner_registered"] = True
                if holder is not None:
                    facts["named_owner_registered"] = True
                    facts["named_owner_id"] = holder
                summary = f"The owner {owner} exists" + (f", created {created.date()}" if created else "")
                receipts.append(session.receipt(user, summary, recheck.ownership))
                message = rules.GITHUB_REPO_MISSING.message
            else:
                receipts.append(
                    session.receipt(user, f"Whether {owner} is registered could not be read", recheck.unresolved)
                )
                message = "The repository was not found. Whether the owner name is registered could not be checked."
            finding = rules.reference_finding(
                rules.GITHUB_REPO_MISSING,
                reference,
                context.files,
                level=EvidenceLevel.RESOLVED,
                message=f"{message} {rules.ROLE_WORDS[reference.role]}",
                evidence=tuple(receipts),
            )
        resolution = Resolution(
            reference.id,
            ResolutionState.DOES_NOT_EXIST,
            resolver=self.name,
            receipts=tuple(receipts),
            facts=facts,
            checked_at=receipts[0].observed_at,
            next_check_at=min(item.next_check_at for item in receipts if item.next_check_at is not None),
        )
        return Outcome(resolution, (finding,))

    def _old_owner(
        self,
        reference: Reference,
        old_owner: str,
        full_name: str,
        facts: dict[str, FactValue],
        session: Session,
        context: ResolveContext,
        receipts: list[Evidence],
    ) -> list[Finding]:
        """The URL names an owner the repository no longer has: is that owner name free, or someone else's?

        Whoever holds the old name is kept as the ``named_owner`` facts and compared with the holder the last
        answered check stored for the same name, never with the repository's owner (another account)."""
        recheck = session.settings.recheck
        user = session.ask(self.name, f"{API}/users/{quote(old_owner, safe='')}")
        if user.status == 404:
            receipts.append(
                session.receipt(user, f"The old owner name {old_owner} is not registered", recheck.ownership)
            )
            facts["named_owner_registered"] = False
            message = (
                f"{rules.GITHUB_REDIRECT_CLAIMABLE.message} It redirects to {full_name}. "
                f"{rules.ROLE_WORDS[reference.role]} {rules.RETIRED_NAME_CAVEAT}"
            )
            return [
                rules.reference_finding(
                    rules.GITHUB_REDIRECT_CLAIMABLE,
                    reference,
                    context.files,
                    level=EvidenceLevel.RESOLVED,
                    message=message,
                    evidence=tuple(receipts),
                )
            ]
        old_id = _user_id(user)
        if user.status != 200 or old_id is None:
            receipts.append(
                session.receipt(user, f"Whether {old_owner} is registered could not be read", recheck.unresolved)
            )
            facts["named_owner"] = f"not checked: {_why(user).value}"
            return []
        created = _created(user)
        receipts.append(
            session.receipt(user, f"The old owner name {old_owner} is registered (id {old_id})", recheck.ownership)
        )
        facts["named_owner_registered"] = True
        facts["named_owner_id"] = old_id
        change = _name_change(context.prior.get(reference.target), old_owner, old_id, created)
        if change is None:
            # A transfer: the old name is held by the account that held it at the last answered check, or
            # there is no answered check to compare with. Kept as facts, not a finding.
            return []
        message = (
            f"This URL redirects to {full_name}. {change}, and that account can create this repository and "
            f"capture the clone. {rules.ROLE_WORDS[reference.role]}"
        )
        return [_finding(rules.GITHUB_OWNER_CHANGED, reference, context, message, receipts)]

    def _compare(
        self,
        reference: Reference,
        context: ResolveContext,
        facts: Mapping[str, FactValue],
        owner_created: datetime | None,
        receipts: list[Evidence],
    ) -> list[Finding]:
        """Compare with what the last answered check stored, identity by identity. The same ids give nothing."""
        prior = context.prior.get(reference.target)
        if prior is None:
            return []
        owner_id, repo_id = facts["owner_id"], facts["repo_id"]
        stored_owner = _identity(prior.facts.get("owner_id"))
        stored_repo = _identity(prior.facts.get("repo_id"))
        if stored_owner is not None and stored_owner != owner_id:
            message = (
                f"{rules.GITHUB_OWNER_CHANGED.message} Owner id {stored_owner} then, {owner_id} now. "
                f"{rules.ROLE_WORDS[reference.role]}"
            )
            return [_finding(rules.GITHUB_OWNER_CHANGED, reference, context, message, receipts)]
        named_id = _identity(facts.get("named_owner_id"))
        if named_id is not None:
            change = _name_change(prior, str(facts["owner_login"]), named_id, owner_created)
            if change is not None:
                message = f"{rules.GITHUB_OWNER_CHANGED.message} {change}. {rules.ROLE_WORDS[reference.role]}"
                return [_finding(rules.GITHUB_OWNER_CHANGED, reference, context, message, receipts)]
        if stored_repo is not None and stored_repo != repo_id:
            message = f"{rules.GITHUB_REPO_REPLACED.message} Repository id {stored_repo} then, {repo_id} now."
            return [_finding(rules.GITHUB_REPO_REPLACED, reference, context, message, receipts)]
        return []


def _stored_name_holder(prior: PriorState) -> tuple[bool, int | None] | None:
    """Who held the owner name in the URL at the last answered check: (registered, account id), or ``None``
    when that check said nothing comparable about the name.

    ``named_owner_*`` facts say it directly. Facts stored before they existed still say it in two cases: a
    not-found answer (``owner_registered: false``), and a repository reached without a redirect, whose
    ``owner_id`` is the holder of the name. After a redirect, ``owner_id`` is another account's."""
    facts = prior.facts
    named = _identity(facts.get("named_owner_id"))
    if named is not None:
        return True, named
    if facts.get("named_owner_registered") is False or facts.get("owner_registered") is False:
        return False, None
    legacy = _identity(facts.get("owner_id"))
    if legacy is not None and "redirected_from" not in facts:
        return True, legacy
    return None


def _name_change(prior: PriorState | None, name: str, holder: int, created: datetime | None) -> str | None:
    """How the holder of ``name`` differs from the last answered check, or ``None`` when it does not or there
    is nothing comparable."""
    stored = _stored_name_holder(prior) if prior is not None else None
    if stored is None:
        return None
    registered, then = stored
    when = f", created {created.date()}" if created is not None else ""
    if not registered:
        return f"The owner name {name} was not registered at the last check and is now held by account {holder}{when}"
    if then != holder:
        return f"The owner name {name} was held by account {then} at the last check and is account {holder} now{when}"
    return None


def _finding(
    rule: RuleMeta,
    reference: Reference,
    context: ResolveContext,
    message: str,
    receipts: list[Evidence],
) -> Finding:
    return rules.reference_finding(
        rule,
        reference,
        context.files,
        level=EvidenceLevel.RESOLVED,
        message=message,
        evidence=tuple(receipts),
    )


def _refresh(findings: list[Finding], receipts: list[Evidence]) -> list[Finding]:
    """Give every finding the full set of receipts gathered, including those taken after it was made."""
    from dataclasses import replace

    return [replace(finding, evidence=tuple(receipts)) for finding in findings]


def _created(exchange: Exchange) -> datetime | None:
    if exchange.status != 200:
        return None
    try:
        data: Any = exchange.json()
        return datetime.fromisoformat(str(data["created_at"]).replace("Z", "+00:00"))
    except (ValueError, KeyError, TypeError):
        return None


def _identity(value: Any) -> int | None:
    """A GitHub account or repository id: a positive whole number. Anything else (missing, zero, a flag, text)
    is no identity, and nothing is compared with it."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _user_id(exchange: Exchange) -> int | None:
    if exchange.status != 200:
        return None
    try:
        return _identity(exchange.json()["id"])
    except (ValueError, KeyError, TypeError):
        return None


def _why(exchange: Exchange) -> Reason:
    if exchange.error is not None:
        return exchange.error.reason
    if exchange.status == 200:
        return Reason.UNEXPECTED_ANSWER
    return reason_for_status(exchange)


def _unresolved(reference: Reference, receipts: list[Evidence], reason: Reason, detail: str | None = None) -> Outcome:
    resolution = Resolution(
        reference.id,
        ResolutionState.UNRESOLVED,
        resolver=GitHubResolver.name,
        reason=reason,
        detail=detail,
        receipts=tuple(receipts),
        checked_at=receipts[0].observed_at if receipts else None,
        next_check_at=min((item.next_check_at for item in receipts if item.next_check_at is not None), default=None),
    )
    return Outcome(resolution)
