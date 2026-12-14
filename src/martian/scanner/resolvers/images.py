"""Container images: does the image exist on its registry, and can its tag move? (MartianSecurity/martian-notes#441)

An image reference (``docker run``, ``FROM``, ``image:``) is asked about over the OCI distribution
API: ``HEAD /v2/{repository}/manifests/{tag or digest}``. A registry that asks for a token with a
``WWW-Authenticate: Bearer`` challenge gets an anonymous pull token from the realm it names, only
when that realm is on the registry's own domain (``auth.docker.io`` for Docker Hub), so a
registry named by a scanned file cannot send the scanner elsewhere. No credentials are sent.

- 200: the image exists; the digest the tag points at today is a fact, and a tag that points at a
  different digest than an earlier scan stored is reported as moved.
- 404: the image or tag does not exist.
- Docker Hub answers an image that does not exist as if it were private. There the Hub's own API is
  asked whether the repository and its namespace exist; a namespace nobody has registered is
  reported as claimable.

A tag is mutable whatever it names; an image not pinned by digest is a level-0 fact reported offline
(``unpinned_image_findings``). An image that could not be checked is not a finding (plan section
4, step 7); it is unresolved in the coverage.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import quote, urlencode, urlsplit

from martian.scanner.artifacts import Reference, ReferenceKind, ReferenceRole
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import Evidence, Finding
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.resolvers import rules
from martian.scanner.resolvers.base import Outcome, ResolveContext
from martian.scanner.resolvers.http import NoSuchHost, Reason
from martian.scanner.resolvers.lookalike import registrable
from martian.scanner.resolvers.model import FactValue, Resolution, ResolutionState
from martian.scanner.resolvers.pinning import CLIENT_RUN
from martian.scanner.resolvers.session import Exchange, Session, reason_for_status

MANIFEST_ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
    )
)
DOCKER_HUB = "docker.io"
_HUB_API = "https://hub.docker.com/v2"
_CHALLENGE = re.compile(r'\b(\w+)="([^"]*)"')
BUILD_VIAS = frozenset({"dockerfile", "compose"})


@dataclass(frozen=True)
class ImageName:
    registry: str
    repository: str
    tag: str | None
    digest: str | None

    @property
    def api(self) -> str:
        return "https://registry-1.docker.io" if self.registry == DOCKER_HUB else f"https://{self.registry}"

    @property
    def reference(self) -> str:
        return self.digest or self.tag or "latest"


def parse_image(name: str, version: str | None) -> ImageName:
    parts = name.split("/")
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        registry, repository = parts[0].lower(), "/".join(parts[1:])
    else:
        registry, repository = DOCKER_HUB, name
    if registry in {"index.docker.io", "registry-1.docker.io", "registry.hub.docker.com"}:
        registry = DOCKER_HUB
    if registry == DOCKER_HUB and "/" not in repository:
        repository = f"library/{repository}"
    digest = version if version and version.startswith("sha256:") else None
    tag = None if digest else version
    return ImageName(registry, repository, tag, digest)


class ImageResolver:
    name = "oci"

    def accepts(self, reference: Reference) -> bool:
        return reference.kind is ReferenceKind.CONTAINER_IMAGE and bool(reference.name)

    def resolve(self, reference: Reference, session: Session, context: ResolveContext) -> Outcome:
        assert reference.name is not None
        image = parse_image(reference.name, reference.version)
        recheck = session.settings.recheck
        receipts: list[Evidence] = []
        facts: dict[str, FactValue] = {
            "registry": image.registry,
            "repository": image.repository,
            "tag": image.tag or ("latest (implied)" if image.digest is None else None),
        }
        url = f"{image.api}/v2/{image.repository}/manifests/{quote(image.reference, safe=':')}"
        exchange = session.ask(self.name, url, method="HEAD", headers={"Accept": MANIFEST_ACCEPT})
        if exchange.status == 401:
            token = self._token(exchange, image, session, receipts)
            if token is not None:
                exchange = session.ask(
                    self.name,
                    url,
                    method="HEAD",
                    headers={"Accept": MANIFEST_ACCEPT, "Authorization": f"Bearer {token}"},
                )
        label = f"{image.registry}/{image.repository}:{image.reference}"
        if isinstance(exchange.error, NoSuchHost):
            receipts.append(
                session.receipt(exchange, f"The registry {image.registry} has no address", recheck.ownership)
            )
            return self._missing(
                reference, context, receipts, facts, f"The registry host {image.registry} does not resolve."
            )
        if exchange.error is not None:
            receipts.append(session.receipt(exchange, f"{label} could not be asked about", recheck.unresolved))
            return _outcome(
                reference, ResolutionState.UNRESOLVED, receipts, facts, exchange.error.reason, exchange.error.detail
            )
        status = exchange.status or 0
        if status == 200:
            digest = exchange.response.header("docker-content-digest") if exchange.response is not None else None
            facts["digest"] = digest
            if image.digest is not None:
                facts["pin_verified"] = True
            receipts.append(
                session.receipt(exchange, f"{label} exists" + (f", digest {digest}" if digest else ""), recheck.mutable)
            )
            findings = self._moved(reference, context, image, digest, receipts)
            return _outcome(reference, ResolutionState.RESOLVED, receipts, facts, findings=findings)
        if status == 404:
            receipts.append(session.receipt(exchange, f"{label} is not on the registry", recheck.ownership))
            return self._missing(
                reference, context, receipts, facts, f"{image.registry} has no {image.repository}:{image.reference}."
            )
        if status == 401 and image.registry == DOCKER_HUB:
            receipts.append(session.receipt(exchange, f"{label} is not public", recheck.unresolved))
            return self._hub(reference, image, session, context, receipts, facts)
        receipts.append(session.receipt(exchange, f"{label} answered {status}", recheck.unresolved))
        return _outcome(
            reference, ResolutionState.UNRESOLVED, receipts, facts, reason_for_status(exchange), f"HTTP {status}"
        )

    def _token(self, challenge: Exchange, image: ImageName, session: Session, receipts: list[Evidence]) -> str | None:
        """An anonymous pull token from the realm the registry names, when the realm is on its own domain."""
        header = challenge.response.header("www-authenticate") if challenge.response is not None else None
        if not header or not header.lower().startswith("bearer "):
            return None
        fields = dict(_CHALLENGE.findall(header))
        realm = fields.get("realm", "")
        host = (urlsplit(realm).hostname or "").lower()
        registry_host = urlsplit(image.api).hostname or ""
        if urlsplit(realm).scheme != "https" or registrable(host) != registrable(registry_host):
            return None
        query = {"scope": f"repository:{image.repository}:pull"}
        if fields.get("service"):
            query["service"] = fields["service"]
        answer = session.ask(self.name, f"{realm}?{urlencode(sorted(query.items()))}")
        recheck = session.settings.recheck
        summary = f"{host} {'issued' if answer.status == 200 else 'refused'} an anonymous pull token"
        receipts.append(
            session.receipt(answer, summary, recheck.unresolved if answer.status != 200 else recheck.mutable)
        )
        try:
            data = answer.json() if answer.status == 200 else None
        except ValueError:
            data = None
        token = (data.get("token") or data.get("access_token")) if isinstance(data, Mapping) else None
        return str(token) if token else None

    def _hub(
        self,
        reference: Reference,
        image: ImageName,
        session: Session,
        context: ResolveContext,
        receipts: list[Evidence],
        facts: dict[str, FactValue],
    ) -> Outcome:
        """Docker Hub hides a missing image behind a sign-in: ask the Hub whether it and its namespace exist."""
        recheck = session.settings.recheck
        namespace, _, repo = image.repository.partition("/")
        listing = session.ask(
            "docker-hub", f"{_HUB_API}/repositories/{quote(namespace, safe='')}/{quote(repo, safe='')}/"
        )
        if listing.status == 200:
            receipts.append(
                session.receipt(listing, f"Docker Hub has {image.repository}, but not this tag", recheck.ownership)
            )
            return self._missing(
                reference, context, receipts, facts, f"Docker Hub has no tag {image.reference} of {image.repository}."
            )
        if listing.status != 404:
            receipts.append(session.receipt(listing, "Docker Hub did not answer", recheck.unresolved))
            return _outcome(
                reference, ResolutionState.UNRESOLVED, receipts, facts, Reason.SIGN_IN_REQUIRED, "not public"
            )
        receipts.append(session.receipt(listing, f"Docker Hub has no public {image.repository}", recheck.ownership))
        registered = None
        for kind in ("orgs", "users"):
            owner = session.ask("docker-hub", f"{_HUB_API}/{kind}/{quote(namespace, safe='')}/")
            if owner.status == 404:
                receipts.append(session.receipt(owner, f"Docker Hub has no {kind[:-1]} {namespace}", recheck.ownership))
                registered = False if registered is None else registered
                continue
            if owner.status is not None and owner.status < 400:
                receipts.append(
                    session.receipt(owner, f"Docker Hub has the {kind[:-1]} {namespace}", recheck.ownership)
                )
                registered = True
                break
            receipts.append(session.receipt(owner, f"Whether {namespace} exists was not read", recheck.unresolved))
            registered = None
            break
        facts["namespace_registered"] = registered
        if registered is False:
            message = (
                f"{rules.IMAGE_NAMESPACE_CLAIMABLE.message} Namespace: {namespace}. {rules.ROLE_WORDS[reference.role]}"
            )
            finding = _finding(rules.IMAGE_NAMESPACE_CLAIMABLE, reference, context, message, receipts)
            return _outcome(reference, ResolutionState.DOES_NOT_EXIST, receipts, facts, findings=[finding])
        detail = "not public: it does not exist or is private, and its namespace exists"
        return _outcome(reference, ResolutionState.UNRESOLVED, receipts, facts, Reason.SIGN_IN_REQUIRED, detail)

    def _missing(
        self,
        reference: Reference,
        context: ResolveContext,
        receipts: list[Evidence],
        facts: dict[str, FactValue],
        what: str,
    ) -> Outcome:
        finding = _finding(rules.IMAGE_MISSING, reference, context, f"{rules.IMAGE_MISSING.message} {what}", receipts)
        return _outcome(reference, ResolutionState.DOES_NOT_EXIST, receipts, facts, findings=[finding])

    def _moved(
        self,
        reference: Reference,
        context: ResolveContext,
        image: ImageName,
        digest: str | None,
        receipts: list[Evidence],
    ) -> list[Finding]:
        prior = context.prior.get(reference.target)
        if prior is None or image.digest is not None or digest is None:
            return []
        before = prior.facts.get("digest")
        same_tag = prior.facts.get("tag") == (image.tag or "latest (implied)")
        if not same_tag or before in {None, digest}:
            return []
        message = f"{rules.IMAGE_TAG_MOVED.message} {image.reference}: {before} then, {digest} now."
        return [_finding(rules.IMAGE_TAG_MOVED, reference, context, message, receipts)]


def unpinned_image_findings(references: Sequence[Reference], files: Mapping[str, bytes]) -> tuple[Finding, ...]:
    """Images a client or a build pulls by tag, not by digest (level 0). Images in prose are not findings."""
    findings: list[Finding] = []
    seen: set[str] = set()
    for reference in references:
        if (
            reference.kind is not ReferenceKind.CONTAINER_IMAGE
            or reference.id in seen
            or reference.role not in {ReferenceRole.EXECUTED_CODE, ReferenceRole.DEPENDENCY}
            or (reference.via not in CLIENT_RUN and reference.via not in BUILD_VIAS)
            or (reference.version or "").startswith("sha256:")
        ):
            continue
        seen.add(reference.id)
        how = f"the tag {reference.version}" if reference.version else "no tag, so latest"
        message = f"{rules.IMAGE_UNPINNED.message} {reference.name} names {how}."
        findings.append(
            rules.reference_finding(
                rules.IMAGE_UNPINNED, reference, files, level=EvidenceLevel.INVENTORY, message=message
            )
        )
    return tuple(findings)


def _finding(
    rule: RuleMeta, reference: Reference, context: ResolveContext, message: str, receipts: list[Evidence]
) -> Finding:
    return rules.reference_finding(
        rule, reference, context.files, level=EvidenceLevel.RESOLVED, message=message, evidence=tuple(receipts)
    )


def _outcome(
    reference: Reference,
    state: ResolutionState,
    receipts: list[Evidence],
    facts: dict[str, FactValue],
    reason: Reason | None = None,
    detail: str | None = None,
    *,
    findings: list[Finding] | None = None,
) -> Outcome:
    resolution = Resolution(
        reference.id,
        state,
        resolver=ImageResolver.name,
        reason=reason,
        detail=detail,
        receipts=tuple(receipts),
        facts=dict(facts),
        checked_at=receipts[0].observed_at,
        next_check_at=min((item.next_check_at for item in receipts if item.next_check_at is not None), default=None),
    )
    return Outcome(resolution, tuple(findings or ()))
