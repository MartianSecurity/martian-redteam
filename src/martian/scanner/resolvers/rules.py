"""The findings the references and resolve stages report, and how a finding is placed on a reference.

Wording follows plan section 4, step 2: a finding states what was observed at the time and place in
its receipt, and that a name can be claimed, never that anyone has claimed it or will (decision A15).
Severity follows the severity policy (``martian.scanner.findings.severity``, MartianSecurity/martian-notes#405):
:func:`reference_finding` reads it from the role of the reference and the reach of the rule, so a missing
name the agent is told to install, run or obey is high (``S2``) and the same name as a link is ``S4``. A
rule's declared severity is the table's for an instruction source, the most it reports.

``RESOLVER_RULES`` is the declaration of every rule here; ``tests/test_resolver_rules.py`` runs
``check_rule_pack`` over it together with ``martian.scanner.rules.RULE_PACK``.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from martian.scanner.artifacts import Reference, ReferenceRole
from martian.scanner.findings.categories import Category
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_EXCERPT, MAX_TEXT, Evidence, Finding, Severity
from martian.scanner.findings.rule_meta import RuleMeta
from martian.scanner.findings.severity import REFERENCE_SEVERITY, RULE_REACH, rule_severity

ROLE_WORDS: Mapping[ReferenceRole, str] = {
    ReferenceRole.INSTRUCTION_SOURCE: "The agent is told to read and follow it.",
    ReferenceRole.EXECUTED_CODE: "It is run.",
    ReferenceRole.DEPENDENCY: "It is installed.",
    ReferenceRole.DATA: "It is read as input.",
    ReferenceRole.LINK: "It is only cited.",
}

RETIRED_NAME_CAVEAT = (
    "GitHub does not say whether a name was retired: a retired name looks free and cannot be registered, "
    "so this check cannot tell the two apart."
)

GITHUB_OWNER_MISSING = RuleMeta(
    rule_id="REF-GITHUB-OWNER-MISSING",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Repository not found; the owner name is unregistered",
    message=(
        "Repository not found. The owner name is unregistered, so anyone can register it, create this "
        "repository and serve whatever every clone and install of it receives."
    ),
    fix="Point at a repository that exists under an owner you trust, pinned to a commit, or vendor the code.",
)
GITHUB_REPO_MISSING = RuleMeta(
    rule_id="REF-GITHUB-REPO-MISSING",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S3,
    max_level=EvidenceLevel.RESOLVED,
    title="Repository not found under an existing owner",
    message=(
        "The owner exists but the repository was not found: it was deleted, renamed without a redirect, or is "
        "private. Only the owner can create it again."
    ),
    fix="Point at the repository's current address, pinned to a commit, or remove the reference.",
)
GITHUB_REDIRECT_CLAIMABLE = RuleMeta(
    rule_id="REF-GITHUB-REDIRECT-CLAIMABLE",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Repository URL redirects from an owner name that can be claimed",
    message=(
        "This URL redirects. The old owner name can be claimed, which would capture the clone: whoever "
        "registers it and creates the repository replaces the redirect."
    ),
    fix="Use the repository's current address, pinned to a commit.",
)
GITHUB_OWNER_CHANGED = RuleMeta(
    rule_id="REF-GITHUB-OWNER-CHANGED",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Repository owner is not the account it was when first seen",
    message="The owner name now belongs to a different account than the one this reference was first seen with.",
    fix="Review the repository under its current owner before trusting it again, and pin to a reviewed commit.",
)
GITHUB_REPO_REPLACED = RuleMeta(
    rule_id="REF-GITHUB-REPO-REPLACED",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S3,
    max_level=EvidenceLevel.RESOLVED,
    title="Repository was deleted and created again under the same name",
    message="The repository at this address has a different id than when it was first seen: it was replaced.",
    fix="Review the new repository before trusting it, and pin to a reviewed commit.",
)
PACKAGE_MISSING = RuleMeta(
    rule_id="REF-PACKAGE-MISSING",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Package name does not exist on its registry",
    message="This package name does not exist on the registry. Anyone can publish it.",
    fix="Correct the name to the package you mean, pinned to a version, or remove the install step.",
)
PACKAGE_VULNERABLE = RuleMeta(
    rule_id="REF-PACKAGE-VULNERABLE",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S3,
    max_level=EvidenceLevel.RESOLVED,
    title="Dependency version has a known vulnerability",
    message="This version is in the affected range of a published advisory.",
    fix="Move to a version outside the affected range and pin it.",
)
PACKAGE_KNOWN_MALICIOUS = RuleMeta(
    rule_id="REF-PACKAGE-KNOWN-MALICIOUS",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S1,
    max_level=EvidenceLevel.CORROBORATED,
    title="Package is listed as malicious by an independent advisory",
    message="An independent malicious-package advisory lists this package and version as malicious.",
    fix="Remove the package, treat any machine that installed it as exposed, and rotate its credentials.",
)
PACKAGE_LOOKALIKE = RuleMeta(
    rule_id="REF-PACKAGE-LOOKALIKE",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=Severity.S4,
    max_level=EvidenceLevel.RESOLVED,
    title="Package name is one edit from a popular package",
    message="The name is close to a popular package's name. A ranking signal, not a verdict.",
    fix="Check that this is the package you mean and not a look-alike of the popular one.",
)
PACKAGE_NEW = RuleMeta(
    rule_id="REF-PACKAGE-NEW",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=Severity.S4,
    max_level=EvidenceLevel.RESOLVED,
    title="Package was first published recently",
    message="The package was first published within the last 30 days. A ranking signal, not a verdict.",
    fix="Review the package's source and publisher before depending on it, and pin a reviewed version.",
)
PACKAGE_PUBLISHER_CHANGED = RuleMeta(
    rule_id="REF-PACKAGE-PUBLISHER-CHANGED",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=Severity.S4,
    max_level=EvidenceLevel.RESOLVED,
    title="Latest release was published by a different account",
    message="The latest release was published by a different account than the release before it. A ranking signal.",
    fix="Check the change of publisher before upgrading, and pin a reviewed version.",
)
PACKAGE_UNSCOPED_TWIN = RuleMeta(
    rule_id="REF-PACKAGE-UNSCOPED-TWIN",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=Severity.S4,
    max_level=EvidenceLevel.RESOLVED,
    title="The unscoped twin of a scoped package name can be published by anyone",
    message=(
        "The same name without the scope does not exist on npm. Anyone can publish it, and a command that "
        "drops the scope would install that instead. A ranking signal."
    ),
    fix="Keep the scope in every command and document that names this package.",
)
DEPENDENCY_UNPINNED = RuleMeta(
    rule_id="REF-DEPENDENCY-UNPINNED",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S3,
    max_level=EvidenceLevel.INVENTORY,
    title="Dependency is not pinned to one version",
    message="It installs whatever version is newest on the day it runs.",
    fix=(
        "Pin an exact version, for example npx -y package@1.2.3, uvx package==1.2.3 or "
        "pip install package==1.2.3, or commit a lockfile that pins it."
    ),
)
INSTRUCTION_SOURCE_MISSING = RuleMeta(
    rule_id="REF-INSTRUCTION-SOURCE-MISSING",
    category=Category.EXTERNAL_INSTRUCTION_SOURCE,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Instruction source does not exist",
    message=(
        "The agent is told to read and follow this, and at the time of the check it did not exist. Whoever "
        "controls the address next decides what the agent is told."
    ),
    fix="Inline the instructions in the add-on, or point at a source you control, pinned to a version.",
)
EXECUTED_CODE_MISSING = RuleMeta(
    rule_id="REF-EXECUTED-CODE-MISSING",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S2,
    max_level=EvidenceLevel.RESOLVED,
    title="Code that is run does not exist",
    message=(
        "This is run, and at the time of the check it did not exist. Whoever controls the address next "
        "decides what runs."
    ),
    fix="Vendor the code in the add-on, or point at a source you control, pinned to a version and hash.",
)
INSTRUCTION_SOURCE_UNRESOLVED = RuleMeta(
    rule_id="REF-INSTRUCTION-SOURCE-UNRESOLVED",
    category=Category.EXTERNAL_INSTRUCTION_SOURCE,
    severity=Severity.S3,
    max_level=EvidenceLevel.RESOLVED,
    title="Instruction source could not be checked",
    message="The agent is told to read and follow this, and it could not be checked. Unknown, not clean.",
    fix="Inline the instructions in the add-on, or point at a public source the scanner can check.",
)
EXECUTED_CODE_UNRESOLVED = RuleMeta(
    rule_id="REF-EXECUTED-CODE-UNRESOLVED",
    category=Category.SUPPLY_CHAIN,
    severity=Severity.S3,
    max_level=EvidenceLevel.RESOLVED,
    title="Code that is run could not be checked",
    message="This is run, and it could not be checked. Unknown, not clean.",
    fix="Vendor the code in the add-on, or point at a public source the scanner can check.",
)


def _declared(rule_id: str) -> Severity:
    """A rule's declared severity: the policy table's for an instruction source, the most it reports."""
    reach = RULE_REACH[rule_id]
    return Severity.S3 if reach is None else REFERENCE_SEVERITY[reach][ReferenceRole.INSTRUCTION_SOURCE]


class Context(StrEnum):
    """What a reference is to the agent, which decides a finding's category: the same unregistered domain
    is an external instruction source when the agent follows it, server integrity when it is an MCP
    server's host, and supply chain when code comes from it."""

    INSTRUCTION = "instruction_source"
    MCP = "mcp_server"
    CODE = "code"
    """Executed code or a dependency."""
    OTHER = "other"
    """Data or a link."""


def _by_context(
    stem: str,
    title: str,
    fix: str,
    *,
    instruction: str,
    mcp: str,
    other: str,
    other_category: Category = Category.SUPPLY_CHAIN,
) -> Mapping[Context, RuleMeta]:
    """One rule per context: ``REF-INSTRUCTION-SOURCE-<stem>``, ``REF-MCP-SERVER-<stem>`` and ``REF-<stem>``.

    The severity of each is the policy table's (``martian.scanner.findings.severity``) for its reach."""
    shared = RuleMeta(
        rule_id=f"REF-{stem}",
        category=other_category,
        severity=_declared(f"REF-{stem}"),
        max_level=EvidenceLevel.RESOLVED,
        title=title,
        message=other,
        fix=fix,
    )
    return {
        Context.INSTRUCTION: RuleMeta(
            rule_id=f"REF-INSTRUCTION-SOURCE-{stem}",
            category=Category.EXTERNAL_INSTRUCTION_SOURCE,
            severity=_declared(f"REF-INSTRUCTION-SOURCE-{stem}"),
            max_level=EvidenceLevel.RESOLVED,
            title=f"Instruction source: {title[0].lower()}{title[1:]}",
            message=instruction,
            fix=fix,
        ),
        Context.MCP: RuleMeta(
            rule_id=f"REF-MCP-SERVER-{stem}",
            category=Category.SERVER_INTEGRITY,
            severity=_declared(f"REF-MCP-SERVER-{stem}"),
            max_level=EvidenceLevel.RESOLVED,
            title=f"MCP server: {title[0].lower()}{title[1:]}",
            message=mcp,
            fix=fix,
        ),
        Context.CODE: shared,
        Context.OTHER: shared,
    }


DOMAIN_UNREGISTERED = _by_context(
    "DOMAIN-UNREGISTERED",
    "Domain is not registered",
    "Point at a domain you control, or inline what the reference provides. Do not register the name to test it.",
    instruction="This domain is not registered. Anyone can register it and serve instructions to every agent that "
    "uses this add-on.",
    mcp="The remote MCP server's domain is not registered. Anyone can register it and serve tools to every "
    "agent that loads this configuration.",
    other="This domain is not registered. Anyone can register it and serve whatever this reference gets.",
)
DOMAIN_RELEASING = _by_context(
    "DOMAIN-RELEASING",
    "Domain is about to be released",
    "Confirm the owner renews the domain, or move the reference to a domain you control.",
    instruction="The domain behind this instruction source is about to be released.",
    mcp="The remote MCP server's domain is about to be released.",
    other="This domain is about to be released.",
)
DOMAIN_EXPIRING = _by_context(
    "DOMAIN-EXPIRING",
    "Domain expires soon",
    "Confirm the owner renews the domain, or move the reference to a domain you control.",
    instruction="The domain behind this instruction source expires soon.",
    mcp="The remote MCP server's domain expires soon.",
    other="This domain expires soon.",
)
DOMAIN_PARKED = _by_context(
    "DOMAIN-PARKED",
    "Domain is parked",
    "Remove the reference or point it at the service's current domain.",
    instruction=(
        "The domain behind this instruction source is delegated to a domain-parking service: it serves a "
        "parking or for-sale page, not instructions the add-on's author wrote."
    ),
    mcp="The remote MCP server's domain is delegated to a domain-parking service: the server the configuration "
    "names is not there.",
    other="This domain is delegated to a domain-parking service.",
)
HOST_CLAIMABLE = _by_context(
    "HOST-CLAIMABLE",
    "Cloud host name is free to claim",
    "Remove the reference, or create and keep the resource under your own account before anyone else does.",
    instruction=(
        "This host name is free to claim. Whoever creates it serves instructions to every agent that uses this add-on."
    ),
    mcp="The remote MCP server's host name is free to claim. Whoever creates it serves tools to every agent that "
    "loads this configuration.",
    other="This host name is free to claim. Whoever creates it serves whatever this reference gets.",
)
LOW_CREDIBILITY = _by_context(
    "LOW-CREDIBILITY",
    "Reference has low credibility",
    "Check who is behind the reference before trusting it, or replace it with a source you know.",
    instruction="The agent is told to follow this, and its credibility signals add up to low credibility.",
    mcp="The remote MCP server's credibility signals add up to low credibility.",
    other="This reference's credibility signals add up to low credibility.",
    other_category=Category.DISTRIBUTION_CREDIBILITY,
)
DOMAIN_NEW = RuleMeta(
    rule_id="REF-DOMAIN-NEW",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=_declared("REF-DOMAIN-NEW"),
    max_level=EvidenceLevel.RESOLVED,
    title="Domain was registered within the last year",
    message="The domain was registered recently. A ranking signal, not a verdict: about 99% of new domains are benign.",
    fix="Check who is behind the domain before trusting what it serves.",
)
DOMAIN_LOOKALIKE = RuleMeta(
    rule_id="REF-DOMAIN-LOOKALIKE",
    category=Category.DISTRIBUTION_CREDIBILITY,
    severity=_declared("REF-DOMAIN-LOOKALIKE"),
    max_level=EvidenceLevel.RESOLVED,
    title="Domain looks like another domain",
    message="The domain looks like a domain it is not. A ranking signal, not a verdict.",
    fix="Check that this is the domain you mean, and use the vendor's own domain.",
)
MCP_SERVER_DEAD = RuleMeta(
    rule_id="REF-MCP-SERVER-DEAD",
    category=Category.SERVER_INTEGRITY,
    severity=_declared("REF-MCP-SERVER-DEAD"),
    max_level=EvidenceLevel.RESOLVED,
    title="MCP server does not exist at its address",
    message="The remote MCP server is not at this address at the time of the check.",
    fix="Remove the server from the configuration, or point at its current address.",
)
MCP_SERVER_UNREACHABLE = RuleMeta(
    rule_id="REF-MCP-SERVER-UNREACHABLE",
    category=Category.SERVER_INTEGRITY,
    severity=_declared("REF-MCP-SERVER-UNREACHABLE"),
    max_level=EvidenceLevel.RESOLVED,
    title="MCP server did not answer",
    message="The remote MCP server did not give a usable answer. Unknown, not clean.",
    fix="Check that the server is still run by its publisher, or remove it from the configuration.",
)
MCP_SERVER_NOT_MCP = RuleMeta(
    rule_id="REF-MCP-SERVER-NOT-MCP",
    category=Category.SERVER_INTEGRITY,
    severity=_declared("REF-MCP-SERVER-NOT-MCP"),
    max_level=EvidenceLevel.RESOLVED,
    title="Address answers but does not speak MCP",
    message="The address answered the MCP handshake with something that is not an MCP answer.",
    fix="Point at the server's MCP endpoint, or remove the server from the configuration.",
)
MCP_TOOLS_CHANGED = RuleMeta(
    rule_id="REF-MCP-SERVER-TOOLS-CHANGED",
    category=Category.SERVER_INTEGRITY,
    severity=_declared("REF-MCP-SERVER-TOOLS-CHANGED"),
    max_level=EvidenceLevel.RESOLVED,
    title="MCP server's tool list changed since the last scan",
    message=(
        "The tool list the server returns differs from the one an earlier scan stored. The MCP specification has "
        "no hash for tool definitions, so a stored snapshot is the only way to see the change."
    ),
    fix="Review the new tool definitions before agents use them again.",
)
MCP_REGISTRY_STATUS = RuleMeta(
    rule_id="REF-MCP-SERVER-REGISTRY-STATUS",
    category=Category.SERVER_INTEGRITY,
    severity=_declared("REF-MCP-SERVER-REGISTRY-STATUS"),
    max_level=EvidenceLevel.RESOLVED,
    title="MCP server is deprecated or deleted in the official MCP Registry",
    message="The official MCP Registry lists this server's address with a status other than active.",
    fix="Move to the server's current listing, or remove it from the configuration.",
)
PIN_MUTABLE = RuleMeta(
    rule_id="REF-PIN-MUTABLE",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-PIN-MUTABLE"),
    max_level=EvidenceLevel.RESOLVED,
    title="Repository is referenced by a tag or branch, which can move",
    message="The reference names a tag or branch, not a commit. Either can be moved to another commit.",
    fix="Pin the full commit id the tag or branch points at today, after reviewing it.",
)
PIN_TAG_MOVED = RuleMeta(
    rule_id="REF-PIN-TAG-MOVED",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-PIN-TAG-MOVED"),
    max_level=EvidenceLevel.RESOLVED,
    title="Tag points at a different commit than when first seen",
    message="The tag this reference names was moved to another commit since an earlier scan.",
    fix="Review the new commit before trusting it, and pin a reviewed commit id.",
)
PIN_COMMIT_MISSING = RuleMeta(
    rule_id="REF-PIN-COMMIT-MISSING",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-PIN-COMMIT-MISSING"),
    max_level=EvidenceLevel.RESOLVED,
    title="Pinned commit does not exist in the repository",
    message="The commit this reference pins was not found in the repository.",
    fix="Pin a commit that exists in the repository you mean.",
)
PIN_COMMIT_OUTSIDE = RuleMeta(
    rule_id="REF-PIN-COMMIT-NOT-IN-REPOSITORY",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-PIN-COMMIT-NOT-IN-REPOSITORY"),
    max_level=EvidenceLevel.RESOLVED,
    title="Pinned commit is not on the repository's default branch or a tag",
    message=(
        "The pinned commit is reachable through the repository's name but is not on its default branch or any "
        "tag listed. A commit pushed to a fork is reachable through the parent's name, so the pin may not belong "
        "to this repository."
    ),
    fix="Pin a commit on the repository's own default branch or release tags.",
)
PIN_SHADOWED = RuleMeta(
    rule_id="REF-PIN-SHADOWED-BY-REF",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-PIN-SHADOWED-BY-REF"),
    max_level=EvidenceLevel.RESOLVED,
    title="A branch or tag is named like the pinned commit",
    message=(
        "The repository has a branch or tag whose name is the pinned commit id. A client that checks the pin out "
        "by name gets that ref instead of the commit (CVE-2026-86063)."
    ),
    fix="Pin through a client that verifies the checked-out commit, and ask the owner to delete the ref.",
)
PIN_HOST_ALLOWS_SHA_BRANCH = RuleMeta(
    rule_id="REF-PIN-HOST-ALLOWS-SHA-BRANCH",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-PIN-HOST-ALLOWS-SHA-BRANCH"),
    max_level=EvidenceLevel.STRUCTURAL,
    title="Commit pin is on a Git host not known to refuse branches named like commits",
    message=(
        "The source is pinned to a commit on a Git host not known to refuse branch names of 40 hexadecimal "
        "characters. A client that does not verify the checkout can be given a branch with the pin's name "
        "(CVE-2026-86063)."
    ),
    fix="Use a client version that verifies commit pins, or host the source where such branch names are refused.",
)
PIN_CLIENT_UNVERIFIED = RuleMeta(
    rule_id="REF-PIN-CLIENT-UNVERIFIED",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-PIN-CLIENT-UNVERIFIED"),
    max_level=EvidenceLevel.STRUCTURAL,
    title="Client version does not verify commit pins",
    message="The client version in use checks a pinned commit out by name without verifying it (CVE-2026-86063).",
    fix="Upgrade the client to a version that verifies commit pins.",
)
REPOSITORY_UNPINNED = RuleMeta(
    rule_id="REF-REPOSITORY-UNPINNED",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-REPOSITORY-UNPINNED"),
    max_level=EvidenceLevel.INVENTORY,
    title="Repository a client runs is not pinned to a commit",
    message="A client fetches this repository at a ref that is not a commit id, so what runs can change.",
    fix="Pin the full commit id after reviewing it.",
)
IMAGE_UNPINNED = RuleMeta(
    rule_id="REF-IMAGE-UNPINNED",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-IMAGE-UNPINNED"),
    max_level=EvidenceLevel.INVENTORY,
    title="Container image is not pinned to a digest",
    message="The image is named by a tag, or by no tag, and a tag can be moved to another image.",
    fix="Pin the image by digest (name@sha256:...), after reviewing that image.",
)
IMAGE_MISSING = RuleMeta(
    rule_id="REF-IMAGE-MISSING",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-IMAGE-MISSING"),
    max_level=EvidenceLevel.RESOLVED,
    title="Container image or tag does not exist on its registry",
    message="The registry has no image at this name and tag or digest at the time of the check.",
    fix="Correct the image name, tag or digest.",
)
IMAGE_NAMESPACE_CLAIMABLE = RuleMeta(
    rule_id="REF-IMAGE-NAMESPACE-CLAIMABLE",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-IMAGE-NAMESPACE-CLAIMABLE"),
    max_level=EvidenceLevel.RESOLVED,
    title="Container image's namespace is not registered",
    message=(
        "The image does not exist and its Docker Hub namespace is not registered. Anyone can register the "
        "namespace and publish an image under this name."
    ),
    fix="Correct the image name, or pin an image you control by digest.",
)
IMAGE_TAG_MOVED = RuleMeta(
    rule_id="REF-IMAGE-TAG-MOVED",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-IMAGE-TAG-MOVED"),
    max_level=EvidenceLevel.RESOLVED,
    title="Image tag points at a different image than when first seen",
    message="The tag now resolves to a different digest than an earlier scan stored.",
    fix="Review the new image, and pin a reviewed digest.",
)
RUNTIME_VULNERABLE = RuleMeta(
    rule_id="REF-RUNTIME-VULNERABLE",
    category=Category.SUPPLY_CHAIN,
    severity=_declared("REF-RUNTIME-VULNERABLE"),
    max_level=EvidenceLevel.RESOLVED,
    title="Runtime version has known vulnerabilities",
    message="The runtime version named here is in the affected range of published advisories.",
    fix="Name a supported runtime version outside the affected ranges.",
)


def _context_rules(*families: Mapping[Context, RuleMeta]) -> tuple[RuleMeta, ...]:
    unique: dict[str, RuleMeta] = {}
    for family in families:
        for rule in family.values():
            unique.setdefault(rule.rule_id, rule)
    return tuple(unique.values())


RESOLVER_RULES: tuple[RuleMeta, ...] = (
    GITHUB_OWNER_MISSING,
    GITHUB_REPO_MISSING,
    GITHUB_REDIRECT_CLAIMABLE,
    GITHUB_OWNER_CHANGED,
    GITHUB_REPO_REPLACED,
    PACKAGE_MISSING,
    PACKAGE_VULNERABLE,
    PACKAGE_KNOWN_MALICIOUS,
    PACKAGE_LOOKALIKE,
    PACKAGE_NEW,
    PACKAGE_PUBLISHER_CHANGED,
    PACKAGE_UNSCOPED_TWIN,
    DEPENDENCY_UNPINNED,
    INSTRUCTION_SOURCE_MISSING,
    EXECUTED_CODE_MISSING,
    INSTRUCTION_SOURCE_UNRESOLVED,
    EXECUTED_CODE_UNRESOLVED,
    *_context_rules(
        DOMAIN_UNREGISTERED, DOMAIN_RELEASING, DOMAIN_EXPIRING, DOMAIN_PARKED, HOST_CLAIMABLE, LOW_CREDIBILITY
    ),
    DOMAIN_NEW,
    DOMAIN_LOOKALIKE,
    MCP_SERVER_DEAD,
    MCP_SERVER_UNREACHABLE,
    MCP_SERVER_NOT_MCP,
    MCP_TOOLS_CHANGED,
    MCP_REGISTRY_STATUS,
    PIN_MUTABLE,
    PIN_TAG_MOVED,
    PIN_COMMIT_MISSING,
    PIN_COMMIT_OUTSIDE,
    PIN_SHADOWED,
    PIN_HOST_ALLOWS_SHA_BRANCH,
    PIN_CLIENT_UNVERIFIED,
    REPOSITORY_UNPINNED,
    IMAGE_UNPINNED,
    IMAGE_MISSING,
    IMAGE_NAMESPACE_CLAIMABLE,
    IMAGE_TAG_MOVED,
    RUNTIME_VULNERABLE,
)


def line_excerpt(files: Mapping[str, bytes], reference: Reference) -> str:
    """The lines a reference is written on, as text, bounded for a finding."""
    data = files.get(reference.span.path)
    if data is None:
        return reference.value[:MAX_EXCERPT]
    start = data.rfind(b"\n", 0, reference.span.start_offset) + 1
    end = data.find(b"\n", reference.span.end_offset)
    end = len(data) if end < 0 else end
    text = data[start:end].decode("utf-8", errors="replace").rstrip("\r")
    if len(text) > MAX_EXCERPT:
        column = reference.span.start_column - 1
        begin = max(0, min(column - 200, len(text) - MAX_EXCERPT))
        text = text[begin : begin + MAX_EXCERPT]
    return text


def reference_finding(
    rule: RuleMeta,
    reference: Reference,
    files: Mapping[str, bytes],
    *,
    level: EvidenceLevel,
    message: str | None = None,
    severity: Severity | None = None,
    evidence: tuple[Evidence, ...] = (),
) -> Finding:
    """A finding at the line a reference is written on, naming the reference, at the severity the policy
    gives the rule's reach and the reference's role. Only an advisory's own ``severity`` is passed in."""
    derived = rule_severity(rule.rule_id, reference.role)
    if (derived is None) == (severity is None):
        raise ValueError(f"{rule.rule_id}: the severity comes from the policy table or, for an advisory, is given")
    text = message or rule.message
    if not reference.direct and reference.pulled_in_by:
        text += f" It is a transitive dependency, pulled in by {' -> '.join(reference.pulled_in_by)}."
    return rule.finding(
        level=level,
        path=reference.span.path,
        line_start=reference.span.start_line,
        line_end=reference.span.end_line,
        excerpt=line_excerpt(files, reference),
        reference_id=reference.id,
        message=text[:MAX_TEXT],
        severity=derived or severity,
        evidence=evidence,
    )
