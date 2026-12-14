"""How severe a finding is: the severity policy (MartianSecurity/martian-notes#405).

**References.** A reference finding's severity comes from two things, read from one table
(:data:`REFERENCE_SEVERITY`): what the agent or an installer does with the reference (its role), and
what the check found about it (its reach). An instruction source the agent obeys and code that is run
rank above a dependency, which ranks above data and links. A name anyone can claim, or an owner that
changed, ranks above a name that is gone for good or could not be checked, which ranks above an
unpinned version, which ranks above a ranking signal such as a package's age. So the same missing
repository is ``S2`` as an instruction source and ``S4`` as a link. Each resolver rule declares its
reach in :data:`RULE_REACH`; ``tests/test_severity_policy.py`` derives the severity of every rule from
the table. One reach is not in the table: a published advisory's own severity
(``REF-PACKAGE-VULNERABLE``, ``REF-RUNTIME-VULNERABLE``), which the scanner reports as the advisory gives it.

**Files loaded without approval.** A finding in an agent file that a client loads without asking anyone is
raised one step (:func:`raise_unapproved`) when the file makes the client run something or sets what it
may run (hooks, MCP servers, settings, configuration as code: :data:`RUNS`). The client path map
(``martian.scanner.parsers.clients``) says, for each client that loads a file, what it asks first and what
its headless run does (``ClientLoad.without_approval``). Repository hooks, settings and MCP servers that
``claude -p`` and the Agent SDK use without a trust prompt are such files (plan section 8, item 11).

**An organisation's own severity.** The backend keeps an organisation's severity per rule and stores a
finding of that rule with it, beside the scanner's (MartianBackend, ``PUT /v1/scanner/severity-policy``).
The scanner always reports its own.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from enum import StrEnum

from martian.scanner.artifacts import AgentFile, Approval, ReferenceRole, Scope
from martian.scanner.findings.model import MAX_TEXT, Finding, Severity


class Reach(StrEnum):
    """What a check found about a reference, from the most to the least that someone else can do with it."""

    CORROBORATED = "corroborated"
    """An independent malicious-package record lists it."""
    CLAIMABLE = "claimable"
    """It does not exist, and its name can be registered or published by anyone."""
    OWNER_CHANGED = "owner_changed"
    """The name now belongs to another account than the one first seen."""
    GONE = "gone"
    """It does not exist, or was replaced, and only its owner can create it again."""
    UNRESOLVED = "unresolved"
    """It could not be checked: unknown, not clean."""
    LOW_CREDIBILITY = "low_credibility"
    """Weak signals about it add up under the organisation's credibility policy (MartianSecurity/martian-notes#442)."""
    UNPINNED = "unpinned"
    """It installs or runs whatever version is newest on the day."""
    SIGNAL = "signal"
    """A ranking signal: a new package, a changed publisher, a look-alike or free twin name."""


ROLES: tuple[ReferenceRole, ...] = (
    ReferenceRole.INSTRUCTION_SOURCE,
    ReferenceRole.EXECUTED_CODE,
    ReferenceRole.DEPENDENCY,
    ReferenceRole.DATA,
    ReferenceRole.LINK,
)
"""The table's columns, from what is obeyed or run to what is only cited."""

_S1, _S2, _S3, _S4, _S5 = Severity.S1, Severity.S2, Severity.S3, Severity.S4, Severity.S5
REFERENCE_SEVERITY: Mapping[Reach, Mapping[ReferenceRole, Severity]] = {
    reach: dict(zip(ROLES, row, strict=True))
    for reach, row in (
        #                     instruction executed  dependency data  link
        (Reach.CORROBORATED, (_S1, _S1, _S1, _S2, _S3)),
        (Reach.CLAIMABLE, (_S2, _S2, _S2, _S3, _S4)),
        (Reach.OWNER_CHANGED, (_S2, _S2, _S2, _S3, _S4)),
        (Reach.GONE, (_S3, _S3, _S3, _S4, _S4)),
        (Reach.UNRESOLVED, (_S3, _S3, _S3, _S4, _S5)),
        (Reach.LOW_CREDIBILITY, (_S3, _S3, _S4, _S4, _S5)),
        (Reach.UNPINNED, (_S3, _S3, _S4, _S5, _S5)),
        (Reach.SIGNAL, (_S4, _S4, _S5, _S5, _S5)),
    )
}
"""The severity of a reference finding by what the check found (rows) and the reference's role (columns)."""

RULE_REACH: Mapping[str, Reach | None] = {
    "REF-PACKAGE-KNOWN-MALICIOUS": Reach.CORROBORATED,
    "REF-GITHUB-OWNER-MISSING": Reach.CLAIMABLE,
    "REF-GITHUB-REDIRECT-CLAIMABLE": Reach.CLAIMABLE,
    "REF-PACKAGE-MISSING": Reach.CLAIMABLE,
    "REF-INSTRUCTION-SOURCE-MISSING": Reach.CLAIMABLE,
    "REF-EXECUTED-CODE-MISSING": Reach.CLAIMABLE,
    "REF-GITHUB-OWNER-CHANGED": Reach.OWNER_CHANGED,
    "REF-GITHUB-REPO-MISSING": Reach.GONE,
    "REF-GITHUB-REPO-REPLACED": Reach.GONE,
    "REF-INSTRUCTION-SOURCE-UNRESOLVED": Reach.UNRESOLVED,
    "REF-EXECUTED-CODE-UNRESOLVED": Reach.UNRESOLVED,
    "REF-DEPENDENCY-UNPINNED": Reach.UNPINNED,
    "REF-PACKAGE-LOOKALIKE": Reach.SIGNAL,
    "REF-PACKAGE-NEW": Reach.SIGNAL,
    "REF-PACKAGE-PUBLISHER-CHANGED": Reach.SIGNAL,
    "REF-PACKAGE-UNSCOPED-TWIN": Reach.SIGNAL,
    "REF-PACKAGE-VULNERABLE": None,
    # Domains, cloud hosts and credibility (#438, #442): one rule per context, the same reach.
    **{
        f"REF-{context}{stem}": reach
        for context in ("", "INSTRUCTION-SOURCE-", "MCP-SERVER-")
        for stem, reach in (
            ("DOMAIN-UNREGISTERED", Reach.CLAIMABLE),
            ("DOMAIN-RELEASING", Reach.CLAIMABLE),
            ("HOST-CLAIMABLE", Reach.CLAIMABLE),
            ("DOMAIN-PARKED", Reach.OWNER_CHANGED),
            ("DOMAIN-EXPIRING", Reach.SIGNAL),
            ("LOW-CREDIBILITY", Reach.LOW_CREDIBILITY),
        )
    },
    "REF-DOMAIN-NEW": Reach.SIGNAL,
    "REF-DOMAIN-LOOKALIKE": Reach.SIGNAL,
    # MCP servers (#440).
    "REF-MCP-SERVER-DEAD": Reach.GONE,
    "REF-MCP-SERVER-NOT-MCP": Reach.GONE,
    "REF-MCP-SERVER-REGISTRY-STATUS": Reach.GONE,
    "REF-MCP-SERVER-TOOLS-CHANGED": Reach.GONE,
    "REF-MCP-SERVER-UNREACHABLE": Reach.UNRESOLVED,
    # Pins (#439): a pin that resolves to someone else's code ranks with a changed owner.
    "REF-PIN-SHADOWED-BY-REF": Reach.OWNER_CHANGED,
    "REF-PIN-TAG-MOVED": Reach.OWNER_CHANGED,
    "REF-PIN-COMMIT-MISSING": Reach.GONE,
    "REF-PIN-COMMIT-NOT-IN-REPOSITORY": Reach.UNRESOLVED,
    "REF-PIN-MUTABLE": Reach.UNPINNED,
    "REF-PIN-HOST-ALLOWS-SHA-BRANCH": Reach.UNPINNED,
    "REF-PIN-CLIENT-UNVERIFIED": Reach.UNPINNED,
    "REF-REPOSITORY-UNPINNED": Reach.UNPINNED,
    # Images and runtimes (#441); a runtime's advisories carry their own severity.
    "REF-IMAGE-NAMESPACE-CLAIMABLE": Reach.CLAIMABLE,
    "REF-IMAGE-MISSING": Reach.GONE,
    "REF-IMAGE-UNPINNED": Reach.UNPINNED,
    "REF-IMAGE-TAG-MOVED": Reach.SIGNAL,
    "REF-RUNTIME-VULNERABLE": None,
}
"""Each resolver rule's reach; ``None`` for the rules that report an advisory's own severity."""


def reference_severity(reach: Reach, role: ReferenceRole) -> Severity:
    return REFERENCE_SEVERITY[reach][role]


def rule_severity(rule_id: str, role: ReferenceRole) -> Severity | None:
    """The table's severity for a resolver rule on a reference of ``role``; ``None`` for an advisory's."""
    reach = RULE_REACH[rule_id]
    return None if reach is None else reference_severity(reach, role)


# --- files loaded without approval ------------------------------------------------------------------

RUNS: frozenset[str] = frozenset({"hooks", "mcp", "settings", "config_code"})
"""The parser families whose files make a client run something or set what it may run: hooks, MCP servers,
settings and configuration written as code. Instructions, skills and agents are read by the model; a
finding in one keeps its severity."""


def unapproved_files(agent_files: Iterable[AgentFile]) -> dict[str, str]:
    """Each repository file of a family in :data:`RUNS` that a client loads without asking, by path, with
    why: the clients whose load of it (``martian.scanner.parsers.clients``, the client path map) needs no
    prompt, or none in a headless run. A file only a plugin's or package's install loads is not one: the
    install is the approval."""
    quiet: dict[str, set[str]] = {}
    headless: dict[str, bool] = {}
    for item in agent_files:
        if item.family not in RUNS or item.scope is not Scope.PROJECT:
            continue
        for load in item.loads:
            if load.without_approval:
                quiet.setdefault(item.path, set()).add(load.client)
                headless[item.path] = headless.get(item.path, False) or load.approval is not Approval.NONE
    found: dict[str, str] = {}
    for path, clients in quiet.items():
        names = sorted(clients)
        how = "with no prompt, or none in a headless run (CI, -p, an SDK)" if headless[path] else "with no prompt"
        found[path] = f"{', '.join(names)} {'loads' if len(names) == 1 else 'load'} this file {how}"
    return found


_ORDER = tuple(Severity)


def raised(severity: Severity) -> Severity:
    """One step more severe; ``S1`` stays ``S1``."""
    return _ORDER[max(0, _ORDER.index(severity) - 1)]


UNPROMPTED_NOTE = " it without a prompt."
"""The words a configuration rule puts in its message when it has already raised the finding for the
clients that load the file without a prompt (``rules.checks.loaders.load_note``). A finding's message
is rule-authored and never holds scanned text, so these words can only come from that rule."""


def raise_unapproved(finding: Finding, unapproved: Mapping[str, str]) -> Finding:
    """The finding raised one step, with the reason added to its message, when its file is in
    ``unapproved`` (:func:`unapproved_files`); otherwise the finding unchanged. A finding its rule has
    already rated by the clients that load it (:data:`UNPROMPTED_NOTE`) is not raised a second time
    for the same reason. The fingerprint does not change."""
    why = unapproved.get(finding.path)
    if why is None or UNPROMPTED_NOTE in finding.message:
        return finding
    message = f"{finding.message} Severity raised one step: {why}."
    return replace(finding, severity=raised(finding.severity), message=message[:MAX_TEXT])
