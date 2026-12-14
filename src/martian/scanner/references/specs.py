"""Package and repository specs as written in commands and manifests, and whether they are pinned.

Nothing here touches the network. A spec that does not parse as a valid name is not a package
reference; the text is still scanned for URLs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from martian.scanner.artifacts import PinState

PYPI = "pypi"
NPM = "npm"
GITHUB = "github"

_PYPI_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,198}[A-Za-z0-9])?$")
_PYPI_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(.*)$")
_NPM_NAME = re.compile(r"^(?:@[a-z0-9~-][a-z0-9._~-]*/)?[a-z0-9~-][a-z0-9._~-]*$", re.IGNORECASE)
_SEMVER_EXACT = re.compile(r"^v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")
_DIST_TAG = re.compile(r"^[A-Za-z][A-Za-z0-9._-]*$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_GITHUB_SHORTHAND = re.compile(r"^(?:github:)?([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/([A-Za-z0-9._-]{1,100})(?:#(.+))?$")
_OWNER = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO = re.compile(r"^[A-Za-z0-9._-]{1,100}$")

GITHUB_SITE_PATHS = frozenset(
    {
        "about",
        "account",
        "apps",
        "codespaces",
        "collections",
        "contact",
        "copilot",
        "dashboard",
        "discussions",
        "enterprise",
        "enterprises",
        "events",
        "explore",
        "features",
        "issues",
        "join",
        "login",
        "logout",
        "marketplace",
        "mobile",
        "new",
        "notifications",
        "organizations",
        "orgs",
        "pricing",
        "pulls",
        "readme",
        "resources",
        "search",
        "security",
        "sessions",
        "settings",
        "signup",
        "site",
        "solutions",
        "sponsors",
        "stars",
        "team",
        "topics",
        "trending",
        "user-attachments",
        "users",
    }
)
"""First path segments of ``github.com`` that are pages of the site and that no account holds, so what follows
one is never a repository: ``github.com/user-attachments/assets/…`` is an image in a README,
``github.com/orgs/acme/people`` a page about an organisation. A name is listed only when it is a path of the
site and not an account; ``/users/{name}`` on the API answers 404 for each."""


@dataclass(frozen=True)
class PackageSpec:
    ecosystem: str
    name: str
    version: str | None
    """The version or range as written, without the operator for an exact pin."""
    pin: PinState

    @property
    def target(self) -> str:
        return f"{self.ecosystem}:{self.name}"


@dataclass(frozen=True)
class RepositorySpec:
    host: str
    owner: str
    repo: str
    ref: str | None

    @property
    def target(self) -> str:
        return f"{self.host}/{self.owner}/{self.repo}"

    @property
    def pin(self) -> PinState:
        if self.ref is None:
            return PinState.UNPINNED
        return PinState.PINNED if _COMMIT.match(self.ref) else PinState.UNPINNED


def pypi_normalise(name: str) -> str:
    """PEP 503: runs of ``-``, ``_`` and ``.`` become one ``-``, lower case."""
    return re.sub(r"[-_.]+", "-", name).lower()


def valid_pypi_name(name: str) -> bool:
    return bool(_PYPI_NAME.match(name))


def valid_npm_name(name: str) -> bool:
    return len(name) <= 214 and bool(_NPM_NAME.match(name))


def parse_pypi_requirement(text: str) -> PackageSpec | None:
    """A PEP 508 requirement line, reduced to name, version and pin. ``None`` when it names no package.

    ``name @ url`` direct references are not packages on PyPI; the URL is picked up separately.
    """
    text = text.strip()
    match = _PYPI_REQUIREMENT.match(text)
    if match is None:
        return None
    name, _extras, rest = match.groups()
    if not valid_pypi_name(name):
        return None
    rest = rest.split(";", 1)[0].strip()
    if rest.startswith("@"):
        return None
    if not rest:
        return PackageSpec(PYPI, pypi_normalise(name), None, PinState.UNPINNED)
    clauses = [clause.strip() for clause in rest.strip("()").split(",") if clause.strip()]
    if len(clauses) == 1:
        exact = re.match(r"^(===?)\s*([^\s*]+)$", clauses[0])
        if exact is not None:
            return PackageSpec(PYPI, pypi_normalise(name), exact.group(2), PinState.PINNED)
    if not all(re.match(r"^(~=|===?|!=|<=|>=|<|>)\s*\S+$", clause) for clause in clauses):
        return None
    return PackageSpec(PYPI, pypi_normalise(name), ",".join(clauses), PinState.RANGE)


def parse_npm_spec(text: str) -> PackageSpec | None:
    """``name``, ``name@version``, ``@scope/name@range`` or ``name@tag``. ``None`` for anything else."""
    text = text.strip()
    if text.startswith("@"):
        slash = text.find("/")
        at = text.find("@", slash + 1) if slash > 0 else -1
    else:
        at = text.find("@")
    name, version = (text, None) if at <= 0 else (text[:at], text[at + 1 :])
    if not valid_npm_name(name):
        return None
    return PackageSpec(NPM, name.lower(), version or None, npm_pin(version))


def npm_pin(version: str | None) -> PinState:
    """An exact semver is pinned; no version or a dist-tag is unpinned; anything else is a range."""
    if version is None or version == "" or (_DIST_TAG.match(version) and not version.startswith("v")):
        return PinState.UNPINNED
    if _SEMVER_EXACT.match(version.lstrip("=")):
        return PinState.PINNED
    return PinState.RANGE


def npm_dependency(name: str, spec: str) -> PackageSpec | RepositorySpec | None:
    """An entry of a ``package.json`` dependency map: a registry range, a GitHub shorthand or a URL."""
    if not valid_npm_name(name):
        return None
    spec = spec.strip()
    if spec.startswith(("file:", "link:", "workspace:", "portal:", "patch:")):
        return None
    if spec.startswith("npm:"):
        return parse_npm_spec(spec[4:])
    repository = github_repository(spec)
    if repository is not None:
        return repository
    if "://" in spec or spec.startswith("git+"):
        return None
    return PackageSpec(NPM, name.lower(), spec or None, npm_pin(spec or None))


def github_repository(text: str) -> RepositorySpec | None:
    """A GitHub repository named by URL, SSH address or ``owner/repo`` shorthand, with its ref if any."""
    text = text.strip().strip("'\"")
    if text.startswith("git+"):
        text = text[4:]
    ssh = re.match(r"^(?:ssh://)?git@github\.com[:/]([^/\s]+)/([^/\s#@]+?)(?:\.git)?(?:#(\S+))?$", text)
    if ssh is not None:
        return _repository(ssh.group(1), ssh.group(2), ssh.group(3))
    if "://" in text:
        try:
            parts = urlsplit(text)
            host = (parts.hostname or "").lower()
        except ValueError:  # a bracket that does not close: not an address any client fetches
            return None
        if host not in {"github.com", "www.github.com"}:
            return None
        segments = [segment for segment in parts.path.split("/") if segment]
        if len(segments) < 2:
            return None
        owner, repo = segments[0], segments[1]
        ref = parts.fragment or None
        if "@" in repo:
            repo, ref = repo.split("@", 1)
        if len(segments) >= 4 and segments[2] in {"tree", "blob", "commit", "releases"}:
            ref = segments[4] if segments[2] == "releases" and len(segments) > 4 else segments[3]
        if repo.endswith(".git"):
            repo = repo[:-4]
        return _repository(owner, repo, ref)
    shorthand = _GITHUB_SHORTHAND.match(text)
    if shorthand is not None and (text.startswith("github:") or "." not in shorthand.group(1)):
        return _repository(shorthand.group(1), shorthand.group(2), shorthand.group(3))
    return None


_SHORTCUT_HOSTS = {"gitlab": "gitlab.com", "bitbucket": "bitbucket.org"}
_GIT_PATH = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")


def git_repository(text: str) -> RepositorySpec | None:
    """A repository on a Git host other than GitHub, with its ref: what installers accept as a Git source.

    ``git+https://host/owner/repo.git@ref`` (pip), ``git+ssh://git@host/owner/repo.git#ref`` and
    ``git+https://...#ref`` (npm), ``git@host:owner/repo.git``, ``gitlab:owner/repo#ref`` and
    ``bitbucket:owner/repo#ref``. Subgroups stay in the owner (``group/sub``). GitHub is
    :func:`github_repository`.
    """
    text = text.strip().strip("'\"")
    shortcut = re.match(r"^(gitlab|bitbucket):([^#\s]+?)/([^/#\s]+?)(?:\.git)?(?:#(\S+))?$", text)
    if shortcut is not None:
        host, owner, repo, ref = (
            _SHORTCUT_HOSTS[shortcut.group(1)],
            shortcut.group(2),
            shortcut.group(3),
            shortcut.group(4),
        )
        return _other(host, owner, repo, ref)
    scp = re.match(r"^(?:git\+)?(?:ssh://)?git@([\w.-]+)[:/]([^#\s]+?)(?:#(\S+))?$", text)
    if scp is not None:
        host, path, ref = scp.group(1).lower(), scp.group(2), scp.group(3)
    elif text.startswith("git+") or (text.startswith(("https://", "http://")) and ".git" in text):
        try:
            parts = urlsplit(text.removeprefix("git+"))
            hostname = parts.hostname
        except ValueError:
            return None
        if parts.scheme not in {"https", "http", "ssh", "git"} or not hostname:
            return None
        host, path, ref = hostname.lower(), parts.path.strip("/"), parts.fragment or None
    else:
        return None
    if host in {"github.com", "www.github.com"}:
        return None
    if ref is None and "@" in path.rsplit("/", 1)[-1]:
        path, ref = path.rsplit("@", 1)
    path = path.removesuffix(".git").strip("/")
    if "/" not in path:
        return None
    owner, repo = path.rsplit("/", 1)
    return _other(host, owner, repo, ref)


def _other(host: str, owner: str, repo: str, ref: str | None) -> RepositorySpec | None:
    repo = repo.removesuffix(".git")
    if not _GIT_PATH.match(owner) or not _REPO.match(repo) or repo in {".", ".."} or ".." in owner.split("/"):
        return None
    return RepositorySpec(host, owner, repo, ref or None)


def _repository(owner: str, repo: str, ref: str | None) -> RepositorySpec | None:
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not _OWNER.match(owner) or not _REPO.match(repo) or repo in {".", ".."}:
        return None
    if owner.lower() in GITHUB_SITE_PATHS:
        return None
    return RepositorySpec("github.com", owner, repo, ref or None)


def is_commit(ref: str | None) -> bool:
    return ref is not None and bool(_COMMIT.match(ref))
