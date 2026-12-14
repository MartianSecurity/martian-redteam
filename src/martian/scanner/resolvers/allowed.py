"""An organisation's allowed domains and registries (MartianSecurity/martian-notes#464).

An organisation names the domains and the registry namespaces it knows who is behind: its own domains,
its GitHub organisation, its npm scope. The backend keeps the list (``scanner_settings.allowed_sources``)
and hands it to the worker in the claim; the scan marks every reference that points at one of them.

**What "allowed" changes, and only this:**

- the reference's ``allowed`` names the entry it matched (``acme.example``, ``npm:@acme``);
- at an allowed reference, the credibility signals that only say the source is unfamiliar
  (:data:`FAMILIARITY_SIGNALS`: a recently registered domain, a recently created GitHub owner, a
  recently published or little-downloaded package, a name on a shared cloud host) are still listed,
  with weight 0 and the entry named, so they do not add up to low credibility;
- the two findings that report those same facts on their own, ``REF-DOMAIN-NEW`` and ``REF-PACKAGE-NEW``
  (:data:`FAMILIARITY_RULES`), are not reported for it. The fact stays in the reference's ``facts``.

**What it does not change.** An allowed reference is resolved, fetched and followed exactly as any
other, with the same receipts. Every finding that says it is missing, unregistered, expiring, being
released, parked, claimable, a look-alike, vulnerable, known malicious, unpinned, moved, unreachable or
not what it claims is reported as before, and so is every finding about the content fetched from it: an
allowed domain serving hostile text is still reported. An allowed reference that could not be asked
about is unresolved or not attempted, never clean.

Entries:

- a **domain** (``acme.example``) matches that host and every name under it (``docs.acme.example``),
  at a label boundary: ``acme.example.evil.test`` and ``notacme.example`` do not match. It is matched
  against URLs, domains, cloud hosts and repositories on a host other than GitHub. A host where anyone
  can publish (:data:`SHARED_HOSTS`, a cloud or tunnel suffix) and a public suffix (``co.uk``) are
  refused: allowing one would allow everyone on it.
- a **registry** namespace, ``<registry>:<namespace>``: ``github:<owner>`` (repositories of that owner,
  and their raw and archive addresses), ``npm:@<scope>`` (every package in the scope), ``npm:<name>`` and
  ``pypi:<name>`` (that package), ``image:<registry host>/<namespace>`` (container images under it).
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from martian.evals._digits import ascii_digits
from martian.scanner.artifacts import Reference, ReferenceKind

MAX_ENTRIES = 100
"""At most this many domains, and this many registry namespaces."""
FAMILIARITY_SIGNALS = frozenset(
    {"domain.new", "domain.very_new", "owner.new", "package.new", "package.low_downloads", "host.cloud"}
)
"""The credibility signals that say only that a source is unfamiliar; an allowed reference's weigh 0."""
FAMILIARITY_RULES = frozenset({"REF-DOMAIN-NEW", "REF-PACKAGE-NEW"})
"""The findings that report one of those signals on its own; not reported for an allowed reference."""
SHARED_HOSTS = frozenset(
    {
        "github.com",
        "githubusercontent.com",
        "github.io",
        "gitlab.com",
        "gitlab.io",
        "bitbucket.org",
        "npmjs.com",
        "npmjs.org",
        "pypi.org",
        "pythonhosted.org",
        "docker.io",
        "docker.com",
        "ghcr.io",
        "amazonaws.com",
        "s3.amazonaws.com",
        "cloudfront.net",
        "windows.net",
        "core.windows.net",
        "blob.core.windows.net",
        "azurewebsites.net",
        "herokuapp.com",
        "vercel.app",
        "netlify.app",
        "onrender.com",
        "web.app",
        "firebaseapp.com",
        "fly.dev",
        "pages.dev",
        "workers.dev",
        "ngrok.io",
        "ngrok-free.app",
        "trycloudflare.com",
    }
)
"""Hosts where anyone can publish under their own name. A domain entry may name a host under one
(``acme.github.io``), never one of these or a name they sit under. Every cloud and tunnel suffix the
scanner knows (``data/cloud-hosts.json``) is here; ``tests/test_allowed_sources.py`` holds it so."""
REGISTRIES = ("github", "npm", "pypi", "image")

_LABEL = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
_GITHUB_OWNER = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,38})$")
_NPM_SCOPE = re.compile(r"^@[a-z0-9][a-z0-9._-]{0,213}$")
_NPM_NAME = re.compile(r"^(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]{0,213}$")
_PYPI_NAME = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,198}[a-z0-9])?$")
_IMAGE_PATH = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
_GITHUB_HOSTS = frozenset({"github.com", "www.github.com", "raw.githubusercontent.com", "codeload.github.com"})
_DOMAIN_KINDS = frozenset(
    {ReferenceKind.URL, ReferenceKind.DOMAIN, ReferenceKind.CLOUD_HOST, ReferenceKind.GIT_REPOSITORY}
)


class AllowedSourcesError(ValueError):
    """An entry that cannot be used. The message names it."""


def _shared(domain: str) -> bool:
    # Imported here: the resolver framework (``base``) imports this module, and these import it.
    from martian.scanner.resolvers import cloud

    suffixes = {item.lstrip(".") for provider in cloud.providers() for item in provider.suffixes}
    suffixes |= {item.lstrip(".") for item in cloud.tunnel_suffixes()}
    return any(host == domain or host.endswith("." + domain) for host in SHARED_HOSTS | suffixes)


def check_domain(entry: Any) -> str:
    """A domain entry as stored, or :class:`AllowedSourcesError`."""
    if not isinstance(entry, str) or not entry or len(entry) > 253:
        raise AllowedSourcesError(f"{entry!r} is not a domain name")
    if entry != entry.lower() or entry.endswith("."):
        raise AllowedSourcesError(f"{entry!r}: write the domain in lower case, without a trailing dot")
    try:
        ipaddress.ip_address(entry)
    except ValueError:
        pass
    else:
        raise AllowedSourcesError(f"{entry!r} is an IP address, not a domain name")
    labels = entry.split(".")
    if len(labels) < 2 or not all(_LABEL.match(label) for label in labels) or ascii_digits(labels[-1]):
        raise AllowedSourcesError(f"{entry!r} is not a domain name of two or more labels (IDNs as xn--)")
    from martian.scanner.resolvers.lookalike import multi_label_suffixes

    if entry in multi_label_suffixes():
        raise AllowedSourcesError(f"{entry!r} is a public suffix: allowing it would allow every name under it")
    if _shared(entry):
        raise AllowedSourcesError(f"{entry!r} is a host where anyone can publish: name your own host under it instead")
    return entry


def check_registry(entry: Any) -> str:
    """A registry namespace entry as stored, or :class:`AllowedSourcesError`."""
    if not isinstance(entry, str) or ":" not in entry or len(entry) > 300:
        raise AllowedSourcesError(f"{entry!r} is not <registry>:<namespace>")
    registry, namespace = entry.split(":", 1)
    if registry not in REGISTRIES:
        raise AllowedSourcesError(f"{entry!r}: the registry is one of {', '.join(REGISTRIES)}")
    if namespace != namespace.lower():
        raise AllowedSourcesError(f"{entry!r}: write the namespace in lower case")
    valid = {
        "github": _GITHUB_OWNER.match(namespace) is not None,
        "npm": (_NPM_SCOPE.match(namespace) or _NPM_NAME.match(namespace)) is not None,
        "pypi": _PYPI_NAME.match(namespace) is not None,
        "image": _image_namespace(namespace),
    }[registry]
    if not valid:
        what = {
            "github": "a GitHub owner",
            "npm": "an npm scope (@acme) or package name",
            "pypi": "a PyPI package name",
            "image": "a registry host and a namespace (ghcr.io/acme)",
        }[registry]
        raise AllowedSourcesError(f"{entry!r}: the namespace is not {what}")
    return entry


def _image_namespace(namespace: str) -> bool:
    host, _, path = namespace.partition("/")
    if not path or "." not in host and ":" not in host and host != "localhost":
        return False
    return all(_IMAGE_PATH.match(part) for part in path.split("/"))


def _pypi(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class AllowedSources:
    """The organisation's allowed domains and registry namespaces. Empty allows nothing."""

    domains: tuple[str, ...] = ()
    registries: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AllowedSources:
        """``{"domains": [...], "registries": [...]}``, as the backend stores it. Unknown keys, more than
        :data:`MAX_ENTRIES` of either, an entry given twice and any entry the checks refuse are refused."""
        unknown = sorted(set(data) - {"domains", "registries"})
        if unknown:
            raise AllowedSourcesError(f"unknown field: {', '.join(unknown)}")
        found: dict[str, tuple[str, ...]] = {}
        for key, check in (("domains", check_domain), ("registries", check_registry)):
            items = data.get(key, [])
            if not isinstance(items, list) or len(items) > MAX_ENTRIES:
                raise AllowedSourcesError(f"{key} is not a list of at most {MAX_ENTRIES} entries")
            checked = [check(item) for item in items]
            if len(set(checked)) != len(checked):
                raise AllowedSourcesError(f"{key} names an entry twice")
            found[key] = tuple(sorted(checked))
        return cls(found["domains"], found["registries"])

    def __bool__(self) -> bool:
        return bool(self.domains or self.registries)

    def to_json(self) -> dict[str, list[str]]:
        return {"domains": list(self.domains), "registries": list(self.registries)}

    def match(self, reference: Reference) -> str | None:
        """The entry ``reference`` points under, or ``None``. A registry namespace is tried first."""
        for entry in self.registries:
            if _registry_matches(entry, reference):
                return entry
        if reference.kind not in _DOMAIN_KINDS:
            return None
        host = _host(reference)
        if host is None or host in _GITHUB_HOSTS:
            return None
        for entry in self.domains:
            if host == entry or host.endswith("." + entry):
                return entry
        return None


def _registry_matches(entry: str, reference: Reference) -> bool:
    registry, namespace = entry.split(":", 1)
    if registry == "github":
        owner = _github_owner(reference)
        return owner is not None and owner == namespace
    if reference.kind is ReferenceKind.PACKAGE and reference.name and reference.ecosystem == registry:
        name = reference.name.lower()
        if registry == "npm":
            scope = namespace.startswith("@") and "/" not in namespace
            return name.startswith(namespace + "/") if scope else name == namespace
        if registry == "pypi":
            return _pypi(name) == _pypi(namespace)
    if registry == "image" and reference.kind is ReferenceKind.CONTAINER_IMAGE and reference.name:
        # Imported here: the image resolver imports the resolver framework, which imports this module.
        from martian.scanner.resolvers.images import DOCKER_HUB, parse_image

        image = parse_image(reference.name.lower(), None)
        registry_host = "docker.io" if image.registry == DOCKER_HUB else image.registry
        return f"{registry_host}/{image.repository}".startswith(namespace + "/")
    return False


def _github_owner(reference: Reference) -> str | None:
    if reference.kind is ReferenceKind.GIT_REPOSITORY:
        parts = reference.target.lower().split("/")
        if len(parts) >= 2 and parts[0] in _GITHUB_HOSTS:
            return parts[1]
        return None
    if reference.kind is ReferenceKind.URL:
        try:
            split = urlsplit(reference.target)
        except ValueError:
            return None
        if (split.hostname or "").lower() in _GITHUB_HOSTS:
            segments = [item for item in split.path.split("/") if item]
            return segments[0].lower() if segments else None
    return None


def _host(reference: Reference) -> str | None:
    target = reference.target.strip()
    if reference.kind is ReferenceKind.GIT_REPOSITORY and "://" not in target:
        return target.split("/", 1)[0].lower().rstrip(".") or None
    if "://" in target:
        try:
            return (urlsplit(target).hostname or "").lower().rstrip(".") or None
        except ValueError:
            return None
    return target.lower().rstrip(".") or None
