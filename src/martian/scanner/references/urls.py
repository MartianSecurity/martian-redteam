"""URLs and host names found in text: what kind of reference each is, and its normalised target."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlsplit, urlunsplit

from martian.scanner.artifacts import ReferenceKind, ReferenceRole
from martian.scanner.references.found import Found, repository
from martian.scanner.references.specs import github_repository

_URL_CHAR = r"[^\s<>\"'`)\[\]}|,;\udc80-\udcff]"
URL_PATTERN = re.compile(
    rf"(?:git\+)?(?:https?|wss?|s3|gs)://(?:\[[0-9A-Fa-f:.]+\]|(?={_URL_CHAR})){_URL_CHAR}*", re.IGNORECASE
)
"""A URL in running text. It stops at white space, quotes, brackets and shell separators, and at a byte that is not
UTF-8 (text is decoded with ``surrogateescape``; no address holds one). A bracket is read only around an IPv6
address right after the scheme, so an unclosed one (``http://[::1``, which ``urlsplit`` refuses) is not a URL."""

_TRAILING = ".,:;!?*_~"

CLOUD_HOST_SUFFIXES = (
    ".vercel.app",
    ".netlify.app",
    ".herokuapp.com",
    ".pages.dev",
    ".workers.dev",
    ".web.app",
    ".firebaseapp.com",
    ".github.io",
    ".gitlab.io",
    ".azurewebsites.net",
    ".blob.core.windows.net",
    ".s3.amazonaws.com",
    ".cloudfront.net",
    ".appspot.com",
    ".run.app",
    ".fly.dev",
    ".onrender.com",
    ".ngrok.io",
    ".ngrok-free.app",
    ".trycloudflare.com",
    ".replit.app",
    ".glitch.me",
)
"""Hosting providers whose sub-domain names a customer chooses and can abandon (plan section 4, step 1)."""

_S3_PATH_STYLE = re.compile(r"^s3[.-]([a-z0-9-]+\.)?amazonaws\.com$")

BARE_HOST_TOP_LEVEL_DOMAINS = (
    "com",
    "net",
    "org",
    "io",
    "dev",
    "ai",
    "app",
    "co",
    "sh",
    "cloud",
    "xyz",
    "me",
    "so",
    "tech",
    "site",
    "info",
    "biz",
    "us",
    "uk",
    "de",
    "fr",
    "eu",
    "run",
    "link",
    "page",
    "tools",
    "services",
    "host",
    "online",
    "store",
)
"""The top-level domains under which a name written without a scheme (``api.example.com`` in a host setting, in
inline code or in running text) is read as a host. A dotted name is far more often a file, an attribute or a
person than a host, so the list is short; a URL names its host under any top-level domain."""

CODE_NAME_ENDINGS = frozenset({"sh", "run", "host", "tools", "page"})
"""The listed top-level domains that are also how a script (``setup.sh``), a method (``Tool.run``) or a property
(``uri.host``, ``group.tools``, ``monitor.page``) ends. In the docs of published MCP packages and plugins every
name written on its own under one of them was such a code name and none was a host
(MartianSecurity/martian-notes#861). A name under one is a host only where a host setting gives it or a URL
holds it."""

STANDALONE_HOST_TOP_LEVEL_DOMAINS = tuple(item for item in BARE_HOST_TOP_LEVEL_DOMAINS if item not in CODE_NAME_ENDINGS)
"""The top-level domains under which a name is read as a host with only its ending to say so: inline code, and
the text the look-alike check reads."""


def clean_url(text: str) -> str:
    """Strip punctuation that ends a sentence rather than the URL, and an unmatched closing bracket."""
    while text and text[-1] in _TRAILING:
        text = text[:-1]
    return text


def normalise_url(url: str) -> str:
    """Lower-case scheme and host, no fragment, no default port. The path and query are kept as written."""
    try:
        parts = urlsplit(url.removeprefix("git+"))
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return url
    netloc = f"[{host}]" if ":" in host else host  # an IPv6 address keeps its brackets
    if port is not None and not ((parts.scheme == "https" and port == 443) or (parts.scheme == "http" and port == 80)):
        netloc = f"{host}:{port}"
    return urlunsplit((parts.scheme.lower(), netloc, parts.path or "/", parts.query, ""))


def host_of(url: str) -> str | None:
    try:
        host = urlsplit(url.removeprefix("git+")).hostname
    except ValueError:
        return None
    return host.lower().rstrip(".") if host else None


def is_cloud_host(host: str) -> bool:
    return host.endswith(CLOUD_HOST_SUFFIXES) or bool(_S3_PATH_STYLE.match(host))


_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")
_INET_ATON = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)(?:\.(?:0x[0-9a-f]*|[0-9]+)){0,3}$")
"""The forms the C library's ``inet_aton`` reads as an IPv4 address: decimal, octal, hexadecimal, 1 to 4 parts."""


def is_public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether a connection to ``address`` reaches the public internet and nothing private.

    ``is_global`` alone lets through multicast, deprecated site-local addresses, and IPv6 addresses that
    carry an IPv4 address inside them (NAT64, IPv4-compatible, IPv4-mapped, 6to4, Teredo), which a
    translating network delivers to the IPv4 address they carry: the metadata address among them.
    """
    if not address.is_global or address.is_multicast:
        return False
    if isinstance(address, ipaddress.IPv6Address):
        if address.is_site_local:
            return False
        inner: ipaddress.IPv4Address | None = address.ipv4_mapped or address.sixtofour
        if inner is None and address.teredo is not None:
            inner = address.teredo[1]
        if inner is None and (address in _NAT64 or address in _IPV4_COMPATIBLE):
            inner = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        if inner is not None and not is_public_address(inner):
            return False
    return True


def literal_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The address a host written as an address means, in any form a resolver accepts; ``None`` for a name.

    Besides the dotted and bracketed forms this reads what ``inet_aton`` reads (``2130706433``, ``0177.0.0.1``,
    ``0x7f.1``, ``127.1``), because the lookup the transport makes, and any proxy, connects to those too.
    """
    bare = host.strip("[]").rstrip(".").lower()
    try:
        return ipaddress.ip_address(bare)
    except ValueError:
        pass
    if not _INET_ATON.match(bare):
        return None
    try:
        return ipaddress.IPv4Address(socket.inet_aton(bare))
    except (OSError, ValueError):
        return None


def is_private_host(host: str) -> bool:
    """An address or a name that can only mean a private network, judged without any lookup."""
    name = host.strip("[]").rstrip(".").lower()
    if name in {"localhost", "localhost.localdomain"} or name.endswith((".localhost", ".local", ".internal", ".lan")):
        return True
    address = literal_address(name)
    return address is not None and not is_public_address(address)


def url_reference(url: str, role: ReferenceRole, via: str, start: int, end: int) -> Found:
    """A URL as a reference: a GitHub repository, a cloud bucket or host, or a plain URL."""
    scheme = url.split("://", 1)[0].lower()
    if scheme in {"s3", "gs"}:
        bucket = url.split("://", 1)[1].split("/", 1)[0].lower()
        return Found(ReferenceKind.CLOUD_HOST, role, url, f"{scheme}://{bucket}", via, start, end, name=bucket)
    repo = github_repository(url)
    if repo is not None and _is_repository_root(url):
        return repository(repo, role, url, via, start, end)
    host = host_of(url) or ""
    kind = ReferenceKind.CLOUD_HOST if is_cloud_host(host) else ReferenceKind.URL
    return Found(kind, role, url, normalise_url(url), via, start, end, name=host or None)


def _is_repository_root(url: str) -> bool:
    """``github.com/owner/repo`` or a ref of it, not a file, issue or wiki page under it."""
    try:
        segments = [segment for segment in urlsplit(url.removeprefix("git+")).path.split("/") if segment]
    except ValueError:
        return False
    return len(segments) == 2 or (len(segments) >= 3 and segments[2] in {"tree", "commit", "releases"})


def urls_in(text: str, role: ReferenceRole, via: str) -> list[Found]:
    """Every URL in ``text`` with the given role."""
    found = []
    for match in URL_PATTERN.finditer(text):
        url = clean_url(match.group(0))
        if len(url) <= len(match.group(0).split("://", 1)[0]) + 3:
            continue
        found.append(url_reference(url, role, via, match.start(), match.start() + len(url)))
    return found
