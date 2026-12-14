"""What the scanner may ask outside, and through which route (MartianSecurity/martian-notes#522).

A site may let the worker reach the internet, reach only some hosts, reach them only through its
proxy, or reach nothing at all. Each is a :class:`Transport` here, so every resolver, the source fetcher
and the re-checks obey it without knowing which it is:

- :class:`NoLookups`: outside lookups are off. Every request is refused before anything is sent, so the
  reference is *not attempted* (reason ``policy``) with a detail that says lookups are off, never
  unresolved and never clean. With an imported advisory database the vulnerability check still runs.
- :class:`AllowList`: only the listed hosts are asked. A host off the list is refused the same way, named
  in the detail. A pattern is a host name (``pypi.org``) or a suffix (``.githubusercontent.com``, which
  matches every host below it but not the bare name).
- A proxy (``HttpTransport(proxy=...)``): the transport connects to the proxy and asks it for a tunnel
  (``CONNECT``) to the host for HTTPS, or sends it the absolute address for HTTP. The worker then does not
  resolve the name, so it cannot refuse a name that answers a private address; a proxy inside a site's
  network may reach exactly those. The worker therefore takes a proxy only together with an allow-list
  (:func:`egress_transport` refuses one without the other).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from martian.scanner.resolvers.http import HttpRequest, HttpResponse, HttpTransport, RequestRefused, Transport

LOOKUPS_OFF = "outside lookups are off on this scanner"


class EgressError(ValueError):
    """An egress setting that cannot be used. The message is safe to print."""


def valid_pattern(pattern: str) -> bool:
    body = pattern[1:] if pattern.startswith(".") else pattern
    labels = body.split(".")
    return (
        bool(body)
        and len(body) <= 253
        and all(label and len(label) <= 63 and label.replace("-", "").isalnum() and label.isascii() for label in labels)
        and not body.startswith("-")
    )


def host_allowed(host: str, patterns: Sequence[str]) -> bool:
    host = host.lower().rstrip(".")
    for pattern in patterns:
        if pattern.startswith("."):
            if host.endswith(pattern) and len(host) > len(pattern):
                return True
        elif host == pattern:
            return True
    return False


class NoLookups:
    """Refuses every request: nothing outside is asked."""

    def send(self, request: HttpRequest, *, timeout: float, max_bytes: int) -> HttpResponse:
        host = (urlsplit(request.url).hostname or "").lower()
        raise RequestRefused(f"{LOOKUPS_OFF}; {host or request.url} was not asked")


@dataclass(frozen=True)
class AllowList:
    """Sends a request through ``inner`` only when its host matches a pattern."""

    inner: Transport
    patterns: tuple[str, ...]

    def send(self, request: HttpRequest, *, timeout: float, max_bytes: int) -> HttpResponse:
        host = (urlsplit(request.url).hostname or "").lower()
        if not host_allowed(host, self.patterns):
            raise RequestRefused(f"{host or request.url} is not on the scanner's outbound allow-list; nothing was sent")
        return self.inner.send(request, timeout=timeout, max_bytes=max_bytes)


def parse_patterns(raw: str) -> tuple[str, ...]:
    """A comma- or space-separated allow-list, lower-cased. Raises :class:`EgressError` on a bad entry."""
    patterns = tuple(item.strip().lower().rstrip(".") for item in raw.replace(",", " ").split() if item.strip())
    bad = [item for item in patterns if not valid_pattern(item)]
    if bad:
        raise EgressError(f"not a host name or .suffix: {', '.join(bad[:5])}")
    return patterns


def parse_proxy(raw: str) -> tuple[str, int]:
    """``http://host:port`` of a proxy. Credentials, paths and HTTPS to the proxy are refused."""
    parts = urlsplit(raw.strip())
    if parts.scheme != "http" or not parts.hostname:
        raise EgressError("the proxy must be an http://host:port address")
    if parts.username or parts.password or parts.query or parts.fragment or parts.path not in ("", "/"):
        raise EgressError("the proxy address must not carry credentials, a path, a query or a fragment")
    try:
        port = parts.port or 80
    except ValueError:
        raise EgressError("the proxy address has an invalid port") from None
    return parts.hostname.lower(), port


def egress_transport(*, lookups: bool, allow: Sequence[str] = (), proxy: str = "") -> Transport:
    """The transport for a scan: :class:`NoLookups` when lookups are off, else the real transport, through
    the proxy when one is given (which needs an allow-list), limited to the allow-list when one is given."""
    if not lookups:
        return NoLookups()
    patterns = tuple(allow)
    if proxy and not patterns:
        raise EgressError("a proxy is used only with an outbound allow-list")
    transport: Transport = HttpTransport(proxy=parse_proxy(proxy)) if proxy else HttpTransport()
    return AllowList(transport, patterns) if patterns else transport
