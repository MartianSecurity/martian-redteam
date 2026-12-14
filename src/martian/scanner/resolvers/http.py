"""The HTTP transport resolvers ask through, and the address check every request passes.

Resolvers depend on the :class:`Transport` protocol, so tests pass a fake and never touch the
network. :class:`HttpTransport` is the real one, built on ``http.client`` so that it:

- accepts only ``http`` and ``https``;
- resolves the host once, refuses the request when any address is private, loopback, link-local,
  multicast or otherwise not global, and connects to the checked address (no second lookup);
- verifies TLS against the host name;
- never follows a redirect: a 3xx comes back as an answer, and the caller records it as a hop and
  decides whether to ask again;
- caps the time of the whole exchange with one deadline (a timer shuts the socket when it passes, so an
  answer that drips a few bytes at a time cannot outlast it) and the bytes read; a body over the cap is cut and marked
  ``truncated``, never passed off as complete.

Given a proxy, it connects to the proxy instead: a ``CONNECT`` tunnel for HTTPS (TLS is still verified
against the host name, end to end) and the absolute address for HTTP. It then does not resolve the host
itself, so the address check is the proxy's; it still refuses a host written as a private address or a
local name. ``martian.scanner.resolvers.egress`` allows a proxy only with an allow-list.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import socket
import ssl
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Protocol
from urllib.parse import urljoin, urlsplit

from martian.evals._digits import ascii_digits
from martian.scanner.references.urls import is_private_host, is_public_address


class Reason(StrEnum):
    """Why a reference was not answered, or not asked about at all."""

    # Asked, no usable answer: the reference is unresolved.
    SIGN_IN_REQUIRED = "sign_in_required"
    """401, 403 or 407: the answer is behind a sign-in."""
    PRIVATE_ADDRESS = "private_address"
    """The host is, or resolves to, a private, loopback or link-local address. Nothing was sent."""
    TIMEOUT = "timeout"
    SIZE_CAP = "size_cap"
    """The answer was larger than the cap and was not read whole."""
    RATE_LIMITED = "rate_limited"
    SERVER_ERROR = "server_error"
    NETWORK_ERROR = "network_error"
    """The connection or TLS failed, or the host name could not be looked up at this time."""
    UNEXPECTED_ANSWER = "unexpected_answer"
    """An answer that does not have the shape the registry documents."""
    TOO_MANY_REDIRECTS = "too_many_redirects"
    UNSUPPORTED = "unsupported"
    """Not an HTTP or HTTPS address."""
    LEGAL_BLOCK = "legal_block"
    """451: withheld for legal reasons."""
    # Not asked: the reference is not attempted.
    OFFLINE = "offline"
    """The scan ran without the resolve stage."""
    NO_RESOLVER = "no_resolver"
    """No resolver exists yet for this kind of reference or registry."""
    BUDGET = "budget"
    """The scan's request budget ran out before this reference was asked about."""
    POLICY = "policy"
    """The transport declined to send the request: a policy forbids it, or a replay has no recorded answer."""
    VERSION_NOT_DETERMINED = "version_not_determined"
    """The version could not be read from what is written (a runtime named in prose without one), so
    there was nothing exact to look up."""
    DEPTH_LIMIT = "depth_limit"
    """Found in fetched content deeper than the scan follows (MartianSecurity/martian-notes#447)."""


class TransportError(Exception):
    """A request that got no HTTP answer, with the reason and a short detail."""

    def __init__(self, reason: Reason, detail: str, *, address: str | None = None) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason
        self.detail = detail
        self.address = address


class RequestRefused(Exception):
    """The transport declined to send a request at all. Nothing was asked, so the reference is not
    attempted (reason ``policy``), never unresolved and never clean."""


class NoSuchHost(TransportError):
    """DNS answered that the name does not exist. A fact about the name, not a failure to ask."""

    def __init__(self, host: str) -> None:
        super().__init__(Reason.NETWORK_ERROR, f"{host} has no address")


@dataclass(frozen=True)
class HttpRequest:
    method: str
    url: str
    headers: tuple[tuple[str, str], ...] = ()
    body: bytes | None = None


@dataclass(frozen=True)
class HttpResponse:
    status: int
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    """Header names in lower case."""
    body: bytes = b""
    truncated: bool = False
    address: str | None = None
    """The address the transport connected to."""
    observed_at: datetime | None = None
    """When the answer was given, when the transport knows better than the session's clock (a replay)."""

    def header(self, name: str) -> str | None:
        return self.headers.get(name.lower())


class Transport(Protocol):
    def send(self, request: HttpRequest, *, timeout: float, max_bytes: int) -> HttpResponse:
        """One request, no redirects followed. Raises :class:`TransportError` when there is no answer,
        and :class:`RequestRefused` when the request is not sent at all."""
        ...


def check_address(host: str, port: int) -> str:
    """The first address of ``host`` when every address it resolves to is public; raises otherwise."""
    if is_private_host(host):
        raise TransportError(Reason.PRIVATE_ADDRESS, f"{host} is a private or local address")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        if error.errno in (socket.EAI_NONAME, getattr(socket, "EAI_NODATA", socket.EAI_NONAME)):
            raise NoSuchHost(host) from None
        raise TransportError(Reason.NETWORK_ERROR, f"{host} could not be looked up: {error.strerror}") from None
    except (UnicodeError, ValueError):
        # A label the IDNA codec refuses (over 63 characters, empty) or a NUL: no lookup can be made.
        raise TransportError(Reason.UNSUPPORTED, "the host name cannot be looked up as written") from None
    addresses = [str(info[4][0]) for info in infos]
    if not addresses:
        raise NoSuchHost(host)
    for address in addresses:
        if not is_public_address(ipaddress.ip_address(address.split("%", 1)[0])):
            raise TransportError(
                Reason.PRIVATE_ADDRESS, f"{host} resolves to {address}, which is not public", address=address
            )
    return addresses[0]


class HttpTransport:
    """The real transport. One connection per request; nothing is kept between requests."""

    def __init__(self, *, tls_context: ssl.SSLContext | None = None, proxy: tuple[str, int] | None = None) -> None:
        self._tls = tls_context or ssl.create_default_context()
        self._proxy = proxy

    def send(self, request: HttpRequest, *, timeout: float, max_bytes: int) -> HttpResponse:
        try:
            parts = urlsplit(request.url)
            hostname = parts.hostname
        except ValueError:
            raise TransportError(Reason.UNSUPPORTED, "not a well-formed address") from None
        scheme = parts.scheme.lower()
        if scheme not in {"http", "https"} or not hostname:
            raise TransportError(Reason.UNSUPPORTED, f"{scheme or 'no'} scheme")
        host = hostname.lower()
        try:
            port = parts.port or (443 if scheme == "https" else 80)
        except ValueError:
            raise TransportError(Reason.UNSUPPORTED, "invalid port") from None
        deadline = time.monotonic() + timeout
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"
        if self._proxy is not None:
            if is_private_host(host):
                raise TransportError(Reason.PRIVATE_ADDRESS, f"{host} is a private or local address")
            address = f"proxy {self._proxy[0]}:{self._proxy[1]}"
        else:
            address = check_address(host, port)
        watchdog: threading.Timer | None = None
        try:
            sock = socket.create_connection((address, port) if self._proxy is None else self._proxy, timeout=timeout)
            # A per-read timeout does not bound an answer that drips a few bytes at a time, so the
            # whole exchange has one deadline: when it passes, the socket is shut and the read ends.
            watchdog = threading.Timer(max(0.0, deadline - time.monotonic()), _shut, (sock,))
            watchdog.daemon = True
            watchdog.start()
            if self._proxy is not None:
                if scheme == "https":
                    _tunnel(sock, host, port, address)
                else:
                    path = f"http://{parts.netloc}{path}"
            if scheme == "https":
                sock = self._tls.wrap_socket(sock, server_hostname=host)
            connection = http.client.HTTPConnection(host, port, timeout=timeout)
            connection.sock = sock
            headers = dict(request.headers)
            headers.setdefault("Accept-Encoding", "identity")
            headers.setdefault("Connection", "close")
            connection.request(request.method, path, body=request.body, headers=headers)
            response = connection.getresponse()
            chunks: list[bytes] = []
            size = 0
            truncated = False
            while True:
                if time.monotonic() > deadline:
                    raise TransportError(Reason.TIMEOUT, f"no complete answer within {timeout:g} s", address=address)
                # read1 returns what one read of the socket gives, so the deadline is checked between reads.
                chunk = response.read1(min(65536, max_bytes + 1 - size))
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
                if size > max_bytes:
                    truncated = True
                    break
            body = b"".join(chunks)[:max_bytes]
            result = HttpResponse(
                status=response.status,
                url=request.url,
                headers={name.lower(): value for name, value in response.getheaders()},
                body=body,
                truncated=truncated,
                address=address,
            )
            connection.close()
            if truncated is False and time.monotonic() > deadline:
                # The watchdog shut the socket: what was read is not the whole answer.
                raise TransportError(Reason.TIMEOUT, f"no complete answer within {timeout:g} s", address=address)
            return result
        except TransportError:
            raise
        except TimeoutError:
            raise TransportError(Reason.TIMEOUT, f"no answer within {timeout:g} s", address=address) from None
        except (OSError, http.client.HTTPException, UnicodeError) as error:
            # UnicodeError: an address with a character the request line cannot carry (a byte that is not UTF-8).
            if time.monotonic() >= deadline:
                raise TransportError(
                    Reason.TIMEOUT, f"no complete answer within {timeout:g} s", address=address
                ) from None
            if isinstance(error, ssl.SSLError):
                raise TransportError(
                    Reason.NETWORK_ERROR, f"TLS failed: {error.reason or error}", address=address
                ) from None
            raise TransportError(
                Reason.NETWORK_ERROR, f"{type(error).__name__}: {error}"[:300], address=address
            ) from None
        finally:
            if watchdog is not None:
                watchdog.cancel()


def next_location(current: str, location: str) -> str | None:
    """The address a redirect's ``Location`` names, resolved against ``current``; ``None`` when it is not a
    well-formed address (a bracket that does not close, a port out of range), which ``urljoin`` and
    ``urlsplit`` raise on. Whether its scheme and host may be asked is the caller's and the transport's check.
    """
    try:
        joined = urljoin(current, location.strip())
        parts = urlsplit(joined)
        _ = parts.hostname, parts.port
    except ValueError:
        return None
    return joined


def _shut(sock: socket.socket) -> None:
    """End a socket's reads and writes from the deadline's timer thread."""
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


_MAX_TUNNEL_ANSWER = 16 * 1024


def _tunnel(sock: socket.socket, host: str, port: int, address: str) -> None:
    """Ask the proxy for a tunnel to ``host:port``. Raises :class:`TransportError` unless it answers 2xx."""
    target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    sock.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode("ascii"))
    answer = b""
    while b"\r\n\r\n" not in answer:
        chunk = sock.recv(1024)
        if not chunk:
            raise TransportError(Reason.NETWORK_ERROR, "the proxy closed the connection", address=address)
        answer += chunk
        if len(answer) > _MAX_TUNNEL_ANSWER:
            raise TransportError(Reason.NETWORK_ERROR, "the proxy's answer to CONNECT is too long", address=address)
    status_line = answer.split(b"\r\n", 1)[0].decode("latin-1")
    fields = status_line.split(" ", 2)
    status = int(fields[1]) if len(fields) > 1 and ascii_digits(fields[1]) else 0
    if status == 407:
        raise TransportError(Reason.SIGN_IN_REQUIRED, "the proxy asks for credentials", address=address)
    if not 200 <= status < 300:
        raise TransportError(
            Reason.NETWORK_ERROR, f"the proxy refused the tunnel: {status_line[:100]}", address=address
        )
