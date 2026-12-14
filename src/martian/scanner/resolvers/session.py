"""The resolver framework: one session per scan, with a cache, per-provider rate limits, credentials,
a stated user agent, a request budget and receipts (MartianSecurity/martian-notes#434).

Every request goes through :meth:`Session.ask`. It never follows a redirect; a resolver that wants
the next hop asks again, and each hop gets its own receipt. Credentials are sent only to the host
they are configured for. Answers are cached by method, address, body and whether credentials were
sent, for ``cache_seconds``: a second scan that shares the cache within that window makes no
request, and its receipts keep the time the answer was first observed.

Only answers are cached. A request that got no answer (a transport error), a server error (5xx) and a
rate-limited answer (429, or 403 with ``X-RateLimit-Remaining: 0`` or a ``Retry-After``) are kept for the
rest of that scan only, so the next scan asks again. A rate-limited answer, or a 503 with ``Retry-After``,
also holds its host until the time the answer gives (``Retry-After`` in seconds or as a date, else
``X-RateLimit-Reset``; ``DEFAULT_HOLD`` when it gives none, at most ``MAX_HOLD``): until then nothing more is
sent to that host by any scan that shares the cache, and each such request comes back as no answer, reason
``rate_limited``, with that time as its next check (MartianSecurity/martian-notes#569).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit

from martian.evals._digits import ascii_digits
from martian.scanner import __version__
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_TEXT, Evidence, EvidenceKind
from martian.scanner.references.urls import is_private_host
from martian.scanner.resolvers.http import (
    HttpRequest,
    HttpResponse,
    Reason,
    RequestRefused,
    Transport,
    TransportError,
)

DEFAULT_USER_AGENT = f"martian-scanner/{__version__} (reference resolver)"

PROVIDER_HOSTS: Mapping[str, str] = {
    "github": "api.github.com",
    "pypi": "pypi.org",
    "npm": "registry.npmjs.org",
    "npm-downloads": "api.npmjs.org",
    "osv": "api.osv.dev",
}
"""The one host each provider's credentials may be sent to."""

DEFAULT_HOLD = timedelta(seconds=60)
"""How long a host that rate limited without saying until when is left alone."""
MAX_HOLD = timedelta(days=1)
"""The longest a host's own answer can hold it; a longer ``Retry-After`` is read as this."""


@dataclass(frozen=True)
class Recheck:
    """When a fact is due to be checked again (plan section 4, step 6; decision A8)."""

    mutable: timedelta = timedelta(0)
    """Unpinned packages, branches and script URLs: on every scan."""
    ownership: timedelta = timedelta(days=1)
    """Names, owners and registration state: daily."""
    advisories: timedelta = timedelta(days=1)
    unresolved: timedelta = timedelta(hours=1)
    """A reference with no answer is asked again soon."""


@dataclass(frozen=True)
class ResolverSettings:
    user_agent: str = DEFAULT_USER_AGENT
    network_path: str = "scanner worker egress"
    """Named in every receipt as where the question was asked from."""
    timeout_seconds: float = 10.0
    max_response_bytes: int = 16 * 1024 * 1024
    max_redirects: int = 5
    max_requests: int = 400
    """The most requests one scan may make. References left when it runs out are not attempted."""
    cache_seconds: int = 3600
    credentials: Mapping[str, str] = field(default_factory=dict, repr=False)
    """Provider name to token. Only ``github`` is read today."""
    min_interval_seconds: Mapping[str, float] = field(
        default_factory=lambda: {
            "github": 0.5,
            "pypi": 0.05,
            "npm": 0.05,
            "npm-downloads": 0.2,
            "osv": 0.05,
            "web": 0.2,
            "rdap": 0.5,
            "dns": 0.05,
            "cloud": 0.2,
            "mcp": 0.2,
            "mcp-registry": 0.2,
            "oci": 0.2,
            "docker-hub": 0.5,
        }
    )
    dependency_depth: int = 1
    """How many levels of registry metadata the dependency closure follows below a direct dependency."""
    recheck: Recheck = field(default_factory=Recheck)
    rdap_bootstrap: str = "https://data.iana.org/rdap/dns.json"
    """IANA's bootstrap file: which RDAP service answers for each top-level domain (RFC 9224)."""
    dns_over_https: str = "https://dns.google/resolve"
    """The DNS-over-HTTPS JSON interface DNS questions are asked through. It learns every host name asked about."""
    mcp_registry: str = "https://registry.modelcontextprotocol.io/v0.1/servers"
    """The official MCP Registry's server list, asked where a remote server is listed."""
    lookups: bool = True
    """Whether anything outside may be asked. Off, every request is refused before it is sent
    (``martian.scanner.resolvers.egress``) and only an imported advisory database answers."""
    allow_hosts: tuple[str, ...] = ()
    """When not empty, the only hosts that may be asked (``egress.AllowList``)."""
    proxy: str = ""
    """``http://host:port`` of a proxy every request goes through; only with ``allow_hosts``."""
    advisory_db: str | None = None
    """An imported advisory database (``martian.scanner.advisories``). When set, OSV's package advisories are
    read from it and OSV is not asked over the network."""


class BudgetExhausted(Exception):
    """The scan's request budget is spent."""


@dataclass(frozen=True)
class Exchange:
    """One question and its answer: an HTTP response, or the reason there was none."""

    request: HttpRequest
    provider: str
    observed_at: datetime
    authenticated: bool
    response: HttpResponse | None = None
    error: TransportError | None = None
    cached: bool = False
    retry_at: datetime | None = None
    """For a rate-limited or held request: when the host may be asked again. The receipt's next check."""

    @property
    def status(self) -> int | None:
        return self.response.status if self.response is not None else None

    def json(self) -> Any:
        """The answer as JSON. Raises ``ValueError`` when it is not JSON or was cut at the size cap."""
        if self.response is None:
            raise ValueError("no answer")
        if self.response.truncated:
            raise ValueError("the answer was cut at the size cap")
        try:
            return json.loads(self.response.body.decode("utf-8"))
        except RecursionError:
            # An answer nested deeper than the decoder recurses is not an answer any resolver reads.
            raise ValueError("the answer nests too deeply to read") from None


class ResponseCache:
    """Answers kept for ``ttl`` seconds, shared by every session that is given this cache.

    With ``max_bytes``, the bodies kept add up to at most that many bytes: the oldest answers are
    dropped first. A cache is picklable, so the worker hands it to each spawned resolve stage and
    keeps what the stage returns for the next scan of the same organisation.
    """

    def __init__(
        self, ttl_seconds: int, *, clock: Callable[[], datetime] | None = None, max_bytes: int | None = None
    ) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._max_bytes = max_bytes
        self._entries: dict[str, Exchange] = {}
        self._holds: dict[str, datetime] = {}
        """Host to the time a rate-limited answer said to wait until."""

    def __getstate__(self) -> dict[str, Any]:
        # The clock may be a closure; a cache that crosses a process boundary uses the real clock.
        state = dict(self.__dict__)
        state["_clock"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state.setdefault("_holds", {})
        self.__dict__.update(state)
        self._clock = lambda: datetime.now(UTC)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def size_bytes(self) -> int:
        return sum(_body_size(entry) for entry in self._entries.values())

    def get(self, key: str) -> Exchange | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._clock() - entry.observed_at > self._ttl:
            del self._entries[key]
            return None
        return entry

    def put(self, key: str, exchange: Exchange) -> None:
        self._entries.pop(key, None)
        self._entries[key] = exchange
        self._trim()

    def hold(self, host: str, until: datetime) -> None:
        """Ask ``host`` nothing more until ``until`` (a rate-limited answer); a later hold extends it."""
        current = self._holds.get(host)
        if current is None or until > current:
            self._holds[host] = until

    def held_until(self, host: str) -> datetime | None:
        until = self._holds.get(host)
        if until is not None and self._clock() >= until:
            del self._holds[host]
            return None
        return until

    def prune(self) -> None:
        """Drop every answer older than the window and every hold that ended, then the oldest answers until the
        bodies fit ``max_bytes``."""
        now = self._clock()
        for key in [key for key, entry in self._entries.items() if now - entry.observed_at > self._ttl]:
            del self._entries[key]
        for host in [host for host, until in self._holds.items() if now >= until]:
            del self._holds[host]
        self._trim()

    def _trim(self) -> None:
        if self._max_bytes is None:
            return
        total = self.size_bytes
        for key in list(self._entries):
            if total <= self._max_bytes:
                break
            total -= _body_size(self._entries.pop(key))


def _body_size(exchange: Exchange) -> int:
    return len(exchange.response.body) if exchange.response is not None else 0


class RateLimiter:
    """Spaces requests to one provider at least ``min_interval`` apart."""

    def __init__(
        self,
        intervals: Mapping[str, float],
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._intervals = dict(intervals)
        self._monotonic = monotonic
        self._sleep = sleep
        self._last: dict[str, float] = {}

    def wait(self, provider: str) -> None:
        interval = self._intervals.get(provider, 0.0)
        last = self._last.get(provider)
        now = self._monotonic()
        if last is not None and now - last < interval:
            self._sleep(interval - (now - last))
            now = self._monotonic()
        self._last[provider] = now


class Session:
    """The resolver session of one scan."""

    def __init__(
        self,
        transport: Transport,
        settings: ResolverSettings | None = None,
        *,
        cache: ResponseCache | None = None,
        clock: Callable[[], datetime] | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.settings = settings or ResolverSettings()
        self.transport = transport
        self.clock = clock or (lambda: datetime.now(UTC))
        self.cache = cache if cache is not None else ResponseCache(self.settings.cache_seconds, clock=self.clock)
        self.limiter = limiter or RateLimiter(self.settings.min_interval_seconds)
        self.requests_made = 0
        self._failed: dict[str, Exchange] = {}
        """Requests that got no answer in this scan. Not shared through the cache: a failure is asked again
        on the next scan."""

    def ask(
        self,
        provider: str,
        url: str,
        *,
        method: str = "GET",
        headers: Mapping[str, str] | None = None,
        body: bytes | None = None,
        max_bytes: int | None = None,
    ) -> Exchange:
        """One request to ``url``, or the cached answer. Never follows a redirect."""
        host = _hostname(url)
        token = self.settings.credentials.get(provider)
        authenticated = bool(token) and PROVIDER_HOSTS.get(provider) == host
        merged = {"User-Agent": self.settings.user_agent, "Accept": "application/json"}
        merged.update(headers or {})
        if authenticated:
            merged["Authorization"] = f"Bearer {token}"
        request = HttpRequest(method, url, tuple(sorted(merged.items())), body)
        bearer = authenticated or any(name.lower() == "authorization" for name in (headers or {}))
        key = _cache_key(
            method, url, body, bearer, merged.get("Accept", ""), max_bytes or self.settings.max_response_bytes
        )
        cached = self.cache.get(key) or self._failed.get(key)
        if cached is not None:
            return Exchange(
                request=_public(request),
                provider=provider,
                observed_at=cached.observed_at,
                authenticated=authenticated,
                response=cached.response,
                error=cached.error,
                cached=True,
                retry_at=cached.retry_at,
            )
        held = self.cache.held_until(host)
        if held is not None:
            detail = f"not sent: {host} rate limited this scanner and asked it to wait until {held.isoformat()}"
            error = TransportError(Reason.RATE_LIMITED, detail)
            return Exchange(_public(request), provider, self.clock(), authenticated, error=error, retry_at=held)
        if is_private_host(host):
            error = TransportError(Reason.PRIVATE_ADDRESS, f"{host} is a private or local address; nothing was sent")
            return Exchange(_public(request), provider, self.clock(), authenticated, error=error)
        if self.requests_made >= self.settings.max_requests:
            raise BudgetExhausted(f"{self.settings.max_requests} requests made")
        self.limiter.wait(provider)
        self.requests_made += 1
        observed_at = self.clock()
        try:
            response = self.transport.send(
                request,
                timeout=self.settings.timeout_seconds,
                max_bytes=max_bytes or self.settings.max_response_bytes,
            )
            observed_at = response.observed_at or observed_at
            exchange = Exchange(_public(request), provider, observed_at, authenticated, response=response)
        except TransportError as error:
            exchange = Exchange(_public(request), provider, observed_at, authenticated, error=error)
            self._failed[key] = exchange
            return exchange
        if rate_limited(response) or response.status >= 500:
            # Not an answer: kept for this scan only, and a host that asked to be left alone is held.
            until = _retry_at(response, observed_at)
            if until is not None:
                exchange = replace(exchange, retry_at=until)
                self.cache.hold(host, until)
            self._failed[key] = exchange
            return exchange
        self.cache.put(key, exchange)
        return exchange

    def ask_if_allowed(self, provider: str, url: str, **options: Any) -> Exchange | None:
        """:meth:`ask` for a supporting question a resolver can do without, such as a download count.

        ``None`` when the transport declined to send it; the resolver then records that fact as not read.
        """
        try:
            return self.ask(provider, url, **options)
        except RequestRefused:
            return None

    def receipt(self, exchange: Exchange, summary: str, next_check: timedelta) -> Evidence:
        """The receipt for one exchange: what was asked, from where, when, the answer and the next check."""
        request = exchange.request
        query = f"{request.method} {request.url}"
        if request.body:
            query += f" {request.body.decode('utf-8', errors='replace')}"
        if exchange.authenticated:
            query += " (authenticated)"
        host = _hostname(request.url)
        source = f"{host} via {self.settings.network_path}"
        if exchange.response is not None and exchange.response.address:
            source += f", connected to {exchange.response.address}"
        if exchange.cached:
            source += ", answer from the scanner cache"
        return Evidence(
            kind=EvidenceKind.RESOLUTION,
            level=EvidenceLevel.RESOLVED,
            summary=summary[:MAX_TEXT],
            query=query[:MAX_TEXT],
            source=source[:MAX_TEXT],
            observed_at=exchange.observed_at,
            answer=answer_text(exchange)[:MAX_TEXT],
            content_sha256=hashlib.sha256(exchange.response.body).hexdigest()
            if exchange.response is not None
            else None,
            next_check_at=exchange.retry_at if exchange.retry_at is not None else exchange.observed_at + next_check,
        )


def _hostname(url: str) -> str:
    """The host of ``url`` in lower case; empty for an address ``urlsplit`` cannot read (the transport then
    refuses it as not well-formed)."""
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def answer_text(exchange: Exchange) -> str:
    if exchange.error is not None:
        return f"no answer: {exchange.error.reason.value}: {exchange.error.detail}"
    assert exchange.response is not None
    response = exchange.response
    text = f"HTTP {response.status}"
    location = response.header("location")
    if location:
        text += f", Location: {location}"
    if response.truncated:
        text += ", body cut at the size cap"
    return text


def rate_limited(response: HttpResponse) -> bool:
    """429, or a 403 that says it is a rate limit: GitHub's primary limit (``X-RateLimit-Remaining: 0``) or a
    secondary limit (``Retry-After``)."""
    if response.status == 429:
        return True
    return response.status == 403 and (
        response.header("x-ratelimit-remaining") == "0" or response.header("retry-after") is not None
    )


def _retry_at(response: HttpResponse, observed_at: datetime) -> datetime | None:
    """When a rate-limited answer, or a 503 that says so, allows the next request; ``None`` for any other
    server error (it is asked again on the next scan)."""
    limited = rate_limited(response)
    after = (response.header("retry-after") or "").strip()
    if not limited and not (response.status == 503 and after):
        return None
    until: datetime | None = None
    if ascii_digits(after):
        until = observed_at + timedelta(seconds=min(int(after), int(MAX_HOLD.total_seconds())))
    elif after:
        try:
            until = parsedate_to_datetime(after)
        except (TypeError, ValueError, IndexError):
            until = None
        if until is not None and until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
    reset = (response.header("x-ratelimit-reset") or "").strip()
    if until is None and ascii_digits(reset) and response.header("x-ratelimit-remaining") == "0":
        try:
            until = datetime.fromtimestamp(int(reset), UTC)
        except (OverflowError, OSError, ValueError):
            until = None
    if until is None or until <= observed_at:
        until = observed_at + DEFAULT_HOLD
    return min(until, observed_at + MAX_HOLD)


def reason_for_status(exchange: Exchange) -> Reason:
    """The unresolved reason for an answer that is not a success, a redirect or a not-found."""
    status = exchange.status or 0
    if exchange.response is not None and rate_limited(exchange.response):
        return Reason.RATE_LIMITED
    if status in {401, 403, 407}:
        return Reason.SIGN_IN_REQUIRED
    if status == 451:
        return Reason.LEGAL_BLOCK
    if status >= 500:
        return Reason.SERVER_ERROR
    return Reason.UNEXPECTED_ANSWER


def _cache_key(method: str, url: str, body: bytes | None, authenticated: bool, accept: str, cap: int) -> str:
    """Two requests share an answer only when they read as far: a probe cut at a small cap is no answer to a
    request that reads the whole body (a re-check's deep fetch, ``martian.scanner.recheck``)."""
    hasher = hashlib.sha256()
    for part in (method, url, accept, "auth" if authenticated else "anon", str(cap)):
        hasher.update(part.encode("utf-8", "surrogateescape"))
        hasher.update(b"\0")
    hasher.update(body or b"")
    return hasher.hexdigest()


def _public(request: HttpRequest) -> HttpRequest:
    """The request without its credentials, as it is kept in a receipt or the cache."""
    return HttpRequest(
        request.method,
        request.url,
        tuple((name, value) for name, value in request.headers if name.lower() != "authorization"),
        request.body,
    )
