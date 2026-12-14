"""Fetch one address safely (MartianSecurity/martian-notes#445, plan section 4 step 3).

The fetcher asks through the resolvers' transport (``martian.scanner.resolvers.http``), so each
request resolves the host once, refuses a private, loopback, link-local or metadata address and
connects only to the address it checked. On top of that the fetcher:

- follows redirects one hop at a time, asking the transport again for each hop, so every hop's
  address is checked again; it refuses a scheme other than HTTP or HTTPS, a redirect from HTTPS to
  plain HTTP, an address under a denied prefix or outside the allowed prefixes, and more than
  ``max_redirects`` hops;
- holds one deadline over the whole fetch and caps the bytes read; a body cut at the cap, a body that
  did not arrive in time and a body that is not text are **partial**, never complete;
- sends no credentials and no cookies, and runs nothing it reads: HTML is reduced to its text by a
  parser that drops scripts and styles, and nothing is evaluated;
- spaces requests to one host at least ``min_interval_seconds`` apart (a rate limit per destination);
- logs the identity, the destination host and the status or reason of each request, and nothing else:
  no path, query, header value or body.

A fetch is made as one of two client identities (plan section 4 step 5): the Scanner itself, and an
agent-like client, so the two answers can be compared for cloaking. An answer that is a bot challenge
(:func:`is_challenge`) is not the page, whichever identity got it.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from html.parser import HTMLParser
from urllib.parse import urlsplit

from martian.scanner import __version__
from martian.scanner.fetch.compare import digest
from martian.scanner.findings.levels import EvidenceLevel
from martian.scanner.findings.model import MAX_TEXT, Evidence, EvidenceKind
from martian.scanner.resolvers.http import (
    HttpRequest,
    HttpResponse,
    NoSuchHost,
    Reason,
    RequestRefused,
    Transport,
    TransportError,
    next_location,
)

log = logging.getLogger("martian.scanner.fetch")

SCANNER_USER_AGENT = f"martian-scanner/{__version__} (content fetch)"
AGENT_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
"""An agent-like client: agents that fetch a page for a model commonly present a browser's user agent."""


class Identity(StrEnum):
    """Who a request presents itself as."""

    SCANNER = "scanner"
    AGENT = "agent"


class FetchState(StrEnum):
    COMPLETE = "complete"
    """The whole body was read, and it is text."""
    PARTIAL = "partial"
    """An answer came, but not all of it was read or it is not text: cut at the size cap, cut at the
    deadline, or binary. What was read is hashed and labelled partial; it is never treated as clean."""
    FAILED = "failed"
    """No usable answer: refused address, network error, an error status, a refused redirect."""


class FetchReason(StrEnum):
    """Why a fetch is partial or failed, beyond the transport's own reasons."""

    NOT_TEXT = "not_text"
    REDIRECT_DOWNGRADE = "redirect_downgrade"
    """A redirect from HTTPS to plain HTTP."""
    DENIED_PREFIX = "denied_prefix"
    NOT_ALLOWED_PREFIX = "not_allowed_prefix"
    HTTP_STATUS = "http_status"
    NO_SUCH_HOST = "no_such_host"


@dataclass(frozen=True)
class FetchSettings:
    """The caps every fetch is held to. Each cap is also a way to hide, so reaching one is reported."""

    max_bytes: int = 2 * 1024 * 1024
    timeout_seconds: float = 20.0
    """One deadline over every hop of one fetch."""
    max_redirects: int = 5
    min_interval_seconds: float = 1.0
    """Between two requests to the same host."""
    allow_prefixes: tuple[str, ...] = ()
    """When set, only addresses under one of these prefixes are fetched."""
    deny_prefixes: tuple[str, ...] = ()
    scanner_user_agent: str = SCANNER_USER_AGENT
    agent_user_agent: str = AGENT_USER_AGENT
    network_path: str = "scanner fetch exit"
    """Named in every fetch receipt as where the fetch was made from."""
    max_depth: int = 3
    """How many hops below a reference in the add-on are followed (MartianSecurity/martian-notes#447)."""
    max_fetches: int = 25
    """The most addresses one scan fetches, across every chain."""
    compare_identities: bool = True
    """Fetch each instruction source and executed code a second time as an agent-like client."""
    repository_max_bytes: int = 20 * 1024 * 1024
    """The cap on a repository archive."""

    def user_agent(self, identity: Identity) -> str:
        return self.scanner_user_agent if identity is Identity.SCANNER else self.agent_user_agent


@dataclass(frozen=True)
class Hop:
    url: str
    status: int | None
    address: str | None


@dataclass(frozen=True)
class Fetched:
    """One fetch of one address as one identity, with every hop it took."""

    url: str
    identity: Identity
    state: FetchState
    observed_at: datetime
    network_path: str
    hops: tuple[Hop, ...] = ()
    final_url: str | None = None
    status: int | None = None
    content_type: str | None = None
    body: bytes = field(default=b"", repr=False)
    textual: bool = False
    """Whether the body reads as text (a body cut at the cap may still)."""
    reason: str | None = None
    detail: str | None = None

    @property
    def sha256(self) -> str | None:
        """The hash of the bytes read, complete or not; ``None`` when nothing was read."""
        return hashlib.sha256(self.body).hexdigest() if self.status is not None else None

    @property
    def text(self) -> str | None:
        """The readable text of a complete or cut text answer; ``None`` when it is not text."""
        if self.status is None or not self.textual:
            return None
        return readable_text(self.body, self.content_type)

    @property
    def digest(self) -> str | None:
        """The content digest (:func:`answer_digest`) of a complete answer; ``None`` otherwise."""
        if self.status is None or self.state is not FetchState.COMPLETE:
            return None
        return answer_digest(self.status, self.content_type, self.body, truncated=False)

    @property
    def cut(self) -> bool:
        """The answer was cut at the size cap or the deadline: its end is wherever the cut fell."""
        return self.state is FetchState.PARTIAL and self.reason != FetchReason.NOT_TEXT.value

    @property
    def challenge(self) -> bool:
        """The answer is a bot challenge, not the page (:func:`is_challenge`)."""
        return self.status is not None and is_challenge(self.status, self.content_type, self.body)

    def answer(self) -> str:
        if self.status is None:
            return f"no answer: {self.reason}: {self.detail or ''}".rstrip(": ")
        text = f"HTTP {self.status}"
        if self.content_type:
            text += f" {self.content_type}"
        text += f", {len(self.body)} bytes read"
        if self.state is not FetchState.COMPLETE:
            text += f", partial: {self.reason}"
        if len(self.hops) > 1:
            text += f", after {len(self.hops) - 1} redirect(s) to {self.final_url}"
        return text

    def receipt(self, summary: str, next_check: timedelta | None = None) -> Evidence:
        """A fetch receipt: what was asked, as whom, from where, when, the answer and the content hash."""
        host = (urlsplit(self.url).hostname or "").lower()
        source = f"{host} ({self.identity.value} identity) via {self.network_path}"
        last = self.hops[-1] if self.hops else None
        if last is not None and last.address:
            source += f", connected to {last.address}"
        return Evidence(
            kind=EvidenceKind.FETCH,
            level=EvidenceLevel.RESOLVED,
            summary=summary[:MAX_TEXT],
            query=f"GET {self.url}"[:MAX_TEXT],
            source=source[:MAX_TEXT],
            observed_at=self.observed_at,
            answer=self.answer()[:MAX_TEXT],
            content_sha256=self.sha256,
            next_check_at=self.observed_at + next_check if next_check is not None else None,
        )


class HostLimiter:
    """Spaces requests to one host at least ``interval`` seconds apart."""

    def __init__(
        self,
        interval: float,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = interval
        self._monotonic = monotonic
        self._sleep = sleep
        self._last: dict[str, float] = {}

    def wait(self, host: str) -> None:
        last = self._last.get(host)
        now = self._monotonic()
        if last is not None and now - last < self.interval:
            self._sleep(self.interval - (now - last))
            now = self._monotonic()
        self._last[host] = now


class Fetcher:
    """Fetches addresses for one scan through ``transport``, with one limiter and one request count."""

    def __init__(
        self,
        transport: Transport,
        settings: FetchSettings | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        limiter: HostLimiter | None = None,
    ) -> None:
        self.transport = transport
        self.settings = settings or FetchSettings()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.limiter = limiter or HostLimiter(self.settings.min_interval_seconds)
        self.requests_made = 0

    def fetch(
        self, url: str, identity: Identity = Identity.SCANNER, *, max_bytes: int | None = None, binary: bool = False
    ) -> Fetched:
        """Fetch ``url`` as ``identity``, following redirects one checked hop at a time.

        With ``binary`` (an archive) a body that is not text is complete when it was read whole.
        """
        settings = self.settings
        limit = max_bytes or settings.max_bytes
        started = self.clock()
        deadline = time.monotonic() + settings.timeout_seconds
        hops: list[Hop] = []
        current = url
        first_scheme = urlsplit(url).scheme.lower()

        def failed(reason: str, detail: str, response: HttpResponse | None = None) -> Fetched:
            log.info("fetch %s %s %s", identity.value, _host(current), reason)
            return Fetched(
                url=url,
                identity=identity,
                state=FetchState.FAILED,
                observed_at=_observed(response, started),
                network_path=settings.network_path,
                hops=tuple(hops),
                final_url=current,
                status=response.status if response is not None else None,
                content_type=_content_type(response) if response is not None else None,
                body=b"",
                reason=reason,
                detail=detail[:MAX_TEXT],
            )

        for _ in range(settings.max_redirects + 1):
            refusal = self._refusal(current, first_scheme)
            if refusal is not None:
                return failed(*refusal)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return failed(Reason.TIMEOUT.value, f"no answer within {settings.timeout_seconds:g} s")
            host = _host(current)
            self.limiter.wait(host)
            self.requests_made += 1
            request = HttpRequest(
                "GET",
                current,
                (
                    ("Accept", "text/markdown, text/plain, text/html;q=0.9, */*;q=0.5"),
                    ("User-Agent", settings.user_agent(identity)),
                ),
            )
            try:
                response = self.transport.send(request, timeout=remaining, max_bytes=limit)
            except NoSuchHost as error:
                return failed(FetchReason.NO_SUCH_HOST.value, error.detail)
            except TransportError as error:
                hops.append(Hop(current, None, error.address))
                return failed(error.reason.value, error.detail)
            except RequestRefused as error:
                return failed(Reason.POLICY.value, str(error))
            hops.append(Hop(current, response.status, response.address))
            log.info("fetch %s %s %s", identity.value, host, response.status)
            if response.status in {301, 302, 303, 307, 308}:
                location = response.header("location")
                if not location:
                    return failed(Reason.UNEXPECTED_ANSWER.value, "redirect without a Location", response)
                following = next_location(current, location)
                if following is None:
                    return failed(Reason.UNEXPECTED_ANSWER.value, "redirect to a malformed address", response)
                current = following
                continue
            if not 200 <= response.status < 300:
                return failed(FetchReason.HTTP_STATUS.value, f"HTTP {response.status}", response)
            return self._answered(url, identity, response, hops, current, started, binary)
        return failed(Reason.TOO_MANY_REDIRECTS.value, f"more than {settings.max_redirects} redirects")

    def _refusal(self, url: str, first_scheme: str) -> tuple[str, str] | None:
        try:
            parts = urlsplit(url)
            hostname = parts.hostname
        except ValueError:
            return Reason.UNSUPPORTED.value, "not a well-formed address"
        scheme = parts.scheme.lower()
        if scheme not in {"http", "https"} or not hostname:
            return Reason.UNSUPPORTED.value, f"{scheme or 'no'} scheme"
        if parts.username or parts.password:
            return Reason.POLICY.value, "an address with credentials in it is not fetched"
        if first_scheme == "https" and scheme == "http":
            return FetchReason.REDIRECT_DOWNGRADE.value, "a redirect from HTTPS to plain HTTP"
        if any(url.startswith(prefix) for prefix in self.settings.deny_prefixes):
            return FetchReason.DENIED_PREFIX.value, "the address is under a denied prefix"
        if self.settings.allow_prefixes and not any(url.startswith(p) for p in self.settings.allow_prefixes):
            return FetchReason.NOT_ALLOWED_PREFIX.value, "the address is outside the allowed prefixes"
        return None

    def _answered(
        self,
        url: str,
        identity: Identity,
        response: HttpResponse,
        hops: list[Hop],
        final: str,
        started: datetime,
        binary: bool,
    ) -> Fetched:
        content_type = _content_type(response)
        textual = is_text(response.body, content_type)
        state, reason, detail = FetchState.COMPLETE, None, None
        if response.truncated:
            state, reason, detail = FetchState.PARTIAL, Reason.SIZE_CAP.value, "the body was cut at the size cap"
        elif not textual and not binary:
            state, reason, detail = FetchState.PARTIAL, FetchReason.NOT_TEXT.value, "the body is not text"
        return Fetched(
            url=url,
            identity=identity,
            state=state,
            observed_at=_observed(response, started),
            network_path=self.settings.network_path,
            hops=tuple(hops),
            final_url=final,
            status=response.status,
            content_type=content_type,
            body=response.body,
            textual=textual,
            reason=reason,
            detail=detail,
        )


_TEXT_TYPES = (
    "text/",
    "application/json",
    "application/x-yaml",
    "application/yaml",
    "application/xml",
    "application/x-sh",
    "application/x-shellscript",
    "application/javascript",
    "application/toml",
)


def is_text(body: bytes, content_type: str | None) -> bool:
    """Whether a body is read as text: a text-like content type, or none, and valid UTF-8 without NUL."""
    if content_type and not content_type.startswith(_TEXT_TYPES) and content_type != "application/octet-stream":
        return False
    if b"\0" in body[:65536]:
        return False
    try:
        body.decode("utf-8")
    except UnicodeDecodeError as error:
        # A body cut at the cap may end inside a character.
        return error.start >= len(body) - 3
    return True


CHALLENGE_STATUSES = frozenset({202})
"""HTTP 202 Accepted: the request was taken, the page was not given. Bot walls answer a challenge with it."""
_CHALLENGE_MARKERS = (
    b'id="anubis_challenge"',  # Anubis proof-of-work
    b"/cdn-cgi/challenge-platform/",  # Cloudflare managed challenge
    b"window._cf_chl_opt",  # Cloudflare
    b"AwsWafIntegration",  # AWS WAF challenge
    b"<title>DDoS-Guard</title>",  # DDoS-Guard
    b"sucuri_cloudproxy_js",  # Sucuri
    b"<title>Vercel Security Checkpoint</title>",  # Vercel
)
"""Markup only a bot-challenge page carries, read in the first 64 KiB of an HTML answer."""


def is_challenge(status: int, content_type: str | None, body: bytes) -> bool:
    """Whether an answer is a bot challenge rather than the page: a 202, or an HTML answer carrying a known
    challenge's markup. A challenge is never treated as the page; an answer wrongly taken for one is only
    left uncompared (unknown), never cleared."""
    if status in CHALLENGE_STATUSES:
        return True
    if content_type not in {None, "text/html"}:
        return False
    head = body[:65536]
    return any(marker in head for marker in _CHALLENGE_MARKERS)


def answer_digest(status: int, content_type: str | None, body: bytes, *, truncated: bool) -> str | None:
    """The content digest of a whole text answer (``martian.scanner.fetch.compare.digest`` of its readable text),
    what a later scan, a re-check and the backend's drift compare. ``None`` for an answer that was cut, is not
    text, is not a success or is a bot challenge: such an answer is never compared, so it is never "unchanged"."""
    if truncated or not 200 <= status < 300 or not is_text(body, content_type):
        return None
    if is_challenge(status, content_type, body):
        return None
    return digest(readable_text(body, content_type))


def response_digest(response: HttpResponse) -> str | None:
    """:func:`answer_digest` of a transport answer."""
    return answer_digest(response.status, _content_type(response), response.body, truncated=response.truncated)


def readable_text(body: bytes, content_type: str | None) -> str:
    """The text an agent would read: HTML reduced to its text, anything else decoded as it is."""
    text = body.decode("utf-8", errors="replace")
    if content_type == "text/html" or (
        content_type is None and text.lstrip()[:15].lower().startswith("<!doctype html")
    ):
        return html_text(text)
    return text


class _TextOnly(HTMLParser):
    """Collects the text of a page. Scripts, styles and templates are dropped; nothing is run."""

    _SKIP = frozenset({"script", "style", "template", "noscript"})
    _BLOCK = frozenset({"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "section", "article"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skipping += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skipping:
            self._skipping -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


def html_text(html: str) -> str:
    parser = _TextOnly()
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def _content_type(response: HttpResponse) -> str | None:
    value = response.header("content-type")
    if not value:
        return None
    return value.split(";", 1)[0].strip().lower() or None


def _observed(response: HttpResponse | None, started: datetime) -> datetime:
    if response is not None and response.observed_at is not None:
        return response.observed_at
    return started


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
