"""Domain registration data over RDAP (MartianSecurity/martian-notes#438).

RDAP is the registries' JSON interface over HTTPS and, for generic top-level domains, the definitive
source of registration data since January 2025; WHOIS (port 43) is not used. Which RDAP service
answers for a top-level domain is read from IANA's bootstrap file (RFC 9224,
``ResolverSettings.rdap_bootstrap``), so the answer comes from the registry itself and no
third-party redirector learns the name. The bootstrap is cached like any other answer.

- 200 with a domain object: registered, with its registration and expiry dates, statuses and registrar.
- 404 from the registry's service: not registered. A registry answers for its own names only, so
  this is the strong fact; the caller still compares it with DNS.
- A top-level domain the bootstrap does not list (many country-code domains): unknown, reason
  ``unsupported``. Registration is then not checked, and the result says so.
- Anything else: unknown, with the reason.

Registrant identity is usually redacted and is not read. A transfer that does not change the
expiry is invisible here (plan section 4, step 2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from urllib.parse import quote, urlsplit

from martian.scanner.findings.model import Evidence
from martian.scanner.resolvers.http import Reason, next_location
from martian.scanner.resolvers.session import Exchange, Session, reason_for_status

PROVIDER = "rdap"
CLAIM_SOON_STATUSES = frozenset({"redemption period", "pending delete", "pending restore"})
"""EPP statuses after expiry: the name is about to be released and anyone can then register it."""
HELD_STATUSES = frozenset({"client hold", "server hold", "inactive"})
"""The name is registered but not published in DNS."""


class Registered(StrEnum):
    YES = "registered"
    NO = "not_registered"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Registration:
    domain: str
    registered: Registered
    receipts: tuple[Evidence, ...]
    reason: Reason | None = None
    detail: str | None = None
    service: str | None = None
    registered_at: datetime | None = None
    expires_at: datetime | None = None
    changed_at: datetime | None = None
    statuses: tuple[str, ...] = ()
    registrar: str | None = None
    observed_at: datetime | None = None
    events: Mapping[str, str] = field(default_factory=dict)


def lookup(domain: str, session: Session) -> Registration:
    """The registration of ``domain`` (a registrable name, not a host under it)."""
    recheck = session.settings.recheck
    try:
        ascii_name = domain.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return Registration(domain, Registered.UNKNOWN, (), Reason.UNSUPPORTED, "the name is not a valid domain name")
    bootstrap = session.ask(PROVIDER, session.settings.rdap_bootstrap)
    if bootstrap.error is not None or bootstrap.status != 200:
        receipt = session.receipt(bootstrap, "The RDAP bootstrap could not be read", recheck.unresolved)
        reason = bootstrap.error.reason if bootstrap.error is not None else reason_for_status(bootstrap)
        return Registration(domain, Registered.UNKNOWN, (receipt,), reason, "IANA RDAP bootstrap")
    try:
        services = _services(bootstrap.json())
    except (ValueError, KeyError, TypeError):
        receipt = session.receipt(bootstrap, "The RDAP bootstrap has an unexpected shape", recheck.unresolved)
        return Registration(domain, Registered.UNKNOWN, (receipt,), Reason.UNEXPECTED_ANSWER, "IANA RDAP bootstrap")
    base = service_for(ascii_name, services)
    tld = ascii_name.rsplit(".", 1)[-1]
    if base is None:
        receipt = session.receipt(bootstrap, f"No RDAP service is listed for .{tld}", recheck.ownership)
        return Registration(
            domain,
            Registered.UNKNOWN,
            (receipt,),
            Reason.UNSUPPORTED,
            f"no RDAP service for .{tld} in the IANA bootstrap; registration not checked",
        )
    receipts = [session.receipt(bootstrap, f"RDAP for .{tld} is served by {base}", recheck.ownership)]
    url = f"{base.rstrip('/')}/domain/{quote(ascii_name, safe='')}"
    for hop in range(session.settings.max_redirects + 1):
        exchange = session.ask(PROVIDER, url, headers={"Accept": "application/rdap+json, application/json"})
        status = exchange.status or 0
        if exchange.error is None and status in {301, 302, 303, 307, 308}:
            location = exchange.response.header("location") if exchange.response is not None else None
            receipts.append(session.receipt(exchange, f"RDAP redirects, hop {hop + 1}", recheck.ownership))
            following = next_location(url, location) if location else None
            if following is None or urlsplit(following).scheme not in {"https", "http"}:
                return _unknown(domain, receipts, Reason.UNEXPECTED_ANSWER, "RDAP redirect without a usable Location")
            url = following
            continue
        return _answer(domain, exchange, session, receipts, base)
    return _unknown(domain, receipts, Reason.TOO_MANY_REDIRECTS, None)


def _answer(domain: str, exchange: Exchange, session: Session, receipts: list[Evidence], base: str) -> Registration:
    recheck = session.settings.recheck
    if exchange.error is not None:
        receipts.append(session.receipt(exchange, f"RDAP could not be asked about {domain}", recheck.unresolved))
        return _unknown(domain, receipts, exchange.error.reason, exchange.error.detail)
    if exchange.status == 404:
        receipts.append(session.receipt(exchange, f"The registry has no domain {domain}", recheck.ownership))
        return Registration(domain, Registered.NO, tuple(receipts), service=base, observed_at=exchange.observed_at)
    if exchange.status != 200:
        receipts.append(session.receipt(exchange, f"RDAP did not answer for {domain}", recheck.unresolved))
        return _unknown(domain, receipts, reason_for_status(exchange), f"HTTP {exchange.status}")
    try:
        data: Any = exchange.json()
        if not isinstance(data, Mapping) or data.get("objectClassName") != "domain":
            raise ValueError("not a domain object")
        events = _events(data.get("events"))
        statuses = tuple(str(item).lower() for item in data.get("status") or [] if isinstance(item, str))
    except (ValueError, TypeError):
        receipts.append(
            session.receipt(exchange, f"RDAP answered for {domain} in an unexpected shape", recheck.unresolved)
        )
        return _unknown(domain, receipts, Reason.UNEXPECTED_ANSWER, None)
    registered_at = _date(events.get("registration"))
    expires_at = _date(events.get("expiration"))
    parts = [f"{domain} is registered"]
    if registered_at is not None:
        parts.append(f"since {registered_at.date().isoformat()}")
    if expires_at is not None:
        parts.append(f"until {expires_at.date().isoformat()}")
    if statuses:
        parts.append(f"status {', '.join(statuses)}")
    receipts.append(session.receipt(exchange, " ".join(parts), recheck.ownership))
    return Registration(
        domain,
        Registered.YES,
        tuple(receipts),
        service=base,
        registered_at=registered_at,
        expires_at=expires_at,
        changed_at=_date(events.get("last changed")),
        statuses=statuses,
        registrar=_registrar(data.get("entities")),
        observed_at=exchange.observed_at,
        events=events,
    )


def _unknown(domain: str, receipts: list[Evidence], reason: Reason, detail: str | None) -> Registration:
    return Registration(domain, Registered.UNKNOWN, tuple(receipts), reason, detail)


def _services(data: Any) -> list[tuple[tuple[str, ...], str]]:
    """``(labels, base URL)`` pairs from the bootstrap, preferring an HTTPS base for each entry."""
    services: list[tuple[tuple[str, ...], str]] = []
    for entry in data["services"]:
        names, urls = entry[0], entry[1]
        chosen = next((str(url) for url in urls if str(url).startswith("https://")), None) or next(
            (str(url) for url in urls if str(url).startswith("http://")), None
        )
        if chosen is None:
            continue
        for name in names:
            services.append((tuple(str(name).lower().strip(".").split(".")), chosen))
    return services


def service_for(domain: str, services: Sequence[tuple[tuple[str, ...], str]]) -> str | None:
    """The base URL whose entry matches the most trailing labels of ``domain`` (RFC 9224, section 4)."""
    labels = tuple(domain.lower().split("."))
    best: tuple[int, str] | None = None
    for entry, url in services:
        if len(entry) <= len(labels) and labels[-len(entry) :] == entry and (best is None or len(entry) > best[0]):
            best = (len(entry), url)
    return best[1] if best else None


def _events(raw: Any) -> dict[str, str]:
    events: dict[str, str] = {}
    for item in raw or []:
        if isinstance(item, Mapping) and isinstance(item.get("eventAction"), str) and item.get("eventDate"):
            events.setdefault(str(item["eventAction"]).lower(), str(item["eventDate"]))
    return events


def _date(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return value if value.utcoffset() is not None else None


def _registrar(entities: Any) -> str | None:
    for entity in entities or []:
        if not isinstance(entity, Mapping) or "registrar" not in (entity.get("roles") or []):
            continue
        card = entity.get("vcardArray")
        if isinstance(card, list) and len(card) == 2 and isinstance(card[1], list):
            for item in card[1]:
                if isinstance(item, list) and len(item) >= 4 and item[0] == "fn":
                    return str(item[3])[:200]
        handle = entity.get("handle")
        return str(handle)[:200] if handle else None
    return None
