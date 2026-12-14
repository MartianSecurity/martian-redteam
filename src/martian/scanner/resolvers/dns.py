"""DNS questions the resolvers ask, through an interface (MartianSecurity/martian-notes#438).

Resolvers depend on :class:`DnsClient`, so tests pass a fake. :class:`DohClient` is the real one: it
asks a DNS-over-HTTPS service's JSON interface (``https://dns.google/resolve`` by default, set by
``ResolverSettings.dns_over_https``) through the resolver session, so every answer is a receipt, is
cached, is rate limited and goes through the transport's address check like any other request. The
standard library's resolver can only look up addresses; name servers and aliases need a DNS query
of their own, and the session already holds the hardened transport.

An answer is one of: the name exists with records of the type asked (``NOERROR``), the name exists
without such records (``NOERROR`` and none), the name does not exist (``NXDOMAIN``), or no usable
answer (``SERVFAIL``, a refusal, a timeout). Only ``NXDOMAIN`` says a name does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol
from urllib.parse import quote

from martian.scanner.findings.model import Evidence
from martian.scanner.resolvers.http import RequestRefused
from martian.scanner.resolvers.session import Session

RECORD_TYPES = {"A": 1, "NS": 2, "CNAME": 5, "SOA": 6, "AAAA": 28}


class DnsStatus(StrEnum):
    NOERROR = "NOERROR"
    NXDOMAIN = "NXDOMAIN"
    FAILED = "FAILED"
    """No usable answer: a server failure, a refused or unanswered question, an answer of the wrong shape."""
    NOT_ASKED = "NOT_ASKED"
    """The transport declined to send the question (a policy, or a replay without it)."""


@dataclass(frozen=True)
class DnsAnswer:
    name: str
    rtype: str
    status: DnsStatus
    records: tuple[str, ...] = ()
    """The record data of the type asked, lower case and without the trailing dot."""
    receipt: Evidence | None = None
    detail: str | None = None

    @property
    def exists(self) -> bool | None:
        """Whether the name exists: ``None`` when DNS did not say."""
        if self.status is DnsStatus.NOERROR:
            return True
        if self.status is DnsStatus.NXDOMAIN:
            return False
        return None


class DnsClient(Protocol):
    def query(self, name: str, rtype: str) -> DnsAnswer: ...


class DohClient:
    """DNS over HTTPS, JSON form (the interface Google Public DNS and Cloudflare both serve)."""

    provider = "dns"

    def __init__(self, session: Session, endpoint: str | None = None) -> None:
        self.session = session
        self.endpoint = endpoint or session.settings.dns_over_https

    def query(self, name: str, rtype: str) -> DnsAnswer:
        name = name.lower().rstrip(".")
        url = f"{self.endpoint}?name={quote(name, safe='')}&type={rtype}"
        try:
            exchange = self.session.ask(self.provider, url, headers={"Accept": "application/dns-json"})
        except RequestRefused as refused:
            return DnsAnswer(name, rtype, DnsStatus.NOT_ASKED, detail=str(refused))
        recheck = self.session.settings.recheck
        if exchange.error is not None or exchange.status != 200:
            receipt = self.session.receipt(exchange, f"DNS {rtype} {name}: no answer", recheck.unresolved)
            return DnsAnswer(name, rtype, DnsStatus.FAILED, receipt=receipt, detail=_detail(exchange))
        try:
            data: Any = exchange.json()
            code = int(data["Status"])
            answers = data.get("Answer") or []
            records = tuple(
                str(item["data"]).lower().rstrip(".")
                for item in answers
                if isinstance(item, dict) and int(item.get("type", -1)) == RECORD_TYPES[rtype]
            )
        except (ValueError, KeyError, TypeError):
            receipt = self.session.receipt(exchange, f"DNS {rtype} {name}: unexpected answer", recheck.unresolved)
            return DnsAnswer(name, rtype, DnsStatus.FAILED, receipt=receipt, detail="unexpected answer")
        if code == 3:
            receipt = self.session.receipt(exchange, f"DNS: {name} does not exist (NXDOMAIN)", recheck.ownership)
            return DnsAnswer(name, rtype, DnsStatus.NXDOMAIN, receipt=receipt)
        if code != 0:
            receipt = self.session.receipt(exchange, f"DNS {rtype} {name}: status {code}", recheck.unresolved)
            return DnsAnswer(name, rtype, DnsStatus.FAILED, receipt=receipt, detail=f"DNS status {code}")
        listed = ", ".join(records) if records else f"no {rtype} records"
        receipt = self.session.receipt(exchange, f"DNS {rtype} {name}: {listed}", recheck.ownership)
        return DnsAnswer(name, rtype, DnsStatus.NOERROR, records, receipt)


def _detail(exchange: Any) -> str:
    if exchange.error is not None:
        return f"{exchange.error.reason.value}: {exchange.error.detail}"
    return f"HTTP {exchange.status}"
