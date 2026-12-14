"""Cloud host names a customer chose and can abandon: is the name free to claim? (MartianSecurity/martian-notes#438)

Each provider in ``data/cloud-hosts.json`` answers a name nobody holds in a known way: a
documented error code (Amazon S3's ``NoSuchBucket``), a header (Vercel's
``DEPLOYMENT_NOT_FOUND``), an error page, or no DNS record at all (Azure). A probe asks once and
compares the answer with every condition of the fingerprint. Only a full match says "free to
claim"; any other answer says the name is held, or that the check could not tell. GitHub Pages
also needs the account named by the host to be missing, since only that account can publish there.

The probe reads; it never creates, registers or claims anything (decision A15).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache
from importlib import resources
from typing import Any
from urllib.parse import quote

from martian.scanner.findings.model import Evidence
from martian.scanner.resolvers.dns import DnsClient, DnsStatus
from martian.scanner.resolvers.http import NoSuchHost, Reason
from martian.scanner.resolvers.session import Session, reason_for_status

PROBE_BYTES = 64 * 1024


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    suffixes: tuple[str, ...]
    schemes: tuple[str, ...]
    probe: str
    free_when: Mapping[str, Any]
    names: str
    source: str
    url: str | None = None


class Claim(StrEnum):
    FREE = "free"
    """Every condition of the provider's fingerprint held: the name is free to claim."""
    HELD = "held"
    """The provider answered, and not with its free-name fingerprint."""
    NO_ADDRESS = "no_address"
    """The host has no address, on a provider without a DNS fingerprint: gone, but whether it can be
    claimed is not known."""
    UNKNOWN = "unknown"
    """No usable answer."""


@dataclass(frozen=True)
class ProbeResult:
    claim: Claim
    receipts: tuple[Evidence, ...]
    provider: Provider | None
    name: str
    reason: Reason | None = None
    detail: str | None = None
    facts: Mapping[str, str | int | bool | None] = field(default_factory=dict)


@cache
def _data() -> Mapping[str, Any]:
    loaded: Mapping[str, Any] = json.loads(
        resources.files("martian.scanner.resolvers").joinpath("data/cloud-hosts.json").read_text("utf-8")
    )
    return loaded


@cache
def providers() -> tuple[Provider, ...]:
    return tuple(
        Provider(
            id=str(item["id"]),
            name=str(item["name"]),
            suffixes=tuple(item["suffixes"]),
            schemes=tuple(item["schemes"]),
            probe=str(item["probe"]),
            free_when=dict(item["free_when"]),
            names=str(item["names"]),
            source=str(item["source"]),
            url=item.get("url"),
        )
        for item in _data()["providers"]
    )


@cache
def tunnel_suffixes() -> tuple[str, ...]:
    return tuple(_data()["tunnels"]["suffixes"])


def is_tunnel(host: str) -> bool:
    return host.endswith(tunnel_suffixes())


def locate(target: str) -> tuple[Provider | None, str, str]:
    """The provider, the name the customer chose, and the host to ask about, for a cloud host target.

    ``target`` is a host (``acme.vercel.app``) or a bucket address (``s3://acme-assets``).
    """
    if "://" in target:
        scheme, rest = target.split("://", 1)
        bucket = rest.split("/", 1)[0].lower()
        provider = next((item for item in providers() if scheme.lower() in item.schemes), None)
        host = (provider.url or "").format(name=bucket).split("/")[2] if provider and provider.url else bucket
        return provider, bucket, host
    host = target.lower().rstrip(".")
    for provider in providers():
        for suffix in provider.suffixes:
            if host.endswith(suffix) and len(host) > len(suffix):
                return provider, host[: -len(suffix)], host
    return None, host.split(".", 1)[0], host


def probe(target: str, session: Session, dns: DnsClient) -> ProbeResult:
    """Ask the provider about one cloud host name and compare the answer with its fingerprint."""
    provider, name, host = locate(target)
    recheck = session.settings.recheck
    if provider is None or provider.probe == "dns":
        answer = dns.query(host, "A")
        found = (answer.receipt,) if answer.receipt is not None else ()
        facts: dict[str, str | int | bool | None] = {"host_resolves": answer.exists}
        if answer.status is DnsStatus.NOT_ASKED:
            return ProbeResult(Claim.UNKNOWN, found, provider, name, Reason.POLICY, answer.detail, facts)
        if answer.status is DnsStatus.FAILED:
            return ProbeResult(
                Claim.UNKNOWN, found, provider, name, Reason.NETWORK_ERROR, answer.detail or "DNS failed", facts
            )
        if answer.status is DnsStatus.NXDOMAIN:
            claim = (
                Claim.FREE if provider is not None and provider.free_when.get("dns") == "NXDOMAIN" else Claim.NO_ADDRESS
            )
            return ProbeResult(claim, found, provider, name, facts=facts)
        return ProbeResult(Claim.HELD, found, provider, name, facts=facts)
    url = provider.url.format(name=quote(name, safe="")) if provider.url else f"https://{host}/"
    exchange = session.ask("cloud", url, headers={"Accept": "*/*"}, max_bytes=PROBE_BYTES)
    if isinstance(exchange.error, NoSuchHost):
        receipt = session.receipt(exchange, f"{host} has no address", recheck.ownership)
        return ProbeResult(Claim.NO_ADDRESS, (receipt,), provider, name, facts={"host_resolves": False})
    if exchange.error is not None:
        receipt = session.receipt(exchange, f"{provider.name} could not be asked about {name}", recheck.unresolved)
        return ProbeResult(Claim.UNKNOWN, (receipt,), provider, name, exchange.error.reason, exchange.error.detail)
    assert exchange.response is not None
    conditions = provider.free_when
    body = exchange.response.body.decode("utf-8", errors="replace")
    matched = exchange.status == conditions.get("status")
    if "body_contains" in conditions:
        matched = matched and str(conditions["body_contains"]) in body
    if "header" in conditions:
        header, value = conditions["header"]
        matched = matched and (exchange.response.header(str(header)) or "").strip() == str(value)
    facts = {"provider": provider.name, "probe_status": exchange.status}
    if not matched:
        status = exchange.status or 0
        if status >= 500 or status == 429:
            receipt = session.receipt(exchange, f"{provider.name} did not answer for {name}", recheck.unresolved)
            return ProbeResult(
                Claim.UNKNOWN, (receipt,), provider, name, reason_for_status(exchange), f"HTTP {status}", facts
            )
        receipt = session.receipt(exchange, f"{provider.name} holds {name} (HTTP {status})", recheck.ownership)
        return ProbeResult(Claim.HELD, (receipt,), provider, name, facts=facts)
    summary = f"{provider.name} answered for {name} with its fingerprint of a name nobody holds"
    receipts = [session.receipt(exchange, summary, recheck.ownership)]
    if conditions.get("github_owner") == "missing":
        owner = session.ask("github", f"https://api.github.com/users/{quote(name, safe='')}")
        if owner.status == 404:
            receipts.append(session.receipt(owner, f"The GitHub account {name} does not exist", recheck.ownership))
            facts["account_registered"] = False
        elif owner.status == 200:
            receipts.append(session.receipt(owner, f"The GitHub account {name} exists", recheck.ownership))
            facts["account_registered"] = True
            facts["site_published"] = False
            return ProbeResult(Claim.HELD, tuple(receipts), provider, name, facts=facts)
        else:
            receipts.append(
                session.receipt(owner, f"Whether the GitHub account {name} exists was not read", recheck.unresolved)
            )
            reason = owner.error.reason if owner.error is not None else reason_for_status(owner)
            return ProbeResult(Claim.UNKNOWN, tuple(receipts), provider, name, reason, "GitHub account", facts)
    return ProbeResult(Claim.FREE, tuple(receipts), provider, name, facts=facts)
