"""Registrable domains and look-alike names (MartianSecurity/martian-notes#438).

A domain is compared with two lists: the vendors in ``data/vendor-domains.json`` and the host names
the scanned add-on itself writes (:func:`hosts_in_text`: a dotted name counts only when it ends like a
host and not like a code name, and in program source only inside a quoted string, so ``snowflake.connector``,
``cursor.close`` and ``uri.host`` are not hosts). It is a look-alike when it is not that domain and:

- its name reads the same once confusable characters are folded (``examp1ecloud`` and
  ``examplecloud``, Cyrillic ``а`` and Latin ``a``, ``rn`` and ``m``, hyphens dropped), or it is
  the same name under another top-level domain;
- its name is one edit from the other's (names of five characters or more); or
- its name joins the vendor's name with another word (``render-internal``), a combosquat.

This is a ranking signal and never a verdict. Look-alike checks have a very low base rate: in one
study about 0.1% of look-alike alerts were malware (plan section 4, step 2). The finding says so.
"""

from __future__ import annotations

import contextlib
import json
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources

from martian.scanner.references.text import quoted_strings
from martian.scanner.references.urls import STANDALONE_HOST_TOP_LEVEL_DOMAINS
from martian.scanner.resolvers.packages import _edit_distance_at_most_one

LOOKALIKE_CAVEAT = (
    "A ranking signal, not a verdict: look-alike names have a very low base rate of abuse "
    "(about 0.1% of look-alike alerts were malware in one study)."
)
_CONFUSABLE = str.maketrans(
    {
        "0": "o",
        "1": "l",
        "3": "e",
        "5": "s",
        "а": "a",  # Cyrillic a
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "у": "y",
        "х": "x",
        "і": "i",
        "ј": "j",
        "һ": "h",
        "ο": "o",  # Greek omicron
        "α": "a",
        "ι": "i",
        "ı": "i",  # dotless i
        "i": "l",
        "-": None,
        "_": None,
    }
)
_HOST_IN_TEXT = re.compile(
    r"(?<![\w.@/-])((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62})(?![\w@-])(?!\.[\w<{$%])",
    re.I,
)
"""A dotted name that could be a host, taken whole. A name that goes on past its ending is a longer name and not
a host (``shopify.app.<name>.toml``, ``product.metafields.app.care_guide``), and one followed by ``@`` is the
local part of an email address. A full stop that ends a sentence does not continue the name."""
_FILE_ENDINGS = frozenset(
    {
        "md",
        "json",
        "jsonc",
        "yaml",
        "yml",
        "toml",
        "txt",
        "py",
        "js",
        "mjs",
        "cjs",
        "ts",
        "tsx",
        "sh",
        "bash",
        "lock",
        "cfg",
        "ini",
        "html",
        "css",
        "rs",
        "go",
        "rb",
        "env",
        "log",
        "csv",
        "xml",
        "png",
        "jpg",
        "svg",
        "pdf",
        "zip",
        "gz",
        "tar",
        "whl",
        "exe",
        "dll",
        "so",
        "mdc",
    }
)


@dataclass(frozen=True)
class Vendor:
    name: str
    aliases: tuple[str, ...]
    domains: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class Lookalike:
    domain: str
    """The domain checked."""
    of: str
    """The registrable domain it looks like."""
    how: str
    """``confusable``, ``other_tld``, ``one_edit`` or ``combosquat``."""
    vendor: str | None = None
    named_in_add_on: bool = False
    """The add-on names that domain, or that vendor."""

    def how_text(self) -> str:
        """How it looks like the other domain, as the rest of a sentence about it."""
        whose = f"{self.vendor}'s domain {self.of}" if self.vendor else self.of
        return {
            "confusable": f"reads as {whose} once look-alike characters are folded",
            "other_tld": f"is the name of {whose} under another top-level domain",
            "one_edit": f"is one character from {whose}",
            "combosquat": f"joins the name of {whose} with another word",
        }[self.how]


@cache
def _data(name: str) -> Mapping[str, object]:
    loaded: Mapping[str, object] = json.loads(
        resources.files("martian.scanner.resolvers").joinpath(f"data/{name}").read_text("utf-8")
    )
    return loaded


@cache
def vendors() -> tuple[Vendor, ...]:
    raw = _data("vendor-domains.json")["vendors"]
    assert isinstance(raw, list)
    return tuple(
        Vendor(str(item["name"]), tuple(item["aliases"]), tuple(item["domains"]), str(item["source"])) for item in raw
    )


@cache
def multi_label_suffixes() -> frozenset[str]:
    section = _data("domains.json")["multi_label_suffixes"]
    assert isinstance(section, Mapping)
    return frozenset(section["suffixes"])


@cache
def internal_words() -> frozenset[str]:
    section = _data("domains.json")["internal_words"]
    assert isinstance(section, Mapping)
    return frozenset(section["words"])


def parking_service(nameservers: Iterable[str]) -> str | None:
    """The parking service whose name servers these are, if any (``data/domains.json``)."""
    section = _data("domains.json")["parking_nameservers"]
    assert isinstance(section, Mapping)
    for service in section["services"]:
        suffix = str(service["nameserver_domain"])
        if any(server == suffix or server.endswith("." + suffix) for server in nameservers):
            return str(service["name"])
    return None


def registrable(host: str) -> str:
    """The name a registrant holds: the last two labels, or three under a listed multi-label suffix."""
    labels = host.lower().rstrip(".").split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in multi_label_suffixes():
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def name_label(domain: str) -> str:
    """The label a registrant chose: ``examplecloud`` in ``docs.examplecloud.co.uk``."""
    reg = registrable(domain)
    return reg.split(".", 1)[0]


def skeleton(label: str) -> str:
    """The label with confusable characters folded, case folded and separators dropped."""
    if label.startswith("xn--"):
        with contextlib.suppress(UnicodeError):
            label = label.encode("ascii").decode("idna")
    text = unicodedata.normalize("NFKC", label).lower().translate(_CONFUSABLE)
    return text.replace("rn", "m").replace("vv", "w")


def looks_internal(domain: str) -> bool:
    words = set(re.split(r"[-.]", name_label(domain)))
    return bool(words & internal_words())


def compare(domain: str, other: str) -> str | None:
    """How ``domain`` looks like ``other`` (both registrable), or ``None``."""
    if domain == other:
        return None
    mine, theirs = domain.split(".", 1)[0], other.split(".", 1)[0]
    if mine == theirs:
        return "other_tld" if len(theirs) >= 4 else None
    if len(theirs) >= 4 and skeleton(mine) == skeleton(theirs):
        return "confusable"
    if len(theirs) >= 5 and abs(len(mine) - len(theirs)) <= 1 and _edit_distance_at_most_one(mine, theirs):
        return "one_edit"
    if len(theirs) >= 4 and theirs in [part for part in mine.split("-") if part] and mine != theirs:
        return "combosquat"
    return None


def find_lookalike(domain: str, named_hosts: Iterable[str], add_on_text: str) -> Lookalike | None:
    """The first look-alike match for ``domain``: hosts the add-on names first, then the vendor list."""
    reg = registrable(domain)
    named = sorted({registrable(host) for host in named_hosts} - {reg})
    vendor_domains = {item for vendor in vendors() for item in vendor.domains}
    if reg in vendor_domains:
        return None
    lowered = add_on_text.lower()
    for other in named:
        how = compare(reg, other)
        if how is not None and how != "combosquat":
            owner = next((item.name for item in vendors() if other in item.domains), None)
            return Lookalike(reg, other, how, owner, named_in_add_on=True)
    for vendor in vendors():
        for other in vendor.domains:
            how = compare(reg, other)
            if how is None:
                continue
            names = (vendor.name, *vendor.aliases)
            named_vendor = any(re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", lowered) for name in names)
            return Lookalike(reg, other, how, vendor.name, named_in_add_on=named_vendor)
    return None


def hosts_in_text(
    text: str, *, top_level: Collection[str] = STANDALONE_HOST_TOP_LEVEL_DOMAINS, quoted_only: bool = False
) -> set[str]:
    """Host names written in text, for comparison only.

    A dotted name is far more often a file, an attribute or a person than a host. It is read as a host only when
    it ends in one of ``top_level`` (by default the top-level domains a name is read as a host under with only its
    ending to say so, which leaves out the ones code names share: ``subprocess.run``, ``config.host``), is not a
    file name (``SKILL.md``), is not called (``asyncio.run(``), does not go on past that ending and is not the
    local part of an email address. Inline code written with a capital letter is a code name
    (``RuntimeMode.CLOUD``), as it is for a reference; in running text a capital is how a brand is written
    (``Fly.io``), and the name counts. With ``quoted_only``, for program source, only quoted strings are read:
    outside one, a dotted name is attribute access (``cursor.close``).
    """
    hosts = set()
    for piece in quoted_strings(text) if quoted_only else (text,):
        for match in _HOST_IN_TEXT.finditer(piece):
            written = match.group(1)
            host = written.lower()
            ending = host.rsplit(".", 1)[-1]
            if ending in _FILE_ENDINGS or ending not in top_level or piece.startswith("(", match.end()):
                continue
            if written != host and piece.endswith("`", 0, match.start()) and piece.startswith("`", match.end()):
                continue
            hosts.add(host)
    return hosts
