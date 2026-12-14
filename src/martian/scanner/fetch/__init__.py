"""Fetching what an add-on points at (MartianSecurity/martian-notes#444, plan section 4 steps 3, 5 and 6).

- ``http``: the safe fetcher. Every request goes through the resolvers' transport, so the address is
  checked and the connection made to the checked address; redirects are followed one checked hop at a
  time; size and time are capped; nothing read is run (#445). Requests to one host are spaced, and
  only the host and the status are logged (#446).
- ``repository``: a GitHub repository as its archive, unpacked by the bundle unpacker, without Git,
  submodules or hooks (#445).
- ``compare``: the cloaking comparison of what two client identities were given (#451).
- ``stage``: the fetch stage. It follows instruction sources and executed code to a set depth (#447),
  hashes each fetch and compares it with the last scan's (#448), and compares identities (#451).
- ``rules``: the findings the fetch stage reports, ``FETCH_RULES``.
"""

from martian.scanner.fetch.compare import Compared, Comparison, compare, normalise
from martian.scanner.fetch.http import Fetched, Fetcher, FetchSettings, FetchState, Identity
from martian.scanner.fetch.rules import FETCH_RULES
from martian.scanner.fetch.stage import Document, FetchedResource, FetchReport, fetch_stage
from martian.scanner.findings.coverage import FetchCoverage

__all__ = [
    "FETCH_RULES",
    "Compared",
    "Comparison",
    "Document",
    "FetchCoverage",
    "FetchReport",
    "FetchSettings",
    "FetchState",
    "Fetched",
    "FetchedResource",
    "Fetcher",
    "Identity",
    "compare",
    "fetch_stage",
    "normalise",
]
