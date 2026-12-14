"""Resolvers ask the outside world about a reference and keep a receipt of every answer
(MartianSecurity/martian-notes#432).

- ``http``: the transport protocol and the real transport with its address check; unresolved reasons.
- ``session``: the framework every resolver uses: cache, rate limits, credentials, user agent,
  request budget and receipts (#434).
- ``model``: the four states a reference ends in and the resolution record (#443).
- ``github``: deleted, renamed and re-registered owners (#435).
- ``packages`` and ``osv``: PyPI and npm existence, age, look-alikes, and known vulnerabilities (#436).
- ``engine``: the resolve stage, with the dependency closure (#437); ``pinning``: unpinned packages.
- ``web``: whether an address answers.
- ``dns``, ``rdap``, ``lookalike``, ``cloud`` and ``domains``: registration, expiry, look-alikes and
  claimable cloud hosts (#438).
- ``mcp``: remote MCP servers: alive, speaking MCP, tool-list snapshots, registry status (#440).
- ``pins``: commit pins verified, tags and branches reported as mutable, moved tags (#439).
- ``images`` and ``runtimes``: container images on their registries, runtimes against advisories (#441).
- ``credibility``: signals per reference, rated against a policy (#442).
- ``contexts``: whether a reference is an instruction source, an MCP server, code or a link.
- ``offline``: the reference findings that need no outside request.
- ``rules``: the rules these stages report under, ``RESOLVER_RULES``.
"""

from martian.scanner.resolvers.base import Outcome, PriorState, ResolveContext, Resolver
from martian.scanner.resolvers.engine import ResolveReport, default_resolvers, resolve_references
from martian.scanner.resolvers.http import HttpRequest, HttpResponse, HttpTransport, Reason, Transport, TransportError
from martian.scanner.resolvers.model import Resolution, ResolutionState
from martian.scanner.resolvers.offline import offline_findings
from martian.scanner.resolvers.pinning import unpinned_findings
from martian.scanner.resolvers.rules import RESOLVER_RULES
from martian.scanner.resolvers.session import Recheck, ResolverSettings, ResponseCache, Session

__all__ = [
    "RESOLVER_RULES",
    "HttpRequest",
    "HttpResponse",
    "HttpTransport",
    "Outcome",
    "PriorState",
    "Reason",
    "Recheck",
    "Resolution",
    "ResolutionState",
    "ResolveContext",
    "ResolveReport",
    "Resolver",
    "ResolverSettings",
    "ResponseCache",
    "Session",
    "Transport",
    "TransportError",
    "default_resolvers",
    "resolve_references",
    "offline_findings",
    "unpinned_findings",
]
