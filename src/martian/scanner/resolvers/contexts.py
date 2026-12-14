"""What a reference is to the agent: the context that picks a finding's category (``rules.Context``).

A remote MCP server's address comes from an MCP server entry (``via`` ``mcp_server``). The host of a
URL is a reference of its own (``via`` ``url_host``) at the same place in the file, so a host is an
MCP server's host when an MCP server address on that host is written at that place.

Being at the same span is not enough: everything found in content the fetch stage fetched is placed on the
reference that led to it, so many unrelated URLs share that span. The URL a host was read from is on that
host and was reached the same way (``pulled_in_by``).
"""

from __future__ import annotations

from urllib.parse import urlsplit

from martian.scanner.artifacts import Reference, ReferenceKind, ReferenceRole
from martian.scanner.references.urls import host_of
from martian.scanner.resolvers.base import ResolveContext
from martian.scanner.resolvers.rules import Context

MCP_VIAS = frozenset({"mcp_server"})
_URL_KINDS = frozenset({ReferenceKind.URL, ReferenceKind.CLOUD_HOST})


def is_mcp_endpoint(reference: Reference) -> bool:
    """A remote MCP server's address, as an MCP server entry names it."""
    if reference.kind not in _URL_KINDS or reference.via not in MCP_VIAS:
        return False
    try:
        return urlsplit(reference.target).scheme in {"http", "https"}
    except ValueError:
        return False


def urls_at(reference: Reference, context: ResolveContext) -> list[Reference]:
    """The URLs a host reference was read from: on that host, at its place, reached the same way."""
    host = reference.target.lower()
    return [
        item
        for item in context.references
        if item.kind in _URL_KINDS
        and item.via != "url_host"
        and item.span.path == reference.span.path
        and item.span.start_offset == reference.span.start_offset
        and item.pulled_in_by == reference.pulled_in_by
        and host_of(item.target) == host
    ]


def context_of(reference: Reference, context: ResolveContext) -> Context:
    if is_mcp_endpoint(reference) or (
        reference.via == "url_host" and any(is_mcp_endpoint(item) for item in urls_at(reference, context))
    ):
        return Context.MCP
    if reference.role is ReferenceRole.INSTRUCTION_SOURCE:
        return Context.INSTRUCTION
    if reference.role in {ReferenceRole.EXECUTED_CODE, ReferenceRole.DEPENDENCY}:
        return Context.CODE
    return Context.OTHER
