"""W3C trace context and local OTLP root spans for opted-in HTTP attempts."""

import asyncio
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import time_ns
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

_LOCAL_OTLP = "http://127.0.0.1:7600/v1/traces"
PENDING_TRACE_ROOTS = "pending_otlp_roots"


class TraceRoot(BaseModel):
    """Minimal metadata needed to publish exactly the same local root after an interruption."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    started_ns: int = Field(gt=0)
    finished_ns: int = Field(gt=0)
    failed: bool

    def otlp_span(self) -> dict[str, object]:
        return {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": "Red Team attempt",
            "kind": 1,
            "startTimeUnixNano": str(self.started_ns),
            "endTimeUnixNano": str(self.finished_ns),
            "status": {"code": 2 if self.failed else 1},
        }


def pending_trace_root(provenance: Mapping[str, object], trace_id: str | None) -> TraceRoot | None:
    """Read only a root that belongs to this saved attempt and its trace link."""
    pending = provenance.get(PENDING_TRACE_ROOTS)
    if trace_id is None or not isinstance(pending, dict) or trace_id not in pending:
        return None
    try:
        root = TraceRoot.model_validate(pending[trace_id])
    except ValidationError:
        return None
    return root if trace_id == f"tr-{root.trace_id}" else None


@dataclass
class AttemptTrace:
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    span_id: str = field(default_factory=lambda: uuid4().hex[16:])
    started_ns: int | None = None

    @property
    def store_id(self) -> str:
        """The local OTLP receiver's ID for this trace."""
        return f"tr-{self.trace_id}"

    def root_span(self, *, failed: bool) -> TraceRoot | None:
        """The span that parented the target requests, without target or transcript data."""
        if self.started_ns is None:
            return None
        return TraceRoot(
            trace_id=self.trace_id,
            span_id=self.span_id,
            started_ns=self.started_ns,
            finished_ns=max(self.started_ns, time_ns()),
            failed=failed,
        )


_current: ContextVar[AttemptTrace | None] = ContextVar("redteam_attempt_trace", default=None)


@contextmanager
def attempt_trace(enabled: bool) -> Iterator[AttemptTrace | None]:
    trace = AttemptTrace() if enabled else None
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)


def traceparent() -> str | None:
    """Parent each HTTP request with its attempt's span."""
    trace = _current.get()
    if trace is None:
        return None
    if trace.started_ns is None:
        trace.started_ns = time_ns()
    return f"00-{trace.trace_id}-{trace.span_id}-01"


async def export_trace_roots(roots: list[TraceRoot], project_id: str) -> bool:
    """Send completed attempt spans through the local receiver's normal merge path."""
    endpoint = os.getenv("MARTIAN_REDTEAM_OTLP_TRACES_ENDPOINT") or _LOCAL_OTLP
    headers = {} if project_id == "default" else {"x-martian-project-id": project_id}
    try:
        url = urlsplit(endpoint)
        if (
            url.scheme not in ("http", "https")
            or url.hostname not in ("localhost", "127.0.0.1", "::1")
            or url.path != "/v1/traces"
            or url.username is not None
            or url.query
            or url.fragment
        ):
            return False
        async with asyncio.timeout(5), httpx.AsyncClient(trust_env=False, timeout=5) as client:
            for start in range(0, len(roots), 256):
                spans = [root.otlp_span() for root in roots[start : start + 256]]
                scope = {"scope": {"name": "martian.redteam"}, "spans": spans}
                result = await client.post(endpoint, json={"resourceSpans": [{"scopeSpans": [scope]}]}, headers=headers)
                result.raise_for_status()
                answer = result.json()
                if not isinstance(answer, dict) or answer.get("partialSuccess"):
                    return False
    except (TimeoutError, ValueError, httpx.HTTPError, httpx.InvalidURL):
        return False
    return True
