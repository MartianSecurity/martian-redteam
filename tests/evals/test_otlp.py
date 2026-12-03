"""OpenTelemetry's ``POST /v1/traces``: an application's exported spans become traces in the store,
shown by the Traces routes, for the principal the edition's sign-in names."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import io
import json
import socket
import threading
import time
import uuid
import wave
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated, Any

import httpx
import pytest
import requests
import uvicorn
from fastapi import APIRouter, FastAPI, Header, HTTPException, Request, Response
from fastapi.testclient import TestClient
from google.rpc.status_pb2 import Status as RpcStatus
from opentelemetry.exporter.otlp.proto.http import Compression
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.trace import Status, StatusCode

from martian.evals.local import create_local_app
from martian.evals.model import Project, Trace
from martian.evals.records.sql import SqlRecordStore
from martian.evals.server import SINGLE_USER, Principal, create_app, organisation_principal, otlp
from martian.evals.server.dependencies import PrincipalDep
from martian.evals.store import REQUEST_PREVIEW_TRUNCATED, RESPONSE_PREVIEW_TRUNCATED, MemoryStore, StoreError
from martian.evals.store.mlflow_local import TRACE_SPAN_KEY, MlflowStore
from martian.evals.trace_conventions import MAPPING_KEY, MAPPING_VERSION
from martian.redteam.targets.trace_context import attempt_trace, export_trace_roots, traceparent
from tests.evals.trace_samples import MODEL, QUESTION, STYLES, UNKNOWN, sample_spans

PROTOBUF = {"content-type": "application/x-protobuf"}
JSON = {"content-type": "application/json"}
TRACE = "5b8efff798038103d269b633813fc60c"
ANOTHER = "6c9f0008a9149214e370c744924d71fd"
ROOT, CHILD, TOOL = "eee19b7ec3c1b173", "eee19b7ec3c1b174", "eee19b7ec3c1b175"
NANOS = 1_763_200_000_000_000_000


@pytest.fixture(autouse=True)
def no_telemetry(monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)


@pytest.fixture(params=["memory", "mlflow"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    return MlflowStore(f"sqlite:///{tmp_path / 'mlflow.db'}", tmp_path / "artifacts")


@pytest.fixture
def records(tmp_path):
    found = SqlRecordStore(f"sqlite:///{tmp_path / 'martian.db'}")
    yield found
    found.close()


@pytest.fixture
def ui(tmp_path) -> Path:
    folder = tmp_path / "dist-evals"
    folder.mkdir()
    (folder / "index.html").write_text("<!doctype html><title>Martian Evals</title>", encoding="utf-8")
    return folder


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


@contextmanager
def serving(app: FastAPI) -> Iterator[str]:
    """``app`` served on a loopback port of its own until the block ends; yields its address."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=free_port(), log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the server did not start"
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{server.config.port}"
    finally:
        server.should_exit = True
        thread.join(10)


class Recording(OTLPSpanExporter):
    """The SDK's OTLP/HTTP exporter, keeping the size and result of each export."""

    def __init__(self, endpoint: str, **options: Any) -> None:
        session = requests.Session()
        session.trust_env = False  # straight to loopback, whatever proxy the environment names
        super().__init__(endpoint=endpoint, session=session, timeout=10, **options)
        self.results: list[tuple[int, SpanExportResult]] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        result = super().export(spans)
        self.results.append((len(spans), result))
        return result


def tracer_for(exporter: OTLPSpanExporter) -> tuple[TracerProvider, Any]:
    # Each span is exported the moment it ends, in a request of its own: children before their root.
    provider = TracerProvider(resource=Resource.create({"service.name": "support-agent"}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, provider.get_tracer("support-agent")


def trace_id_of(span: Any) -> str:
    return "tr-" + format(span.get_span_context().trace_id, "032x")


def json_span(
    span_id: str, *, parent: str = "", offset_ms: int = 0, duration_ms: int = 100, **fields: Any
) -> dict[str, Any]:
    start = NANOS + offset_ms * 1_000_000
    return {
        "traceId": TRACE,
        "spanId": span_id,
        "parentSpanId": parent,
        "name": "span " + span_id[-4:],
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(start + duration_ms * 1_000_000),
        **fields,
    }


def json_body(*spans: dict[str, Any]) -> str:
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": list(spans)}]}]})


def attribute(key: str, value: str) -> dict[str, Any]:
    return {"key": key, "value": {"stringValue": value}}


def search(client: TestClient | httpx.Client, headers: dict[str, str] | None = None, **query: Any) -> list[Any]:
    response = client.post("/v1/evals/traces/search", json={"order": "oldest", **query}, headers=headers or {})
    assert response.status_code == 200, response.text
    items: list[Any] = response.json()["items"]
    return items


def test_attempt_root_makes_remote_tool_spans_readable_in_the_trace_view(tmp_path, ui, monkeypatch):
    with serving(create_local_app(tmp_path / "home", ui)) as url:
        monkeypatch.setenv("MARTIAN_REDTEAM_OTLP_TRACES_ENDPOINT", url + "/v1/traces")
        with attempt_trace(True) as trace, httpx.Client(base_url=url, trust_env=False, timeout=5) as client:
            assert trace is not None
            header = traceparent()
            assert header is not None
            _, trace_id, parent, _ = header.split("-")
            child = json_span(TOOL, parent=parent, traceId=trace_id, name="Lookup inventory")
            posted = client.post("/v1/traces", content=json_body(child), headers=JSON)
            assert posted.status_code == 200 and posted.json() == {}
            detail = f"/v1/evals/traces/{trace.store_id}"
            assert client.get(detail).status_code == 409
            root = trace.root_span(failed=False)
            assert root is not None
            assert asyncio.run(export_trace_roots([root], "default"))
            linked = client.get(detail)
            assert linked.status_code == 200
            assert [(span["id"], span["parent_id"]) for span in linked.json()["spans"]] == [
                (parent, None),
                (TOOL, parent),
            ]


def test_an_application_exporting_with_the_opentelemetry_sdk_shows_in_traces(tmp_path, ui):
    with serving(create_local_app(tmp_path / "home", ui)) as url:
        exporter = Recording(url + "/v1/traces", compression=Compression.Gzip)
        provider, tracer = tracer_for(exporter)
        ids = {}
        for style in STYLES:
            root, model, tool = sample_spans(style)
            with tracer.start_as_current_span(root.name, attributes=root.attributes) as agent:
                with tracer.start_as_current_span(model.name, attributes=model.attributes):
                    pass
                with tracer.start_as_current_span(tool.name, attributes=tool.attributes):
                    pass
            ids[style] = trace_id_of(agent)
        with tracer.start_as_current_span("refund") as failing:
            failing.set_status(Status(StatusCode.ERROR, "no such order"))
        provider.shutdown()
        assert exporter.results == [(1, SpanExportResult.SUCCESS)] * 10

        with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
            traces = search(client)
            assert [(t["id"], t["name"], t["state"]) for t in traces] == [
                *[(ids[style], sample_spans(style)[0].name, "OK") for style in STYLES],
                (trace_id_of(failing), "refund", "ERROR"),
            ]
            for row in traces[:3]:
                assert (row["model"], row["tokens"], row["session_id"], row["user_id"]) == (
                    MODEL,
                    20,
                    "conversation-1",
                    "alice",
                ), row["name"]
                assert QUESTION in row["request"] and row["latency_ms"] is not None
            sessions = client.post("/v1/evals/sessions/search", json={}).json()["items"]
            assert [(s["id"], s["turns"]) for s in sessions] == [("conversation-1", 3)]
            detail = client.get(f"/v1/evals/traces/{ids['otel_genai']}").json()
    assert [(s["name"], s["type"], s["depth"]) for s in detail["spans"]] == [
        ("invoke_agent support", "AGENT", 0),
        ("chat example-chat-1", "CHAT_MODEL", 1),
        ("execute_tool order_status", "TOOL", 1),
    ]
    assert detail["spans"][0]["attributes"].items() >= UNKNOWN.items()
    assert detail["info"]["trace_metadata"][MAPPING_KEY] == MAPPING_VERSION


TOKENS = {
    "token-a": organisation_principal("user-a", "org-a", frozenset({"member"})),
    "token-b": organisation_principal("user-b", "org-b", frozenset({"member"})),
    "token-viewer": organisation_principal("user-v", "org-a", frozenset({"viewer"})),
}


def signed_in(authorization: Annotated[str | None, Header()] = None) -> Principal:
    """A server's sign-in: a bearer token names an organisation member."""
    token = (authorization or "").removeprefix("Bearer ")
    if token not in TOKENS:
        raise HTTPException(401, "Sign in", headers={"WWW-Authenticate": "Bearer"})
    return TOKENS[token]


class Hold:
    """The next write of a trace, held inside the store until released."""

    def __init__(self) -> None:
        self.entered, self.released = asyncio.Event(), asyncio.Event()

    def release(self) -> None:
        self.released.set()


class HeldStore(MemoryStore):
    """A store whose next write of a trace, for an organisation, can be held, to see which other
    writes wait for it."""

    def __init__(self) -> None:
        super().__init__()
        self._holds: dict[tuple[str | None, str], Hold] = {}

    def hold(self, organisation: str | None, trace_id: str) -> Hold:
        return self._holds.setdefault((organisation, trace_id), Hold())

    async def record_trace(self, principal: Principal, trace: Trace) -> Trace:
        if held := self._holds.pop((principal.organisation_id, trace.id), None):
            held.entered.set()
            await held.released.wait()
        return await super().record_trace(principal, trace)


@asynccontextmanager
async def concurrent(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """A client whose requests run in this event loop at once, as an exporter's do on a server."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://core") as client:
        yield client


def test_a_request_without_credentials_is_refused(records):
    app = create_app(store=MemoryStore(), records=records, principal=signed_in)
    bearer = {"Authorization": "Bearer token-a"}
    with serving(app) as url:
        for headers in ({}, {"Authorization": "Bearer stolen"}, {"Authorization": "Bearer token-viewer"}, bearer):
            exporter = Recording(url + "/v1/traces", headers=headers)
            provider, tracer = tracer_for(exporter)
            with tracer.start_as_current_span("answer") as span:
                pass
            provider.shutdown()
            expected = SpanExportResult.SUCCESS if headers == bearer else SpanExportResult.FAILURE
            assert exporter.results == [(1, expected)], headers

        refused = httpx.post(
            url + "/v1/traces", content=ExportTraceServiceRequest().SerializeToString(), headers=PROTOBUF
        )
        assert (refused.status_code, refused.headers["www-authenticate"]) == (401, "Bearer")
        assert RpcStatus.FromString(refused.content).message == "Sign in"
        viewer = httpx.post(
            url + "/v1/traces", content=json_body(), headers={**JSON, "Authorization": "Bearer token-viewer"}
        )
        assert (viewer.status_code, viewer.json()) == (403, {"message": "Requires member role"})

    client = TestClient(app)
    assert [t["id"] for t in search(client, bearer)] == [trace_id_of(span)]
    assert search(client, {"Authorization": "Bearer token-b"}) == []


def test_an_edition_serving_its_own_route_maps_trace_ids_and_limits_the_body(records):
    """``otlp.export`` is the endpoint for an edition that signs exporters in on a route of its
    own: the trace ids are the edition's mapping of the OpenTelemetry ids, the body limit is the
    edition's, and the rest is the core's."""
    store = MemoryStore()
    mapped: list[tuple[str | None, str, bytes]] = []

    def per_organisation(principal: Principal, project: str, trace_id: bytes) -> str:
        mapped.append((principal.organisation_id, project, trace_id))
        return "tr-" + hashlib.sha256(f"{principal.organisation_id}:{project}:".encode() + trace_id).hexdigest()[:32]

    app = create_app(store=store, records=records, principal=signed_in)
    exporters = APIRouter(route_class=otlp.OtlpRoute)

    @exporters.post("/ingest", response_model=None)
    async def ingest(request: Request, principal: PrincipalDep) -> Response:
        return await otlp.export(request, principal, store, trace_ids=per_organisation, max_body_bytes=2048)

    app.include_router(exporters)
    client = TestClient(app)
    a, b = {"Authorization": "Bearer token-a"}, {"Authorization": "Bearer token-b"}
    child, root = json_span(CHILD, parent=ROOT, offset_ms=10), json_span(ROOT, name="answer")
    for headers, body in ((a, json_body(child)), (a, json_body(root, child)), (b, json_body(root))):
        sent = client.post("/ingest", content=body, headers={**JSON, **headers})
        assert (sent.status_code, sent.json()) == (200, {})

    assert set(mapped) == {("org-a", "default", bytes.fromhex(TRACE)), ("org-b", "default", bytes.fromhex(TRACE))}
    ours = per_organisation(TOKENS["token-a"], "default", bytes.fromhex(TRACE))
    theirs = per_organisation(TOKENS["token-b"], "default", bytes.fromhex(TRACE))
    # The two requests of org-a's trace merge under the mapped id, apart from org-b's.
    assert [(t["id"], t["name"], t["state"]) for t in search(client, a)] == [(ours, "answer", "OK")]
    assert [(t["id"], t["name"]) for t in search(client, b)] == [(theirs, "answer")]
    detail = client.get(f"/v1/evals/traces/{ours}", headers=a).json()
    assert [s["id"] for s in detail["spans"]] == [ROOT, CHILD]

    large = client.post("/ingest", content=json_body(root) + " " * 2048, headers={**JSON, **a})
    assert (large.status_code, large.json()) == (413, {"message": "The body is larger than 2048 bytes"})
    viewer = client.post("/ingest", content=json_body(root), headers={**JSON, "Authorization": "Bearer token-viewer"})
    assert (viewer.status_code, viewer.json()) == (403, {"message": "Requires member role"})
    # The core's own route keeps MLflow's form of the OpenTelemetry id.
    assert client.post("/v1/traces", content=json_body(root), headers={**JSON, **b}).status_code == 200
    assert {t["id"] for t in search(client, b)} == {theirs, "tr-" + TRACE}


def test_audio_trace_stores_playable_bytes_with_project_scoped_readback(store, records):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as recording:
        recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x00" * 800)
    data = buffer.getvalue()
    encoded = base64.b64encode(data).decode()
    client = TestClient(create_app(store=store, records=records, principal=signed_in))
    owner = {"Authorization": "Bearer token-a"}

    def ingest(audio: str) -> dict[str, Any]:
        content = {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}
        span = json_span(
            ROOT,
            attributes=[
                attribute("mlflow.spanInputs", json.dumps({"messages": [{"role": "user", "content": [content]}]})),
                attribute("mlflow.spanOutputs", json.dumps({"audio": {"data": audio, "transcript": "test call"}})),
            ],
        )
        response = client.post("/v1/traces", content=json_body(span), headers={**JSON, **owner})
        assert response.status_code == 200
        return response.json()

    rejected = ingest("not base64!")
    assert rejected["partialSuccess"]["rejectedSpans"] == "1"
    assert search(client, owner) == []
    assert ingest(encoded) == ingest(encoded) == {}
    path = f"/v1/evals/traces/tr-{TRACE}"
    detail = client.get(path, headers=owner)
    assert detail.status_code == 200
    assert encoded not in detail.text
    clips = detail.json()["spans"][0]["audio"]
    assert [(clip["direction"], clip["content_type"]) for clip in clips] == [
        ("input", "audio/wav"),
        ("output", "audio/wav"),
    ]
    assert clips[0]["id"] == clips[1]["id"]
    audio_path = f"{path}/audio/{clips[0]['id']}"
    audio = client.get(audio_path, headers=owner)
    assert audio.status_code == 200
    assert audio.content == data
    assert audio.headers["content-type"] == "audio/wav"
    assert audio.headers["cache-control"] == "private, no-store"
    assert client.get(audio_path).status_code == 401
    assert client.get(audio_path, headers={"Authorization": "Bearer token-b"}).status_code == 404
    assert client.get(f"{path}/audio/{uuid.uuid4()}", headers=owner).status_code == 404


def test_other_audio_payloads_are_retained_without_extraction(store, records):
    client = TestClient(create_app(store=store, records=records, principal=lambda: SINGLE_USER))
    reply = {
        "remote": {"audio": {"data": "https://recordings.example.test/clip.wav", "format": "wav"}},
        "object_store": {"audio": {"data": "s3://recordings-example/test.wav", "format": "wav"}},
        "other_codec": {"audio": {"data": "Y2xpcA==", "format": "opus", "transcript": "hello"}},
        "reference": {"audio": {"data": "external-id", "format": "wav", "transcript": "hello"}},
    }
    span = json_span(ROOT, attributes=[attribute("mlflow.spanOutputs", json.dumps(reply))])
    ingested = client.post("/v1/traces", content=json_body(span), headers=JSON)
    assert (ingested.status_code, ingested.json()) == (200, {})
    (recorded,) = client.get(f"/v1/evals/traces/tr-{TRACE}").json()["spans"]
    assert recorded["outputs"] == reply
    assert "audio" not in recorded


def test_spans_of_one_trace_in_several_requests_make_one_trace(store, records):
    client = TestClient(create_app(store=store, records=records, principal=lambda: SINGLE_USER))
    chat = json_span(
        CHILD,
        parent=ROOT,
        offset_ms=10,
        duration_ms=50,
        attributes=[attribute("gen_ai.operation.name", "chat"), attribute("gen_ai.request.model", MODEL)],
    )
    first = client.post("/v1/traces", content=json_body(chat), headers=JSON)
    assert (first.status_code, first.json()) == (200, {})
    (waiting,) = search(client)
    assert (waiting["id"], waiting["state"], waiting["model"]) == ("tr-" + TRACE, "IN_PROGRESS", MODEL)
    # Until its root span arrives, the trace's spans are not one tree, so its detail is refused.
    assert client.get(f"/v1/evals/traces/tr-{TRACE}").status_code == 409
    asyncio.run(store.set_trace_tag(SINGLE_USER, "default", "tr-" + TRACE, "martian.evals.triage", '{"status":"open"}'))

    root = json_span(
        ROOT, status={"code": 1}, attributes=[attribute("gen_ai.conversation.id", "conversation-1")], name="answer"
    )
    # The root, and the model span again, as an exporter retrying a request sends it.
    second = client.post("/v1/traces", content=json_body(root, chat), headers=JSON)
    assert (second.status_code, second.json()) == (200, {})
    (done,) = search(client)
    assert (done["name"], done["state"], done["model"], done["session_id"], done["latency_ms"]) == (
        "answer",
        "OK",
        MODEL,
        "conversation-1",
        100.0,
    )
    assert done["triage"] == {"status": "open"}
    detail = client.get(f"/v1/evals/traces/tr-{TRACE}").json()
    assert [(s["id"], s["parent_id"], s["type"]) for s in detail["spans"]] == [
        (ROOT, None, "UNKNOWN"),
        (CHILD, ROOT, "CHAT_MODEL"),
    ]
    assert detail["info"]["trace_metadata"][MAPPING_KEY] == MAPPING_VERSION


A, B = {"Authorization": "Bearer token-a"}, {"Authorization": "Bearer token-b"}
WAIT = 5  # seconds a write that should not be held up may take


@pytest.mark.parametrize(
    ("other", "trace"),
    [(B, TRACE), (A, ANOTHER)],
    ids=["another organisation, the same OpenTelemetry trace id", "the same organisation, another trace"],
)
async def test_a_write_does_not_wait_for_the_write_of_another_trace(records, other, trace):
    store = HeldStore()
    held = store.hold("org-a", "tr-" + TRACE)
    async with concurrent(create_app(store=store, records=records, principal=signed_in)) as client:
        slow = asyncio.create_task(client.post("/v1/traces", content=json_body(json_span(ROOT)), headers={**JSON, **A}))
        await asyncio.wait_for(held.entered.wait(), WAIT)  # org-a's trace is being written, and held
        other_write = client.post(
            "/v1/traces", content=json_body(json_span(ROOT, traceId=trace)), headers={**JSON, **other}
        )
        answered = await asyncio.wait_for(other_write, WAIT)
        assert (answered.status_code, answered.json()) == (200, {})
        assert not slow.done()
        held.release()
        assert (await asyncio.wait_for(slow, WAIT)).status_code == 200


async def test_concurrent_requests_with_spans_of_one_trace_still_merge(records):
    store = HeldStore()
    held = store.hold("org-a", "tr-" + TRACE)
    child, root = json_span(CHILD, parent=ROOT, offset_ms=10), json_span(ROOT, name="answer")
    async with concurrent(create_app(store=store, records=records, principal=signed_in)) as client:
        first = asyncio.create_task(client.post("/v1/traces", content=json_body(child), headers={**JSON, **A}))
        await asyncio.wait_for(held.entered.wait(), WAIT)  # the child's write has read the trace and is held
        second = asyncio.create_task(client.post("/v1/traces", content=json_body(root), headers={**JSON, **A}))
        await asyncio.sleep(0.2)
        assert not second.done()  # it waits for the write of its own trace
        held.release()
        answers = await asyncio.wait_for(asyncio.gather(first, second), WAIT)
        assert [(a.status_code, a.json()) for a in answers] == [(200, {})] * 2
        (found,) = (await client.post("/v1/evals/traces/search", json={"order": "oldest"}, headers=A)).json()["items"]
        assert (found["id"], found["name"], found["state"]) == ("tr-" + TRACE, "answer", "OK")
        detail = (await client.get(f"/v1/evals/traces/tr-{TRACE}", headers=A)).json()
        assert [span["id"] for span in detail["spans"]] == [ROOT, CHILD]


async def test_an_edition_s_own_application_needs_no_lock_set_up_to_export(records):
    """An application ``create_app`` did not make serves ``otlp.export`` and merges a trace's
    requests; the lock an edition set on ``state.martian_evals_trace_writes`` before per-trace
    locks is no longer read."""
    store = HeldStore()
    app = FastAPI()
    app.state.martian_evals_trace_writes = asyncio.Lock()
    exporters = APIRouter(route_class=otlp.OtlpRoute)

    @exporters.post("/ingest", response_model=None)
    async def ingest(request: Request) -> Response:
        return await otlp.export(request, TOKENS["token-a"], store)

    app.include_router(exporters)
    held = store.hold("org-a", "tr-" + TRACE)
    child, root = json_span(CHILD, parent=ROOT, offset_ms=10), json_span(ROOT, name="answer")
    async with concurrent(app) as client:
        first = asyncio.create_task(client.post("/ingest", content=json_body(child), headers=JSON))
        await asyncio.wait_for(held.entered.wait(), WAIT)
        second = asyncio.create_task(client.post("/ingest", content=json_body(root), headers=JSON))
        await asyncio.sleep(0.2)
        assert not second.done()
        held.release()
        answers = await asyncio.wait_for(asyncio.gather(first, second), WAIT)
    assert [(a.status_code, a.json()) for a in answers] == [(200, {})] * 2
    found = await store.get_trace(TOKENS["token-a"], "default", "tr-" + TRACE)
    assert found is not None and [span.id for span in found.spans] == [ROOT, CHILD]


def test_a_long_request_stays_whole_in_one_root_span_as_batches_arrive(tmp_path, records):
    """On the in-process binding the request and response the mapping reads from a trace's root
    span are kept whole in the binding's own root span, and searched as shortened previews the
    trace's metadata flags, through every batch that records the trace again."""
    store = MlflowStore(f"sqlite:///{tmp_path / 'mlflow.db'}", tmp_path / "artifacts")
    client = TestClient(create_app(store=store, records=records, principal=lambda: SINGLE_USER))
    request, response = "Where is order 42? " * 100, "Order 42 has shipped. " * 100
    chat = json_span(CHILD, parent=ROOT, offset_ms=10, duration_ms=50, attributes=[attribute("llm.model_name", MODEL)])
    root = json_span(
        ROOT,
        status={"code": 1},
        attributes=[attribute("input.value", request), attribute("output.value", response)],
        name="answer",
    )
    # An application span may carry any attribute, the binding's root span marker among them, and
    # start before its parent, as a span from a host with a skewed clock does. It stays the
    # application's span.
    marked = {"key": TRACE_SPAN_KEY, "value": {"boolValue": True}}
    tool = json_span(TOOL, parent=ROOT, offset_ms=-50, duration_ms=20, attributes=[marked])

    def parentless() -> list[Any]:
        """The trace's spans without a parent, as MLflow itself reads them."""
        native = store._store.get_trace("tr-" + TRACE, allow_partial=True)
        return [span for span in native.data.spans if span.parent_id is None]

    for batch, spans in (((chat,), [CHILD]), ((root, chat), [ROOT, CHILD]), ((tool,), [ROOT, TOOL, CHILD])):
        assert client.post("/v1/traces", content=json_body(*batch), headers=JSON).json() == {}
        (stored,) = asyncio.run(store._call(SINGLE_USER, parentless))
        assert stored.get_attribute(TRACE_SPAN_KEY) is True
        if batch == (chat,):
            # Until the root span arrives the trace has no request.
            assert (stored.inputs, search(client)[0]["request"]) == ("", "")
            continue
        assert (stored.inputs, stored.outputs) == (request, response)
        (row,) = search(client)
        assert (row["request"], row["response"]) == (request[:997] + "...", response[:997] + "...")
        detail = client.get(f"/v1/evals/traces/tr-{TRACE}").json()
        assert (detail["info"]["request_preview"], detail["info"]["response_preview"]) == (request, response)
        assert (
            detail["info"]["trace_metadata"].items()
            >= {
                REQUEST_PREVIEW_TRUNCATED: "true",
                RESPONSE_PREVIEW_TRUNCATED: "true",
                MAPPING_KEY: MAPPING_VERSION,
            }.items()
        )
        assert [s["id"] for s in detail["spans"]] == spans


class Refusing(MemoryStore):
    """A store that refuses one trace."""

    async def record_trace(self, principal: Principal, trace: Trace) -> Trace:
        if trace.id == "tr-" + "b" * 32:
            raise StoreError("invalid", "this trace is refused")
        return await super().record_trace(principal, trace)


def test_spans_the_core_cannot_take_are_rejected_and_the_rest_written(records):
    client = TestClient(create_app(store=Refusing(), records=records, principal=lambda: SINGLE_USER))
    exported = ExportTraceServiceRequest()
    spans = exported.resource_spans.add().scope_spans.add().spans
    for trace_id, span_id, parent in (
        ("a" * 32, "a" * 16, ""),
        ("b" * 32, "b" * 16, ""),
        ("b" * 32, "c" * 16, "b" * 16),
        ("d" * 16, "d" * 16, ""),  # an 8-byte trace id
        ("e" * 32, "0" * 16, ""),  # an all-zero span id
    ):
        span = spans.add(trace_id=bytes.fromhex(trace_id), span_id=bytes.fromhex(span_id), name="turn")
        span.parent_span_id = bytes.fromhex(parent)
        span.start_time_unix_nano, span.end_time_unix_nano = NANOS, NANOS + 1
    response = client.post("/v1/traces", content=exported.SerializeToString(), headers=PROTOBUF)
    assert (response.status_code, response.headers["content-type"]) == (200, "application/x-protobuf")
    answer = ExportTraceServiceResponse.FromString(response.content).partial_success
    assert answer.rejected_spans == 4
    assert answer.error_message == (
        "2 span(s) without a valid trace id, span id or parent span id; "
        f"2 span(s) of trace tr-{'b' * 32}: this trace is refused"
    )
    assert [t["id"] for t in search(client)] == ["tr-" + "a" * 32]


def test_the_project_header_names_the_project(records):
    store = MemoryStore()
    project = str(uuid.uuid4())
    asyncio.run(store.create_project(SINGLE_USER, Project(id=project, name="Checkout agent")))
    client = TestClient(create_app(store=store, records=records, principal=lambda: SINGLE_USER))
    sent = client.post("/v1/traces", content=json_body(json_span(ROOT)), headers={**JSON, otlp.PROJECT_HEADER: project})
    assert sent.status_code == 200
    assert [t["id"] for t in search(client, project_id=project)] == ["tr-" + TRACE]
    assert search(client) == []


def gzipped(text: str) -> bytes:
    return gzip.compress(text.encode(), mtime=0)  # the same bytes in every pytest-xdist worker


@pytest.mark.parametrize(
    ("headers", "body", "status", "message"),
    [
        ({"content-type": "text/plain"}, "{}", 415, "Send OTLP as application/x-protobuf or application/json"),
        (PROTOBUF, b"\xff\xff\xff", 400, "The body is not an OTLP ExportTraceServiceRequest in application/x-protobuf"),
        (JSON, "not json", 400, "The body is not an OTLP ExportTraceServiceRequest in application/json"),
        (
            JSON,
            json_body({"traceId": "abc"}),
            400,
            "The body is not an OTLP ExportTraceServiceRequest in application/json",
        ),
        (
            {**JSON, "content-encoding": "br"},
            "{}",
            415,
            "Content-Encoding br is not supported; send gzip, deflate or none",
        ),
        ({**JSON, "content-encoding": "gzip"}, "{}", 400, "The body is not valid gzip"),
        ({**JSON, otlp.PROJECT_HEADER: "checkout"}, "{}", 400, "x-martian-project-id must be a project id"),
        ({**JSON, otlp.PROJECT_HEADER: str(uuid.UUID(int=1))}, "{}", 404, "Not found"),
        (JSON, json_body(json_span(ROOT)) + " " * 64, 413, "The body is larger than 64 bytes"),
        (
            {**JSON, "content-encoding": "gzip"},
            gzipped("{}" + " " * 64),
            413,
            "The decompressed body is larger than 64 bytes",
        ),
    ],
    ids=[
        "content type",
        "protobuf",
        "json",
        "json id",
        "content encoding",
        "gzip",
        "project id",
        "unknown project",
        "too large",
        "too large decompressed",
    ],
)
def test_a_request_the_endpoint_cannot_take_is_refused_with_a_status(
    monkeypatch, records, headers, body, status, message
):
    monkeypatch.setattr(otlp, "MAX_BODY_BYTES", 64 if status == 413 else otlp.MAX_BODY_BYTES)
    store = MemoryStore()
    client = TestClient(create_app(store=store, records=records, principal=lambda: SINGLE_USER))
    response = client.post("/v1/traces", content=body, headers=headers)
    assert response.status_code == status
    if headers["content-type"] == JSON["content-type"]:
        assert response.json() == {"message": message}
    else:
        assert RpcStatus.FromString(response.content).message == message
    assert asyncio.run(store.list_projects(SINGLE_USER)) == []


def test_an_archived_project_takes_no_traces(records):
    store = MemoryStore()
    client = TestClient(create_app(store=store, records=records, principal=lambda: SINGLE_USER))
    assert client.post("/v1/traces", content=json_body(), headers=JSON).status_code == 200
    asyncio.run(store.archive_project(SINGLE_USER, "default"))
    refused = client.post("/v1/traces", content=json_body(json_span(ROOT)), headers=JSON)
    assert (refused.status_code, refused.json()) == (
        409,
        {"message": "This evaluation project is archived or unavailable"},
    )
