"""The core's read routes are the frozen evals contract's: each operation as the contract declares
it, and each response one the contract allows. The contract is the server's, copied unchanged into
``tests/evals/contracts`` (see ``evals_contract.py``)."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from martian.evals.model import Case
from martian.evals.records.sql import SqlRecordStore
from martian.evals.server import DEFAULT_PROJECT, SINGLE_USER, create_app
from martian.evals.store import MemoryStore
from tests.evals.evals_contract import CONTRACT, VERSION, operation, references, validate_request, validate_response
from tests.evals.read_fixture import seed

READ_OPERATIONS = [
    ("get", "/v1/evals"),
    ("get", "/v1/evals/{run_id}"),
    ("get", "/v1/evals/{run_id}/workbench"),
    ("get", "/v1/evals/{run_id}/items/{item_id}/trace"),
    ("get", "/v1/evals/{run_id}/provenance"),
    ("get", "/v1/evals/compare"),
    ("get", "/v1/evals/projects"),
    ("post", "/v1/evals/traces/search"),
    ("post", "/v1/evals/sessions/search"),
    ("post", "/v1/evals/overview"),
    ("post", "/v1/evals/quality-issues/search"),
    ("get", "/v1/evals/traces/{trace_id}"),
    ("get", "/v1/evals/traces/{trace_id}/audio/{attachment_id}"),
    ("get", "/v1/evals/traces/{trace_id}/payload"),
    ("get", "/v1/evals/datasets"),
    ("get", "/v1/evals/datasets/{dataset_name}"),
    ("get", "/v1/evals/datasets/{dataset_name}/items"),
    ("get", "/v1/evals/datasets/{dataset_name}/items/detail"),
]

# The fields of the server's untyped responses, from the code that builds them in
# MartianSecurity/MartianBackend: public_job, public_assessment, public_review (app/evals_workbench.py),
# project_out (app/api/evals_explorer.py), project_trace and sessions (app/evals_explorer.py), safe_trace and
# compare_runs (app/evals_workbench.py), compare_assessments and scorecard (app/evals_quality.py).
JOB = {"id", "run_id", "config", "state", "error", "created_at", "finished_at", "total", "succeeded", "errors"}
JOB |= {"cancel_requested_at"}
ASSESSMENT = {"id", "item_id", "job_id", "name", "value", "rationale", "source", "source_id", "provenance"}
ASSESSMENT |= {"error", "native_id", "telemetry_state", "created_at"}
REVIEW = {"id", "item_id", "queue_id", "criterion", "previous_id", "actor_id", "assignee_id", "assessment_id"}
REVIEW |= {"state", "value", "comment", "created_at"}
# The core's addition to the server's fields: whether the answer was given blind
# (MartianSecurity/martian-notes#357). The response is untyped, so the contract allows it.
REVIEW |= {"blind"}
WORKBENCH = {"jobs", "assessments", "reviews", "latest_reviews", "latest_reviews_truncated", "members", "queues"}
WORKBENCH |= {"selected_job", "pagination", "truncated", "scorecard", "calibration"}
TRACE_ROW = {"id", "name", "state", "timestamp", "timestamp_ms", "latency_ms", "request", "response", "session_id"}
TRACE_ROW |= {"user_id", "model", "tokens", "cost", "assessments", "triage", "run_id"}
TRACE_VIEW = {"trace_id", "spans", "token_usage", "estimated_cost", "truncated", "usage_note"}
SPAN = {"id", "parent_id", "name", "duration_ms", "offset_ms", "type", "token_usage", "cost", "model"}
SPAN |= {"retrieved_documents", "inputs", "outputs", "status", "attributes", "events", "depth"}
COMPARISON = {"compatible", "reason", "baseline_id", "candidate_id", "coverage", "changes", "items"}
JOB_COMPARISON = {"criteria", "baseline_job_id", "candidate_job_id", "baseline_scorecard", "candidate_scorecard"}
# The core's own additions (martian.evals.stats); the server's comparison does not have them yet.
COMPARISON |= {"significance"}
JOB_COMPARISON |= {"criteria_significance"}
SIGNIFICANCE = {"label", "test", "p_value", "alpha", "compared", "changed", "improved", "regressed", "baseline"}
SIGNIFICANCE |= {"candidate", "effect", "minimum_detectable_effect"}
SCORECARD = {"criteria", "total", "latency", "gate"}
CARD = {"name", "kind", "categories", "total", "evaluated", "missing", "errors", "coverage", "pass_rate", "passed"}
CARD |= {"confidence_95", "mean", "p50", "p95", "minimum", "maximum", "gate", "policy"}
# The core's own addition (martian.evals.stats); the server's scorecard does not have it yet.
CARD |= {"mean_confidence_95"}
# summarize and quality_issues (app/evals_explorer.py).
OVERVIEW = {"requests", "errors", "latency", "tokens", "cost", "feedback", "has_more", "limit", "bucket_ms", "series"}
ISSUES = {"items", "has_more", "traces_examined", "limit", "method"}


@pytest.fixture
def served(tmp_path):
    store, records = MemoryStore(), SqlRecordStore(f"sqlite:///{tmp_path / 'martian.db'}")
    seeded = asyncio.run(seed(store, records, SINGLE_USER))
    yield TestClient(create_app(store=store, records=records, principal=lambda: SINGLE_USER)), seeded
    records.close()


def test_the_copy_has_the_expected_contract_version():
    assert CONTRACT["info"]["version"] == VERSION == "10"
    assert CONTRACT["info"]["title"] == "Martian Evals API"


@pytest.fixture
def openapi(tmp_path):
    records = SqlRecordStore(f"sqlite:///{tmp_path / 'martian.db'}")
    yield create_app(store=MemoryStore(), records=records, principal=lambda: SINGLE_USER).openapi()
    records.close()


@pytest.mark.parametrize(("method", "path"), READ_OPERATIONS)
def test_each_read_operation_is_the_contracts(openapi, method, path):
    assert openapi["paths"][path][method] == operation(method, path)


def test_the_schemas_the_read_operations_use_are_the_contracts(openapi):
    ours = openapi["components"]["schemas"]
    used = references([operation(method, path) for method, path in READ_OPERATIONS])
    assert {"EvalRunOut", "EvalRunDetailOut", "EvalItemOut", "EvalDatasetItemsOut", "TraceQuery"} <= used
    for name in sorted(used):
        assert ours[name] == CONTRACT["components"]["schemas"][name], name


def test_typed_responses_are_ones_the_contract_allows(served):
    client, seeded = served
    runs = client.get("/v1/evals", params={"default_only": True}).json()
    assert len(runs) == 2
    validate_response("get", "/v1/evals", runs)
    validate_response("get", "/v1/evals", client.get("/v1/evals").json())
    validate_response("get", "/v1/evals", client.get("/v1/evals", params={"project_id": seeded.project_id}).json())
    detail = client.get(f"/v1/evals/{seeded.candidate.id}").json()
    assert len(detail["items"]) == 3
    validate_response("get", "/v1/evals/{run_id}", detail)
    datasets = client.get("/v1/evals/datasets").json()
    assert {d["name"] for d in datasets} == {"support-faq", "martian:jailbreak-basics"}
    validate_response("get", "/v1/evals/datasets", datasets)
    validate_response("get", "/v1/evals/datasets/{dataset_name}", client.get("/v1/evals/datasets/support-faq").json())
    for params in ({}, {"q": "invoice"}, {"page": 2, "limit": 2}):
        page = client.get("/v1/evals/datasets/support-faq/items", params=params).json()
        validate_response("get", "/v1/evals/datasets/{dataset_name}/items", page)


def test_a_refused_parameter_is_the_contracts_validation_error(served):
    client, seeded = served
    response = client.get("/v1/evals", params={"page": 0})
    assert response.status_code == 422
    validate_response("get", "/v1/evals", response.json(), 422)
    response = client.get(f"/v1/evals/{seeded.candidate.id}/workbench", params={"job_id": "not-a-job"})
    assert response.status_code == 422
    validate_response("get", "/v1/evals/{run_id}/workbench", response.json(), 422)
    response = client.get("/v1/evals/traces/not-a-trace")
    assert response.status_code == 422
    validate_response("get", "/v1/evals/traces/{trace_id}", response.json(), 422)


def test_dataset_record_detail_returns_complete_fields_for_the_exact_id(served):
    client, seeded = served
    prompt = "Invoice details.\n" * 35 + "Final line."
    expected = '{"note":"' + "Check the invoice. " * 24 + '","approved":true}'
    dataset = asyncio.run(
        seeded.store.create_dataset(
            SINGLE_USER,
            DEFAULT_PROJECT,
            "invoice-checks",
            [
                Case(id="first", inputs={"message": "Where is the receipt?"}),
                Case(id="invoice/1", inputs={"message": prompt}, expectations={"expected_response": expected}),
            ],
        )
    )
    items_path = "/v1/evals/datasets/invoice-checks/items"
    for params in ({"page": 2, "limit": 1}, {"q": "Final line."}):
        preview = client.get(items_path, params=params).json()
        assert preview["version"] == dataset.digest
        assert preview["positions"] == {"invoice/1": 1}
        assert [(item["prompt"], item["expected"]) for item in preview["items"]] == [(prompt[:360], expected[:360])]

    path = items_path + "/detail"
    locator = {"item_id": "invoice/1", "version": dataset.digest, "position": 1}
    response = client.get(path, params=locator)
    assert response.status_code == 200
    assert response.json() == {
        "id": "invoice/1",
        "prompt": prompt,
        "expected": expected,
        "status": "ACTIVE",
        "usable": True,
    }
    validate_response("get", "/v1/evals/datasets/{dataset_name}/items/detail", response.json())
    assert client.get(path, params={**locator, "position": 0}).status_code == 404
    assert client.get(path, params={**locator, "version": "old"}).status_code == 409
    assert client.get(path, params={**locator, "position": 4000}).status_code == 422


def test_the_ui_trace_query_is_the_contracts():
    # initialQuery in the Evals UI (packages/evals/src/lib/eval-explorer.js in MartianSecurity/MartianFrontend).
    validate_request(
        "TraceQuery",
        {"project_id": None, "q": "", "state": "", "session_id": "", "user_id": "", "order": "newest", "limit": 25},
    )


def test_untyped_responses_have_the_servers_fields(served):
    client, seeded = served
    projects = client.get("/v1/evals/projects").json()
    assert set(projects) == {"items", "datasets_scope"}
    assert set(projects["items"][0]) == {"id", "name", "description", "state"}
    assert set(projects["items"][1]) == {"id", "name", "description", "state", "created_at", "archived_at"}

    work = client.get(f"/v1/evals/{seeded.candidate.id}/workbench").json()
    assert set(work) == WORKBENCH
    assert set(work["selected_job"]) == JOB and set(work["jobs"][0]) == JOB
    assert work["assessments"] and all(set(a) == ASSESSMENT for a in work["assessments"])
    assert work["reviews"] and all(set(r) == REVIEW for r in work["reviews"] + work["latest_reviews"])
    assert set(work["pagination"]) == {"jobs", "assessments", "reviews"}
    assert set(work["pagination"]["jobs"]) == {"page", "limit", "total", "has_more"}
    assert set(work["scorecard"]) == SCORECARD and set(work["scorecard"]["criteria"][0]) == CARD
    validate_response("get", "/v1/evals/{run_id}/workbench", work)

    pair = {"baseline_id": seeded.baseline.id, "candidate_id": seeded.candidate.id}
    comparison = client.get("/v1/evals/compare", params=pair).json()
    assert set(comparison) == COMPARISON and set(comparison["significance"]) == SIGNIFICANCE
    assert set(comparison["items"][0]) == {"dataset_item_id", "prompt", "expected", "baseline", "candidate", "change"}
    assert set(comparison["items"][0]["baseline"]) == {"trace_id", "status", "output", "latency_ms"}
    jobs = {"baseline_job_id": seeded.baseline_job.id, "candidate_job_id": seeded.candidate_job.id}
    scored = client.get("/v1/evals/compare", params={**pair, **jobs}).json()
    assert set(scored) == COMPARISON | JOB_COMPARISON
    assert set(scored["criteria_significance"]["correctness"]) == SIGNIFICANCE
    assert set(scored["baseline_scorecard"]) == SCORECARD

    search = client.post("/v1/evals/traces/search", json={"limit": 2}).json()
    assert set(search) == {"items", "next_cursor", "limit"}
    assert all(set(row) == TRACE_ROW for row in search["items"])
    assert set(search["items"][0]["assessments"][0]) == {"id", "name", "value", "rationale", "source", "error"}

    sessions = client.post("/v1/evals/sessions/search", json={}).json()
    assert set(sessions) == {"items", "has_more", "traces_examined", "ungrouped", "limit"}
    assert set(sessions["items"][0]) == {"id", "turns", "errors", "started_at", "last_at", "preview", "tokens"}
    filtered = client.post("/v1/evals/sessions/search", json={"min_latency_ms": 500}).json()
    assert set(filtered) == set(sessions) and filtered["items"]

    overview = client.post("/v1/evals/overview", json={}).json()
    assert set(overview) == OVERVIEW and overview["requests"] == 7
    assert set(overview["latency"]) == {"count", "p50", "p95"} and set(overview["tokens"]) == {"reported", "total"}
    assert set(overview["series"][0]) == {"timestamp_ms", "requests", "errors", "latency_ms"}
    assert overview["feedback"]["helpful"] == {"kind": "boolean", "count": 1, "pass_rate": 1.0}
    issues = client.post("/v1/evals/quality-issues/search", json={}).json()
    assert set(issues) == ISSUES and issues["traces_examined"] == 7
    assert all(set(group) == {"id", "name", "count", "open", "traces"} for group in issues["items"])
    assert all(set(row) == TRACE_ROW for group in issues["items"] for row in group["traces"])

    trace_id = seeded.traces[(seeded.candidate.id, "faq-1")]
    detail = client.get(f"/v1/evals/traces/{trace_id}").json()
    assert set(detail) == TRACE_VIEW | {"info"}
    assert all(set(span) == SPAN for span in detail["spans"])
    item_id = next(i["id"] for i in client.get(f"/v1/evals/{seeded.candidate.id}").json()["items"])
    item_trace = client.get(f"/v1/evals/{seeded.candidate.id}/items/{item_id}/trace").json()
    assert set(item_trace) == TRACE_VIEW | {"annotations"}

    provenance = client.get(f"/v1/evals/{seeded.candidate.id}/provenance").json()
    assert set(provenance) == {"admission", "native", "note"}
    assert set(provenance["native"]) == {"id", "status", "metrics", "datasets"}
