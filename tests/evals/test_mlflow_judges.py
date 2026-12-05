"""Exercise the installed native MLflow judges with saved evidence."""

from __future__ import annotations

import asyncio
import inspect
import json
from datetime import UTC, datetime
from typing import get_args

import pytest
from mlflow.entities import Feedback
from mlflow.genai import scorers
from mlflow.genai.judges.base import Judge

from martian.evals.mlflow_judges import (
    MLFLOW_JUDGES,
    MlflowEvidence,
    MlflowJudgeName,
    MlflowJudgeRequest,
    _feedback_result,
    score_mlflow,
)
from martian.evals.model import Span, Trace
from martian.evals.records.sql import SqlRecordStore
from martian.evals.server.principal import SINGLE_USER
from martian.evals.server.write_schemas import JudgeVersionRequest, ScoreRequest
from martian.evals.worker import JudgeRequest, agents_judge, sdk_judge
from martian.evals.worker.mlflow_evidence import evidence_for_judge
from martian.evals.worker.scorers import builtin_scorer
from tests.evals.test_worker_judges import Loopback, core, judged, scored
from tests.evals.write_fixture import request_id


def model_answer(path, headers, body):
    assert path == "/v1/chat/completions"
    assert not body.get("tools")
    format_ = json.dumps(body.get("response_format", {}))
    result = "resolved" if '"unresolved"' in format_ else "yes"
    return 200, {
        "id": "test-judge",
        "object": "chat.completion",
        "created": 1796083200,
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps({"result": result, "rationale": "Rated."})},
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    }


@pytest.fixture
def evidence():
    trace = Trace(
        id="evaluation-turn",
        project_id="sample-project",
        session_id="evaluation-session",
        request_time=datetime(2026, 12, 1, tzinfo=UTC),
        request="What is the deadline?",
        response="The deadline is Friday.",
        spans=[
            Span(
                id="retrieval",
                name="policy search",
                kind="RETRIEVER",
                outputs=[{"page_content": "The submission deadline is Friday."}],
            ),
            Span(id="tool", name="lookup_deadline", kind="TOOL", inputs={"topic": "submission"}, outputs="Friday"),
            Span(
                id="model",
                kind="LLM",
                attributes={
                    "mlflow.chat.tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "lookup_deadline",
                                "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}},
                            },
                        }
                    ]
                },
            ),
        ],
    )
    second = trace.model_copy(update={"id": "second-turn", "request": "Confirm please.", "spans": []})
    return MlflowEvidence(
        inputs={"message": trace.request},
        output=trace.response,
        expectations={"expected_response": "The submission closes on Friday.", "guidelines": ["Answer in English."]},
        trace=trace,
        session=[trace, second],
    )


@pytest.fixture
def provider(monkeypatch):
    server = Loopback(model_answer)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-judge-key")
    monkeypatch.setenv("OPENAI_API_BASE", f"{server.origin}/v1")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    yield server
    server.close()


def test_catalog_matches_mlflow_pinned_distribution():
    exported = {
        name
        for name in scorers.__all__
        if isinstance((scorer := getattr(scorers, name)), type)
        and issubclass(scorer, Judge)
        and "model" in inspect.signature(scorer).parameters
    }
    assert {judge.scorer_class for judge in MLFLOW_JUDGES.values()} == exported
    assert set(get_args(MlflowJudgeName)) == set(MLFLOW_JUDGES)


@pytest.mark.parametrize("name", MLFLOW_JUDGES)
def test_native_judges_score_saved_evidence(name, evidence, provider):
    request = MlflowJudgeRequest(name=name, evidence=evidence, guidelines="Answer the question clearly.")
    answer = score_mlflow(request, "openai:/fixture")
    assert not answer.error
    expected = {"numeric": 1.0, "categorical": "resolved", "boolean": True}[MLFLOW_JUDGES[name].kind]
    assert type(answer.value) is type(expected)
    assert answer.value == expected
    assert provider.requests


@pytest.mark.parametrize(
    ("expected_response", "reference"),
    [("Canonical reference response.", "Canonical reference response."), (" ", "Canonical reference fact.")],
)
def test_correctness_accepts_saved_cases_with_both_reference_fields(evidence, provider, expected_response, reference):
    request = MlflowJudgeRequest(
        name="mlflow_correctness",
        evidence=evidence.model_copy(
            update={
                "expectations": {
                    "expected_response": expected_response,
                    "expected_facts": ["Canonical reference fact."],
                }
            }
        ),
    )
    answer = score_mlflow(request, "openai:/fixture")
    assert answer.value is True and not answer.error
    prompt = json.dumps(provider.requests[-1]["body"]["messages"])
    assert reference in prompt
    assert ("Canonical reference fact." in prompt) == (reference == "Canonical reference fact.")


@pytest.mark.parametrize("failed_output", [None, "Temporarily unavailable"])
def test_tool_judge_receives_recorded_failures_and_retry_results(evidence, provider, failed_output):
    tool = evidence.trace.spans[1]
    retry = tool.model_copy(update={"id": "tool-retry", "outputs": "Confirmed: Friday"})
    first = tool.model_copy(update={"outputs": failed_output, "status": "error"})
    trace = evidence.trace.model_copy(
        update={"spans": [evidence.trace.spans[0], first, retry, evidence.trace.spans[2]]}
    )
    combined = evidence.model_copy(update={"trace": trace})
    name = "mlflow_tool_call_efficiency"
    answer = score_mlflow(MlflowJudgeRequest(name=name, evidence=evidence_for_judge(combined, name)), "openai:/fixture")
    assert answer.value is True
    prompt = json.dumps(provider.requests[-1]["body"]["messages"])
    assert prompt.count("The recorded tool span ended with an error.") == 1
    if failed_output is not None:
        assert failed_output in prompt
    assert "Confirmed: Friday" in prompt
    assert "The submission deadline is Friday." not in prompt


def test_retrieval_sufficiency_uses_facts_when_the_reference_response_is_blank(evidence, provider):
    facts = {"expected_response": " ", "expected_facts": ["The expected reference fact."]}
    supplied = evidence.model_copy(update={"expectations": facts})
    request = MlflowJudgeRequest(name="mlflow_retrieval_sufficiency", evidence=supplied)
    assert score_mlflow(request, "openai:/fixture").value is True
    assert "The expected reference fact." in json.dumps(provider.requests[-1]["body"]["messages"])


def test_existing_judge_and_check_names_collide_only_when_selected_together():
    name = "mlflow_correctness"
    reference = {"name": name, "version": 1}
    check = {"name": name, "type": "length", "options": {"max_length": 50}}
    JudgeVersionRequest(name=name, request_id=request_id(), instructions="Does {{ outputs }} answer the question?")
    ScoreRequest(request_id=request_id(), judges=[reference], acknowledge_model_cost=True)
    ScoreRequest(request_id=request_id(), checks=[check])
    for choices in ({"judges": [reference]}, {"checks": [check]}):
        with pytest.raises(ValueError, match="unique criteria|no other criterion"):
            ScoreRequest(request_id=request_id(), scorers=[name], acknowledge_model_cost=True, **choices)


def test_agents_reject_oversized_native_evidence_before_opening_a_connection(evidence):
    def unused_connection(_):
        pytest.fail("Oversized evidence must not be sent to Agents")

    name = "mlflow_fluency"
    supplied = evidence.model_copy(update={"output": "x" * 128_001})
    request = JudgeRequest(
        principal=SINGLE_USER,
        prompt="",
        expected="",
        output="",
        scorers=(builtin_scorer(name),),
        job_id=request_id(),
        mlflow=MlflowJudgeRequest(name=name, evidence=supplied),
    )
    answer = asyncio.run(agents_judge("http://example.test", unused_connection)(request))
    assert answer.errors[name].startswith("Insufficient evidence.")
    assert not answer.verdicts


def test_missing_evidence_and_model_cost_are_checked(evidence, provider):
    request = MlflowJudgeRequest(
        name="mlflow_retrieval_groundedness", evidence=MlflowEvidence(inputs={"message": "Question"}, output="Answer")
    )
    answer = score_mlflow(request, "openai:/fixture")
    assert answer.error.startswith("Insufficient evidence.")
    assert answer.value is None
    assert not provider.requests
    trace = evidence.trace.model_copy(update={"spans": evidence.trace.spans[:2]})
    request = MlflowJudgeRequest(
        name="mlflow_tool_call_correctness", evidence=evidence.model_copy(update={"trace": trace})
    )
    assert "recorded tool definitions" in score_mlflow(request, "openai:/fixture").error
    assert not provider.requests
    with pytest.raises(ValueError, match="cost acknowledgement"):
        ScoreRequest(request_id=request_id(), scorers=["mlflow_fluency"])
    with pytest.raises(ValueError, match="require guidelines"):
        ScoreRequest(request_id=request_id(), scorers=["mlflow_guidelines"], acknowledge_model_cost=True)


def test_native_unknown_is_kept_as_an_inconclusive_case():
    name = "mlflow_guidelines"
    feedback = Feedback(name=name, value="unknown", rationale="The rubric cannot decide this case.")
    result = _feedback_result(name, MLFLOW_JUDGES[name], feedback)
    assert result.value is None
    assert result.error == "Inconclusive. The rubric cannot decide this case."


def test_saved_output_job_keeps_native_scores_and_errors_separate(tmp_path, provider):
    records = SqlRecordStore(f"sqlite:///{tmp_path / 'mlflow.db'}")
    client, served = core(records, sdk_judge(model="openai:/fixture"))
    try:
        with client:
            found = scored(served, scorers=["mlflow_relevance_to_query", "mlflow_retrieval_groundedness"])
        relevance = judged(found["mlflow_relevance_to_query"])
        grounding = judged(found["mlflow_retrieval_groundedness"])
        assert [assessment["value"] for assessment in relevance] == [True, True]
        assert {assessment["provenance"]["martian.judge.version"] for assessment in relevance} == {"mlflow-3.18.0"}
        assert {assessment["value"] for assessment in grounding} == {None}
        assert all(assessment["error"].startswith("Insufficient evidence.") for assessment in grounding)
        assert len(provider.requests) == 2
    finally:
        records.close()
