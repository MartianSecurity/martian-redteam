"""Read a scoring case's evidence through the edition's own project-scoped store."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from martian.evals.mlflow_judges import EXPECTATION_FIELDS, MAX_SESSION_TRACES, MLFLOW_JUDGES, MlflowEvidence
from martian.evals.model import CaseResult, Trace
from martian.evals.server.projection import prompt_text, text_of

if TYPE_CHECKING:
    from martian.evals.server.principal import Principal
    from martian.evals.store import EvalStore


async def case_evidence(
    store: EvalStore, principal: Principal, project: str, case: CaseResult, selected: set[str]
) -> MlflowEvidence:
    """Use the saved trace and recorded turns belonging to this case."""
    sources = {MLFLOW_JUDGES[name].evidence for name in selected}
    trace = None
    if sources & {"retrieval", "tools"} and case.store.trace_id:
        trace = await store.get_trace(principal, project, case.store.trace_id)
        if trace is not None and trace.run_id not in (None, case.run_id):
            trace = None
    session: list[Trace] = []
    if "session" in sources and case.session_id and len(case.turns) <= MAX_SESSION_TRACES:
        for turn in case.turns:
            if turn.output is None or turn.error:
                session = []
                break
            found = await store.get_trace(principal, project, turn.trace_id) if turn.trace_id else None
            if found is not None and (
                found.run_id not in (None, case.run_id) or found.session_id not in (None, case.session_id)
            ):
                session = []
                break
            session.append(
                Trace(
                    id=turn.trace_id or f"turn-{turn.number}",
                    project_id=project,
                    session_id=case.session_id,
                    request_time=found.request_time if found else None,
                    latency_ms=turn.latency_ms,
                    request=prompt_text(turn.inputs),
                    response=text_of(turn.output),
                    spans=found.spans if found else [],
                )
            )
        if any(turn.request_time is None for turn in session):
            # Use the saved turn order when the telemetry cannot supply a time for every turn.
            session = [
                turn.model_copy(update={"request_time": datetime.fromtimestamp(index, tz=UTC)})
                for index, turn in enumerate(session, start=1)
            ]
    expectations = {key: value for key, value in case.expectations.items() if key in EXPECTATION_FIELDS}
    if "expected_response" not in expectations:
        for key in ("answer", "content"):
            if isinstance(case.expectations.get(key), str) and case.expectations[key].strip():
                expectations["expected_response"] = case.expectations[key]
                break
    return MlflowEvidence(
        inputs=case.inputs,
        output=case.output,
        expectations=expectations,
        trace=trace,
        session=session,
    )


def evidence_for_judge(evidence: MlflowEvidence, name: str) -> MlflowEvidence:
    """Project just the trace evidence the selected judge uses."""
    scope = MLFLOW_JUDGES[name].evidence
    trace = evidence.trace
    projected_trace = None
    if trace is not None and scope in ("retrieval", "tools"):
        projected_trace = _without_unrelated_data(trace, "RETRIEVER" if scope == "retrieval" else "TOOL")
    turn_outputs = "TOOL" if name == "mlflow_conversational_tool_call_efficiency" else None
    session = [_without_unrelated_data(turn, turn_outputs) for turn in evidence.session] if scope == "session" else []
    return evidence.model_copy(update={"trace": projected_trace, "session": session})


def _without_unrelated_data(trace: Trace, output_kind: str | None) -> Trace:
    return Trace(
        id=trace.id,
        project_id=trace.project_id,
        request_time=trace.request_time,
        latency_ms=trace.latency_ms,
        request=trace.request,
        response=trace.response,
        session_id=trace.session_id,
        spans=[
            span.model_copy(
                update={
                    "kind": span.kind.upper(),
                    "inputs": _tool_inputs(span.kind.upper(), span.inputs),
                    "outputs": span.outputs if span.kind.upper() == output_kind else None,
                    "attributes": {
                        key: value
                        for key, value in span.attributes.items()
                        if key in {"mlflow.chat.messages", "mlflow.chat.tools", "gen_ai.tool.name"}
                    },
                }
            )
            for span in trace.spans
        ],
    )


def _tool_inputs(kind: str, inputs: object) -> object:
    if kind == "TOOL":
        return inputs
    if kind in ("CHAT_MODEL", "LLM") and isinstance(inputs, dict) and "tools" in inputs:
        return {"tools": inputs["tools"]}
    return None
