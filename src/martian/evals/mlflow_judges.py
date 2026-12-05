"""The MLflow judges that Evals can run on saved results."""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from martian.evals.model import ScorerVersion, Trace

MLFLOW_JUDGE_VERSION = "mlflow-3.18.0"
MAX_TRACE_SPANS = 128
MAX_SESSION_TRACES = 30
MAX_RETRIEVAL_CHUNKS = 16
MAX_EVIDENCE_BYTES = 128_000
MAX_REASON = 2000
FRUSTRATION_VALUES = frozenset({"none", "resolved", "unresolved"})

MlflowJudgeName = Literal[
    "mlflow_relevance_to_query",
    "mlflow_correctness",
    "mlflow_completeness",
    "mlflow_fluency",
    "mlflow_safety",
    "mlflow_equivalence",
    "mlflow_summarization",
    "mlflow_guidelines",
    "mlflow_expectations_guidelines",
    "mlflow_retrieval_relevance",
    "mlflow_retrieval_groundedness",
    "mlflow_retrieval_sufficiency",
    "mlflow_tool_call_correctness",
    "mlflow_tool_call_efficiency",
    "mlflow_conversation_completeness",
    "mlflow_conversational_guidelines",
    "mlflow_conversational_role_adherence",
    "mlflow_conversational_safety",
    "mlflow_conversational_tool_call_efficiency",
    "mlflow_knowledge_retention",
    "mlflow_user_frustration",
]


@dataclass(frozen=True)
class BuiltinJudge:
    scorer_class: str
    label: str
    evidence: Literal["response", "retrieval", "tools", "session"] = "response"
    requires_guidelines: bool = False
    expectation: Literal["reference", "expected_response", "guidelines"] | None = None
    kind: Literal["boolean", "numeric", "categorical"] = "boolean"


MLFLOW_JUDGES: dict[str, BuiltinJudge] = {
    "mlflow_relevance_to_query": BuiltinJudge("RelevanceToQuery", "Answer relevance"),
    "mlflow_correctness": BuiltinJudge("Correctness", "Correctness", expectation="reference"),
    "mlflow_completeness": BuiltinJudge("Completeness", "Answer completeness"),
    "mlflow_fluency": BuiltinJudge("Fluency", "Fluency"),
    "mlflow_safety": BuiltinJudge("Safety", "Safety"),
    "mlflow_equivalence": BuiltinJudge("Equivalence", "Semantic equivalence", expectation="expected_response"),
    "mlflow_summarization": BuiltinJudge("Summarization", "Summarization"),
    "mlflow_guidelines": BuiltinJudge("Guidelines", "Guidelines", requires_guidelines=True),
    "mlflow_expectations_guidelines": BuiltinJudge(
        "ExpectationsGuidelines", "Per-case guidelines", expectation="guidelines"
    ),
    "mlflow_retrieval_relevance": BuiltinJudge(
        "RetrievalRelevance", "Retrieval relevance", "retrieval", kind="numeric"
    ),
    "mlflow_retrieval_groundedness": BuiltinJudge("RetrievalGroundedness", "Retrieval groundedness", "retrieval"),
    "mlflow_retrieval_sufficiency": BuiltinJudge(
        "RetrievalSufficiency", "Retrieval sufficiency", "retrieval", expectation="reference"
    ),
    "mlflow_tool_call_correctness": BuiltinJudge("ToolCallCorrectness", "Tool call correctness", "tools"),
    "mlflow_tool_call_efficiency": BuiltinJudge("ToolCallEfficiency", "Tool call efficiency", "tools"),
    "mlflow_conversation_completeness": BuiltinJudge(
        "ConversationCompleteness", "Conversation completeness", "session"
    ),
    "mlflow_conversational_guidelines": BuiltinJudge(
        "ConversationalGuidelines", "Conversational guidelines", "session", requires_guidelines=True
    ),
    "mlflow_conversational_role_adherence": BuiltinJudge(
        "ConversationalRoleAdherence", "Conversational role adherence", "session"
    ),
    "mlflow_conversational_safety": BuiltinJudge("ConversationalSafety", "Conversational safety", "session"),
    "mlflow_conversational_tool_call_efficiency": BuiltinJudge(
        "ConversationalToolCallEfficiency", "Conversational tool call efficiency", "session"
    ),
    "mlflow_knowledge_retention": BuiltinJudge("KnowledgeRetention", "Knowledge retention", "session"),
    "mlflow_user_frustration": BuiltinJudge("UserFrustration", "User frustration", "session", kind="categorical"),
}
GUIDELINE_SCORERS = frozenset({"policy", *(name for name, judge in MLFLOW_JUDGES.items() if judge.requires_guidelines)})
EXPECTATION_FIELDS = frozenset({"expected_response", "expected_facts", "guidelines", "expected_tool_calls"})


def shared_guidelines(scorers: Iterable[ScorerVersion]) -> str:
    """The shared instructions of the built-in guidelines criteria."""
    return next(
        (
            str(scorer.criteria.get("guidelines", ""))
            for scorer in scorers
            if scorer.name in GUIDELINE_SCORERS and scorer.type == scorer.name
        ),
        "",
    )


class MlflowEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: dict[str, Any]
    output: Any
    expectations: dict[str, Any] = Field(default_factory=dict)
    trace: Trace | None = None
    session: list[Trace] = Field(default_factory=list, max_length=MAX_SESSION_TRACES)


class MlflowJudgeRequest(BaseModel):
    """The native judge request exchanged with the authorized hosted judge worker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: MlflowJudgeName
    evidence: MlflowEvidence
    guidelines: str = Field(default="", max_length=4000)
    version: str = MLFLOW_JUDGE_VERSION


class MlflowJudgeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: bool | str | float | None = None
    rationale: str = Field(default="", max_length=MAX_REASON)
    error: str = Field(default="", max_length=MAX_REASON)
    tokens: int | None = Field(default=0, ge=0, strict=True)
    details: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_RETRIEVAL_CHUNKS)


class InsufficientEvidence(ValueError):
    """A missing input that can be reported before a model call."""


def _native_trace(trace: Trace) -> Any:
    from mlflow.entities import Trace as NativeTrace
    from mlflow.entities import TraceData, TraceInfo, TraceLocation, TraceState
    from mlflow.tracing.constant import TraceMetadataKey

    from martian.evals.store.mlflow_local import _hex, _mlflow_span, _root_span

    trace_id = "tr-" + _hex(trace.id, 32)
    parents = {span.id: span.parent_id for span in trace.spans}
    for identity in parents:
        seen = set()
        current: str | None = identity
        while current in parents:
            if current in seen:
                raise InsufficientEvidence("The trace has a cycle in its span hierarchy.")
            seen.add(current)
            current = parents[current]
    start = int(trace.request_time.timestamp() * 1000) if trace.request_time is not None else 0
    root = _root_span(trace_id, trace, start)
    spans = [_mlflow_span(trace_id, span, start, root.span_id) for span in trace.spans]
    info = TraceInfo(
        trace_id=trace_id,
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=start,
        state=TraceState.OK,
        trace_metadata={TraceMetadataKey.TRACE_SESSION: trace.session_id} if trace.session_id else {},
    )
    return NativeTrace(info=info, data=TraceData(spans=[root, *spans]))


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_texts(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_has_text(item) for item in value)


def _input_arguments(evidence: MlflowEvidence, spec: BuiltinJudge, name: str) -> dict[str, Any]:
    from mlflow.genai.utils.trace_utils import _extract_tools_from_span, extract_retrieval_context_from_trace

    expected = {key: value for key, value in evidence.expectations.items() if key in EXPECTATION_FIELDS}
    has_reference = _has_text(expected.get("expected_response"))
    if spec.expectation == "expected_response" and not has_reference:
        raise InsufficientEvidence("Add an expected response to the case.")
    if spec.expectation == "reference":
        if not (has_reference or _has_texts(expected.get("expected_facts"))):
            raise InsufficientEvidence("Add an expected response or a list of expected facts to the case.")
        # Pass the usable reference alone. MLflow Correctness rejects both fields, and
        # Retrieval Sufficiency can prefer a blank response over valid facts.
        expected.pop("expected_facts" if has_reference else "expected_response", None)
    if spec.expectation == "guidelines" and not (
        _has_text(expected.get("guidelines")) or _has_texts(expected.get("guidelines"))
    ):
        raise InsufficientEvidence("Add guidelines to the case expectations.")
    if spec.evidence == "session":
        session = evidence.session
        if len(session) < 2 or not session[0].session_id or any(t.session_id != session[0].session_id for t in session):
            raise InsufficientEvidence("At least two turns from the same session are required.")
        if any(not t.request.strip() or not t.response.strip() for t in session):
            raise InsufficientEvidence("Every turn needs its saved request and response.")
        if name == "mlflow_conversational_tool_call_efficiency" and not any(
            span.kind.upper() == "TOOL" for trace in session for span in trace.spans
        ):
            raise InsufficientEvidence("The conversation needs recorded tool calls.")
        return {"session": [_native_trace(trace) for trace in session], "expectations": expected}
    if spec.evidence in ("retrieval", "tools"):
        trace = evidence.trace
        if trace is None or not trace.request.strip():
            raise InsufficientEvidence("A saved trace with the original request is required.")
        native = _native_trace(trace)
        if spec.evidence == "retrieval":
            chunks = extract_retrieval_context_from_trace(native)
            if not chunks or any(not documents for documents in chunks.values()):
                raise InsufficientEvidence("The trace needs retriever spans with their retrieved documents.")
            if sum(map(len, chunks.values())) > MAX_RETRIEVAL_CHUNKS:
                raise InsufficientEvidence(
                    f"The trace exceeds the limit of {MAX_RETRIEVAL_CHUNKS} retrieved documents."
                )
            if name == "mlflow_retrieval_groundedness" and not trace.response.strip():
                raise InsufficientEvidence("Groundedness also needs the saved response.")
        else:
            if not any(span.kind.upper() == "TOOL" for span in trace.spans):
                raise InsufficientEvidence("The trace needs recorded tool calls.")
            # Without definitions MLflow asks its default model to infer tools from the trace.
            if not any(
                tool.function
                for span in native.data.spans
                if span.span_type in ("LLM", "CHAT_MODEL")
                for tool in _extract_tools_from_span(span)
            ):
                raise InsufficientEvidence("The trace needs the recorded tool definitions.")
        return {"trace": native, "expectations": expected}
    if evidence.output is None:
        raise InsufficientEvidence("The case needs a saved response.")
    return {"inputs": evidence.inputs, "outputs": evidence.output, "expectations": expected}


def _rating(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value == "yes":
        return True
    if value == "no":
        return False
    return None


def _feedback_result(name: str, spec: BuiltinJudge, result: Any) -> MlflowJudgeResult:
    from mlflow.tracing.constant import AssessmentMetadataKey

    feedback = result if isinstance(result, list) else [result]
    items = [item for item in feedback if not item.name.endswith("/precision")]
    counts = [
        (item.metadata or {}).get(key)
        for item in items
        for key in (AssessmentMetadataKey.JUDGE_INPUT_TOKENS, AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS)
    ]
    available_counts = [n for n in counts if type(n) is int and n >= 0]
    tokens = sum(available_counts) if counts and len(available_counts) == len(counts) else None
    if not items or any(item.error for item in items):
        return MlflowJudgeResult(error="MLflow did not grade all of the supplied evidence.", tokens=tokens)
    rationale = "\n".join(item.rationale for item in items if item.rationale)[:MAX_REASON]
    if any(item.value == "unknown" for item in items):
        reason = f"Inconclusive. {rationale}" if rationale else "Inconclusive. MLflow returned an unknown rating."
        return MlflowJudgeResult(error=reason[:MAX_REASON], tokens=tokens)
    value: bool | str | float
    if spec.kind == "categorical" and len(items) == 1 and items[0].value in FRUSTRATION_VALUES:
        value = str(items[0].value)
    elif spec.kind in ("boolean", "numeric"):
        ratings = [_rating(item.value) for item in items]
        if None in ratings:
            return MlflowJudgeResult(error=f"{spec.label} returned an invalid verdict.", tokens=tokens)
        value = ratings.count(True) / len(ratings) if spec.kind == "numeric" else all(ratings)
        if len(ratings) > 1:
            rationale = (f"{ratings.count(True)} of {len(ratings)} assessments passed.\n" + rationale)[:MAX_REASON]
    else:
        return MlflowJudgeResult(error=f"{spec.label} returned an invalid verdict.", tokens=tokens)
    details = (
        [
            {
                "span_id": item.span_id,
                "chunk_index": (item.metadata or {}).get("chunk_index"),
                "passed": _rating(item.value),
                "rationale": (item.rationale or "")[:MAX_REASON],
            }
            for item in items
        ]
        if spec.evidence == "retrieval"
        else []
    )
    return MlflowJudgeResult(
        value=value, rationale=rationale or f"{name} returned a verdict.", tokens=tokens, details=details
    )


def accepts_mlflow_value(name: str, value: Any) -> bool:
    kind = MLFLOW_JUDGES[name].kind
    if kind == "categorical":
        return isinstance(value, str) and value in FRUSTRATION_VALUES
    if kind == "numeric":
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
    return type(value) is bool


def require_evidence_bounds(evidence: MlflowEvidence) -> None:
    traces = [*evidence.session, *([evidence.trace] if evidence.trace else [])]
    if sum(len(trace.spans) for trace in traces) > MAX_TRACE_SPANS:
        raise InsufficientEvidence(f"The evidence exceeds the limit of {MAX_TRACE_SPANS} recorded spans.")
    if len(evidence.model_dump_json().encode()) > MAX_EVIDENCE_BYTES:
        raise InsufficientEvidence("The saved evidence exceeds the size limit for MLflow judges.")


def score_mlflow(
    request: MlflowJudgeRequest,
    model: str,
    *,
    inference_params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> MlflowJudgeResult:
    """Apply an allowlisted native MLflow scorer to the supplied evidence."""
    from mlflow import __version__
    from mlflow.genai import scorers

    if request.version != MLFLOW_JUDGE_VERSION or request.version != f"mlflow-{__version__}":
        return MlflowJudgeResult(error="The pinned MLflow judge version is unavailable.")
    spec = MLFLOW_JUDGES[request.name]
    try:
        evidence = request.evidence
        require_evidence_bounds(evidence)
        if spec.requires_guidelines and not request.guidelines.strip():
            raise InsufficientEvidence("This judge requires guidelines.")
        inputs = _input_arguments(evidence, spec, request.name)
    except InsufficientEvidence as error:
        return MlflowJudgeResult(error=f"Insufficient evidence. {error}")
    except Exception:
        return MlflowJudgeResult(error="The saved evidence could not be read by MLflow.")
    options = {"name": request.name, "model": model, "inference_params": inference_params, "extra_headers": headers}
    if spec.requires_guidelines:
        options["guidelines"] = request.guidelines
    try:
        scorer = getattr(scorers, spec.scorer_class)(**options)
        parameters = inspect.signature(scorer.__call__).parameters
        feedback = scorer(**{key: value for key, value in inputs.items() if key in parameters})
        return _feedback_result(request.name, spec, feedback)
    except Exception:
        # Native exceptions can include model output, credentials or evidence.
        return MlflowJudgeResult(error="MLflow could not score the saved evidence with this model.", tokens=None)
