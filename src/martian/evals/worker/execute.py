"""The work itself: running a queued run against its target, and scoring a finished run.

A port of ``app/evals_execution.py`` and ``_execute_scores`` in ``app/evals_workbench.py``
(MartianSecurity/MartianBackend) onto the store and the record store:

- A run reads the active cases of its published dataset (the default project's dataset version it
  was admitted with) up to its case limit, calls the target once per case with no retry, giving it
  the case's id and inputs and nothing else (:func:`~martian.evals.worker.targets.sent_case`), and
  grades each output by exact match. Each case that called the target gets a trace in the store,
  with its exact-match score; a case with no usable prompt or expected text is skipped (a case with
  no expected text runs when a required installed check grades it), and so is a
  conversation case (``Case.turns``, or a ``Case.simulated_user`` whose turns a simulator writes),
  which ``martian evals run`` runs turn by turn. A failed
  call is the case's error: an HTTP target's in its own words (``TargetCallError``), which name
  the setting to check, anything else with its type.
- A target that reports the model that answered (a :class:`~martian.evals.worker.TargetReply`)
  has it recorded as the case's trace's ``model`` and its target span's ``gen_ai.response.model``,
  and counted in the run's ``provenance["model"]``: ``name``, the model of the latest case that
  reported one, and ``cases``, how many cases each model answered.
- Before a run calls its target, on its first start and on every resume, the worker pins the
  target as it has it now; a pin that is not the run's (``provenance["target"]``) fails the run,
  naming the target, so one run never mixes two systems.
- Around each case that calls the target, the hooks the worker's setup installs run: each setup
  before the call, each teardown after the case is graded, also when the case failed, timed out
  or was cancelled. A run's installed checks (its scorers of type ``installed``) grade each
  answered case with the case's state from its hooks, before the teardown, beside its exact-match
  score (:mod:`martian.evals.worker.hooks`, :data:`InstalledChecks`). A hook's failure is the
  case's error. A case the run skips, a conversation case included, runs no hook and no check.
- An installed check marked ``required: true`` in its options decides the case's status
  (:func:`_decided`): ``passed`` only when the answer matched, if the case has an expected answer,
  and every required check returned true; ``failed`` when one returned false, with its reason as
  the case's ``error``; ``error`` when one gave no verdict. A case with no expected answer is
  graded by its required checks alone. A check that is not required, and a scoring job's check of
  any kind, only adds a score: a job never changes a stored case's status.
- A scoring job scores every case result of a completed run (at most 1,000) with each of its
  scorers: the built-in code scorers here, a custom Python scorer (kind ``code``) by the function
  the worker's setup installs under its name (:data:`InstalledScorers`), an installed check by the
  check the setup installs under its name, with no state, and judge scorers through the worker's
  judge, one request per model the job's judges are pinned to. Each judge score records the model
  and version that produced it, and the judge version's calibration that applied
  (``martian.evals.calibration``): its newest when the job starts, if it checks the version as the
  job runs it. Its scores sit beside the run's own, and each scored value is also kept on the
  case's trace.
- A judge graded by a panel is in the request of each of its members' models, so each member
  grades it on its own, and its score is decided by the strict majority of the members that gave
  a verdict (``martian.evals.panel``): every member's vote is in the score's metadata, and no
  majority is the score's error.
- Before each case the record is read again. A cancel request stops the work there; a record that
  is no longer running (someone else failed or finished it) ends it without another write.
- Each piece of work runs under limits (``RunLimits``): the run's own, ``provenance["limits"]``,
  which a scoring job takes from its run, else the worker's. Each start of the work has them
  afresh. Before each case, work that has run for ``max_seconds``, or whose judges have used
  ``max_judge_tokens``, stops: it is ``stopped``, with the limit in its ``error`` and a run's in
  ``provenance["stopped"]`` too, and keeps the cases it finished. A run's remaining cases get no
  result, so a resumed run calls them; the case in flight finishes within its target's own limit.
- Each finished case is checkpointed before the next one starts: a run's case result and its score
  in one transaction (``put_results`` with ``scores``), and a scoring job's scores of one case in
  one transaction. Work that runs again skips the cases already finished, so their target or
  judge is not called again, and counts them as they were recorded.
- Every move from one state to the next names the state it expects, so two workers never both take
  the same work. Work that fails part way is marked ``failed`` with the reason, never left running.
  Work whose worker stopped part way is queued again by the queue's next worker, which resumes it
  after its finished cases (:func:`take_over`), or failed when there is no queue to take it again
  (:func:`fail_unfinished`).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

from martian.config import ConfigError
from martian.evals import _custom
from martian.evals.calibration import CALIBRATION_KEY, applied_calibration, latest_calibrations
from martian.evals.limits import Budget
from martian.evals.manifests import checked_cases
from martian.evals.mlflow_judges import MlflowJudgeName, MlflowJudgeRequest
from martian.evals.model import (
    Case,
    CaseResult,
    CaseStatus,
    Counts,
    PanelMember,
    Run,
    RunLimits,
    RunState,
    Score,
    ScorerVersion,
    ScoringJob,
    Span,
    StoreRef,
    Trace,
    Value,
)
from martian.evals.panel import REASON_LENGTH as PANEL_ERROR_LENGTH
from martian.evals.panel import Vote, decide, panel_source
from martian.evals.records import RecordStore
from martian.evals.runner import TargetCallError
from martian.evals.server.projection import DEFAULT_PROJECT, expected_text, job_config, prompt_text, text_of
from martian.evals.store import EvalStore, StoreError
from martian.evals.trace_audio import record_trace_with_audio

# The package defines these before it imports this module.
from martian.evals.worker import Judge, JudgeError, JudgeRequest, JudgeResult, TargetCall, TargetReply, Work, Worker
from martian.evals.worker.checks import check_score, prepare
from martian.evals.worker.checks import is_check as is_deterministic_check
from martian.evals.worker.hooks import (
    CaseContext,
    CaseHooks,
    CaseState,
    hooked_case,
    is_installed,
    is_required,
    set_up,
    tear_down,
    with_target_inputs,
)
from martian.evals.worker.mlflow_evidence import case_evidence, evidence_for_judge
from martian.evals.worker.scorers import code_score, exact_match, is_mlflow_judge, scorer_source
from martian.evals.worker.targets import FunctionProcessCall, changed_target, reported_model, sent_case

if TYPE_CHECKING:
    from martian.evals.server.principal import Principal

log = logging.getLogger("martian.evals.worker")

MAX_SCORED_RESULTS = 1000
EXACT_MATCH_SCORER = "exact_match"
STOPPED = "Stopped before this target request"
UNUSABLE = "item is missing a usable prompt or expected output"
CONVERSATION = "item is a conversation, which martian evals run runs turn by turn; the worker sends one prompt per item"
NO_OUTPUT = "No successful saved target output"
NO_JUDGE = "Judge unavailable; no automatic model retry"
JUDGE_MODEL_KEY = "martian.judge.model"
JUDGE_MODEL_VERSION_KEY = "martian.judge.model_version"
JUDGE_ENDPOINT_KEY = "martian.judge.endpoint"
JUDGE_VERSION_KEY = "martian.judge.version"
JUDGE_ERROR_LENGTH = 500
INTERRUPTED = "Interrupted: the process working on this run stopped before it finished"
NOT_ACCEPTED = "The worker did not accept this work, so nothing ran"
LIMITS_KEY = "limits"
"""``Run.provenance`` key of the limits a run, and its scoring jobs, run under."""
STOPPED_KEY = "stopped"
"""``Run.provenance`` key of the limit a stopped run reached (``RunLimits.stop``)."""
MODEL_KEY = "model"
"""``Run.provenance`` key of the model its target reported: ``name``, the model the latest case
that reported one named, and ``cases``, how many cases each model answered."""
MODELS_KEPT = 20
"""The most distinct models a run counts; a case that reports another is not counted."""
MODEL_ATTRIBUTE = "gen_ai.response.model"
"""The span attribute a case's target span records the reported model in, OpenTelemetry's name."""

InstalledScorers = Mapping[str, Callable[..., Any]]
"""The custom Python scorers a worker runs, by name: functions its setup imports in the work's own
process. A scoring job's ``code`` scorer runs the one installed under its name; a record never
names code or a file to import."""
NOT_INSTALLED = "This worker has no custom scorer named {name}"

InstalledChecks = Mapping[str, Callable[..., Any]]
"""The checks a worker grades with, by name: functions its setup installs in the work's own
process, which a run's or a scoring job's scorer of type ``installed`` names. Each reads, by name,
the case's ``inputs``, the ``outputs``, the case's ``expectations``, the case's ``state`` from its
hooks (``None`` in a scoring job) and the check's ``options`` (:mod:`martian.evals.worker.hooks`)."""
CHECK_NOT_INSTALLED = "This worker has no installed check named {name}"
NOT_TRUE_OR_FALSE = "it returned a number, not true or false"
REASON_LENGTH = 1800


def _now() -> datetime:
    return datetime.now(UTC)


def run_limits(run: Run, default: RunLimits | None = None) -> RunLimits:
    """The limits ``run`` and its scoring jobs run under: its own, ``provenance["limits"]``, else
    ``default``, the worker's."""
    own = run.provenance.get(LIMITS_KEY)
    if isinstance(own, dict):
        return RunLimits.model_validate(own)
    return default or RunLimits()


def _detail(error: Exception, fallback: str) -> str:
    """What a failed record says: a store's refusal as the store gave it, which names the operation
    and never a value written, anything else generic."""
    return error.detail if isinstance(error, StoreError) else fallback


def trace_id() -> str:
    """A trace id in MLflow's form, which the contract's trace routes take."""
    return "tr-" + uuid.uuid4().hex


def run_model(run: Run) -> str | None:
    """The model ``run``'s target last reported, or None when it reported none."""
    found = run.provenance.get(MODEL_KEY)
    return reported_model(found.get("name")) if isinstance(found, dict) else None


def with_model(provenance: dict[str, Any], model: str) -> dict[str, Any]:
    """``provenance`` with one more case answered by ``model``."""
    found = provenance.get(MODEL_KEY)
    cases = dict(found.get("cases", {})) if isinstance(found, dict) else {}
    if model in cases or len(cases) < MODELS_KEPT:
        cases[model] = int(cases.get(model, 0)) + 1
    return {**provenance, MODEL_KEY: {"name": model, "cases": cases}}


def is_active(case: Case) -> bool:
    return str(case.tags.get("martian.status", "ACTIVE")).upper() == "ACTIVE"


# --- runs -----------------------------------------------------------------------------------


async def execute_run(
    store: EvalStore,
    records: RecordStore,
    work: Work,
    *,
    call_for: Callable[[Run], TargetCall | None],
    pin_for: Callable[[Run], Awaitable[dict[str, Any]]],
    timeout_seconds: float,
    limits: RunLimits | None = None,
    hooks: Sequence[CaseHooks] = (),
    checks: InstalledChecks | None = None,
) -> None:
    """Run a queued run. ``call_for`` gives the call for the run's target, or ``None`` when the
    worker cannot call it, which fails the run. ``pin_for`` pins the run's target as the worker has
    it now, as ``Worker.check_target`` does; a pin that is not the run's fails the run before any
    call (:func:`~martian.evals.worker.targets.changed_target`). ``timeout_seconds`` bounds each
    target call, and ``limits`` are the worker's, for a run that has none of its own. ``hooks``
    run around each case that calls the target, and ``checks`` are the checks the run's
    ``installed`` scorers name (:mod:`martian.evals.worker.hooks`)."""
    principal = work.principal
    run = await records.get_run(principal, work.project_id, work.run_id)
    if run is None or run.state != "queued":
        return
    if run.cancel_requested_at is not None:
        moved = await _move_run(records, principal, run, {"state": "cancelled", "finished_at": _now()}, "queued")
        if moved is not None and run.store.run_id is not None:  # started by a worker that stopped (take_over)
            await store.finish_run(principal, run.project_id, run.id, state="cancelled", counts=run.counts)
        return
    try:
        # A run taken again after its worker stopped keeps the time it first started.
        started = run.started_at or _now()
        run = await records.update_run(
            principal, run.model_copy(update={"state": "running", "started_at": started}), expected_state="queued"
        )
    except StoreError:
        return  # another worker took it, or it was cancelled meanwhile
    call: TargetCall | None = None
    try:
        call = call_for(run)
        grading = _Grading(tuple(hooks), checks or {})
        await _run_cases(store, records, principal, run, call, pin_for, timeout_seconds, limits, grading)
    except Exception as error:  # noqa: BLE001 - a run never stays running after its worker fails
        log.exception("Eval run %s failed", run.id)
        await _fail_run(records, principal, run, _detail(error, "runner crashed"))
    finally:
        if isinstance(call, FunctionProcessCall):  # its process ends with the run
            await asyncio.to_thread(call.close)


async def _move_run(
    records: RecordStore, principal: Principal, run: Run, changes: dict[str, Any], expected: RunState
) -> Run | None:
    try:
        return await records.update_run(principal, run.model_copy(update=changes), expected_state=expected)
    except StoreError as error:
        if error.kind != "conflict":
            raise
        return None


async def _advance_run(
    records: RecordStore, principal: Principal, run: Run, changes: dict[str, Any], *, model: str | None = None
) -> Run | None:
    """Apply ``changes`` to the run as it is stored now, while it is still running, and count
    ``model``, the one the case just finished reported, in its provenance. The run is read again
    first: a cancel request made while a case ran must not be written over."""
    current = await records.get_run(principal, run.project_id, run.id)
    if current is None or current.state != "running":
        return None
    if model is not None:
        changes = {**changes, "provenance": with_model(current.provenance, model)}
    return await _move_run(records, principal, current, changes, "running")


async def _fail_run(records: RecordStore, principal: Principal, run: Run, detail: str) -> None:
    current = await records.get_run(principal, run.project_id, run.id)
    if current is not None and current.state == "running":
        await _move_run(
            records, principal, current, {"state": "failed", "error": detail, "finished_at": _now()}, "running"
        )


async def _run_cases(
    store: EvalStore,
    records: RecordStore,
    principal: Principal,
    run: Run,
    call: TargetCall | None,
    pin_for: Callable[[Run], Awaitable[dict[str, Any]]],
    timeout_seconds: float,
    default_limits: RunLimits | None,
    grading: _Grading,
) -> None:
    if call is None:
        await _fail_run(records, principal, run, "The worker cannot call this run's target")
        return
    # Every start, a resume included, calls only the target the run was admitted with.
    if (changed := changed_target(run, await pin_for(run))) is not None:
        await _fail_run(records, principal, run, changed)
        return
    try:
        # The installed checks that decide a case; a malformed option fails the run, never leaves a check advisory.
        grading = replace(grading, required=frozenset(scorer.name for scorer in run.scorers if is_required(scorer)))
    except ValueError as error:
        await _fail_run(records, principal, run, str(error))
        return
    if isinstance(call, FunctionProcessCall):  # its process, started before the first case's time runs
        try:
            await call.ready()
        except ConfigError as error:
            await _fail_run(records, principal, run, str(error))
            return
    limits = run_limits(run, default_limits)
    budget = Budget(limits)
    dataset_id = run.store.dataset_id
    dataset = await store.get_dataset(principal, DEFAULT_PROJECT, dataset_id) if dataset_id else None
    if dataset is None or (run.dataset_digest is not None and dataset.digest != run.dataset_digest):
        await _fail_run(records, principal, run, "Dataset identity changed; submit a new eval run")
        return
    # Every case, checked against the version's manifest when Martian published it.
    try:
        everything = await checked_cases(store, records, principal, DEFAULT_PROJECT, dataset)
    except StoreError as error:
        await _fail_run(records, principal, run, error.detail)
        return
    active = [case for case in everything if is_active(case)]
    limit = run.max_cases
    cases, truncated = (active[:limit], True) if limit is not None and len(active) > limit else (active, False)
    # The cases a worker that stopped part way already finished: their results are kept, their
    # target is not called again, and they count as they are.
    finished = await finished_cases(records, principal, run, cases)
    counts = Counts(cases=len(cases))
    for result in finished.values():
        counts = _counted(counts, result.status)
    native = await store.start_run(principal, run.model_copy(update={"counts": counts, "truncated": truncated}))
    stored = StoreRef(
        experiment_id=native.store.experiment_id, run_id=native.store.run_id, dataset_id=run.store.dataset_id
    )
    changes: dict[str, Any] = {"counts": counts, "truncated": truncated, "store": stored}
    if LIMITS_KEY not in run.provenance and limits != RunLimits():  # the worker's: kept with the run
        changes["provenance"] = {**run.provenance, LIMITS_KEY: limits.model_dump(mode="json")}
    moved = await _move_run(records, principal, run, changes, "running")
    if moved is None:
        return
    run = moved
    for position, case in enumerate(cases):
        if case.id in finished:
            continue
        current = await records.get_run(principal, run.project_id, run.id)
        if current is None or current.state != "running":
            return
        if current.cancel_requested_at is not None:
            stopped = [
                _skipped(run, offset, pending, STOPPED)
                for offset, pending in enumerate(cases[position:], position)
                if pending.id not in finished
            ]
            await records.put_results(principal, run.project_id, stopped)
            counts = counts.model_copy(update={"skipped": counts.skipped + len(stopped)})
            break
        if (reached := budget.reached()) is not None:
            # The cases not run keep no result, so a resumed run calls them.
            await store.finish_run(principal, run.project_id, run.id, state="stopped", counts=counts)
            stop = {
                "state": "stopped",
                "counts": counts,
                "error": reached["message"],
                "provenance": {**current.provenance, STOPPED_KEY: reached},
                "finished_at": _now(),
            }
            await _move_run(records, principal, current, stop, "running")
            return
        result, scores, model = await _run_case(store, principal, run, position, case, call, timeout_seconds, grading)
        # The case's checkpoint: its result and its scores in one transaction, before the next case.
        await records.put_results(principal, run.project_id, [result], scores=scores)
        counts = _counted(counts, result.status)
        if await _advance_run(records, principal, run, {"counts": counts}, model=model) is None:
            return
    current = await records.get_run(principal, run.project_id, run.id)
    if current is None or current.state != "running":
        return
    state: RunState = "cancelled" if current.cancel_requested_at is not None else "completed"
    await store.finish_run(principal, run.project_id, run.id, state=state, counts=counts)
    await _move_run(records, principal, current, {"state": state, "counts": counts, "finished_at": _now()}, "running")


async def finished_cases(
    records: RecordStore, principal: Principal, run: Run, cases: list[Case]
) -> dict[str, CaseResult]:
    """The results already recorded for ``run``'s ``cases``, by case id: the cases a worker that
    stopped part way finished, each recorded with its scores as it completed. A new run has none.
    The run reads the dataset version it was admitted with, so its cases are the ones those
    results are of."""
    ids = {case.id for case in cases}
    return {result.case_id: result for result in await all_results(records, principal, run) if result.case_id in ids}


def _counted(counts: Counts, status: str) -> Counts:
    field = {"passed": "passed", "failed": "failed", "skipped": "skipped"}.get(status, "errors")
    return counts.model_copy(update={field: getattr(counts, field) + 1})


def _skipped(run: Run, position: int, case: Case, reason: str) -> CaseResult:
    return CaseResult(
        run_id=run.id,
        case_id=case.id,
        position=position,
        status="skipped",
        inputs=case.inputs,
        expectations=case.expectations,
        error=reason,
        finished_at=_now(),
    )


@dataclass(frozen=True)
class _Grading:
    """What the worker's setup installed around each case of a run: its hooks, and the checks the
    run's ``installed`` scorers name, and the names of those that are required: the ones that
    decide a case's status."""

    hooks: tuple[CaseHooks, ...] = ()
    checks: InstalledChecks = field(default_factory=dict)
    required: frozenset[str] = frozenset()


async def _called(call: TargetCall, sent: Case, timeout_seconds: float) -> tuple[Any, str | None, str, float]:
    """The target's output for one case, the model it reported (a :class:`TargetReply`), if any, the
    case's error (empty when it answered), and how long the call took, in milliseconds."""
    clock = perf_counter()
    output: Any = None
    model: str | None = None
    error = ""
    try:
        output = await asyncio.wait_for(call(sent), timeout=timeout_seconds)
        if isinstance(output, TargetReply):
            output, model = output.output, reported_model(output.model)
    except TimeoutError:
        error = "item timed out"
    except TargetCallError as failure:  # the target's own words, which name the setting to check
        error = str(failure)[:1800]
    except Exception as failure:  # noqa: BLE001 - any target failure is the case's error
        error = f"{type(failure).__name__}: {failure}"[:1800]
    return output, model, error, round((perf_counter() - clock) * 1000, 3)


async def _run_case(
    store: EvalStore,
    principal: Principal,
    run: Run,
    position: int,
    case: Case,
    call: TargetCall,
    timeout_seconds: float,
    grading: _Grading,
) -> tuple[CaseResult, list[Score], str | None]:
    """Call the target with one case, between its hooks' setup and teardown, and record its trace,
    with the model the target reported, if any. Returns the case's result, its scores (exact match
    and the run's installed checks) and that model. A conversation case is skipped before any hook:
    the worker runs no conversation, so neither its hooks nor its installed checks see one. A case
    with no expected answer is skipped too, unless a required installed check grades it."""
    if case.turns or case.simulated_user is not None:
        return _skipped(run, position, case, CONVERSATION), [], None
    prompt, expected = prompt_text(case.inputs), expected_text(case.expectations)
    if not prompt or not (expected or grading.required):
        return _skipped(run, position, case, UNUSABLE), [], None
    tid = trace_id()
    state = CaseState()
    context = CaseContext(principal=principal, run=run, case=hooked_case(case), position=position, state=state)
    prepared: list[CaseHooks] = []
    started: datetime | None = None  # when the target was called, if it was
    output: Any = None
    model: str | None = None
    latency = 0.0
    error = teardown = ""
    checked: list[Score] = []
    try:
        error = await set_up(grading.hooks, context, prepared)
        if not error:
            try:
                sent = with_target_inputs(sent_case(case), state)
            except ValueError as taken:
                error = str(taken)
            else:
                started = _now()
                output, model, error, latency = await _called(call, sent, timeout_seconds)
        if started is not None and not error:  # graded while the case's state lives
            installed = [scorer for scorer in run.scorers if is_installed(scorer)]
            checked = await _installed_scores(grading.checks, installed, run, case, tid, output, state)
    finally:  # also when the work is cancelled during the case
        teardown = await tear_down(prepared, context, error)
    failure = "; ".join(part for part in (error, teardown) if part)
    if started is None:  # the target was not called: no trace, and nothing to grade
        unanswered = CaseResult(
            run_id=run.id,
            case_id=case.id,
            position=position,
            status="error",
            inputs=case.inputs,
            expectations=case.expectations,
            error=failure,
            finished_at=_now(),
        )
        return unanswered, [], None
    text = text_of(output)
    matched = exact_match(text, expected) if expected else None  # a case with no expected answer has no match
    status, reason = _decided(failure, matched, checked, grading.required)
    scores = []
    if not error and matched is not None:
        scores.append(
            Score(
                run_id=run.id,
                case_id=case.id,
                trace_id=tid,
                scorer=EXACT_MATCH_SCORER,
                scorer_version="v1",
                source="code",
                source_id="martian.exact_match:v1",
                value=matched,
                passed=matched,
                rationale=code_score(EXACT_MATCH_SCORER, text, expected)[1],
                created_at=_now(),
            )
        )
    start_ms = started.timestamp() * 1000
    trace = await record_trace_with_audio(
        store,
        principal,
        Trace(
            id=tid,
            project_id=run.project_id,
            name=f"{run.code} {case.id}",
            state="error" if status == "error" else "ok",
            request_time=started,
            latency_ms=latency,
            request=prompt,
            response=text,
            run_id=run.id,
            model=model,
            scores=scores,
            spans=[
                Span(
                    id=uuid.uuid4().hex[:16],
                    name="target",
                    kind="AGENT",
                    status="error" if error else "ok",
                    start_ms=start_ms,
                    end_ms=start_ms + latency,
                    inputs=case.inputs,
                    outputs=output,
                    attributes={"martian.case_id": case.id, **({MODEL_ATTRIBUTE: model} if model else {})},
                )
            ],
        ),
    )
    logged = trace.scores[0] if trace.scores else None
    result = CaseResult(
        run_id=run.id,
        case_id=case.id,
        position=position,
        status=status,
        inputs=case.inputs,
        expectations=case.expectations,
        output=output,
        error=reason,
        latency_ms=latency,
        finished_at=_now(),
        store=StoreRef(
            experiment_id=run.store.experiment_id,
            run_id=run.store.run_id,
            trace_id=tid,
            assessment_id=logged.store.assessment_id if logged else None,
        ),
    )
    if logged:
        scores = [scores[0].model_copy(update={"store": logged.store})]
    for score in checked:  # each installed check's value is kept on the case's trace too
        if score.value is not None:
            logged_check = await store.log_score(principal, run.project_id, tid, score)
            score = score.model_copy(update={"store": logged_check.store})
        scores.append(score)
    return result, scores, model


def _decided(
    failure: str, matched: bool | None, checked: Sequence[Score], required: frozenset[str]
) -> tuple[CaseStatus, str]:
    """A case's status and its reason (``CaseResult.error``), once its target has been called.

    ``error`` when the call, a hook or a required check failed: the failure itself, and each
    required check that gave no verdict. Otherwise ``passed`` only when the answer matched, if the
    case has an expected answer (``matched`` is None when it has none), and every required check
    returned true; else ``failed``, with the reason of each required check that returned false. A
    check that is not in ``required`` only adds its score. With no required check this is the
    exact match's verdict and no reason, as the status was before checks could be required."""
    if failure:
        return "error", failure
    problems: list[str] = []
    no_verdict = False
    for score in checked:
        if score.scorer not in required:
            continue
        if score.error or not isinstance(score.value, bool):
            no_verdict = True
            problems.append(_required_reason(score.scorer, "gave no verdict", score.error or NOT_TRUE_OR_FALSE))
        elif not score.value:
            problems.append(_required_reason(score.scorer, "failed", score.rationale))
    reason = "; ".join(problems)[:REASON_LENGTH]
    if no_verdict:
        return "error", reason
    return ("failed" if problems or matched is False else "passed"), reason


def _required_reason(name: str, what: str, reason: str) -> str:
    return f"Required check {name} {what}: {reason}" if reason else f"Required check {name} {what}"


async def _installed_scores(
    checks: InstalledChecks,
    scorers: list[ScorerVersion],
    run: Run,
    case: Case,
    tid: str,
    output: Any,
    state: CaseState,
) -> list[Score]:
    """The scores of a run's installed checks for one answered case, given the case's state."""
    found = []
    for scorer in scorers:
        given = _given(scorer, case.inputs, output, case.expectations, state)
        value, rationale, error = await _installed_score(checks, scorer, given)
        found.append(
            Score(
                run_id=run.id,
                case_id=case.id,
                trace_id=tid,
                scorer=scorer.name,
                scorer_version=scorer.version,
                source="code",
                source_id=scorer_source(scorer),
                value=value,
                passed=value if isinstance(value, bool) else None,
                rationale=rationale,
                error=error,
                created_at=_now(),
            )
        )
    return found


def _given(
    scorer: ScorerVersion, inputs: Mapping[str, Any], output: Any, expectations: Mapping[str, Any], state: Any
) -> dict[str, Any]:
    """Everything an installed check may read (``_custom.CHECK_ARGUMENTS``). Its ``options`` are the
    scorer's, but for ``required``, which is the core's own and which the check is not given."""
    return {
        "inputs": dict(inputs),
        "outputs": output,
        "expectations": dict(expectations),
        "state": state,
        "options": _custom.without_required(scorer.parameters.get("options")),
    }


async def _installed_score(
    checks: InstalledChecks, scorer: ScorerVersion, given: Mapping[str, Any]
) -> tuple[Value, str, str]:
    """An installed check's value, reason and error, run on a thread as a custom scorer is; what it
    raises or returns that it may not is the score's error."""
    function = checks.get(scorer.name)
    if function is None:
        return None, "", CHECK_NOT_INSTALLED.format(name=scorer.name)
    reads = _custom.arguments(function, _custom.CHECK_ARGUMENTS)
    try:
        value, reason = await asyncio.to_thread(_custom.call, function, {name: given[name] for name in reads})
    except _custom.ScorerError as failure:
        return None, "", str(failure)
    return value, reason, ""


# --- scoring jobs ---------------------------------------------------------------------------


async def execute_scoring(
    store: EvalStore,
    records: RecordStore,
    work: Work,
    *,
    judge: Judge | None,
    scorers: InstalledScorers | None = None,
    limits: RunLimits | None = None,
    checks: InstalledChecks | None = None,
) -> None:
    """Score a finished run with a queued scoring job. Without a judge, judge scores are errors;
    a custom scorer the worker has not installed (``scorers``) is an error on each of its scores,
    and so is a check it has not installed (``checks``), which a scoring job runs with no state.
    The job runs under its run's limits, else ``limits``, the worker's."""
    principal, project = work.principal, work.project_id
    job = await _job(records, principal, project, work.run_id, work.job_id or "")
    if job is None or job.state != "queued":
        return
    if job.cancel_requested_at is not None:
        await _move_job(records, principal, project, job, {"state": "cancelled", "finished_at": _now()}, "queued")
        return
    try:
        job = await records.update_scoring_job(
            principal, project, job.model_copy(update={"state": "running"}), expected_state="queued"
        )
    except StoreError:
        return
    try:
        await _score_results(store, records, principal, project, job, judge, scorers or {}, checks or {}, limits)
    except Exception:  # noqa: BLE001 - a job never stays running after its worker fails
        log.exception("Scoring job %s failed", job.id)
        current = await _job(records, principal, project, job.run_id, job.id)
        if current is not None and current.state == "running":
            await _move_job(
                records,
                principal,
                project,
                current,
                {
                    "state": "failed",
                    "error": "Scoring interrupted; saved assessments retained; submit a new job to score again",
                    "finished_at": _now(),
                },
                "running",
            )


async def _job(records: RecordStore, principal: Principal, project: str, run_id: str, job_id: str) -> ScoringJob | None:
    jobs = await records.list_scoring_jobs(principal, project, run_id)
    return next((job for job in jobs if job.id == job_id), None)


async def _move_job(
    records: RecordStore,
    principal: Principal,
    project: str,
    job: ScoringJob,
    changes: dict[str, Any],
    expected: RunState,
) -> ScoringJob | None:
    try:
        return await records.update_scoring_job(
            principal, project, job.model_copy(update=changes), expected_state=expected
        )
    except StoreError as error:
        if error.kind != "conflict":
            raise
        return None


async def _advance_job(
    records: RecordStore, principal: Principal, project: str, job: ScoringJob, changes: dict[str, Any]
) -> ScoringJob | None:
    """:func:`_advance_run` for a scoring job."""
    current = await _job(records, principal, project, job.run_id, job.id)
    if current is None or current.state != "running":
        return None
    return await _move_job(records, principal, project, current, changes, "running")


def model_source(answer: JudgeResult) -> str:
    """A judge score's ``source_id``: the model that produced it, with its version when reported."""
    return f"{answer.model}@{answer.model_version}" if answer.model_version else answer.model


def seats(scorer: ScorerVersion) -> list[tuple[str | None, str | None]]:
    """The models and endpoints a judge scorer is graded on: each member of its panel, or its own."""
    return [(member.model, member.endpoint) for member in scorer.panel] or [(scorer.model, scorer.endpoint)]


def _vote(member: PanelMember, scorer: ScorerVersion, answer: JudgeResult | str | None) -> Vote:
    """A panel member's vote on one scorer from the judge's answer on that member's model."""
    if isinstance(answer, str):
        return Vote(member.model, None, answer, member.endpoint)
    if answer is None:
        return Vote(member.model, None, NO_JUDGE, member.endpoint)
    version = answer.model_version
    if scorer.name in answer.verdicts:
        verdict = answer.verdicts[scorer.name]
        if type(verdict.value) is not bool:
            return Vote(member.model, None, "The judge gave no pass/fail verdict", member.endpoint, version)
        return Vote(member.model, verdict.value, verdict.rationale, member.endpoint, version)
    reason = answer.errors.get(scorer.name, "")[:JUDGE_ERROR_LENGTH] or NO_JUDGE
    return Vote(member.model, None, reason, member.endpoint, version)


def _panel_score(
    scorer: ScorerVersion, answers: dict[tuple[str | None, str | None], JudgeResult | str | None]
) -> tuple[bool | None, str, str, str, dict[str, Any]]:
    """A panel judge's value, rationale, error, source and metadata from its members' answers,
    decided by the strict majority of the members that gave a verdict (``martian.evals.panel``)."""
    decision = decide([_vote(member, scorer, answers.get((member.model, member.endpoint))) for member in scorer.panel])
    metadata: dict[str, Any] = decision.metadata()
    versions = {
        answer.judge_version
        for member in scorer.panel
        if isinstance(answer := answers.get((member.model, member.endpoint)), JudgeResult) and answer.judge_version
    }
    if len(versions) == 1:
        metadata[JUDGE_VERSION_KEY] = versions.pop()
    source = panel_source((member.model, member.endpoint) for member in scorer.panel)
    return decision.passed, decision.rationale, decision.error[:PANEL_ERROR_LENGTH], source, metadata


def _judge_metadata(scorer: ScorerVersion, answer: JudgeResult | None) -> dict[str, Any]:
    """What a judge score records of its model: the model that answered (or the one the judge is
    pinned to, when none did), the version the provider reported, the judge's own version, and
    the endpoint it was asked at."""
    found: dict[str, Any] = {}
    if model := answer.model if answer is not None else scorer.model:
        found[JUDGE_MODEL_KEY] = model
    if answer is not None and answer.model_version:
        found[JUDGE_MODEL_VERSION_KEY] = answer.model_version
    if answer is not None and answer.judge_version:
        found[JUDGE_VERSION_KEY] = answer.judge_version
    if scorer.endpoint:
        found[JUDGE_ENDPOINT_KEY] = scorer.endpoint
    return found


async def _judged(judge: Judge, request: JudgeRequest, what: str) -> JudgeResult | str | None:
    """The judge's answer to one request, an error for each of its scores when the judge refused
    or failed with a message it can show (``JudgeError``) or answered from another model than the
    request names, or None when the judge failed otherwise."""
    try:
        answer = await judge(request)
    except JudgeError as error:
        log.warning("Judge gave no verdict for %s: %s", what, error)
        return str(error)[:JUDGE_ERROR_LENGTH] or NO_JUDGE
    except Exception:  # noqa: BLE001 - a judge failure is each judge score's error
        log.exception("Judge failed for %s", what)
        return None
    if request.model is not None and answer.model != request.model:
        return f"The judge answered with {answer.model}, not {request.model}, the model this judge is pinned to"
    return answer


def job_outcome(succeeded: int, errors: int) -> RunState:
    if succeeded and not errors:
        return "completed"
    return "partial" if succeeded else "failed"


async def all_results(records: RecordStore, principal: Principal, run: Run) -> list[CaseResult]:
    results: list[CaseResult] = []
    while True:
        page = await records.list_results(principal, run.project_id, run.id, offset=len(results), limit=1000)
        results.extend(page.items)
        if page.next_cursor is None:
            return results


async def _custom_score(
    installed: InstalledScorers, scorer: ScorerVersion, result: CaseResult
) -> tuple[Value, str, str]:
    """A custom scorer's value, reason and error for one saved output. It reads, by name, the
    case's ``inputs``, the saved ``outputs`` and the case's ``expectations``, on a thread so that
    the worker's loop goes on; what it raises or returns that it may not is the score's error."""
    function = installed.get(scorer.name) if scorer.type in _custom.CODE_TYPES else None
    if function is None:
        return None, "", NOT_INSTALLED.format(name=scorer.name)
    given = {"inputs": dict(result.inputs), "outputs": result.output, "expectations": dict(result.expectations)}
    reads = _custom.arguments(function, _custom.WORKER_ARGUMENTS)
    try:
        value, reason = await asyncio.to_thread(_custom.call, function, {name: given[name] for name in reads})
    except _custom.ScorerError as failure:
        return None, "", str(failure)
    return value, reason, ""


async def _score_results(
    store: EvalStore,
    records: RecordStore,
    principal: Principal,
    project: str,
    job: ScoringJob,
    judge: Judge | None,
    installed: InstalledScorers,
    checks: InstalledChecks,
    default_limits: RunLimits | None,
) -> None:
    run = await records.get_run(principal, project, job.run_id)
    results = await all_results(records, principal, run) if run else []
    if run is None or run.state != "completed" or len(results) > MAX_SCORED_RESULTS:
        raise ValueError("Saved run must be complete and bounded")
    budget = Budget(run_limits(run, default_limits))
    # The cases a worker that stopped part way already scored: each case's scores of the job are
    # recorded in one transaction, so a case has all of them or none. They are not scored again.
    earlier = [
        score for score in await records.list_scores(principal, project, run.id) if score.scoring_job_id == job.id
    ]
    scored = {score.case_id for score in earlier}
    succeeded = sum(s.value is not None and not s.error for s in earlier)
    errors = sum(s.value is None or bool(s.error) for s in earlier)
    progress = {"total": len(results) * len(job.scorers), "succeeded": succeeded, "errors": errors}
    moved = await _move_job(records, principal, project, job, progress, "running")
    if moved is None:
        return
    job = moved
    # One judge request per model the job's judges are pinned to, in the order they first appear. A
    # judge graded by a panel is in the request of each of its members' models.
    by_model: dict[tuple[str | None, str | None], list[ScorerVersion]] = {}
    native = {scorer.name: scorer for scorer in job.scorers if is_mlflow_judge(scorer)}
    for scorer in job.scorers:
        if scorer.kind == "llm_judge" and scorer.name not in native:
            for seat in seats(scorer):
                by_model.setdefault(seat, []).append(scorer)
    definition = job_config(job)["definition_digest"]
    # The deterministic checks a request named, built once for every case (martian.evals.worker.checks).
    checks_built = prepare(job.scorers)
    # The calibration each judge version had when the job started, if it checks the version as the
    # job runs it: on the model the job runs it on, or its panel's members, and as it is defined now.
    calibrations = await latest_calibrations(records, principal, project)
    applied = {
        (s.name, s.version): applied_calibration(calibrations.get((s.name, s.version)), s)
        for s in job.scorers
        if s.kind == "llm_judge"
    }
    for result in results:
        if result.case_id in scored:
            continue
        current = await _job(records, principal, project, job.run_id, job.id)
        if current is None or current.state != "running":
            return
        if current.cancel_requested_at is not None:
            await _move_job(
                records,
                principal,
                project,
                current,
                {
                    "state": "cancelled",
                    "finished_at": _now(),
                    "error": "Stopped before the next saved-output judgment; existing assessments retained",
                },
                "running",
            )
            return
        if (reached := budget.reached()) is not None:
            # The cases not scored keep no scores of the job, so a resumed job scores them.
            stop = {"state": "stopped", "finished_at": _now(), "error": reached["message"]}
            await _move_job(records, principal, project, current, stop, "running")
            return
        finished = result.status in ("passed", "failed")
        output, expected = text_of(result.output), expected_text(result.expectations)
        answers: dict[tuple[str | None, str | None], JudgeResult | str | None] = {}
        if finished and judge is not None:
            for (model, endpoint), scorers in by_model.items():
                answers[(model, endpoint)] = await _judged(
                    judge,
                    JudgeRequest(
                        principal=principal,
                        prompt=prompt_text(result.inputs),
                        expected=expected,
                        output=output,
                        scorers=tuple(scorers),
                        model=model,
                        endpoint=endpoint,
                        job_id=job.id,
                    ),
                    f"case {result.case_id} of run {run.id}",
                )
        for answer in answers.values():
            if isinstance(answer, JudgeResult):  # a judge that failed reported nothing to count
                budget.spend(answer.tokens)
        mlflow_answers: dict[str, JudgeResult | str | None] = {}
        has_saved_output = result.output is not None and (finished or not result.error)
        if has_saved_output and judge is not None and native:
            evidence = await case_evidence(store, principal, project, result, set(native))
            for name, scorer in native.items():
                supplied = evidence_for_judge(evidence, name)
                answer = await _judged(
                    judge,
                    JudgeRequest(
                        principal=principal,
                        prompt="",
                        expected="",
                        output="",
                        scorers=(scorer,),
                        model=scorer.model,
                        endpoint=scorer.endpoint,
                        job_id=job.id,
                        mlflow=MlflowJudgeRequest(
                            name=cast(MlflowJudgeName, name),
                            evidence=supplied,
                            guidelines=str(scorer.criteria.get("guidelines", "")),
                            version=scorer.version,
                        ),
                    ),
                    f"case {result.case_id} of run {run.id}",
                )
                mlflow_answers[name] = answer
                if isinstance(answer, JudgeResult):
                    budget.spend(answer.tokens)
        scores = []
        for scorer in job.scorers:
            value: Any = None
            rationale = error = ""
            source_id = scorer_source(scorer)
            metadata: dict[str, Any] = {"martian.definition_digest": definition, "martian.job_id": job.id}
            if job.suite_id is not None:
                metadata["martian.suite_id"] = job.suite_id
                metadata["martian.suite_version"] = job.suite_version
            answer = (
                mlflow_answers.get(scorer.name)
                if scorer.name in native
                else answers.get((scorer.model, scorer.endpoint))
            )
            if scorer.kind == "llm_judge" and not scorer.panel:
                metadata |= _judge_metadata(scorer, answer if isinstance(answer, JudgeResult) else None)
            if scorer.kind == "llm_judge":
                metadata[CALIBRATION_KEY] = applied[(scorer.name, scorer.version)]
            if not (has_saved_output if scorer.name in native else finished):
                error = NO_OUTPUT
            elif is_installed(scorer):  # the case's state ended with its run's teardown
                given = _given(scorer, result.inputs, result.output, result.expectations, None)
                value, rationale, error = await _installed_score(checks, scorer, given)
            elif scorer.kind == "code":
                value, rationale, error = await _custom_score(installed, scorer, result)
            elif is_deterministic_check(scorer):  # no model: the suite file's check, on the saved output
                value, rationale, error = await check_score(scorer, checks_built[scorer.name], result)
            elif scorer.kind != "llm_judge":
                value, rationale = code_score(scorer.name, output, expected)
            elif scorer.panel:
                value, rationale, error, source_id, votes = _panel_score(scorer, answers)
                metadata |= votes
            elif isinstance(answer, str):
                error = answer
            elif answer is not None and scorer.name in answer.verdicts:
                verdict = answer.verdicts[scorer.name]
                value, rationale, source_id = verdict.value, verdict.rationale, model_source(answer)
                metadata.update(verdict.metadata)
            elif answer is not None and scorer.name in answer.errors:
                error = answer.errors[scorer.name][:JUDGE_ERROR_LENGTH] or NO_JUDGE
            else:
                error = NO_JUDGE
            score = Score(
                run_id=run.id,
                case_id=result.case_id,
                trace_id=result.store.trace_id,
                scorer=scorer.name,
                scorer_version=scorer.version,
                source="code" if scorer.kind != "llm_judge" else "llm_judge",
                source_id=source_id,
                value=value,
                passed=value if isinstance(value, bool) else None,
                rationale=rationale,
                error=error,
                scoring_job_id=job.id,
                metadata=metadata,
                created_at=_now(),
            )
            if value is not None and result.store.trace_id:
                logged = await store.log_score(principal, project, result.store.trace_id, score)
                score = score.model_copy(update={"store": logged.store})
            scores.append(score)
        await records.put_scores(principal, project, scores)  # the case's checkpoint, in one transaction
        succeeded += sum(s.value is not None and not s.error for s in scores)
        errors += sum(s.value is None or bool(s.error) for s in scores)
        if await _advance_job(records, principal, project, job, {"succeeded": succeeded, "errors": errors}) is None:
            return
    current = await _job(records, principal, project, job.run_id, job.id)
    if current is None or current.state != "running":
        return
    await _move_job(
        records,
        principal,
        project,
        current,
        {
            "state": "cancelled" if current.cancel_requested_at is not None else job_outcome(succeeded, errors),
            "finished_at": _now(),
            "error": "Some assessments failed; saved results retained" if errors else "",
        },
        "running",
    )


# --- work whose worker stopped --------------------------------------------------------------


async def take_over(records: RecordStore, work: Work) -> None:
    """Queue ``work`` again when the worker that was running it stopped before it finished, such as
    one whose process died: a run or scoring job still ``running`` becomes ``queued``, so the
    worker taking it now runs it again. It resumes after the cases already finished: a run's cases
    that have a result are not called again, and a scoring job's cases that have its scores are not
    scored again. The case that was in flight has neither, so it runs again. A re-check keeps no
    checkpoint, so it starts again from its first item.

    Only the queue's worker calls it, while its claim holds the work, so no other worker is on it.
    A finished or queued record is left alone. A monitor's pass has no record to queue again: the
    next pass goes on from the monitor's watermark and takes over the traces it had taken. Nor
    has a schedule's turn: the next turn looks at the same due slot again."""
    principal, project = work.principal, work.project_id
    if work.kind == "recheck":
        recheck = await records.get_recheck(principal, project, work.job_id or "")
        if recheck is not None and recheck.state == "running":
            changes = {"state": "queued", "graded": 0, "errors": 0}
            try:
                await records.update_recheck(
                    principal, project, recheck.model_copy(update=changes), expected_state="running"
                )
            except StoreError as error:
                if error.kind != "conflict":
                    raise
        return
    if work.kind in ("monitor", "schedule"):
        return
    if work.kind == "run":
        run = await records.get_run(principal, project, work.run_id)
        if run is not None and run.state == "running":
            await _move_run(records, principal, run, {"state": "queued"}, "running")
        return
    job = await _job(records, principal, project, work.run_id, work.job_id or "")
    if job is not None and job.state == "running":
        await _move_job(records, principal, project, job, {"state": "queued"}, "running")


async def interrupt(records: RecordStore, principal: Principal, run: Run, state: RunState) -> Run:
    """Finish ``run``, queued or running, which nothing is working on any more, as ``state``
    (``failed``, or ``cancelled`` when someone asked to stop it) with :data:`INTERRUPTED` as its
    error. Raises ``StoreError`` (``conflict``) when the run changed meanwhile."""
    now = _now()
    changes: dict[str, Any] = {"state": state, "error": INTERRUPTED, "finished_at": now}
    if state == "cancelled":
        changes["cancel_requested_at"] = run.cancel_requested_at or now
    return await records.update_run(principal, run.model_copy(update=changes), expected_state=run.state)


async def submit_or_fail(worker: Worker, records: RecordStore, work: Work) -> None:
    """``worker.submit(work)``, for a route that has just recorded the work ``queued``. If the worker
    refuses it or fails, the record is marked ``failed`` with :data:`NOT_ACCEPTED` and the error is
    raised again, so a failed submit never leaves a run, scoring job or re-check queued, which
    would block the next launch, scoring request or re-check."""
    try:
        await worker.submit(work)
    except Exception:
        await fail_unfinished(records, work, NOT_ACCEPTED)
        raise


async def fail_unfinished(records: RecordStore, work: Work, detail: str) -> None:
    """Mark ``work`` failed with ``detail`` when whatever ran it stopped before finishing it, such
    as a run's process that exited early: a run, scoring job or re-check still queued or running
    becomes ``failed``. A finished record is left alone. A monitor, which has no end, keeps
    ``detail`` as its progress's ``error`` and runs again at its next pass; so does a schedule, at
    its next turn."""
    principal, project = work.principal, work.project_id
    changes: dict[str, Any] = {"state": "failed", "error": detail, "finished_at": _now()}
    if work.kind == "recheck":
        recheck = await records.get_recheck(principal, project, work.job_id or "")
        if recheck is not None and recheck.state in ("queued", "running"):
            try:
                await records.update_recheck(
                    principal, project, recheck.model_copy(update=changes), expected_state=recheck.state
                )
            except StoreError as error:
                if error.kind != "conflict":
                    raise
        return
    if work.kind == "monitor":
        progress = await records.monitor_progress(principal, project, work.monitor_id or "")
        if progress is not None:
            failed = progress.model_copy(update={"error": detail, "last_pass_at": _now()})
            await records.set_monitor_progress(principal, project, work.monitor_id or "", failed)
        return
    if work.kind == "schedule":
        found = await records.schedule_progress(principal, project, work.schedule_id or "")
        if found is not None:
            stuck = found.model_copy(update={"error": detail, "last_turn_at": _now()})
            await records.set_schedule_progress(principal, project, work.schedule_id or "", stuck)
        return
    if work.kind == "run":
        run = await records.get_run(principal, project, work.run_id)
        if run is not None and run.state in ("queued", "running"):
            await _move_run(records, principal, run, changes, run.state)
        return
    job = await _job(records, principal, project, work.run_id, work.job_id or "")
    if job is not None and job.state in ("queued", "running"):
        await _move_job(records, principal, project, job, changes, job.state)
