"""The store interface the evals core reads and writes through.

The core never talks to MLflow or a database directly: an edition gives it an ``EvalStore``. The
local edition binds ``mlflow-skinny`` in-process (MartianSecurity/martian-notes#106) and the server
binds its MLflow server over REST (#105). ``MemoryStore`` is the reference implementation, and
``tests/evals/store_contract.py`` is the behaviour every binding must pass.

Every method takes the request's principal first. A binding keeps each organisation's objects
apart (one MLflow workspace per organisation), and the single local user has one space of its
own. Every method takes and returns the shared eval data model's objects, never MLflow's.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from martian.evals._digits import ascii_digits
from martian.evals.model import (
    MAX_PROMPT_LENGTH,
    PROMPT_NAME,
    SESSION_TRACE_LIMIT,
    Case,
    Counts,
    DatasetVersion,
    Page,
    Project,
    Prompt,
    PromptVersion,
    QueueItem,
    ReviewQuestion,
    ReviewQueue,
    Run,
    RunState,
    Score,
    ScorerVersion,
    SessionSearch,
    Trace,
    TraceQuery,
)

if TYPE_CHECKING:
    from martian.evals.server.principal import Principal

StoreState = Literal["not_configured", "pending", "provisioning", "ready", "failed", "needs_review"]

REQUEST_PREVIEW_TRUNCATED = "martian.request_preview_truncated"
"""The trace metadata key that is ``"true"`` when a binding's search gives a shortened preview of
the trace's request instead of the whole; ``get_trace`` gives it whole. Absent otherwise."""
RESPONSE_PREVIEW_TRUNCATED = "martian.response_preview_truncated"
"""The same for the trace's response."""
TEXT_SEARCH_REACH = 1000
"""How much of a trace's request and of its response a free-text search looks in, in every
binding: the whole of one up to this many characters, and the first ``TEXT_SEARCH_REACH - 3``
(997) of a longer one, which is what MLflow's 1,000-character preview holds of it before its
``...``. Looking further means scanning the content of every span in the project without an
index (``docs/trace-store-limits.md``)."""


def text_matches(text: str, name: str, request: str, response: str) -> bool:
    """Whether a search's free ``text`` is, ignoring case, in a trace's name or in the part of its
    request or its response a search looks in (:data:`TEXT_SEARCH_REACH`)."""

    def searched(value: str) -> str:
        return value if len(value) <= TEXT_SEARCH_REACH else value[: TEXT_SEARCH_REACH - 3]

    return text.lower() in f"{name}\n{searched(request)}\n{searched(response)}".lower()


class StoreStatus(BaseModel):
    """Whether the store can take evaluation work for a principal. The same shape as the server's
    ``GET /v1/evals/status`` (``EvalsStatusOut`` in the evals API contract)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StoreState
    ready: bool
    error_code: str | None = None
    updated_at: datetime | None = None
    provider: Literal["mlflow"] | None = None
    admission_paused: bool = False
    routing_epoch: int = 0


class StoreError(Exception):
    """A request the store refuses. ``kind`` is what an API maps to a status code."""

    def __init__(self, kind: Literal["not_found", "conflict", "invalid"], detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{prefix}{number}" for prefix in ("COM", "LPT") for number in "123456789¹²³"}
)


def artifact_parts(name: str) -> list[str]:
    """A portable, slash-delimited relative artifact path."""
    parts = name.split("/")
    for part in parts:
        if (
            not part
            or part.endswith((".", " "))
            or any(char in '<>:"\\|?*' or ord(char) < 32 for char in part)
            or part.split(".", 1)[0].rstrip().upper() in _WINDOWS_DEVICES
        ):
            raise StoreError("invalid", "an artifact name must be a portable relative path")
    return parts


def check_session_search(query: TraceQuery, max_traces: int) -> None:
    """Refuse a session search no binding can answer: one that continues from a cursor, or reads
    more traces than a session search may."""
    if query.cursor is not None:
        raise StoreError("invalid", "a session search starts from the first trace; leave out the cursor")
    if not 1 <= max_traces <= SESSION_TRACE_LIMIT:
        raise StoreError("invalid", f"a session search reads between 1 and {SESSION_TRACE_LIMIT} traces")


CURSOR_DIGITS = 18
"""The most digits an offset cursor has, so that it fits SQL's 64-bit ``OFFSET``."""

TRACE_DELETE_LIMIT = 1000
"""The most traces one call deletes (``EvalStore.delete_traces`` and ``delete_traces_before``) or
forgets (``RecordStore.forget_traces``)."""


def check_trace_deletion(*, trace_ids: list[str] | None = None, limit: int | None = None) -> None:
    """Refuse a trace deletion no binding takes: more than :data:`TRACE_DELETE_LIMIT` ids, or a
    limit outside 1 to :data:`TRACE_DELETE_LIMIT`."""
    if trace_ids is not None and len(trace_ids) > TRACE_DELETE_LIMIT:
        raise StoreError("invalid", f"name at most {TRACE_DELETE_LIMIT} traces a call")
    if limit is not None and not 1 <= limit <= TRACE_DELETE_LIMIT:
        raise StoreError("invalid", f"limit must be between 1 and {TRACE_DELETE_LIMIT}")


def cursor_offset(cursor: str | None) -> int:
    """The offset an offset cursor names: 0 without one, else the digits 0-9 a ``next_cursor``
    holds. Any other cursor is refused as ``invalid``, naming the parameter."""
    if not cursor:
        return 0
    if len(cursor) > CURSOR_DIGITS or not ascii_digits(cursor):
        raise StoreError("invalid", "cursor is not a next_cursor this store returned")
    return int(cursor)


def check_prompt(name: str, text: str | None = None, *, message: str = "", description: str = "") -> None:
    """Refuse a prompt name, text, commit message or description no binding keeps, as ``invalid``."""
    if not re.fullmatch(PROMPT_NAME, name):
        raise StoreError(
            "invalid", "a prompt name is 1 to 64 letters, digits and . _ -, starting with a letter or digit"
        )
    if text is not None and not 1 <= len(text) <= MAX_PROMPT_LENGTH:
        raise StoreError("invalid", f"a prompt's text is 1 to {MAX_PROMPT_LENGTH:,} characters")
    if len(message) > 1000 or len(description) > 1000:
        raise StoreError("invalid", "a commit message or description is at most 1,000 characters")


def check_imported_prompt(prompt: Prompt, versions: list[PromptVersion]) -> None:
    """Refuse, as ``invalid``, a prompt and versions that ``EvalStore.import_prompt`` cannot keep as
    they are: one :func:`check_prompt` refuses, a version of another prompt, or versions not
    numbered 1, 2, 3 and on, in order."""
    check_prompt(prompt.name, description=prompt.description)
    for version in versions:
        check_prompt(version.name, version.text, message=version.message)
    if any(version.name != prompt.name for version in versions):
        raise StoreError("invalid", "every version imported with a prompt is one of that prompt's")
    if [version.version for version in versions] != list(range(1, len(versions) + 1)):
        raise StoreError("invalid", "a prompt's versions are imported numbered from 1, in order")


@runtime_checkable
class EvalStore(Protocol):
    async def status(self, principal: Principal) -> StoreStatus:
        """The store's readiness for this principal's organisation, or for the single local user."""
        ...

    # Projects. In MLflow, one experiment each.
    async def create_project(self, principal: Principal, project: Project) -> Project:
        """Create the project, or return the existing one with the same id. Fills ``store``."""
        ...

    async def get_project(self, principal: Principal, project_id: str) -> Project | None: ...

    async def list_projects(self, principal: Principal) -> list[Project]: ...

    async def archive_project(self, principal: Principal, project_id: str) -> Project: ...

    # Datasets. Immutable: a new version is a new dataset.
    async def create_dataset(
        self, principal: Principal, project_id: str, name: str, cases: list[Case]
    ) -> DatasetVersion:
        """Store the cases as one dataset version; the digest is computed over them. Creating the
        same name with the same cases again returns the existing version."""
        ...

    async def list_datasets(self, principal: Principal, project_id: str) -> list[DatasetVersion]: ...

    async def get_dataset(self, principal: Principal, project_id: str, dataset_id: str) -> DatasetVersion | None: ...

    async def find_dataset(
        self, principal: Principal, project_id: str, name: str, *, digest: str | None = None
    ) -> DatasetVersion | None:
        """The newest version with this name, or the one with this digest."""
        ...

    async def read_cases(
        self, principal: Principal, project_id: str, dataset_id: str, *, offset: int = 0, limit: int = 100
    ) -> Page[Case]: ...

    # Run telemetry. A run's verdicts are case results and scores; this is its record in the store.
    async def start_run(self, principal: Principal, run: Run) -> Run:
        """Record that a run started, linked to its dataset. Starting the same run id again returns
        the existing record. Fills ``store``."""
        ...

    async def get_run(self, principal: Principal, project_id: str, run_id: str) -> Run | None: ...

    async def finish_run(
        self,
        principal: Principal,
        project_id: str,
        run_id: str,
        *,
        state: RunState,
        counts: Counts,
    ) -> Run: ...

    # Traces.
    async def record_trace(
        self, principal: Principal, trace: Trace, *, attachments: dict[str, bytes] | None = None
    ) -> Trace:
        """Store a trace (with its spans), for a case result or for live traffic, mapped with
        ``martian.evals.trace_conventions.map_trace``: the fields its spans' GenAI attributes give
        are filled and the mapping version is kept in its metadata. Attachments are bytes addressed
        by UUID within this trace's artifact directory."""
        ...

    async def get_trace_attachment(
        self, principal: Principal, project_id: str, trace_id: str, attachment_id: str
    ) -> bytes | None: ...

    async def search_traces(self, principal: Principal, query: TraceQuery) -> Page[Trace]:
        """Traces without their spans. A page may hold fewer than ``limit`` traces, or none, and
        still have a ``next_cursor``: only a ``next_cursor`` of ``None`` ends the search. A binding
        may give a preview of a long request or response, and says so in the trace's metadata
        (``REQUEST_PREVIEW_TRUNCATED``). Free text matches as :func:`text_matches` says: the
        start of a long request or response only (``TEXT_SEARCH_REACH``)."""
        ...

    async def search_sessions(
        self, principal: Principal, query: TraceQuery, *, max_traces: int = SESSION_TRACE_LIMIT
    ) -> SessionSearch:
        """The sessions among the first ``max_traces`` traces ``search_traces`` would return for
        the query, grouped by ``Trace.session_id`` (``sessions_from_traces``). The query's
        ``limit`` does not apply; a ``cursor`` is refused as ``invalid``, since a session search
        starts from the first trace. A session's turns are ``search_traces`` with its id."""
        ...

    async def get_trace(self, principal: Principal, project_id: str, trace_id: str) -> Trace | None:
        """One trace with its spans and scores, and its request and response whole."""
        ...

    async def set_trace_tag(
        self, principal: Principal, project_id: str, trace_id: str, key: str, value: str
    ) -> None: ...

    async def link_traces(self, principal: Principal, project_id: str, run_id: str, trace_ids: list[str]) -> None:
        """Make these traces part of the run."""
        ...

    async def delete_traces(self, principal: Principal, project_id: str, trace_ids: list[str]) -> list[str]:
        """Delete these traces of the project for good, at most :data:`TRACE_DELETE_LIMIT` a call:
        each one, its spans, its scores and its items in review queues, so none of it reads back.
        An id the project does not hold is left out. Returns the ids it deleted, in the order
        given. The records that name a deleted trace are the record store's to forget
        (``RecordStore.forget_traces``)."""
        ...

    async def delete_traces_before(
        self, principal: Principal, project_id: str, before: datetime, *, limit: int = TRACE_DELETE_LIMIT
    ) -> list[str]:
        """Delete for good, as :meth:`delete_traces` does, the project's oldest traces whose request
        time is before ``before``, at most ``limit`` (1 to :data:`TRACE_DELETE_LIMIT`) of them.
        Returns their ids, oldest first; a caller deletes until a call returns fewer than
        ``limit``."""
        ...

    # Scores: judge, check and human verdicts on a trace.
    async def log_score(self, principal: Principal, project_id: str, trace_id: str, score: Score) -> Score:
        """Fills ``store.assessment_id``."""
        ...

    async def list_scores(self, principal: Principal, project_id: str, trace_id: str) -> list[Score]: ...

    # Registered scorers (judges), versioned by name.
    async def register_scorer(self, principal: Principal, project_id: str, scorer: ScorerVersion) -> ScorerVersion:
        """Register a new version of the scorer's name; the version is assigned."""
        ...

    async def list_scorers(self, principal: Principal, project_id: str) -> list[ScorerVersion]:
        """The newest version of each registered name."""
        ...

    async def scorer_versions(self, principal: Principal, project_id: str, name: str) -> list[ScorerVersion]: ...

    # Prompts, versioned by name. An organisation's, not a project's. In MLflow, its prompt registry.
    async def create_prompt(self, principal: Principal, name: str, *, description: str = "") -> Prompt:
        """Create the prompt, or return the existing one with the same name and description; the
        same name with another description is ``conflict``. Fills ``created_at`` and
        ``created_by``, the principal's user id."""
        ...

    async def get_prompt(self, principal: Principal, name: str) -> Prompt | None: ...

    async def list_prompts(self, principal: Principal) -> list[Prompt]:
        """Every prompt, by name."""
        ...

    async def add_prompt_version(
        self, principal: Principal, name: str, text: str, *, message: str = ""
    ) -> PromptVersion:
        """Add the next version of the prompt, with this text and commit message, by the principal.
        The version, the digest and the time are assigned. A prompt that does not exist is
        ``not_found``. Every call adds a version, even of text the latest version has."""
        ...

    async def prompt_versions(self, principal: Principal, name: str) -> list[PromptVersion]:
        """The prompt's versions, oldest first. A prompt that does not exist is ``not_found``."""
        ...

    async def find_prompt_versions(self, principal: Principal, digest: str) -> list[PromptVersion]:
        """Every version of any prompt whose text has this content digest (``prompt_digest``),
        oldest first."""
        ...

    async def import_prompt(
        self, principal: Principal, prompt: Prompt, versions: list[PromptVersion]
    ) -> list[PromptVersion]:
        """Create the prompt with its versions as an install it was exported from had them: the
        prompt's description, and each version's text, commit message and number, with who created
        each and when (``created_by``, ``created_at``) kept, not the caller and the current time
        that ``create_prompt`` and ``add_prompt_version`` record (:mod:`martian.evals.data_export`).
        An unset ``created_by`` stays unset, and an unset ``created_at`` is the current time. A
        prompt that exists is ``conflict``; versions :func:`check_imported_prompt` refuses are
        ``invalid``. Returns the versions as stored."""
        ...

    # Review questions and review queues.
    async def save_question(self, principal: Principal, project_id: str, question: ReviewQuestion) -> ReviewQuestion:
        """Create the question, or return the existing one if it is identical."""
        ...

    async def list_questions(self, principal: Principal, project_id: str) -> list[ReviewQuestion]: ...

    async def create_queue(
        self, principal: Principal, project_id: str, queue: ReviewQueue, trace_ids: list[str]
    ) -> ReviewQueue:
        """Create the queue with one pending item per case: ``trace_ids[i]`` is the trace of
        ``queue.case_ids[i]``. Fills ``store``."""
        ...

    async def get_queue(self, principal: Principal, project_id: str, queue_id: str) -> ReviewQueue | None: ...

    async def queue_items(self, principal: Principal, project_id: str, queue_id: str) -> list[QueueItem]: ...

    async def set_queue_item(
        self,
        principal: Principal,
        project_id: str,
        queue_id: str,
        trace_id: str,
        status: Literal["pending", "completed"],
    ) -> QueueItem: ...

    # Run artifacts: exports and reports kept with a run.
    async def put_artifact(
        self, principal: Principal, project_id: str, run_id: str, name: str, data: bytes
    ) -> None: ...

    async def get_artifact(self, principal: Principal, project_id: str, run_id: str, name: str) -> bytes | None: ...

    async def list_artifacts(self, principal: Principal, project_id: str, run_id: str) -> list[str]: ...


STORE_METHODS = frozenset(
    name for name in vars(EvalStore) if not name.startswith("_") and callable(getattr(EvalStore, name))
)
"""Every method of the interface, for bindings and tests to check against."""

from martian.evals.store.memory import MemoryStore  # noqa: E402  (MemoryStore implements the interface above)

__all__ = [
    "REQUEST_PREVIEW_TRUNCATED",
    "RESPONSE_PREVIEW_TRUNCATED",
    "STORE_METHODS",
    "TEXT_SEARCH_REACH",
    "TRACE_DELETE_LIMIT",
    "EvalStore",
    "MemoryStore",
    "StoreError",
    "StoreState",
    "StoreStatus",
    "check_imported_prompt",
    "check_prompt",
    "check_session_search",
    "check_trace_deletion",
    "cursor_offset",
    "text_matches",
]
