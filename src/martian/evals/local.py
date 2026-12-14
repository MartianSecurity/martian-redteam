"""The local edition: the evals core and the Evals UI, served by one process on this machine.

``martian ui`` starts it. It has one fixed user (:data:`~martian.evals.server.SINGLE_USER`), no
sign-in and the Community edition, with as many runs, and as many scoring jobs, in progress at
once as its ``concurrency`` (:func:`local_entitlements`; 1 unless ``martian ui --concurrency`` or
:data:`CONCURRENCY_ENV` names more), which is also how many its worker runs at once. It keeps
everything in one data folder, ``~/.martian/evals`` unless the caller names another:

- ``mlflow.db``: the core's store, :class:`~martian.evals.store.mlflow_local.MlflowStore` on SQLite;
- ``artifacts/``: that store's run artifacts.
- ``martian.db``: the core's records, :class:`~martian.evals.records.sql.SqlRecordStore` on SQLite:
  runs, case results, scores, scoring jobs, reviews, suites and dataset drafts; and the worker's
  queue of runs and scoring jobs (:class:`~martian.evals.records.queue.SqlWorkQueue`), in which
  each run is held by what works on it.
- ``targets.json`` and ``target-keys.json``: the targets the user defines in the UI, in place of
  the hosted console's Agents registry, and their keys, in a file only the user can read
  (:mod:`martian.evals.local_targets`).
- ``settings.json``: the local settings, :class:`~martian.evals.judge_settings.FileJudgeSettings`:
  the default judge model, which an organisation sets on the server. Written when it is first set.

``martian evals run`` records each suite-file run in the same folder
(:mod:`martian.evals.run_record`), so the UI shows it. Both create the default project when they
open the folder, so that an application can then record traces into the project's experiment with
MLflow tracing (``docs/evals-core.md`` gives the settings).

Runs started in the UI are queued durably and run in processes of their own, with the edition's
worker (:class:`~martian.evals.local_runs.LocalWorker`), which the server serves beside the app,
against the targets the user defines, and their suites' model judges run on the SDK judge, on the
default judge model in ``settings.json`` or the judge's own. A run whose server stopped is taken
again when the next one starts. When it starts, the server finishes as interrupted each queued or
running run that is not in the queue at all (:func:`~martian.evals.local_runs.finish_interrupted`).

The API is under ``/v1``: the core's ``/v1/evals`` routes, the red team core's ``/v1/redteam`` routes,
which read the red team runs ``martian redteam run`` keeps in the same folder and start and stop
runs in this process (:class:`~martian.redteam.engine.launcher.LocalLauncher`), the local start of a
red team run against a local target and its resume under ``/v1/local/redteam/runs``
(:mod:`martian.redteam.server.local`), its OpenTelemetry
``POST /v1/traces``, which takes the fixed principal's traces without credentials, the client's session call,
``POST /v1/auth/refresh``, which answers with the fixed principal, the local targets under
``/v1/local/targets`` and the local launch and run again under ``/v1/local/runs``
(:mod:`martian.evals.local_runs`). Every other path is a file of the built Evals UI, by default
the one the wheel ships in ``martian/ui``. The server listens on
127.0.0.1 and refuses a request whose ``Host`` header names another host, so a web page cannot
reach it through a name that resolves to this machine. The container image (``Dockerfile``) sets
:data:`BIND_ENV` so that the server listens on the container's interfaces; the ``Host`` check
stays on there, with any names :data:`ALLOWED_HOSTS_ENV` adds.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Request
from pydantic import BaseModel, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from martian.evals import local_media, local_runs, local_targets
from martian.evals.judge_settings import FileJudgeSettings
from martian.evals.model import Project
from martian.evals.outbox import run_deliveries
from martian.evals.records.sql import SqlRecordStore
from martian.evals.server import (
    COMMUNITY,
    DEFAULT_PROJECT,
    SINGLE_USER,
    Entitlements,
    Principal,
    create_app,
    current_principal,
)
from martian.evals.server.bootstrap import BootstrapPrincipal, principal_out
from martian.evals.store import StoreError
from martian.evals.store.mlflow_local import MlflowStore

HOST = "127.0.0.1"
"""The address the local server listens on unless :data:`BIND_ENV` names another."""

ALLOWED_HOSTS = ("127.0.0.1", "localhost")
"""The ``Host`` headers the local server answers, with any names :data:`ALLOWED_HOSTS_ENV` adds."""

BIND_ENV = "MARTIAN_EVALS_BIND"
"""The container image's setting: the IPv4 address to listen on. The image sets ``0.0.0.0``, the
container's interfaces, so that Docker can publish the port. Unset, the address is :data:`HOST`."""

ALLOWED_HOSTS_ENV = "MARTIAN_EVALS_ALLOWED_HOSTS"
"""The container image's setting: comma-separated host names to answer besides
:data:`ALLOWED_HOSTS`, for a server its users reach by name. Unset, there are none."""

EXPOSURE_WARNING = (
    "WARNING: Martian Evals has no login. Anyone who can reach this port can read and change "
    "everything in it. Do not expose it publicly: publish it on 127.0.0.1 only "
    "(docker run -p 127.0.0.1:7600:7600 ...) and reach it from another machine through an SSH tunnel."
)
"""What ``martian ui`` prints when it listens on an address other than loopback."""

_HOST_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")

ACCESS_TOKEN = "local"
"""What the session call issues. Nothing checks it: the local edition has one user and no sign-in."""

SESSION_ID = "local"

SETTINGS_FILE = "settings.json"
"""The data folder's local settings: the default judge model."""

CONCURRENCY_ENV = "MARTIAN_EVALS_CONCURRENCY"
"""``martian ui --concurrency``: how many runs, and how many scoring jobs, may be in progress at
once, and how many pieces of work the worker runs at once. Unset, 1, the Community edition's."""


def local_entitlements(concurrency: int = 1) -> Entitlements:
    """The local edition's entitlements: Community, with ``concurrency`` as its limits on runs and
    on scoring jobs in progress at once. The user's own machine runs the work, so the user sets
    them."""
    limits = {"concurrent_runs": concurrency, "concurrent_scoring_jobs": concurrency}
    return Entitlements(edition=COMMUNITY.edition, features=COMMUNITY.features, limits=limits)


class LocalEditionError(Exception):
    """The local edition cannot start. The message says why."""


def default_home() -> Path:
    """The local edition's data folder when none is named: ``~/.martian/evals``."""
    return Path.home() / ".martian" / "evals"


def data_folder(home: str | Path | None = None) -> Path:
    """The data folder: ``home`` when one is named, else ``MARTIAN_EVALS_HOME``, else
    :func:`default_home`."""
    return Path(home or os.environ.get("MARTIAN_EVALS_HOME") or default_home()).expanduser().resolve()


def open_stores(home: Path) -> tuple[MlflowStore, SqlRecordStore]:
    """The store and the record store in the data folder ``home``, created on first use, with the
    default project. ``martian ui`` serves them, and ``martian evals run`` records its runs in them.

    The default project is created here, before an application can record traces into its
    experiment with MLflow tracing: MLflow would otherwise create the experiment itself, with its
    artifacts outside the data folder, and the store does not take such an experiment as the
    project. A data folder holding one is refused with :class:`LocalEditionError`."""
    home.mkdir(parents=True, exist_ok=True)
    store = MlflowStore(f"sqlite:///{home / 'mlflow.db'}", home / "artifacts")
    records = SqlRecordStore(f"sqlite:///{home / 'martian.db'}")
    default = Project(id=DEFAULT_PROJECT, name="Default", description="Organization evaluation project")
    try:
        asyncio.run(store.create_project(SINGLE_USER, default))
    except StoreError as error:
        records.close()
        raise LocalEditionError(f"the data folder {home} cannot hold the default project: {error.detail}") from None
    return store, records


def listen_address(value: str | None) -> str:
    """The address to listen on: the IPv4 address in ``value``, the value of :data:`BIND_ENV`, or
    :data:`HOST` when ``value`` is unset or empty."""
    if not value:
        return HOST
    try:
        return str(ipaddress.IPv4Address(value.strip()))
    except ValueError:
        raise LocalEditionError(f"{BIND_ENV} must be an IPv4 address, such as 0.0.0.0: {value!r}") from None


def host_names(value: str | None) -> tuple[str, ...]:
    """:data:`ALLOWED_HOSTS` and the comma-separated host names in ``value``, the value of
    :data:`ALLOWED_HOSTS_ENV`. A name with a port, a scheme or a wildcard is refused: the check
    compares the name alone, and a wildcard would switch it off."""
    names = [name.strip().lower() for name in (value or "").split(",") if name.strip()]
    for name in names:
        if not _HOST_NAME.fullmatch(name):
            raise LocalEditionError(
                f"{ALLOWED_HOSTS_ENV} takes host names without a port, scheme or wildcard: {name!r}"
            )
    return tuple(dict.fromkeys((*ALLOWED_HOSTS, *names)))


def packaged_ui() -> Path:
    """Where the package keeps the built Evals UI: the ``ui`` folder of the ``martian`` package, a
    build of the frontend's Evals app that the wheel ships, named in its ``ui-version.json``."""
    return Path(__file__).resolve().parents[1] / "ui"


class LocalSession(BootstrapPrincipal):
    """The bootstrap's principal, as the session the client keeps."""

    session_id: str


class LocalToken(BaseModel):
    """The answer to the client's session call: what ``refresh()`` in the UI's API client reads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    access_token: str
    session: LocalSession


session_router = APIRouter(prefix="/v1/auth", tags=["session"])


@session_router.post("/refresh", response_model=LocalToken)
async def refresh(principal: Annotated[Principal, Depends(current_principal)]) -> LocalToken:
    """The client's session call. There is no sign-in, so it answers with the edition's principal."""
    session = LocalSession.model_validate({**principal_out(principal).model_dump(), "session_id": SESSION_ID})
    return LocalToken(access_token=ACCESS_TOKEN, session=session)


REVALIDATE = "no-cache"
"""``Cache-Control`` of the UI's page and its other unhashed files: the browser asks again on every
load, so after an SDK upgrade it never keeps a page that names the previous build's assets."""
KEEP = "public, max-age=31536000, immutable"
"""``Cache-Control`` of the build's hashed files under ``assets/``: a new build gives them new names."""


class UiFiles(StaticFiles):
    """The built Evals UI, with the caching each kind of file allows (:data:`REVALIDATE`, :data:`KEEP`)."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code in (200, 304):
            hashed = path.replace("\\", "/").startswith("assets/")
            response.headers["Cache-Control"] = KEEP if hashed else REVALIDATE
        return response


def _same_origin_write(request: Request) -> bool:
    # Native clients (including OTLP collectors) ordinarily send neither browser header.
    sites = request.headers.getlist("sec-fetch-site")
    if sites and sites not in (["same-origin"], ["none"]):
        return False
    origins = request.headers.getlist("origin")
    if not origins:
        return True
    url = request.url
    try:
        port = url.port
    except ValueError:
        return False
    authority = url.hostname
    if authority is None:
        return False
    if port is not None and port != (443 if url.scheme == "https" else 80):
        authority = f"{authority}:{port}"
    return origins == [f"{url.scheme}://{authority}"]


class _BrowserWrites:
    """Refuse cross-origin browser writes before the local app grants its owner identity."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["method"] not in {"GET", "HEAD", "OPTIONS"}
            and not _same_origin_write(Request(scope))
        ):
            response = JSONResponse({"detail": "Local Evals only accepts same-origin browser writes"}, status_code=403)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def create_local_app(home: Path, ui: Path, hosts: Sequence[str] = ALLOWED_HOSTS, *, concurrency: int = 1) -> FastAPI:
    """The local edition as an application: the core on SQLite in ``home`` for the single local
    user, with a worker that serves the folder's queue beside the app and runs each run in a
    process of its own, the session call, the local targets in ``home`` and the local runs, and
    the built UI in ``ui``, a folder holding ``index.html``. It answers a request only when its
    ``Host`` header names one of ``hosts``. ``concurrency`` runs, and as many scoring jobs, may be
    in progress at once, and its worker runs that many pieces at once. Queued or running runs of
    ``home`` that are not in its queue at all are finished as interrupted first."""
    entitlements = local_entitlements(concurrency)
    if not (ui / "index.html").is_file():
        raise LocalEditionError(f"there is no built Evals UI in {ui}: index.html is missing")
    store, records = open_stores(home)
    asyncio.run(local_runs.finish_interrupted(home, store, records))
    targets = local_targets.LocalTargets(home)
    judge_settings = FileJudgeSettings(home / SETTINGS_FILE)
    worker = local_runs.LocalWorker(home, records, targets, judge_settings, concurrency=concurrency)
    from martian.evals.local_scanner import scanner_router
    from martian.redteam.engine.launcher import LocalLauncher, local_launch_key
    from martian.redteam.server import findings as local_findings
    from martian.redteam.server import local as local_redteam

    # Red team runs started from the UI run in this process; a run file's relative file is read
    # from the folder the server was started in, and a run against a local target gets its key.
    launcher = LocalLauncher(records, base_dir=Path.cwd(), targets=targets, launch_key=local_launch_key(home))

    async def principals() -> list[Principal]:
        return [SINGLE_USER]

    @asynccontextmanager
    async def deliveries(_app: FastAPI) -> AsyncIterator[None]:
        # The outbox's loop: what the store could not take at once is delivered when it can.
        task = asyncio.create_task(run_deliveries(store, records, principals))
        try:
            yield
        finally:
            task.cancel()
            await launcher.close()

    app = create_app(
        store=store,
        records=records,
        principal=lambda: SINGLE_USER,
        entitlements=lambda _principal: entitlements,
        worker=worker,
        judge_settings=judge_settings,
        lifespan=deliveries,
    )
    app.state.martian_local_targets = targets
    app.state.martian_redteam_launcher = launcher
    app.include_router(session_router)
    app.include_router(local_targets.router)
    app.include_router(local_runs.router)
    app.include_router(local_media.router)
    app.include_router(local_redteam.router)
    app.include_router(local_findings.router)
    app.include_router(scanner_router(home))
    app.mount("/", UiFiles(directory=ui, html=True), name="ui")
    app.add_middleware(_BrowserWrites)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    return app


def listen(port: int, host: str = HOST) -> socket.socket:
    """A socket listening on ``host``:``port``. A port another process holds is refused."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name != "nt":  # on Windows this option would let a second server share the port
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(128)
    except OSError as error:
        listener.close()
        raise LocalEditionError(f"cannot listen on {host}:{port}: {error.strerror or error}") from None
    return listener


def serve(app: FastAPI, *, port: int, open_browser: bool, announce: Callable[[str], None], host: str = HOST) -> None:
    """Serve ``app`` on ``host``:``port`` until interrupted. Once the port is listening, pass the
    UI's address to ``announce`` and, with ``open_browser``, open it in the default browser."""
    import threading
    import webbrowser

    import uvicorn

    listener = listen(port, host)
    url = f"http://{host}:{port}/"
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    announce(url)
    if open_browser:
        # The browser's first request waits in the listening socket until the server accepts it.
        # The browser gets a thread of its own: a browser command (``BROWSER``) may run until it
        # is closed, and the server must answer it meanwhile.
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    server.run(sockets=[listener])
