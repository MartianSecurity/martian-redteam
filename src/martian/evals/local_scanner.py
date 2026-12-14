"""Local Scanner routes for the single-user SDK dashboard."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError
from starlette.concurrency import run_in_threadpool

from martian.scanner import AssessSettings, Maturity, gate, run_scan
from martian.scanner.assess.openai import OpenAIAnalyst
from martian.scanner.bundle import BundleError, Limits, unpack
from martian.scanner.findings.coverage import AnalysisState
from martian.scanner.html import render

_MODEL = "zai.glm-5"
_SETTINGS = AssessSettings()
_MAX_BYTES = 10 * 1024 * 1024
_MAX_BODY = 16 * 1024 * 1024
_LIMITS = Limits(max_members=500, max_total_bytes=_MAX_BYTES, max_stream_bytes=2 * _MAX_BYTES)
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


_FIELDS = ("rule_id", "severity", "gating", "title", "message", "path", "line_start", "fix", "evidence_level")


def _findings(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [{key: finding[key] for key in _FIELDS} for finding in report["findings"]]


def _bedrock() -> tuple[str, OpenAIAnalyst] | None:
    # Server-controlled destination and model. Never accept credentials or a URL in an upload.
    region = os.environ.get("MARTIAN_SCANNER_BEDROCK_REGION", "")
    token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "").strip()
    if not token or not re.fullmatch(r"[a-z]{2}-[a-z]+-[0-9]+", region):
        return None
    return region, OpenAIAnalyst(_MODEL, f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1", token)


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=1024)
    data: str


class _Upload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    review: Literal["offline", "bedrock_glm"] = "offline"
    allow_model_cost: StrictBool = False
    request_id: UUID | None = None
    name: str = Field(min_length=1, max_length=120)
    files: list[_File] = Field(min_length=1, max_length=_LIMITS.max_members)


def _stage(upload: _Upload, scratch: Path) -> Path:
    root = scratch / "input"
    root.mkdir(mode=0o700)
    remaining = _MAX_BYTES
    for item in upload.files:
        parts = item.path.split("/")
        if (
            len(parts) > _LIMITS.max_depth
            or any(p in ("", ".", "..") or len(p.encode()) > 255 for p in parts)
            or any(c in item.path for c in ("\\", ":"))
            or not item.path.isprintable()
        ):
            raise HTTPException(422, "Choose files with safe, relative paths.")
        content = base64.b64decode(item.data, validate=True)
        remaining -= len(content)
        if remaining < 0:
            raise HTTPException(413, "Select at most 10 MiB of files.")
        if item.path.lower().endswith(".zip"):
            if len(upload.files) != 1:
                raise HTTPException(422, "Select a ZIP on its own or unpack it before scanning.")
            archive = scratch / "upload.zip"
            if not content.startswith((b"PK\x03\x04", b"PK\x05\x06")):
                raise HTTPException(422, "The input is not a ZIP archive.")
            archive.write_bytes(content)
            result = unpack(archive, root, limits=_LIMITS)
            if not result.complete or result.skipped or not result.files_written:
                raise HTTPException(422, "Cannot inspect every ZIP member. Check paths, sizes and compression.")
        else:
            target = root.joinpath(*parts)
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
    return root


def _save(db: Path, raw: bytearray) -> dict[str, Any]:
    try:
        upload = _Upload.model_validate_json(raw)
        if not upload.name.strip() or not upload.name.isprintable():
            raise HTTPException(422, "Enter a scan name without control characters.")
        analyst = None
        region = None
        if upload.review == "bedrock_glm":
            if not upload.allow_model_cost or not upload.request_id:
                raise HTTPException(422, "Confirm paid Bedrock review for this selection and provide a request ID.")
            configured = _bedrock()
            if configured is None:
                raise HTTPException(409, "Bedrock GLM is not configured on this SDK server.")
            region, analyst = configured
        elif upload.allow_model_cost:
            raise HTTPException(422, "Offline scans do not accept model approval.")
        scan_id = str(upload.request_id or uuid4())
        if upload.request_id:
            with closing(sqlite3.connect(db)) as conn:
                if conn.execute("SELECT 1 FROM scans WHERE id=?", (scan_id,)).fetchone():
                    raise HTTPException(409, "This request already completed. Open its report in Scans.")
        with tempfile.TemporaryDirectory(prefix="martian-scan-") as directory:
            root = _stage(upload, Path(directory))
            scan = run_scan(root, min_maturity=Maturity.WARN, analyst=analyst, assess=_SETTINGS)
    except (ValidationError, ValueError, BundleError, FileExistsError, NotADirectoryError, IsADirectoryError):
        raise HTTPException(422, "Invalid upload. Check file names, duplicate paths and file encoding.") from None
    report = scan.report
    coverage = report.coverage
    summary = {
        "id": scan_id,
        "review": upload.review,
        "model": analyst.model if analyst else None,
        "region": region,
        "name": upload.name.strip(),
        "created_at": datetime.now(UTC).isoformat(),
        "components": Counter(artifact.kind.value for artifact in scan.result.artifacts),
        "files": coverage.files.files_read,
        "unchecked": coverage.references_not_attempted + coverage.references_unresolved,
        "gate": 2 if analyst and coverage.analysis.state != AnalysisState.RAN else gate(report),
        "severity": Counter(f.severity.value for f in report.findings),
    }
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "INSERT INTO scans(id, summary, report, html) VALUES (?, ?, ?, ?)",
            (summary["id"], json.dumps(summary), json.dumps(report.to_json()), render(report)),
        )
    return summary


def scanner_router(home: Path) -> APIRouter:
    router = APIRouter(prefix="/v1/local/scanner/scans", tags=["Local Scanner"])
    busy = asyncio.Lock()
    directory = home / "scanner"
    directory.mkdir(mode=0o700, exist_ok=True)
    db = directory / "reports.sqlite"
    db.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS scans (id TEXT PRIMARY KEY, summary TEXT NOT NULL, "
            "report TEXT NOT NULL, html TEXT NOT NULL)"
        )

    @router.post("", status_code=201)
    async def create(request: Request, response: Response) -> dict[str, Any]:
        if request.headers.get("content-type", "").partition(";")[0].strip() != "application/json":
            raise HTTPException(415, "Use application/json.")
        if busy.locked():
            raise HTTPException(409, "Another local scan is running. Wait for it to finish.")
        async with busy:
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > _MAX_BODY:
                    raise HTTPException(413, "Upload exceeds the 16 MiB request limit.")
                raw.extend(chunk)
            response.headers.update(_HEADERS)
            return await run_in_threadpool(_save, db, raw)

    @router.get("")
    def history(response: Response) -> list[dict[str, Any]]:
        response.headers.update(_HEADERS)
        with closing(sqlite3.connect(db)) as conn:
            return [json.loads(row[0]) for row in conn.execute("SELECT summary FROM scans ORDER BY rowid DESC")]

    @router.get("/review")
    def review(response: Response) -> dict[str, Any]:
        response.headers.update(_HEADERS)
        configured = _bedrock()
        return {
            "configured": configured is not None,
            "region": configured[0] if configured else None,
            "model": _MODEL,
            "passes": _SETTINGS.passes,
            "max_requests": _SETTINGS.max_requests,
            "busy": busy.locked(),
        }

    @router.get("/findings")
    def findings(response: Response) -> list[dict[str, Any]]:
        response.headers.update(_HEADERS)
        with closing(sqlite3.connect(db)) as conn:
            rows = conn.execute("SELECT summary, report FROM scans ORDER BY rowid DESC")
            return [
                {"scan": json.loads(summary), "findings": _findings(json.loads(report))} for summary, report in rows
            ]

    @router.get("/{scan_id}")
    def detail(scan_id: UUID, response: Response) -> dict[str, Any]:
        with closing(sqlite3.connect(db)) as conn:
            row = conn.execute("SELECT summary, report FROM scans WHERE id=?", (str(scan_id),)).fetchone()
        if row is None:
            raise HTTPException(404, "This scan is not in the current data directory.")
        response.headers.update(_HEADERS)
        report = json.loads(row[1])
        # Keep the source excerpts, raw references and receipts in the explicit JSON export only.
        return {
            **json.loads(row[0]),
            "digest": report["digest"],
            "coverage": report["coverage"],
            "findings": _findings(report),
        }

    @router.get("/{scan_id}/report.{extension}")
    def download(scan_id: UUID, extension: str) -> Response:
        if extension not in ("json", "html"):
            raise HTTPException(404, "Choose HTML or JSON.")
        with closing(sqlite3.connect(db)) as conn:
            query = (
                "SELECT html FROM scans WHERE id=?" if extension == "html" else "SELECT report FROM scans WHERE id=?"
            )
            row = conn.execute(query, (str(scan_id),)).fetchone()
        if row is None:
            raise HTTPException(404, "This scan is not in the current data directory.")
        return Response(
            row[0],
            media_type="text/html" if extension == "html" else "application/json",
            headers={**_HEADERS, "Content-Disposition": f'attachment; filename="scan-{scan_id}.{extension}"'},
        )

    return router
