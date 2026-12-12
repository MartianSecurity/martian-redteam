"""WAV and MP3 evidence in MLflow's trace attachment format."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import uuid
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from martian.evals._mlflow import MLFLOW_ARTIFACT_LOCATION, Attachment, local_trace_path
from martian.evals.model import Trace
from martian.evals.store import EvalStore, StoreError
from martian.evals.trace_conventions import map_trace

if TYPE_CHECKING:
    from mlflow.entities import TraceInfo

    from martian.evals.server.principal import Principal

AUDIO_BYTES = 50 * 1024 * 1024
ATTACHMENT_ID = r"^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$"
_REFERENCE = "mlflow-attachment://"
_FORMATS = {"wav": "audio/wav", "mp3": "audio/mpeg"}
_MEDIA_TYPES = {
    "audio/wav": "audio/wav",
    "audio/x-wav": "audio/wav",
    "audio/mpeg": "audio/mpeg",
    "audio/mp3": "audio/mpeg",
}


def audio_type(data: bytes) -> str | None:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"ID3") or (len(data) >= 4 and data[0] == 0xFF and data[1] & 0xE6 == 0xE2):
        return "audio/mpeg"
    return None


def _json_content(value: str, markers: tuple[str, ...]) -> dict[str, Any] | list[Any] | None:
    if value.lstrip().startswith(("{", "[")) and any(marker in value for marker in markers):
        try:
            decoded = json.loads(value)
            if isinstance(decoded, (dict, list)):
                return decoded
        except (ValueError, RecursionError):
            pass
    return None


def audio_references(value: Any, trace_id: str) -> Iterator[tuple[str, str]]:
    """A reference belongs to its own trace. The URI never selects a storage path or origin."""
    if isinstance(value, dict):
        for item in value.values():
            yield from audio_references(item, trace_id)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from audio_references(item, trace_id)
    elif isinstance(value, str):
        if value.startswith(_REFERENCE):
            try:
                ref = Attachment.parse_ref(value)
            except ValueError:
                return
            if ref and ref["trace_id"] == trace_id:
                name, kind = ref["attachment_id"], ref["content_type"]
                if (
                    isinstance(name, str)
                    and re.fullmatch(ATTACHMENT_ID, name)
                    and isinstance(kind, str)
                    and kind in _MEDIA_TYPES
                ):
                    yield name, _MEDIA_TYPES[kind]
        elif (decoded := _json_content(value, (_REFERENCE,))) is not None:
            yield from audio_references(decoded, trace_id)


def _extract(trace: Trace, source: TraceInfo | None) -> tuple[Trace, dict[str, bytes]]:
    attachments: dict[str, bytes] = {}
    copied: dict[str, str] = {}
    source_directory = None
    if source is not None:
        directory = local_trace_path(source.tags.get(MLFLOW_ARTIFACT_LOCATION, ""))
        if directory is not None and directory.parts[-3:] == ("traces", source.trace_id, "artifacts"):
            source_directory = directory

    def store_clip(data: bytes, expected: str | None) -> str:
        kind = audio_type(data)
        if kind is None or (expected is not None and kind != expected):
            raise StoreError("invalid", "Trace audio must match its WAV or MP3 format")
        if len(data) > AUDIO_BYTES:
            raise StoreError("invalid", "Trace audio is larger than 50 MB")
        name = str(uuid.UUID(bytes=hashlib.sha256(data).digest()[:16]))
        attachments[name] = data
        query = urlencode({"content_type": kind, "trace_id": trace.id, "size": len(data)})
        return f"{_REFERENCE}{name}?{query}"

    def reference(encoded: str, expected: str | None) -> str | None:
        if len(encoded) > 4 * ((AUDIO_BYTES + 2) // 3):
            if expected is None:
                return None
            raise StoreError("invalid", "Trace audio is larger than 50 MB")
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError:
            if expected is None:
                return None
            raise StoreError("invalid", "Trace audio must be base64-encoded WAV or MP3") from None
        if expected is None and (len(data) > AUDIO_BYTES or audio_type(data) is None):
            return None
        return store_clip(data, expected)

    def copy_clip(uri: str) -> str:
        if source is None or source_directory is None:
            return uri
        if uri in copied:
            return copied[uri]
        found = next(audio_references(uri, source.trace_id), None)
        if found is None:
            return uri
        name, _ = found
        path = source_directory / "attachments" / name
        if not path.is_file() or path.resolve() != path:
            return uri
        with path.open("rb") as clip:
            data = clip.read(AUDIO_BYTES + 1)
        if len(data) > AUDIO_BYTES or audio_type(data) is None:
            return uri
        copied[uri] = store_clip(data, None)
        return copied[uri]

    def audio_block(value: dict[str, Any], *, explicit: bool = False) -> dict[str, Any]:
        data = value.get("data")
        if not isinstance(data, str) or not data or "://" in data or data.startswith("data:"):
            return value
        codec = value.get("format")
        expected = _FORMATS.get(codec, _MEDIA_TYPES.get(codec)) if isinstance(codec, str) else None
        if codec is not None and expected is None:
            return value
        return {**value, "data": reference(data, expected if explicit else None) or data}

    def replace(value: Any) -> Any:
        if isinstance(value, dict):
            fields = {key: replace(item) for key, item in value.items()}
            if value.get("type") == "input_audio" and isinstance(value.get("input_audio"), dict):
                fields["input_audio"] = audio_block(fields["input_audio"], explicit=True)
            if isinstance(value.get("audio"), dict) and ("transcript" in value["audio"] or "format" in value["audio"]):
                fields["audio"] = audio_block(fields["audio"])
            return fields
        if isinstance(value, (list, tuple)):
            return [replace(item) for item in value]
        if isinstance(value, str):
            if value.startswith(_REFERENCE):
                return copy_clip(value)
            if value.startswith("data:audio/"):
                header, _, data = value.partition(",")
                kind = _MEDIA_TYPES.get(header.removeprefix("data:").removesuffix(";base64"))
                if kind and header.endswith(";base64"):
                    # MLflow can label an OpenAI output as WAV even when it
                    # captured MP3 bytes. Its local spans carry native evidence.
                    return reference(data, kind if source is None else None) or value
            if (decoded := _json_content(value, ('"input_audio"', '"audio"', "data:audio/", _REFERENCE))) is not None:
                updated = replace(decoded)
                if updated != decoded:
                    return json.dumps(updated, ensure_ascii=False)
        return value

    spans = [
        span.model_copy(update={field: replace(getattr(span, field)) for field in ("inputs", "outputs", "attributes")})
        for span in trace.spans
    ]
    request, response = replace(trace.request), replace(trace.response)
    if not attachments:
        return trace, attachments
    return trace.model_copy(update={"spans": spans, "request": request, "response": response}), attachments


def prepare_trace(trace: Trace, source: TraceInfo | None) -> tuple[Trace, dict[str, bytes]]:
    return _extract(map_trace(trace), source)


async def record_trace_with_audio(
    store: EvalStore, principal: Principal, trace: Trace, *, source: TraceInfo | None = None
) -> Trace:
    trace, attachments = prepare_trace(trace, source)
    if attachments:
        return await store.record_trace(principal, trace, attachments=attachments)
    return await store.record_trace(principal, trace)
