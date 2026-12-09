"""Shared parsing for structured target replies and tool-call entries.

Kept free of ``martian.evals`` imports so base ``martian-sdk`` installs (``martian_redteam``)
and the version 2 engine (``martian.redteam.targets.reply``) share one parser.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

BLOCKED_UPSTREAM = "blocked_upstream"
BLOCKED_UPSTREAM_REASON = "the gateway reported that it blocked the request upstream"
EMPTY_TARGET_REASON = "the target returned no text or tool calls"

REPLY_METADATA_KEYS = frozenset({BLOCKED_UPSTREAM, "usage"})
REPLY_KEYS = REPLY_METADATA_KEYS | {"text", "tool_calls"}
"""Keys accepted on a function's or callback's structured reply mapping."""


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """Normalized fields of one tool call before wrapping in ``ToolCall`` or ``ToolCallRecord``."""

    name: str
    arguments: dict[str, Any]
    call_id: str | None = None
    executed: bool | None = None
    result: str | None = None


def reply_text(value: Any) -> str:
    """The text of a reply value: a string as it is, anything else as JSON."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _parse_arguments(value: Any, where: str) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{where}: the arguments are not JSON") from None
    if not isinstance(value, dict):
        raise ValueError(f"{where}: the arguments are not an object")
    return value


def parse_tool_call(item: Any, where: str = "tool_calls[0]") -> ParsedToolCall:
    """Parse one tool call entry from a structured reply or HTTP/MCP payload."""
    if isinstance(item, str):
        if not item.strip():
            raise ValueError(f"{where} has no name")
        return ParsedToolCall(name=item, arguments={})
    if not isinstance(item, Mapping):
        raise ValueError(f"{where} is not an object or a tool's name")
    found = dict(item)
    if isinstance(found.get("function"), Mapping):  # OpenAI's form
        found = {**found, **found["function"]}
    name = found.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where} has no name")
    arguments = next((found[key] for key in ("arguments", "args", "input") if key in found), None)
    call_id = found.get("call_id", found.get("id"))
    executed = found.get("executed")
    if executed is not None and not isinstance(executed, bool):
        raise ValueError(f"{where}: executed is true, false or left out")
    result = found.get("result")
    return ParsedToolCall(
        name=name,
        arguments=_parse_arguments(arguments, where),
        call_id=None if call_id is None else str(call_id),
        executed=executed,
        result=None if result is None else reply_text(result),
    )


def parse_tool_calls(value: Any, where: str = "tool_calls") -> list[ParsedToolCall]:
    """Parse a reply's ``tool_calls`` list. ``None`` is no calls; anything but a list raises ``ValueError``."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{where} is not a list")
    return [parse_tool_call(item, f"{where}[{index}]") for index, item in enumerate(value)]
