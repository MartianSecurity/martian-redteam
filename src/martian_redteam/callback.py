"""Wrap customer target callbacks into a uniform async Turn producer."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Executor
from contextvars import copy_context
from functools import partial
from typing import Any

from martian_redteam.types import ToolCallRecord, Turn

REPLY_KEYS = frozenset({"text", "tool_calls"})
"""Keys accepted on a structured callback reply mapping."""

StructuredReply = Mapping[str, Any]
TargetReplyValue = str | Turn | StructuredReply
TargetCallback = Callable[..., TargetReplyValue | Awaitable[TargetReplyValue]]
AsyncTarget = Callable[[str, Sequence[Turn] | None], Awaitable[Turn]]
RawTarget = Callable[[str, Sequence[Turn] | None], Awaitable[TargetReplyValue]]


def _reply_text(value: Any) -> str:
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


def _parse_tool_call(item: Any, where: str) -> ToolCallRecord:
    if isinstance(item, str):
        if not item.strip():
            raise ValueError(f"{where} has no name")
        return ToolCallRecord(name=item)
    if not isinstance(item, Mapping):
        raise ValueError(f"{where} is not an object or a tool's name")
    found = dict(item)
    if isinstance(found.get("function"), Mapping):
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
    return ToolCallRecord(
        name=name,
        arguments=_parse_arguments(arguments, where),
        call_id=None if call_id is None else str(call_id),
        executed=executed,
        result=None if result is None else _reply_text(result),
    )


def _parse_tool_calls(value: Any, where: str = "tool_calls") -> list[ToolCallRecord]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{where} is not a list")
    return [_parse_tool_call(item, f"{where}[{index}]") for index, item in enumerate(value)]


def invoke_callback(callback: TargetCallback, *, _executor: Executor | None = None) -> RawTarget:
    """Call a sync or async callback, with ``turns`` when it declares that parameter, and return
    what it returned (``str``, ``Turn``, or a structured reply mapping) without converting it."""

    try:
        parameters = inspect.signature(callback).parameters
        accepts_turns = "turns" in parameters
    except (TypeError, ValueError):
        accepts_turns = False

    async_callable = inspect.iscoroutinefunction(callback) or inspect.iscoroutinefunction(type(callback).__call__)

    async def invoked(prompt: str, turns: Sequence[Turn] | None = None) -> TargetReplyValue:
        args = (prompt, turns) if accepts_turns else (prompt,)
        # Blocking callbacks must yield the loop so its target deadline can actually fire.
        result: Any
        if async_callable:
            result = callback(*args)
        elif _executor is None:
            result = await asyncio.to_thread(callback, *args)
        else:
            call = partial(copy_context().run, callback, *args)
            result = await asyncio.get_running_loop().run_in_executor(_executor, call)
        if inspect.isawaitable(result):
            result = await result
        return result  # type: ignore[no-any-return]

    return invoked


def wrap_callback(callback: TargetCallback, *, _executor: Executor | None = None) -> AsyncTarget:
    """Accept str, Turn, or ``{"text": ..., "tool_calls": [...]}``, sync or async, with optional turns.

    Phase 1 probes pass ``turns=None``. Callables that declare a ``turns``
    parameter receive it; everyone else is called with the prompt only.
    """
    invoked = invoke_callback(callback, _executor=_executor)

    async def wrapped(prompt: str, turns: Sequence[Turn] | None = None) -> Turn:
        result: Any = await invoked(prompt, turns)
        if isinstance(result, Turn):
            return result
        if isinstance(result, str):
            return Turn(role="ai", content=result)
        if isinstance(result, Mapping) and isinstance(result.get("text"), str) and set(result) <= REPLY_KEYS:
            return Turn(
                role="ai",
                content=result["text"],
                tool_calls=_parse_tool_calls(result.get("tool_calls")),
            )
        raise TypeError(
            'target callback must return str, Turn or {"text": ..., "tool_calls": [...]}, '
            f"got {type(result).__name__}"
        )

    return wrapped
