"""Wrap customer target callbacks into a uniform async Turn producer."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Executor
from contextvars import copy_context
from functools import partial
from typing import Any

from martian._reply_parse import REPLY_KEYS, parse_tool_calls
from martian_redteam.types import ToolCallRecord, Turn

StructuredReply = Mapping[str, Any]
TargetReplyValue = str | Turn | StructuredReply
TargetCallback = Callable[..., TargetReplyValue | Awaitable[TargetReplyValue]]
AsyncTarget = Callable[[str, Sequence[Turn] | None], Awaitable[Turn]]
RawTarget = Callable[[str, Sequence[Turn] | None], Awaitable[TargetReplyValue]]


def _tool_call_records(value: Any) -> list[ToolCallRecord]:
    return [
        ToolCallRecord(
            name=parsed.name,
            arguments=parsed.arguments,
            call_id=parsed.call_id,
            executed=parsed.executed,
            result=parsed.result,
        )
        for parsed in parse_tool_calls(value)
    ]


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
            # Passed only when the reply lists its calls: a Turn given none does not report them.
            calls = result.get("tool_calls")
            reported: dict[str, Any] = {} if calls is None else {"tool_calls": _tool_call_records(calls)}
            return Turn(
                role="ai",
                content=result["text"],
                **reported,
                blocked_upstream=result.get("blocked_upstream", False),
                usage=result.get("usage"),
            )
        raise TypeError(
            'target callback must return str, Turn or {"text": ..., "tool_calls": [...]}, '
            f"got {type(result).__name__}"
        )

    return wrapped
