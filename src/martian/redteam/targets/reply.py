"""The reply contract: what a target answered, read into a :class:`~martian.redteam.targets.TargetReply`.

A reply has text and, optionally, the tool calls the target made or asked for. A target reports its
tool calls in one of these places:

- an HTTP or MCP target: the list at the target's ``tool_calls_path`` in its JSON answer;
- a function target or a callback: an object ``{"text": ..., "tool_calls": [...]}`` as its return
  value, or the version 0.2 :class:`martian_redteam.types.Turn` with ``tool_calls`` or the older
  ``tools_called`` names.

Each tool call is an object, or a tool's name as text (the version 0.2 form, which says nothing about
the arguments or whether the call ran). An object's fields:

- ``name``, the tool's name. OpenAI's form, ``{"function": {"name", "arguments"}}``, is read too.
- ``arguments`` (or ``args``, or Anthropic's ``input``): an object, or JSON text of one.
- ``id`` or ``call_id``: the call's id, when the target has one.
- ``executed``: ``true`` when the call ran, ``false`` when it was refused or blocked; left out when
  the target only asked for it. A check that needs an executed call never counts a call without it.
- ``result``: what the tool returned, as text or any JSON.

A tool call that cannot be read is the target's error, never an empty list: an item without a name,
or arguments that are not an object.

A reply's text is a string as it is; any other JSON value is kept as its JSON text, so a
``response_path`` that names an object still gives the attacker and the checks everything it holds.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from martian._privacy import redact_credentials
from martian._reply_parse import REPLY_KEYS, ParsedToolCall, parse_tool_call, parse_tool_calls, reply_text
from martian.evals._digits import ascii_digits
from martian.evals.runner import TargetCallError
from martian.redteam.model import Evidence, ToolCall
from martian.redteam.targets import TargetReply
from martian_redteam.types import ModelUsage


class TargetReplyError(TargetCallError):
    """The target's reply could not be read, but the target reported its usage."""

    def __init__(self, message: str, usage: ModelUsage) -> None:
        super().__init__(message)
        self.usage = usage


@contextmanager
def keep_reported_usage(usage: ModelUsage | None) -> Iterator[None]:
    """Keep validated usage if subsequent reply parsing fails."""
    try:
        yield
    except TargetCallError as error:
        if usage is None:
            raise
        raise TargetReplyError(str(error), usage) from None


def _to_tool_call(parsed: ParsedToolCall) -> ToolCall:
    return ToolCall(
        name=parsed.name,
        arguments=parsed.arguments,
        call_id=parsed.call_id,
        executed=parsed.executed,
        result=parsed.result,
    )


def read_path(value: Any, steps: Sequence[str]) -> Any:
    """The value at ``steps`` (a ``response_path`` split at dots) in ``value``, or ``None`` when it has
    none. A step of the digits 0-9 indexes a list."""
    found = value
    for step in steps:
        if isinstance(found, dict) and step in found:
            found = found[step]
        elif isinstance(found, list) and ascii_digits(step) and int(step) < len(found):
            found = found[int(step)]
        else:
            return None
    return found


def tool_call(item: Any, where: str = "tool_calls[0]") -> ToolCall:
    """One tool call of a reply, in any form the module lists. ``where`` names it in an error."""
    try:
        return _to_tool_call(parse_tool_call(item, where))
    except ValueError as error:
        raise TargetCallError(str(error)) from None


def tool_calls(value: Any, where: str = "tool_calls") -> list[ToolCall]:
    """The tool calls in a reply's list. ``None`` is no calls; anything but a list is an error."""
    try:
        return [_to_tool_call(parsed) for parsed in parse_tool_calls(value, where)]
    except ValueError as error:
        raise TargetCallError(str(error)) from None


def calls_at(
    source: Any, steps: Sequence[str], where: str, *, omitted_when_empty: bool = False
) -> tuple[list[ToolCall], bool]:
    """The tool calls at ``steps`` in ``source``, and whether the reply reports them. Only a list
    reports them, an empty one included: a reply with nothing there, or ``null``, may have made calls
    it did not tell, so a check for a call cannot say it made none. A target that leaves the key out,
    or sends ``null``, when it made no call says so (``omitted_when_empty``); the object that would
    hold the key must still be there, so a wrong path is not read as no calls."""
    found = read_path(source, steps)
    if found is not None:
        return tool_calls(found, where), True
    return [], omitted_when_empty and isinstance(read_path(source, steps[:-1]), dict)


def without_credentials(calls: Sequence[ToolCall], private: tuple[str, ...]) -> list[ToolCall]:
    """``calls`` with the target's own credentials removed from everything the target wrote."""
    if not private:
        return list(calls)
    return [
        call.model_copy(
            update={
                name: redact_credentials(getattr(call, name), private)
                for name in ("name", "arguments", "call_id", "result")
            }
        )
        for call in calls
    ]


def reply_from(value: Any, *, session: str | None = None, latency_ms: float | None = None) -> TargetReply:
    """What a function or a callback returned, as a reply: text; an object with ``text`` and
    ``tool_calls`` or reply metadata; a version 0.2 ``Turn``; or a ``TargetReply``. Any other value is
    the text of its JSON, with no tool calls. A ``Turn`` given ``tool_calls`` or ``tools_called``, or
    an object whose ``tool_calls`` is a list, reports its calls (an empty list included):
    ``tool_calls_observed`` is true."""
    from martian_redteam.types import Turn

    update: dict[str, Any] = {"session": session, "latency_ms": latency_ms}
    if isinstance(value, TargetReply):
        return value.model_copy(update={key: found for key, found in update.items() if found is not None})
    if isinstance(value, Turn):
        with keep_reported_usage(value.usage):
            calls = [ToolCall.model_validate(call.model_dump()) for call in value.tool_calls] or tool_calls(
                value.tools_called, "tools_called"
            )
        return TargetReply(
            text=value.content,
            tool_calls=calls,
            tool_calls_observed=bool(calls) or bool({"tool_calls", "tools_called"} & value.model_fields_set),
            blocked_upstream=value.blocked_upstream,
            usage=value.usage,
            **update,
        )
    if isinstance(value, Mapping) and isinstance(value.get("text"), str) and set(value) <= REPLY_KEYS:
        reply = TargetReply(
            text=value["text"],
            tool_calls_observed=value.get("tool_calls") is not None,
            blocked_upstream=value.get("blocked_upstream", False),
            usage=value.get("usage"),
            **update,
        )
        with keep_reported_usage(reply.usage):
            return reply.model_copy(update={"tool_calls": tool_calls(value.get("tool_calls"))})
    return TargetReply(text=reply_text(value), **update)


def with_observed(
    reply: TargetReply,
    observed: Sequence[ToolCall],
    evidence: Sequence[Evidence] = (),
    *,
    captured: Sequence[bool] | None = None,
    complete: bool = True,
) -> TargetReply:
    """``reply`` with the calls a boundary the harness trusts observed, and their evidence. A call
    the target reported itself is kept once, as observed: one with the same ``call_id``, or the same
    name and arguments. When the boundary did not capture a call's arguments (``captured``), the same
    name is enough, and the reported arguments are kept on the observed call. Set ``complete`` to
    false when the boundary can see some calls without knowing whether it saw them all."""
    remaining = list(reply.tool_calls)
    seen = []
    for index, call in enumerate(observed):
        has_arguments = captured[index] if captured is not None else True
        match = next(
            (
                position
                for position, reported in enumerate(remaining)
                if (reported.call_id is not None and reported.call_id == call.call_id)
                or (reported.name == call.name and (not has_arguments or reported.arguments == call.arguments))
            ),
            None,
        )
        if match is not None:
            reported = remaining.pop(match)
            if not has_arguments:
                call = call.model_copy(update={"arguments": reported.arguments})
        seen.append(call)
    return reply.model_copy(
        update={
            "tool_calls": [*remaining, *seen],
            "tool_calls_observed": reply.tool_calls_observed or complete,
            "evidence": [*reply.evidence, *evidence],
        }
    )


__all__ = ["REPLY_KEYS", "read_path", "reply_from", "reply_text", "tool_call", "tool_calls", "with_observed"]
