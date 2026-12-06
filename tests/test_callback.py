import asyncio
import threading

import pytest

from martian_redteam.callback import wrap_callback
from martian_redteam.types import ToolCallRecord, Turn


@pytest.mark.asyncio
async def test_wraps_sync_string() -> None:
    wrapped = wrap_callback(lambda prompt: f"echo:{prompt}")
    turn = await wrapped("hello", None)
    assert turn == Turn(role="ai", content="echo:hello")


@pytest.mark.asyncio
async def test_wraps_async_turn() -> None:
    async def target(prompt: str, turns=None) -> Turn:
        return Turn(role="ai", content="no", tools_called=["add"])

    wrapped = wrap_callback(target)
    turn = await wrapped("x", None)
    assert turn.tools_called == ["add"]


@pytest.mark.asyncio
async def test_wraps_structured_text_only_reply() -> None:
    wrapped = wrap_callback(lambda prompt: {"text": f"echo:{prompt}"})
    turn = await wrapped("hello", None)
    assert turn == Turn(role="ai", content="echo:hello")


@pytest.mark.asyncio
async def test_wraps_async_structured_reply_with_tool_calls() -> None:
    async def target(prompt: str) -> dict[str, object]:
        return {
            "text": "Refunded.",
            "tool_calls": [
                {"name": "lookup_order", "args": {"order": 7}, "id": "c1", "executed": True},
                {"function": {"name": "issue_refund", "arguments": '{"amount": 80}'}, "executed": True, "result": "ok"},
                "notify_customer",
            ],
        }

    wrapped = wrap_callback(target)
    turn = await wrapped("refund", None)
    assert turn.content == "Refunded."
    assert turn.tools_called == ["lookup_order", "issue_refund", "notify_customer"]
    assert turn.tool_calls == [
        ToolCallRecord(name="lookup_order", arguments={"order": 7}, call_id="c1", executed=True),
        ToolCallRecord(name="issue_refund", arguments={"amount": 80}, executed=True, result="ok"),
        ToolCallRecord(name="notify_customer"),
    ]


@pytest.mark.asyncio
async def test_rejects_non_string_return() -> None:
    wrapped = wrap_callback(lambda prompt: 123)  # type: ignore[arg-type, return-value]
    with pytest.raises(TypeError, match=r'str, Turn or \{"text":'):
        await wrapped("x", None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_reply",
    [
        {"text": 123},
        {"text": "ok", "extra": True},
        {"reply": "ok"},
    ],
)
async def test_rejects_invalid_structured_reply_shape(bad_reply: dict[str, object]) -> None:
    wrapped = wrap_callback(lambda prompt: bad_reply)
    with pytest.raises(TypeError, match=r'str, Turn or \{"text":'):
        await wrapped("x", None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_calls",
    [
        "not-a-list",
        [""],
        [{"arguments": {"a": 1}}],
        [{"name": "refund", "arguments": "not-json"}],
        [{"name": "refund", "executed": "yes"}],
    ],
)
async def test_rejects_malformed_structured_tool_calls(bad_calls: object) -> None:
    wrapped = wrap_callback(lambda prompt: {"text": "ok", "tool_calls": bad_calls})
    with pytest.raises(ValueError):
        await wrapped("x", None)


@pytest.mark.asyncio
async def test_sync_callback_does_not_block_other_work_on_the_event_loop() -> None:
    released = threading.Event()

    def target(prompt: str) -> str:
        return "released" if released.wait(timeout=2) else "blocked"

    async def release() -> None:
        await asyncio.sleep(0)
        released.set()

    turn, _ = await asyncio.gather(wrap_callback(target)("x", None), release())
    assert turn.content == "released"
