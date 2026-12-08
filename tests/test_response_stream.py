"""The agent must return the same Responses output whether a model's message
content is a plain string or a list of content blocks (reasoning + text)."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from app.utils import message_text, process_agent_astream_events

BLOCKS = [
    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking..."}]},
    {"type": "text", "text": "$1,577 million", "index": 1},
]


@pytest.mark.parametrize(
    "content, expected",
    [
        ("plain", "plain"),
        (BLOCKS, "$1,577 million"),
        ([{"type": "text", "text": "a"}, "b", {"type": "text", "text": "c"}], "abc"),
        ([{"type": "reasoning", "summary": []}], ""),
        (None, ""),
    ],
)
def test_message_text(content, expected):
    assert message_text(content) == expected


def _collect(events):
    async def stream():
        for event in events:
            yield event

    async def run():
        return [e async for e in process_agent_astream_events(stream())]

    return asyncio.run(run())


def _final_text(output_events) -> str:
    done = [e for e in output_events if e.type == "response.output_item.done"]
    item = done[-1].item
    return "".join(part["text"] for part in item["content"])


@pytest.mark.parametrize("content", ["$1,577 million", BLOCKS])
def test_final_message_from_string_or_blocks(content):
    message = AIMessage(content=content, id="msg_1")
    events = _collect([("updates", {"agent": {"messages": [message]}})])
    assert _final_text(events) == "$1,577 million"
    assert message.content == content  # graph state keeps the original (reasoning included)


def test_stream_deltas_skip_reasoning_chunks():
    chunks = [
        AIMessageChunk(content=[{"type": "reasoning", "summary": [], "index": 0}], id="msg_1"),
        AIMessageChunk(content=[{"type": "text", "text": "$1,577", "index": 1}], id="msg_1"),
        AIMessageChunk(content=" million", id="msg_1"),
    ]
    events = _collect([("messages", (chunk, {})) for chunk in chunks])
    assert [e.delta for e in events] == ["$1,577", " million"]
