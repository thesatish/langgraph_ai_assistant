"""Unit tests for Phase 11: Streaming Responses and Server-Sent Events (SSE).

Tests:
1. StreamEvent data models and SSE protocol formatting (to_sse, done_event, error_event).
2. ReasoningTokenFilter state machine suppressing <think>...</think> private chain-of-thought tokens.
3. Handling lookahead buffer when XML tags split across token chunks (<th + ink>).
4. Preserving regular '<' symbols (e.g. math 'x < 10') without suppression.
5. Direct LLM token streaming with token filtering (stream_llm_direct).
6. Agent workflow streaming capturing node transitions, tool invocations, and tokens.
7. StreamingService creating valid FastAPI StreamingResponses with SSE media type.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock
import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage

from app.streaming.agent_streamer import AgentStreamer
from app.streaming.filter import ReasoningTokenFilter
from app.streaming.schemas import (
    ReasoningStatusPayload,
    StreamEvent,
    StreamEventType,
    ToolStreamPayload,
)
from app.streaming.service import StreamingService


# =====================================================================
# 1. StreamEvent & SSE Wire Protocol Tests
# =====================================================================

def test_stream_event_sse_formatting():
    event = StreamEvent(
        event=StreamEventType.CONTENT_DELTA,
        data={"token": "Hello, world!"},
    )
    sse_text = event.to_sse()
    assert sse_text.startswith("event: token\n")
    assert 'data: {"token": "Hello, world!"}\n\n' in sse_text


def test_stream_event_done_and_error():
    done_str = StreamEvent.done_event()
    assert done_str == "event: done\ndata: [DONE]\n\n"

    error_str = StreamEvent.error_event("Model rate limited", code="RATE_LIMIT")
    assert "event: error\n" in error_str
    assert "Model rate limited" in error_str


# =====================================================================
# 2. ReasoningTokenFilter Tests (Suppression of Private Chain-of-Thought)
# =====================================================================

def test_reasoning_filter_no_thinking_tags():
    """Text without thinking tags should stream directly as content."""
    rf = ReasoningTokenFilter()
    events1 = rf.process_chunk("The quick brown fox ")
    events2 = rf.process_chunk("jumps over the lazy dog.")
    events3 = rf.flush()

    all_events = events1 + events2 + events3
    assert all(kind == "content" for kind, _ in all_events)
    full_text = "".join(text for _, text in all_events)
    assert full_text == "The quick brown fox jumps over the lazy dog."


def test_reasoning_filter_suppresses_private_think_tokens():
    """Thinking tokens must be suppressed while emitting semantic status."""
    rf = ReasoningTokenFilter()

    # Model emits: <think>Detailed secret chain of thought</think>The answer is 42.
    chunks = [
        "<think>",
        "Let me calculate ",
        "the secret formula ",
        "and reasoning steps. ",
        "</think>",
        "The answer ",
        "is 42.",
    ]

    all_emitted = []
    for c in chunks:
        all_emitted.extend(rf.process_chunk(c))
    all_emitted.extend(rf.flush())

    # Check that NO private thinking text leaked
    content_text = "".join(text for kind, text in all_emitted if kind == "content")
    assert "secret formula" not in content_text
    assert "reasoning steps" not in content_text
    assert "<think>" not in content_text
    assert "</think>" not in content_text
    assert content_text == "The answer is 42."

    # Check that high-level status events were emitted
    status_events = [text for kind, text in all_emitted if kind == "status"]
    assert len(status_events) >= 1
    assert any("formulating plan" in s.lower() for s in status_events)


def test_reasoning_filter_tag_split_across_chunks():
    """Tags arriving split across token chunk boundaries (<th + ink>)."""
    rf = ReasoningTokenFilter()
    chunks = [
        "<th",
        "ink>",
        "private thoughts here",
        "</th",
        "ink>",
        "Public answer",
    ]

    all_emitted = []
    for c in chunks:
        all_emitted.extend(rf.process_chunk(c))
    all_emitted.extend(rf.flush())

    content_text = "".join(text for kind, text in all_emitted if kind == "content")
    assert "private thoughts" not in content_text
    assert content_text == "Public answer"


def test_reasoning_filter_preserves_regular_less_than_symbols():
    """Regular mathematical '<' symbols must not be suppressed."""
    rf = ReasoningTokenFilter()
    chunks = ["Let x be a variable where x < 10 and y < 20."]

    all_emitted = []
    for c in chunks:
        all_emitted.extend(rf.process_chunk(c))
    all_emitted.extend(rf.flush())

    content_text = "".join(text for kind, text in all_emitted if kind == "content")
    assert "x < 10 and y < 20" in content_text


# =====================================================================
# 3. Direct LLM Streaming Tests
# =====================================================================

@pytest.mark.asyncio
async def test_stream_llm_direct():
    """Verify stream_llm_direct processes token stream, hides think tags, and completes."""
    mock_llm = MagicMock()

    async def mock_astream(messages):
        yield AIMessageChunk(content="<think>Computing sum</think>")
        yield AIMessageChunk(content="The sum ")
        yield AIMessageChunk(content="is 100.")

    mock_llm.astream = mock_astream

    streamer = AgentStreamer()
    events = []
    async for ev in streamer.stream_llm_direct(mock_llm, [HumanMessage(content="Add 50+50")]):
        events.append(ev)

    event_types = [e.event for e in events]
    assert StreamEventType.CONTENT_DELTA in event_types
    assert StreamEventType.FINAL_RESPONSE in event_types
    assert StreamEventType.DONE in event_types

    # Reconstruct streamed text
    text_tokens = [e.data["token"] for e in events if e.event == StreamEventType.CONTENT_DELTA]
    assert "".join(text_tokens) == "The sum is 100."


# =====================================================================
# 4. Agent Workflow Streaming Tests
# =====================================================================

@pytest.mark.asyncio
async def test_stream_agent_workflow():
    """Verify stream_agent_workflow dispatches node transitions, tool events, and tokens."""
    mock_graph = MagicMock()

    async def mock_astream_events(state, config=None, version="v2"):
        # 1. Node start: analyzer
        yield {"event": "on_chain_start", "name": "analyzer", "data": {}}
        yield {"event": "on_chain_end", "name": "analyzer", "data": {"output": {"execution_status": "routing"}}}

        # 2. Node start: agent_node
        yield {"event": "on_chain_start", "name": "agent_node", "data": {}}

        # 3. Tool execution
        yield {"event": "on_tool_start", "name": "calculator", "data": {"input": {"expression": "25 * 50"}}}
        yield {"event": "on_tool_end", "name": "calculator", "data": {"output": "1250"}}

        # 4. LLM response token stream
        yield {"event": "on_chat_model_stream", "name": "ChatOpenAI", "data": {"chunk": AIMessageChunk(content="The result is ")}}
        yield {"event": "on_chat_model_stream", "name": "ChatOpenAI", "data": {"chunk": AIMessageChunk(content="1250.")}}

        # 5. Node end: agent_node
        yield {"event": "on_chain_end", "name": "agent_node", "data": {"output": {"execution_status": "completed"}}}

    mock_graph.astream_events = mock_astream_events
    mock_graph.get_state = MagicMock(return_value=None)

    streamer = AgentStreamer()
    events = []
    async for ev in streamer.stream_agent_workflow(
        graph=mock_graph,
        initial_state={"conversation_id": "test-conv-stream", "user_id": "user-stream"},
    ):
        events.append(ev)

    types = [e.event for e in events]
    assert types[0] == StreamEventType.WORKFLOW_STARTED
    assert StreamEventType.NODE_START in types
    assert StreamEventType.TOOL_START in types
    assert StreamEventType.TOOL_END in types
    assert StreamEventType.CONTENT_DELTA in types
    assert StreamEventType.FINAL_RESPONSE in types
    assert types[-1] == StreamEventType.DONE

    # Verify tool payload
    tool_start_ev = next(e for e in events if e.event == StreamEventType.TOOL_START)
    assert tool_start_ev.data["tool"] == "calculator"
    assert tool_start_ev.data["input"] == {"expression": "25 * 50"}


# =====================================================================
# 5. Streaming Service & FastAPI Integration Tests
# =====================================================================

@pytest.mark.asyncio
async def test_streaming_service_sse_strings():
    """Verify StreamingService yields valid SSE text frames."""
    mock_llm = MagicMock()

    async def mock_astream(messages):
        yield AIMessageChunk(content="Streaming test token.")

    mock_llm.astream = mock_astream

    service = StreamingService()
    sse_frames = []
    async for frame in service.stream_llm_sse(mock_llm, [HumanMessage(content="Hi")]):
        sse_frames.append(frame)

    assert any(f.startswith("event: token\n") for f in sse_frames)
    assert any("Streaming test token." in f for f in sse_frames)


def test_streaming_service_create_fastapi_response():
    """Verify StreamingService creates a FastAPI StreamingResponse with SSE headers."""
    mock_graph = MagicMock()
    service = StreamingService()

    response = service.create_workflow_streaming_response(
        graph=mock_graph,
        initial_state={"conversation_id": "c1", "user_id": "u1"},
    )

    assert response.media_type == "text/event-stream"
    assert response.headers["Cache-Control"] == "no-cache"
    assert response.headers["Connection"] == "keep-alive"

