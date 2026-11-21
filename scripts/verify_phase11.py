"""End-to-End Verification Script for Phase 11: Streaming Responses and SSE.

Demonstrates:
1. Server-Sent Events (SSE) standard protocol serialization.
2. Suppression of internal reasoning tokens (<think>...</think>) while emitting semantic reasoning status.
3. Real-time streaming of LangGraph agent workflow:
   - Node entry/exit transitions
   - Tool execution status (name, arguments, output preview, latency)
   - Incremental response token stream
   - Document citation events
   - Final structured answer payload and [DONE] marker.
4. FastAPI StreamingResponse generation with 'text/event-stream' headers.
"""

import asyncio
from pathlib import Path
import sys
from unittest.mock import MagicMock

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessageChunk, HumanMessage

from app.streaming.agent_streamer import AgentStreamer
from app.streaming.filter import ReasoningTokenFilter
from app.streaming.schemas import StreamEvent, StreamEventType
from app.streaming.service import StreamingService


async def run_verification() -> bool:
    print("=" * 70)
    print("PHASE 11: STREAMING RESPONSES AND SSE VERIFICATION PIPELINE")
    print("=" * 70)

    # 1. SSE Protocol Formatting
    print("\n[1/5] Testing SSE Protocol Wire Formatting...")
    sample_ev = StreamEvent(
        event=StreamEventType.CONTENT_DELTA,
        data={"token": "Hello"},
    )
    sse_output = sample_ev.to_sse()
    done_output = StreamEvent.done_event()
    assert sse_output.startswith("event: token\n")
    assert 'data: {"token": "Hello"}\n\n' in sse_output
    assert done_output == "event: done\ndata: [DONE]\n\n"
    print(f"  ✓ Sample SSE Frame:\n{sse_output.strip()}")
    print(f"  ✓ Terminal SSE Frame: {done_output.strip()}")

    # 2. ReasoningTokenFilter
    print("\n[2/5] Testing Private Chain-of-Thought (<think>) Suppression...")
    filter_engine = ReasoningTokenFilter()
    raw_stream = [
        "<think>",
        "The user is asking for 25% of 5000. ",
        "Formula is 5000 * 0.25 = 1250. ",
        "I will confirm the calculation steps internally. ",
        "</think>",
        "25% of 5,000 ",
        "is 1,250.",
    ]

    filtered_events = []
    for chunk in raw_stream:
        filtered_events.extend(filter_engine.process_chunk(chunk))
    filtered_events.extend(filter_engine.flush())

    content_tokens = [txt for kind, txt in filtered_events if kind == "content"]
    status_updates = [txt for kind, txt in filtered_events if kind == "status"]
    reconstructed_answer = "".join(content_tokens).strip()

    assert "secret" not in reconstructed_answer
    assert "Formula is" not in reconstructed_answer
    assert "<think>" not in reconstructed_answer
    assert "</think>" not in reconstructed_answer
    assert reconstructed_answer == "25% of 5,000 is 1,250."
    print(f"  ✓ Suppressed all private reasoning tokens inside <think>...</think>")
    print(f"  ✓ Emitted semantic status updates: {status_updates}")
    print(f"  ✓ Reconstructed public answer: '{reconstructed_answer}'")

    # 3. Direct LLM Streaming
    print("\n[3/5] Testing Direct LLM Streaming (stream_llm_direct)...")
    mock_llm = MagicMock()

    async def mock_astream(messages):
        yield AIMessageChunk(content="<think>Step 1</think>")
        yield AIMessageChunk(content="LangGraph ")
        yield AIMessageChunk(content="is an agentic framework.")

    mock_llm.astream = mock_astream
    streamer = AgentStreamer()

    llm_events = []
    async for ev in streamer.stream_llm_direct(mock_llm, [HumanMessage(content="Explain LangGraph")]):
        llm_events.append(ev)

    event_types = [e.event for e in llm_events]
    assert StreamEventType.CONTENT_DELTA in event_types
    assert StreamEventType.FINAL_RESPONSE in event_types
    assert StreamEventType.DONE in event_types
    print(f"  ✓ Streamed {len(llm_events)} events from LLM generator (Final: '{llm_events[-2].data.get('answer')}')")

    # 4. Agent Workflow Streaming (Nodes, Tools, Citations, Tokens)
    print("\n[4/5] Testing End-to-End Agent Workflow Streaming...")
    mock_graph = MagicMock()

    async def mock_graph_stream_events(state, config=None, version="v2"):
        # Node 1: analyzer
        yield {"event": "on_chain_start", "name": "analyzer", "data": {}}
        yield {"event": "on_chain_end", "name": "analyzer", "data": {"output": {"execution_status": "routing"}}}

        # Node 2: agent_node
        yield {"event": "on_chain_start", "name": "agent_node", "data": {}}

        # Tool Call: document_search
        yield {
            "event": "on_tool_start",
            "name": "document_search",
            "data": {"input": {"query": "attention mechanism"}},
        }
        yield {
            "event": "on_tool_end",
            "name": "document_search",
            "data": {"output": "Found passage in attention.pdf page 3: Scaled dot-product attention."},
        }

        # LLM streaming tokens
        yield {"event": "on_chat_model_stream", "name": "ChatOpenAI", "data": {"chunk": AIMessageChunk(content="<think>Formulating answer</think>")}}
        yield {"event": "on_chat_model_stream", "name": "ChatOpenAI", "data": {"chunk": AIMessageChunk(content="According to the uploaded documents, ")}}
        yield {"event": "on_chat_model_stream", "name": "ChatOpenAI", "data": {"chunk": AIMessageChunk(content="attention mechanisms compute scaled dot products [Source: attention.pdf, Page: 3].")}}

        # Node 3: synthesizer_node
        yield {"event": "on_chain_end", "name": "agent_node", "data": {"output": {"execution_status": "completed"}}}

    mock_graph.astream_events = mock_graph_stream_events
    mock_graph.get_state = MagicMock(return_value=None)

    workflow_events = []
    async for ev in streamer.stream_agent_workflow(
        graph=mock_graph,
        initial_state={"conversation_id": "conv-demo-stream", "user_id": "user-demo"},
    ):
        workflow_events.append(ev)

    wf_types = [e.event for e in workflow_events]
    assert wf_types[0] == StreamEventType.WORKFLOW_STARTED
    assert StreamEventType.NODE_START in wf_types
    assert StreamEventType.TOOL_START in wf_types
    assert StreamEventType.TOOL_END in wf_types
    assert StreamEventType.CITATION in wf_types
    assert StreamEventType.CONTENT_DELTA in wf_types
    assert StreamEventType.FINAL_RESPONSE in wf_types
    assert wf_types[-1] == StreamEventType.DONE

    print(f"  ✓ Successfully streamed workflow lifecycle with {len(workflow_events)} events:")
    for ev in workflow_events[:8]:
        print(f"    - Event: {ev.event.value:<18} Data: {str(ev.data)[:60]}...")

    # 5. StreamingService & FastAPI StreamingResponse Integration
    print("\n[5/5] Testing StreamingService & FastAPI StreamingResponse...")
    service = StreamingService()
    fastapi_resp = service.create_workflow_streaming_response(
        graph=mock_graph,
        initial_state={"conversation_id": "conv-1", "user_id": "u-1"},
    )
    assert fastapi_resp.media_type == "text/event-stream"
    assert fastapi_resp.headers["Cache-Control"] == "no-cache"
    assert fastapi_resp.headers["Connection"] == "keep-alive"
    assert fastapi_resp.headers["X-Accel-Buffering"] == "no"
    print(f"  ✓ FastAPI StreamingResponse created: media_type='{fastapi_resp.media_type}', headers={dict(fastapi_resp.headers)}")

    print("\n" + "=" * 70)
    print("ALL STREAMING RESPONSES AND SSE FEATURES VERIFIED SUCCESSFULLY!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = asyncio.run(run_verification())
    sys.exit(0 if success else 1)

