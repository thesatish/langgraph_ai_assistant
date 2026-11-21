"""Agent Workflow Streamer converting LangGraph execution events and LLM tokens into SSE events."""

import asyncio
import json
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langgraph.graph.state import CompiledStateGraph

from app.core.logging import logger
from app.streaming.filter import ReasoningTokenFilter
from app.streaming.schemas import StreamEvent, StreamEventType


class AgentStreamer:
    """Orchestrates real-time streaming of LangGraph agent workflows and LLM generations."""

    def __init__(self) -> None:
        pass

    @staticmethod
    async def stream_llm_direct(
        llm: BaseChatModel,
        messages: List[BaseMessage],
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream pure LLM completion tokens with reasoning token suppression."""
        token_filter = ReasoningTokenFilter()
        accumulated_text: List[str] = []

        try:
            async for chunk in llm.astream(messages):
                raw_text = chunk.content if hasattr(chunk, "content") else str(chunk)
                if not raw_text:
                    continue

                for kind, text in token_filter.process_chunk(raw_text):
                    if kind == "status":
                        yield StreamEvent(
                            event=StreamEventType.REASONING_STATUS,
                            data={"status": text},
                        )
                    elif kind == "content":
                        accumulated_text.append(text)
                        yield StreamEvent(
                            event=StreamEventType.CONTENT_DELTA,
                            data={"token": text},
                        )

            # Flush any remaining lookahead buffer
            for kind, text in token_filter.flush():
                if kind == "content":
                    accumulated_text.append(text)
                    yield StreamEvent(
                        event=StreamEventType.CONTENT_DELTA,
                        data={"token": text},
                    )

            full_answer = "".join(accumulated_text).strip()
            yield StreamEvent(
                event=StreamEventType.FINAL_RESPONSE,
                data={"answer": full_answer},
            )
            yield StreamEvent(event=StreamEventType.DONE, data={"status": "completed"})

        except Exception as e:
            logger.error(f"Error in stream_llm_direct: {e}", exc_info=True)
            yield StreamEvent(
                event=StreamEventType.ERROR,
                data={"error": str(e), "type": type(e).__name__},
            )

    @staticmethod
    async def stream_agent_workflow(
        graph: CompiledStateGraph,
        initial_state: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Stream full LangGraph agent execution: node transitions, tool calls, reasoning status, and tokens."""
        token_filter = ReasoningTokenFilter()
        accumulated_tokens: List[str] = []
        conversation_id = initial_state.get("conversation_id", "unknown")
        user_id = initial_state.get("user_id", "unknown")

        # 1. Emit workflow start
        yield StreamEvent(
            event=StreamEventType.WORKFLOW_STARTED,
            data={
                "conversation_id": conversation_id,
                "user_id": user_id,
                "timestamp": time.time(),
            },
        )

        relevant_nodes = {
            "analyzer",
            "agent_node",
            "direct_answer_node",
            "tools",
            "synthesizer_node",
            "hitl_gate",
            "error_node",
        }

        try:
            async for event in graph.astream_events(initial_state, config=config, version="v2"):
                event_type = event.get("event")
                name = event.get("name", "")

                # A. Node Lifecycles (Chains corresponding to graph nodes)
                if event_type == "on_chain_start" and name in relevant_nodes:
                    yield StreamEvent(
                        event=StreamEventType.NODE_START,
                        data={"node": name, "status": "running"},
                    )

                elif event_type == "on_chain_end" and name in relevant_nodes:
                    output_data = event.get("data", {}).get("output", {})
                    # Sanitize output preview
                    preview = (
                        output_data.get("execution_status")
                        if isinstance(output_data, dict)
                        else "completed"
                    )
                    yield StreamEvent(
                        event=StreamEventType.NODE_END,
                        data={"node": name, "status": preview},
                    )

                # B. Tool Execution Events
                elif event_type == "on_tool_start":
                    tool_input = event.get("data", {}).get("input")
                    yield StreamEvent(
                        event=StreamEventType.TOOL_START,
                        data={
                            "tool": name,
                            "input": tool_input,
                            "status": "running",
                        },
                    )

                elif event_type == "on_tool_end":
                    tool_output = str(event.get("data", {}).get("output", ""))
                    # Emit citation events if this was a document search tool
                    if name == "document_search":
                        yield StreamEvent(
                            event=StreamEventType.CITATION,
                            data={"preview": tool_output[:250]},
                        )
                    yield StreamEvent(
                        event=StreamEventType.TOOL_END,
                        data={
                            "tool": name,
                            "output_preview": tool_output[:300] + ("..." if len(tool_output) > 300 else ""),
                            "status": "completed",
                        },
                    )

                elif event_type == "on_tool_error":
                    tool_err = str(event.get("data", {}).get("error", "Unknown error"))
                    yield StreamEvent(
                        event=StreamEventType.TOOL_ERROR,
                        data={"tool": name, "error": tool_err, "status": "failed"},
                    )

                # C. LLM Token Streaming & Reasoning Filter
                elif event_type == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk")
                    if chunk is not None:
                        content = chunk.content if hasattr(chunk, "content") else str(chunk)
                        if content:
                            for kind, text in token_filter.process_chunk(content):
                                if kind == "status":
                                    yield StreamEvent(
                                        event=StreamEventType.REASONING_STATUS,
                                        data={"status": text},
                                    )
                                elif kind == "content":
                                    accumulated_tokens.append(text)
                                    yield StreamEvent(
                                        event=StreamEventType.CONTENT_DELTA,
                                        data={"token": text},
                                    )

            # Flush lookahead buffer
            for kind, text in token_filter.flush():
                if kind == "content":
                    accumulated_tokens.append(text)
                    yield StreamEvent(
                        event=StreamEventType.CONTENT_DELTA,
                        data={"token": text},
                    )

            # Check if workflow was paused for HITL approval
            # Inspect graph checkpoint state if thread_id is configured
            if config and "configurable" in config and "thread_id" in config["configurable"]:
                thread_id = config["configurable"]["thread_id"]
                try:
                    state_snapshot = graph.get_state(config)
                    if state_snapshot and state_snapshot.next:
                        # Graph paused on interrupt / approval gate
                        yield StreamEvent(
                            event=StreamEventType.APPROVAL_REQUIRED,
                            data={
                                "conversation_id": conversation_id,
                                "next_nodes": state_snapshot.next,
                                "status": "interrupted_awaiting_approval",
                            },
                        )
                        yield StreamEvent(event=StreamEventType.DONE, data={"status": "interrupted"})
                        return
                except Exception as snap_err:
                    logger.debug(f"State snapshot check skipped: {snap_err}")

            # 4. Final Response Payload
            final_content = "".join(accumulated_tokens).strip()
            yield StreamEvent(
                event=StreamEventType.FINAL_RESPONSE,
                data={
                    "answer": final_content,
                    "conversation_id": conversation_id,
                    "status": "completed",
                },
            )
            yield StreamEvent(event=StreamEventType.DONE, data={"status": "completed"})

        except Exception as e:
            logger.error(f"Error streaming agent workflow: {e}", exc_info=True)
            yield StreamEvent(
                event=StreamEventType.ERROR,
                data={"error": str(e), "type": type(e).__name__},
            )
            yield StreamEvent(event=StreamEventType.DONE, data={"status": "failed"})

