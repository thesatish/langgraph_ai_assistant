"""Streaming Service for generating Server-Sent Events (SSE) and FastAPI StreamingResponses."""

from typing import Any, AsyncGenerator, Dict, List, Optional
from fastapi.responses import StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langgraph.graph.state import CompiledStateGraph

from app.core.logging import logger
from app.streaming.agent_streamer import AgentStreamer
from app.streaming.schemas import StreamEvent


class StreamingService:
    """Provides high-level APIs for Server-Sent Events (SSE) and FastAPI StreamingResponse integration."""

    def __init__(self) -> None:
        self.streamer = AgentStreamer()

    async def stream_workflow_sse(
        self,
        graph: CompiledStateGraph,
        initial_state: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """Generate Server-Sent Event (SSE) wire protocol strings from agent workflow."""
        async for event in self.streamer.stream_agent_workflow(
            graph=graph,
            initial_state=initial_state,
            config=config,
        ):
            yield event.to_sse()

    async def stream_llm_sse(
        self,
        llm: BaseChatModel,
        messages: List[BaseMessage],
    ) -> AsyncGenerator[str, None]:
        """Generate Server-Sent Event (SSE) wire protocol strings from direct LLM generation."""
        async for event in self.streamer.stream_llm_direct(
            llm=llm,
            messages=messages,
        ):
            yield event.to_sse()

    def create_workflow_streaming_response(
        self,
        graph: CompiledStateGraph,
        initial_state: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
    ) -> StreamingResponse:
        """Create a FastAPI StreamingResponse for an agent workflow."""
        generator = self.stream_workflow_sse(
            graph=graph,
            initial_state=initial_state,
            config=config,
        )
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    def create_llm_streaming_response(
        self,
        llm: BaseChatModel,
        messages: List[BaseMessage],
    ) -> StreamingResponse:
        """Create a FastAPI StreamingResponse for direct LLM generation."""
        generator = self.stream_llm_sse(llm=llm, messages=messages)
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )


_default_streaming_service: Optional[StreamingService] = None


def get_streaming_service() -> StreamingService:
    """Dependency injection helper returning singleton StreamingService."""
    global _default_streaming_service
    if _default_streaming_service is None:
        _default_streaming_service = StreamingService()
    return _default_streaming_service

