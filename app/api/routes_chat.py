"""Chat and conversational agent routes (Non-streaming, SSE Streaming, History, and HITL Resume)."""

import time
import uuid
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from app.agent.state import AgentState
from app.api.dependencies import (
    get_compiled_graph,
    get_current_user_id,
)
from app.api.schemas import (
    ChatHistoryResponse,
    ChatMessageItem,
    ChatRequest,
    ChatResponse,
    ChatResumeRequest,
)
from app.core.exceptions import RateLimitExceededError
from app.core.logging import logger
from app.hitl.schemas import ApprovalDecision, ApprovalStatus
from app.hitl.service import HITLService, get_hitl_service
from app.memory.service import MemoryService, get_memory_service
from app.observability.service import ObservabilityService, get_observability_service
from app.streaming.service import StreamingService, get_streaming_service

router = APIRouter(prefix="/chat", tags=["Conversational Agent"])


@router.post("", response_model=ChatResponse)
async def chat_turn(
    request: ChatRequest,
    current_user_id: str = Depends(get_current_user_id),
    graph: CompiledStateGraph = Depends(get_compiled_graph),
    memory_service: MemoryService = Depends(get_memory_service),
    observability_service: ObservabilityService = Depends(get_observability_service),
    hitl_service: HITLService = Depends(get_hitl_service),
) -> ChatResponse:
    """Execute a single non-streaming conversational agent turn with memory and tools."""
    start_time = time.time()
    user_id = request.user_id or current_user_id
    thread_id = request.thread_id or f"thread_{uuid.uuid4().hex[:12]}"

    # 1. Enforce Rate Limiting
    try:
        observability_service.enforce_rate_limit(client_id=user_id)
    except RateLimitExceededError as rle:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(rle),
        )

    # 2. Retrieve Long-Term Memory context
    memory_context = await memory_service.get_user_memory_context_for_prompt(
        user_id=user_id,
        query=request.message,
    )

    # 3. Formulate Initial State
    initial_state: AgentState = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": user_id,
        "conversation_id": thread_id,
        "intent": None,
        "confidence_score": 0.0,
        "route": None,
        "extracted_entities": {},
        "retrieved_context": None,
        "citations": [],
        "synthesized_response": None,
        "iteration_count": 0,
        "tool_call_history": [],
        "errors": [],
        "execution_time_seconds": 0.0,
        "active_retrieval_strategy": "similarity",
        "pending_sensitive_action": None,
        "approval_granted": None,
        "user_feedback": None,
    }

    config = {"configurable": {"thread_id": thread_id}}

    try:
        # 4. Invoke LangGraph Agent Graph
        final_state = await graph.ainvoke(initial_state, config=config)
    except Exception as e:
        logger.error(f"Error executing agent turn for thread '{thread_id}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent workflow encountered an error: {e}",
        )

    duration = round(time.time() - start_time, 3)

    # 5. Check if Agent Paused for HITL Interruption
    pending_approval = hitl_service.inspect_pending_interrupt(graph, thread_id)
    pending_dict = pending_approval.model_dump() if pending_approval else None

    # 6. Extract Final Response and Citations
    response_text = ""
    if final_state.get("synthesized_response"):
        response_text = str(final_state["synthesized_response"])
    else:
        # Retrieve the latest AI message
        messages = final_state.get("messages", [])
        for m in reversed(messages):
            if isinstance(m, AIMessage):
                response_text = str(m.content)
                break
        if not response_text and pending_approval:
            response_text = (
                f"Action requires confirmation: {pending_approval.description}"
            )

    citations = final_state.get("citations", [])
    if isinstance(citations, list):
        citations_data = [
            c if isinstance(c, dict) else (c.model_dump() if hasattr(c, "model_dump") else str(c))
            for c in citations
        ]
    else:
        citations_data = []

    # 7. Record Turn in Short-Term Memory
    try:
        await memory_service.short_term.record_turn(
            conversation_id=thread_id,
            user_id=user_id,
            last_message=response_text[:120],
        )
    except Exception as e:
        logger.warning(f"Failed to record turn metadata for thread '{thread_id}': {e}")

    # 8. Fetch Token Usage summary
    usage = observability_service.get_user_usage_summary(user_id)
    token_usage_dict = {
        "prompt_tokens": usage.total_prompt_tokens,
        "completion_tokens": usage.total_completion_tokens,
        "total_tokens": usage.total_tokens,
        "estimated_cost_usd": usage.total_cost_usd,
    }

    return ChatResponse(
        thread_id=thread_id,
        response=response_text,
        citations=citations_data,
        intent=final_state.get("intent"),
        execution_time_seconds=duration,
        pending_approval=pending_dict,
        token_usage=token_usage_dict,
    )


@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    current_user_id: str = Depends(get_current_user_id),
    graph: CompiledStateGraph = Depends(get_compiled_graph),
    streaming_service: StreamingService = Depends(get_streaming_service),
    observability_service: ObservabilityService = Depends(get_observability_service),
) -> StreamingResponse:
    """Stream agent execution events, reasoning status updates, and tokens via SSE."""
    user_id = request.user_id or current_user_id
    thread_id = request.thread_id or f"thread_{uuid.uuid4().hex[:12]}"

    try:
        observability_service.enforce_rate_limit(client_id=user_id)
    except RateLimitExceededError as rle:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(rle),
        )

    initial_state: AgentState = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": user_id,
        "conversation_id": thread_id,
        "intent": None,
        "confidence_score": 0.0,
        "route": None,
        "extracted_entities": {},
        "retrieved_context": None,
        "citations": [],
        "synthesized_response": None,
        "iteration_count": 0,
        "tool_call_history": [],
        "errors": [],
        "execution_time_seconds": 0.0,
        "active_retrieval_strategy": "similarity",
        "pending_sensitive_action": None,
        "approval_granted": None,
        "user_feedback": None,
    }

    config = {"configurable": {"thread_id": thread_id}}

    return streaming_service.create_workflow_streaming_response(
        graph=graph,
        initial_state=initial_state,
        config=config,
    )


@router.get("/history/{thread_id}", response_model=ChatHistoryResponse)
async def get_chat_history(
    thread_id: str,
    current_user_id: str = Depends(get_current_user_id),
    graph: CompiledStateGraph = Depends(get_compiled_graph),
    memory_service: MemoryService = Depends(get_memory_service),
) -> ChatHistoryResponse:
    """Retrieve full conversation message history for a given thread."""
    try:
        state_dict = await memory_service.short_term.get_state(
            graph=graph,
            conversation_id=thread_id,
            user_id=current_user_id if current_user_id != "default_user" else None,
        )
    except Exception as e:
        logger.warning(f"Error fetching state history for '{thread_id}': {e}")
        state_dict = {}

    messages_raw = state_dict.get("messages", [])
    chat_items: List[ChatMessageItem] = []

    for msg in messages_raw:
        if isinstance(msg, HumanMessage):
            chat_items.append(ChatMessageItem(role="user", content=str(msg.content)))
        elif isinstance(msg, AIMessage):
            chat_items.append(ChatMessageItem(role="assistant", content=str(msg.content)))
        elif isinstance(msg, ToolMessage):
            chat_items.append(ChatMessageItem(role="tool", content=str(msg.content)))
        elif isinstance(msg, dict):
            chat_items.append(
                ChatMessageItem(
                    role=msg.get("role", "unknown"),
                    content=str(msg.get("content", "")),
                )
            )

    return ChatHistoryResponse(
        thread_id=thread_id,
        user_id=current_user_id,
        messages=chat_items,
        total=len(chat_items),
    )


@router.post("/resume", response_model=ChatResponse)
async def resume_agent_turn(
    request: ChatResumeRequest,
    current_user_id: str = Depends(get_current_user_id),
    graph: CompiledStateGraph = Depends(get_compiled_graph),
    hitl_service: HITLService = Depends(get_hitl_service),
    observability_service: ObservabilityService = Depends(get_observability_service),
) -> ChatResponse:
    """Resume a paused Human-in-the-Loop workflow with user approval or rejection."""
    start_time = time.time()
    user_id = request.user_id or current_user_id

    # 1. Inspect if thread actually has a pending interrupt
    pending_request = hitl_service.inspect_pending_interrupt(graph, request.thread_id)
    if not pending_request:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Thread '{request.thread_id}' has no pending action waiting for approval.",
        )

    # 2. Formulate Approval Decision
    decision = ApprovalDecision(
        request_id=pending_request.request_id,
        approved=request.approved,
        reviewer=request.reviewer or user_id,
        reason=request.reason or ("Approved by user" if request.approved else "Rejected by user"),
    )

    # 3. Log audit record
    new_status = ApprovalStatus.APPROVED if request.approved else ApprovalStatus.REJECTED
    hitl_service.log_audit_record(
        request=pending_request,
        status=new_status,
        decision=decision,
    )

    # 4. Resume workflow via Command(resume=decision)
    try:
        final_state = await hitl_service.resume_workflow(
            graph=graph,
            thread_id=request.thread_id,
            decision=decision,
        )
    except Exception as e:
        logger.error(f"Error resuming thread '{request.thread_id}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to resume interrupted workflow: {e}",
        )

    duration = round(time.time() - start_time, 3)

    # 5. Extract response
    response_text = ""
    if final_state.get("synthesized_response"):
        response_text = str(final_state["synthesized_response"])
    else:
        messages = final_state.get("messages", [])
        for m in reversed(messages):
            if isinstance(m, AIMessage):
                response_text = str(m.content)
                break

    # 6. Check if another interrupt was triggered
    next_pending = hitl_service.inspect_pending_interrupt(graph, request.thread_id)
    next_pending_dict = next_pending.model_dump() if next_pending else None

    usage = observability_service.get_user_usage_summary(user_id)
    token_usage_dict = {
        "prompt_tokens": usage.total_prompt_tokens,
        "completion_tokens": usage.total_completion_tokens,
        "total_tokens": usage.total_tokens,
        "estimated_cost_usd": usage.total_cost_usd,
    }

    return ChatResponse(
        thread_id=request.thread_id,
        response=response_text,
        citations=final_state.get("citations", []),
        intent=final_state.get("intent"),
        execution_time_seconds=duration,
        pending_approval=next_pending_dict,
        token_usage=token_usage_dict,
    )

