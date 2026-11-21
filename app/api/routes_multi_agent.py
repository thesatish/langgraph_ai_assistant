"""Multi-Agent research workflow routes (Supervisor, Research, Document, Data Analyst, Writer)."""

import time
import uuid
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_current_user_id
from app.api.schemas import MultiAgentResearchRequest, MultiAgentResearchResponse
from app.core.logging import logger
from app.multi_agent.service import MultiAgentService, get_multi_agent_service

router = APIRouter(prefix="/multi-agent", tags=["Multi-Agent Workflow"])


@router.post("/research", response_model=MultiAgentResearchResponse)
async def run_multi_agent_research(
    request: MultiAgentResearchRequest,
    current_user_id: str = Depends(get_current_user_id),
    multi_agent_service: MultiAgentService = Depends(get_multi_agent_service),
) -> MultiAgentResearchResponse:
    """Execute a 5-agent specialized research workflow coordinated by a Supervisor."""
    start_time = time.time()
    user_id = request.user_id or current_user_id
    thread_id = request.thread_id or f"multi_{uuid.uuid4().hex[:12]}"

    logger.info(
        f"Starting multi-agent research for user '{user_id}' on topic: '{request.topic[:80]}'"
    )

    try:
        result = await multi_agent_service.run_workflow(
            topic=request.topic,
            user_id=user_id,
            conversation_id=thread_id,
            uploaded_document_ids=request.uploaded_document_ids,
        )
    except Exception as e:
        logger.error(f"Multi-agent research workflow failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Multi-agent research workflow encountered an error: {e}",
        )

    duration = round(time.time() - start_time, 3)

    contributions_data = [
        c.model_dump() if hasattr(c, "model_dump") else c
        for c in result.delegation_trail
    ]

    return MultiAgentResearchResponse(
        thread_id=thread_id,
        topic=request.topic,
        final_report=result.final_report,
        total_iterations=result.total_iterations,
        contributions=contributions_data,
        citations=[],
        structured_response=None,
        duration_seconds=duration,
    )
