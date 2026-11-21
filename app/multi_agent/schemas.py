"""Schemas and data models for Multi-Agent Architecture."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class AgentRole(str, Enum):
    """Specialized roles participating in the multi-agent system."""

    SUPERVISOR = "supervisor"
    RESEARCH_AGENT = "research_agent"
    DOCUMENT_AGENT = "document_agent"
    DATA_ANALYST_AGENT = "data_analyst_agent"
    WRITER_AGENT = "writer_agent"
    FINISH = "FINISH"


class SupervisorDecision(BaseModel):
    """Routing and delegation decision emitted by the Supervisor Agent."""

    next_agent: Literal[
        "research_agent",
        "document_agent",
        "data_analyst_agent",
        "writer_agent",
        "FINISH",
    ] = Field(description="The next specialized agent to execute, or 'FINISH' if complete.")
    task_directive: str = Field(
        description="Specific instructions and focus area for the assigned agent."
    )
    reasoning: str = Field(
        description="Justification for selecting this agent based on current progress."
    )


class AgentContribution(BaseModel):
    """Audit log entry capturing work done by an individual specialized agent."""

    agent: str = Field(description="Role of the contributing agent")
    task_directive: str = Field(description="Instructions received from supervisor")
    summary_output: str = Field(description="Summary of findings or results produced")
    tools_used: List[str] = Field(
        default_factory=list, description="Tools invoked during execution"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class MultiAgentWorkflowResult(BaseModel):
    """Consolidated output of a multi-agent orchestration session."""

    topic: str
    final_report: str
    delegation_trail: List[AgentContribution]
    total_iterations: int
    research_summary: Optional[str] = None
    document_summary: Optional[str] = None
    analysis_summary: Optional[str] = None
    writer_summary: Optional[str] = None

