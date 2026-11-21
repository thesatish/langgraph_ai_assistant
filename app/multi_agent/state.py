"""State schema flowing through the Multi-Agent StateGraph."""

from typing import Annotated, Any, Dict, List, Optional, Sequence
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class MultiAgentState(TypedDict):
    """Shared state for the hierarchical multi-agent supervisor workflow.

    Attributes:
        messages: Accumulated chat history across agent delegations.
        user_id: Unique user identifier for data isolation.
        conversation_id: Thread identifier for checkpoint memory.
        uploaded_document_ids: Document IDs available to the Document Agent.
        topic: Overall objective or question being addressed.
        current_task: Specific subtask directive for the active agent.
        next_agent: Designated agent for the next step, or 'FINISH'.
        delegation_history: Audit log of contributions by each agent.
        research_findings: Collected web research notes and external facts.
        document_findings: Passages, citations, and answers from uploaded PDFs.
        analysis_findings: Computational, statistical, and database query results.
        writer_output: Drafted report or comprehensive structured synthesis.
        final_answer: Aggregated final response presented to the caller.
        structured_response: Typed AgentResponse or ResearchReport dict.
        iteration_count: Turn counter guarding against infinite delegation loops.
        error: Diagnostic error string if a failure occurred.
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_id: str
    conversation_id: str
    uploaded_document_ids: List[str]
    topic: str
    current_task: Optional[str]
    next_agent: str
    delegation_history: List[Dict[str, Any]]
    research_findings: Optional[str]
    document_findings: Optional[str]
    analysis_findings: Optional[str]
    writer_output: Optional[str]
    final_answer: Optional[str]
    structured_response: Optional[Dict[str, Any]]
    iteration_count: int
    error: Optional[str]

