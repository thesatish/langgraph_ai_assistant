"""LangGraph Agent State definition and message reducers."""

from typing import Annotated, Any, Dict, List, Optional, Sequence
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Core state schema flowing through LangGraph nodes.

    Attributes:
        messages: Sequence of chat messages, accumulated using `add_messages` reducer.
        user_id: Unique identifier of the authenticated user.
        conversation_id: Thread/session identifier for short-term checkpoint memory.
        uploaded_document_ids: List of document IDs associated with the session.
        retrieved_documents: Chunks retrieved by RAG nodes for grounding.
        selected_tools: Tools identified by planner or router for execution.
        execution_status: Current execution status (e.g. idle, routing, running_tools, awaiting_approval, finished, error).
        intermediate_results: Dict storing outputs from intermediate subgraphs or tools.
        final_answer: Final synthesized string response.
        error: Error description if a failure occurred.
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_id: str
    conversation_id: str
    uploaded_document_ids: List[str]
    retrieved_documents: List[Dict[str, Any]]
    selected_tools: List[str]
    execution_status: str
    intermediate_results: Dict[str, Any]
    pending_approval: Optional[Dict[str, Any]]
    final_answer: Optional[str]
    structured_response: Optional[Dict[str, Any]]
    error: Optional[str]

