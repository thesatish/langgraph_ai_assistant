"""Service for synthesizing type-safe Pydantic agent responses, research reports, and fact extractions."""

import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.state import AgentState
from app.core.logging import logger
from app.structured.extractor import get_structured_extractor
from app.structured.schemas import (
    AgentResponse,
    FactExtractionResult,
    ResearchReport,
    SourceCitation,
)

CITATION_REGEX = re.compile(r"\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]", re.IGNORECASE)
SENSITIVE_TOOLS = {"send_email", "database_mutation", "external_action"}


class StructuredOutputService:
    """Orchestrates structured data synthesis, citation normalization, and schema validation."""

    def __init__(self) -> None:
        self.extractor = get_structured_extractor()

    def extract_sources_from_state(self, state: AgentState) -> List[Dict[str, Any]]:
        """Extract and deduplicate source citations from retrieved chunks and answer citations."""
        sources: List[Dict[str, Any]] = []
        seen_keys = set()

        # 1. Extract from retrieved documents in state
        retrieved_docs = state.get("retrieved_documents", [])
        for doc in retrieved_docs:
            meta = doc.get("metadata", {})
            source_name = meta.get("source") or meta.get("document_id") or "Uploaded Document"
            page = meta.get("page")
            key = (source_name, page)
            if key not in seen_keys:
                seen_keys.add(key)
                citation = SourceCitation(
                    document_name=source_name,
                    page_number=int(page) if page is not None and str(page).isdigit() else None,
                    snippet=doc.get("content", "")[:200].strip(),
                    score=float(doc.get("score", 0.85)) if doc.get("score") is not None else None,
                )
                sources.append(citation.model_dump())

        # 2. Extract from explicit inline citations in final_answer text
        answer_text = state.get("final_answer", "")
        if answer_text:
            for match in CITATION_REGEX.finditer(answer_text):
                doc_name = match.group(1).strip()
                page_num = int(match.group(2).strip())
                key = (doc_name, page_num)
                if key not in seen_keys:
                    seen_keys.add(key)
                    sources.append(
                        SourceCitation(
                            document_name=doc_name,
                            page_number=page_num,
                            snippet=None,
                            score=0.95,
                        ).model_dump()
                    )

        return sources

    def calculate_confidence(self, state: AgentState) -> float:
        """Estimate answer confidence score (0.0 to 1.0) based on execution signals and grounding."""
        status = state.get("execution_status", "")
        if status == "failed" or state.get("error"):
            return 0.1

        if status == "rejected":
            return 0.5

        # Check intent
        intermediate = state.get("intermediate_results", {})
        intent = intermediate.get("intent", "direct_answer")

        # Document RAG grounding score
        if intent == "document_rag":
            retrieved = state.get("retrieved_documents", [])
            if not retrieved:
                return 0.35  # Question asked about docs but nothing retrieved
            scores = [float(d.get("score", 0.75)) for d in retrieved if d.get("score") is not None]
            if scores:
                avg_score = sum(scores) / len(scores)
                return max(0.5, min(0.98, round(avg_score, 2)))
            return 0.88

        # Tool execution score
        if intent == "tool_call":
            selected = state.get("selected_tools", [])
            # Check if any tool had an error in messages
            for msg in state.get("messages", []):
                if isinstance(msg, ToolMessage) and "error" in msg.content.lower():
                    return 0.4
            return 0.95 if selected else 0.85

        # Direct answer conversational score
        return 0.92

    def build_agent_response(self, state: AgentState) -> AgentResponse:
        """Construct and validate a standard AgentResponse Pydantic model from AgentState."""
        final_answer = state.get("final_answer")
        if not final_answer:
            # Fallback to last AIMessage if final_answer wasn't set yet
            for msg in reversed(state.get("messages", [])):
                if isinstance(msg, AIMessage) and msg.content:
                    final_answer = msg.content
                    break
        if not final_answer:
            final_answer = "No response was generated."

        intermediate = state.get("intermediate_results", {})
        intent = intermediate.get("intent", "direct_answer")
        tools_used = list(state.get("selected_tools", []))
        sources = self.extract_sources_from_state(state)
        confidence = self.calculate_confidence(state)

        # Check if sensitive action or approval occurred
        requires_approval = bool(
            state.get("pending_approval")
            or any(t in SENSITIVE_TOOLS for t in tools_used)
        )

        return AgentResponse(
            answer=final_answer,
            intent=intent,
            tools_used=tools_used,
            sources=sources,
            confidence=confidence,
            requires_human_approval=requires_approval,
            execution_status=state.get("execution_status", "completed"),
            conversation_id=state.get("conversation_id"),
        )

    async def generate_structured_report(
        self,
        topic_or_query: str,
        context: Optional[str] = None,
    ) -> ResearchReport:
        """Generate an executive ResearchReport schema using the structured extraction engine."""
        prompt = f"Topic / Objective:\n{topic_or_query}\n"
        if context:
            prompt += f"\nSupporting Evidentiary Context:\n{context}\n"

        system_prompt = (
            "You are a Senior Principal Research Scientist. Generate a comprehensive, "
            "rigorous research report with executive summary, prioritized findings, "
            "methodology, and objective limitations."
        )

        return await self.extractor.extract_with_llm(
            schema=ResearchReport,
            prompt=prompt,
            system_prompt=system_prompt,
        )

    async def extract_facts(self, text: str) -> FactExtractionResult:
        """Extract structured facts, named entities, and temporal expressions from text."""
        prompt = f"Extract all discrete factual assertions, named entities, and temporal references from:\n\n{text}"
        system_prompt = "You are an information extraction system. Parse the text into structured facts and entities."

        return await self.extractor.extract_with_llm(
            schema=FactExtractionResult,
            prompt=prompt,
            system_prompt=system_prompt,
        )


# Global singleton instance
_service: Optional[StructuredOutputService] = None


def get_structured_output_service() -> StructuredOutputService:
    """Dependency injection helper returning singleton StructuredOutputService."""
    global _service
    if _service is None:
        _service = StructuredOutputService()
    return _service

