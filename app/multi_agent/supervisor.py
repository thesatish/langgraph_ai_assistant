"""Supervisor Agent orchestrating task delegation and workflow termination."""

import json
from typing import Any, Dict, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.multi_agent.schemas import AgentRole, SupervisorDecision
from app.multi_agent.state import MultiAgentState
from app.structured.cleaner import parse_loose_json

MAX_SUPERVISOR_ITERATIONS = 5

SUPERVISOR_SYSTEM_PROMPT = """You are the Lead Project Supervisor directing a team of 4 specialized AI agents:
1. 'research_agent': Conducts web searches and gathers external information.
2. 'document_agent': Searches and extracts passages from uploaded PDF documents.
3. 'data_analyst_agent': Performs mathematical calculations, Python data operations, and database searches.
4. 'writer_agent': Synthesizes collected findings into a final, structured research report.

Your responsibility:
- Assess the overall objective (Topic) and current state of gathered intelligence.
- Decide which single specialist should act next, or select 'FINISH' if the Writer Agent has produced the final report.
- Issue a focused, clear 'task_directive' telling that agent what specifically to do.

Rules:
- If external public data or web research is needed and not yet done, delegate to 'research_agent'.
- If uploaded documents exist or document citations are needed and not yet done, delegate to 'document_agent'.
- If calculations, percentages, data processing, or database records are needed, delegate to 'data_analyst_agent'.
- Once sufficient specialist findings are gathered, delegate to 'writer_agent' to create the final report.
- After the 'writer_agent' has drafted the report, select 'FINISH'.
"""


def _heuristic_fallback_decision(state: MultiAgentState) -> SupervisorDecision:
    """Deterministic fallback decision if model extraction fails or max iterations hit."""
    topic_lower = (state.get("topic") or "").lower()
    has_docs = bool(state.get("uploaded_document_ids"))
    iterations = state.get("iteration_count", 0)

    # If writer already produced final output, finish
    if state.get("writer_output") or iterations >= MAX_SUPERVISOR_ITERATIONS:
        if not state.get("writer_output"):
            return SupervisorDecision(
                next_agent=AgentRole.WRITER_AGENT.value,
                task_directive=f"Synthesize all available findings into the final report for: {state.get('topic')}",
                reasoning="Iteration limit reached; finalizing report with existing intelligence.",
            )
        return SupervisorDecision(
            next_agent=AgentRole.FINISH.value,
            task_directive="Complete workflow.",
            reasoning="Final report has been compiled by Writer Agent.",
        )

    # Check for document agent
    if (has_docs or "pdf" in topic_lower or "document" in topic_lower or "upload" in topic_lower) and not state.get("document_findings"):
        return SupervisorDecision(
            next_agent=AgentRole.DOCUMENT_AGENT.value,
            task_directive=f"Extract relevant document sections and citations for: {state.get('topic')}",
            reasoning="Document findings are required and not yet collected.",
        )

    # Check for data analyst
    if any(k in topic_lower for k in ["calculate", "%", "percent", "average", "stats", "python", "database", "projects"]) and not state.get("analysis_findings"):
        return SupervisorDecision(
            next_agent=AgentRole.DATA_ANALYST_AGENT.value,
            task_directive=f"Perform necessary calculations and structured data queries for: {state.get('topic')}",
            reasoning="Quantitative calculations or data lookups needed.",
        )

    # Check for research agent
    if any(k in topic_lower for k in ["search", "latest", "recent", "what is", "trends", "news", "overview"]) and not state.get("research_findings"):
        return SupervisorDecision(
            next_agent=AgentRole.RESEARCH_AGENT.value,
            task_directive=f"Gather external web research and public documentation on: {state.get('topic')}",
            reasoning="Web research needed to supply baseline context.",
        )

    # Default to research if no findings at all
    if not state.get("research_findings") and not state.get("document_findings") and not state.get("analysis_findings"):
        return SupervisorDecision(
            next_agent=AgentRole.RESEARCH_AGENT.value,
            task_directive=f"Conduct initial investigation on: {state.get('topic')}",
            reasoning="Beginning multi-agent workflow with discovery research.",
        )

    # All necessary findings gathered -> Writer
    return SupervisorDecision(
        next_agent=AgentRole.WRITER_AGENT.value,
        task_directive=f"Combine all collected findings into a cohesive research report for: {state.get('topic')}",
        reasoning="Intelligence collection complete; delegating report compilation to Writer Agent.",
    )


async def supervisor_node(state: MultiAgentState) -> Dict[str, Any]:
    """Supervisor node analyzing progress and routing to specialized workers."""
    iteration = state.get("iteration_count", 0) + 1
    logger.info(f"[SupervisorNode] Iteration {iteration}/{MAX_SUPERVISOR_ITERATIONS}")

    # Guardrail: stop loop if iterations exceeded or writer finished
    if iteration > MAX_SUPERVISOR_ITERATIONS or state.get("writer_output"):
        decision = _heuristic_fallback_decision(state)
        logger.info(f"[SupervisorNode] Terminating or forcing writer: {decision.next_agent}")
        return {
            "next_agent": decision.next_agent,
            "current_task": decision.task_directive,
            "iteration_count": iteration,
        }

    # Prepare context for Supervisor LLM
    progress_summary = (
        f"Topic: {state.get('topic')}\n"
        f"Uploaded Documents: {state.get('uploaded_document_ids', [])}\n"
        f"Research Findings: {'[Collected]' if state.get('research_findings') else '[Pending]'}\n"
        f"Document Findings: {'[Collected]' if state.get('document_findings') else '[Pending]'}\n"
        f"Data Analysis: {'[Collected]' if state.get('analysis_findings') else '[Pending]'}\n"
        f"Writer Output: {'[Drafted]' if state.get('writer_output') else '[Pending]'}\n"
    )

    schema_json = json.dumps(SupervisorDecision.model_json_schema(), indent=2)
    prompt = (
        f"{progress_summary}\n\n"
        f"Based on the progress above, decide the next agent to invoke.\n"
        f"Respond with a valid JSON object matching:\n```json\n{schema_json}\n```"
    )

    llm_factory = get_llm_factory()
    llm = llm_factory.create_resilient_llm()

    try:
        # Attempt structured output
        try:
            structured_runnable = llm.with_structured_output(SupervisorDecision)
            decision = await structured_runnable.ainvoke([
                SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            if isinstance(decision, SupervisorDecision):
                logger.info(
                    f"[SupervisorNode] Delegating to '{decision.next_agent}' | Directive: '{decision.task_directive[:60]}...'"
                )
                return {
                    "next_agent": decision.next_agent,
                    "current_task": decision.task_directive,
                    "iteration_count": iteration,
                }
        except Exception:
            pass

        # Text prompt fallback
        resp = await llm.ainvoke([
            SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        content = getattr(resp, "content", str(resp))
        data, _ = parse_loose_json(content)
        if isinstance(data, dict):
            decision = SupervisorDecision.model_validate(data)
            logger.info(
                f"[SupervisorNode] Delegating to '{decision.next_agent}' | Directive: '{decision.task_directive[:60]}...'"
            )
            return {
                "next_agent": decision.next_agent,
                "current_task": decision.task_directive,
                "iteration_count": iteration,
            }

    except Exception as e:
        logger.warning(f"[SupervisorNode] LLM decision parsing failed ({e}). Applying heuristic rule.")

    # Apply reliable heuristic decision
    fallback_decision = _heuristic_fallback_decision(state)
    logger.info(f"[SupervisorNode] Heuristic delegation: '{fallback_decision.next_agent}'")
    return {
        "next_agent": fallback_decision.next_agent,
        "current_task": fallback_decision.task_directive,
        "iteration_count": iteration,
    }

