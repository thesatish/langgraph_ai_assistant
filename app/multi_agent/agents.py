"""Specialized worker agents for Multi-Agent Architecture."""

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Tuple
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.multi_agent.schemas import AgentContribution, AgentRole
from app.multi_agent.state import MultiAgentState
from app.tools.registry import get_tool_registry

THINKING_PATTERN = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _clean_tokens(content: str) -> str:
    """Strip chain-of-thought XML tags from text."""
    if not isinstance(content, str):
        return str(content)
    cleaned = THINKING_PATTERN.sub("", content).strip()
    return cleaned if cleaned else content.strip()


async def _run_specialist_reasoning(
    role_name: str,
    system_prompt: str,
    tools: List[BaseTool],
    task_directive: str,
    context: str = "",
) -> Tuple[str, List[str]]:
    """Execute specialized agent reasoning, tool binding, and synthesis."""
    llm_factory = get_llm_factory()
    llm = llm_factory.create_resilient_llm()
    tools_used: List[str] = []

    prompt = f"Assigned Subtask:\n{task_directive}\n"
    if context:
        prompt += f"\nRelevant Background Context:\n{context}\n"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]

    try:
        if tools:
            llm_with_tools = llm.bind_tools(tools)
            tool_map = {t.name: t for t in tools}
            response = await llm_with_tools.ainvoke(messages)

            # If tools were requested, execute them and synthesize
            if hasattr(response, "tool_calls") and response.tool_calls:
                tool_messages = []
                for tc in response.tool_calls:
                    t_name = tc.get("name")
                    t_args = tc.get("args", {})
                    t_id = tc.get("id", "call_1")
                    if t_name in tool_map:
                        tools_used.append(t_name)
                        try:
                            t_out = await tool_map[t_name].ainvoke(t_args)
                        except Exception as e:
                            try:
                                t_out = tool_map[t_name].invoke(t_args)
                            except Exception as inner_e:
                                t_out = f"Error in {t_name}: {inner_e}"
                        tool_messages.append(
                            ToolMessage(
                                tool_call_id=t_id,
                                name=t_name,
                                content=str(t_out),
                            )
                        )
                # Second turn: synthesize findings with tool outputs
                messages.extend([response] + tool_messages)
                final_ai = await llm.ainvoke(messages)
                content = getattr(final_ai, "content", str(final_ai))
                return _clean_tokens(content), tools_used

            content = getattr(response, "content", str(response))
            return _clean_tokens(content), tools_used
        else:
            response = await llm.ainvoke(messages)
            content = getattr(response, "content", str(response))
            return _clean_tokens(content), tools_used

    except Exception as e:
        logger.error(f"[{role_name}] Execution failure: {e}", exc_info=True)
        return f"Specialist agent error ({role_name}): {e}", tools_used


# ----------------------------------------------------------------------
# 1. Research Agent Node
# ----------------------------------------------------------------------
async def research_agent_node(state: MultiAgentState) -> Dict[str, Any]:
    """Research Agent performs live web search and synthesizes public facts."""
    logger.info("[ResearchAgent] Starting public information retrieval.")
    tool_reg = get_tool_registry()
    tools = [
        t for t in [tool_reg.get_tool("web_search"), tool_reg.get_tool("text_summarizer")]
        if t is not None
    ]

    task = state.get("current_task") or f"Research topic: {state.get('topic')}"
    system_prompt = (
        "You are the specialized Research Agent on an elite AI intelligence team.\n"
        "Your role: Conduct targeted web searches, extract reliable external facts, "
        "and summarize external findings clearly. Cite URLs or publication dates where applicable."
    )

    output, tools_used = await _run_specialist_reasoning(
        role_name="ResearchAgent",
        system_prompt=system_prompt,
        tools=tools,
        task_directive=task,
        context=f"Overall Topic: {state.get('topic')}",
    )

    prior_findings = state.get("research_findings")
    combined_findings = f"{prior_findings}\n\n{output}" if prior_findings else output

    contribution = AgentContribution(
        agent=AgentRole.RESEARCH_AGENT.value,
        task_directive=task,
        summary_output=output[:300],
        tools_used=tools_used,
    ).model_dump()

    delegation_history = list(state.get("delegation_history", []))
    delegation_history.append(contribution)

    return {
        "research_findings": combined_findings,
        "delegation_history": delegation_history,
        "messages": [AIMessage(content=f"**[Research Agent]**\n{output}")],
    }


# ----------------------------------------------------------------------
# 2. Document Agent Node
# ----------------------------------------------------------------------
async def document_agent_node(state: MultiAgentState) -> Dict[str, Any]:
    """Document Agent performs RAG searches across uploaded PDFs."""
    logger.info("[DocumentAgent] Starting PDF document retrieval.")
    tool_reg = get_tool_registry()
    tools = [
        t for t in [tool_reg.get_tool("document_search"), tool_reg.get_tool("text_summarizer")]
        if t is not None
    ]

    task = state.get("current_task") or f"Extract document passages for: {state.get('topic')}"
    system_prompt = (
        "You are the specialized Document Agent on an elite AI intelligence team.\n"
        "Your role: Retrieve relevant chunks from uploaded PDFs, quote supporting passages, "
        "and provide exact document citations and page numbers. Ground all statements strictly on documents."
    )

    context = f"Topic: {state.get('topic')}\nAvailable Document IDs: {state.get('uploaded_document_ids', [])}"

    output, tools_used = await _run_specialist_reasoning(
        role_name="DocumentAgent",
        system_prompt=system_prompt,
        tools=tools,
        task_directive=task,
        context=context,
    )

    prior = state.get("document_findings")
    combined_findings = f"{prior}\n\n{output}" if prior else output

    contribution = AgentContribution(
        agent=AgentRole.DOCUMENT_AGENT.value,
        task_directive=task,
        summary_output=output[:300],
        tools_used=tools_used,
    ).model_dump()

    delegation_history = list(state.get("delegation_history", []))
    delegation_history.append(contribution)

    return {
        "document_findings": combined_findings,
        "delegation_history": delegation_history,
        "messages": [AIMessage(content=f"**[Document Agent]**\n{output}")],
    }


# ----------------------------------------------------------------------
# 3. Data Analyst Agent Node
# ----------------------------------------------------------------------
async def data_analyst_agent_node(state: MultiAgentState) -> Dict[str, Any]:
    """Data Analyst Agent performs calculations, Python scripts, and database queries."""
    logger.info("[DataAnalystAgent] Starting numerical analysis and data computation.")
    tool_reg = get_tool_registry()
    tools = [
        t for t in [
            tool_reg.get_tool("calculator"),
            tool_reg.get_tool("python_interpreter"),
            tool_reg.get_tool("database_search"),
        ]
        if t is not None
    ]

    task = state.get("current_task") or f"Analyze quantitative aspects of: {state.get('topic')}"
    system_prompt = (
        "You are the specialized Data Analyst Agent on an elite AI intelligence team.\n"
        "Your role: Perform mathematical calculations, run controlled Python data analyses, "
        "and query database records. Produce clear numerical summaries and analytical insights."
    )

    context = f"Topic: {state.get('topic')}\nUser ID: {state.get('user_id')}"

    output, tools_used = await _run_specialist_reasoning(
        role_name="DataAnalystAgent",
        system_prompt=system_prompt,
        tools=tools,
        task_directive=task,
        context=context,
    )

    prior = state.get("analysis_findings")
    combined_findings = f"{prior}\n\n{output}" if prior else output

    contribution = AgentContribution(
        agent=AgentRole.DATA_ANALYST_AGENT.value,
        task_directive=task,
        summary_output=output[:300],
        tools_used=tools_used,
    ).model_dump()

    delegation_history = list(state.get("delegation_history", []))
    delegation_history.append(contribution)

    return {
        "analysis_findings": combined_findings,
        "delegation_history": delegation_history,
        "messages": [AIMessage(content=f"**[Data Analyst Agent]**\n{output}")],
    }


# ----------------------------------------------------------------------
# 4. Writer Agent Node
# ----------------------------------------------------------------------
async def writer_agent_node(state: MultiAgentState) -> Dict[str, Any]:
    """Writer Agent consolidates specialist outputs into an executive research report."""
    logger.info("[WriterAgent] Consolidating findings into final research report.")

    task = state.get("current_task") or f"Synthesize final report for: {state.get('topic')}"
    system_prompt = (
        "You are the specialized Senior Writer Agent on an elite AI intelligence team.\n"
        "Your role: Consolidate the findings from the Research Agent, Document Agent, and Data Analyst Agent "
        "into a cohesive, polished, executive-ready technical report.\n"
        "Structure the report with:\n"
        "# Executive Summary\n"
        "## Key Findings\n"
        "## Quantitative & Analytical Insights\n"
        "## Document Grounding & Citations\n"
        "## Strategic Recommendations"
    )

    collected_context = (
        f"Topic: {state.get('topic')}\n\n"
        f"--- RESEARCH AGENT FINDINGS ---\n{state.get('research_findings') or 'None'}\n\n"
        f"--- DOCUMENT AGENT FINDINGS ---\n{state.get('document_findings') or 'None'}\n\n"
        f"--- DATA ANALYST FINDINGS ---\n{state.get('analysis_findings') or 'None'}"
    )

    output, tools_used = await _run_specialist_reasoning(
        role_name="WriterAgent",
        system_prompt=system_prompt,
        tools=[],  # Writer focuses strictly on synthesis and drafting
        task_directive=task,
        context=collected_context,
    )

    contribution = AgentContribution(
        agent=AgentRole.WRITER_AGENT.value,
        task_directive=task,
        summary_output=output[:300],
        tools_used=tools_used,
    ).model_dump()

    delegation_history = list(state.get("delegation_history", []))
    delegation_history.append(contribution)

    return {
        "writer_output": output,
        "final_answer": output,
        "delegation_history": delegation_history,
        "messages": [AIMessage(content=f"**[Writer Agent - Final Report]**\n{output}")],
    }

