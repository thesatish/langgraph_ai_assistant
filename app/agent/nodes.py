"""LangGraph Agent Nodes for intelligent analysis, tool calling, direct answering, and synthesis."""

import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from app.agent.state import AgentState
from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.tools.registry import get_tool_registry

# Clean <think>...</think> tags emitted by reasoning models like Qwen3
THINKING_PATTERN = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

SYSTEM_PROMPT = """You are an intelligent, production-ready AI Research Assistant.
You assist users with general knowledge, research, calculations, date/time, and document RAG questions.
Guidelines:
- When a user asks a mathematical calculation, percentage, or arithmetic, use the 'calculator' tool.
- When a user asks for current time, dates, weekdays, or date arithmetic, use the 'datetime_tool'.
- When a user asks questions about uploaded documents, PDFs, or specific pages, use the 'document_search' tool and cite the document filename and page number.
- If the uploaded documents do not contain sufficient information, explicitly state that the documents do not contain sufficient information. Never fabricate document citations.
- When a user asks to send an email, dispatch a notification, or share a report via email, use the 'send_email' tool.
- When a user asks to modify, update, insert, or delete research records in the database, use the 'database_mutation' tool.
- When a user asks to execute external actions, deploy services, or trigger webhooks, use the 'external_action' tool.
- For general knowledge and conceptual explanations, answer directly, concisely, and accurately.
- Base your answers strictly on verified information.
"""


def _clean_reasoning_tokens(content: str) -> str:
    """Strip internal chain-of-thought XML tags from user-facing output."""
    if not isinstance(content, str):
        return str(content)
    cleaned = THINKING_PATTERN.sub("", content).strip()
    return cleaned if cleaned else content.strip()


def analyze_intent(text: str, has_documents: bool = False) -> Dict[str, Any]:
    """Rule-based semantic intent classifier for fast, deterministic routing."""
    lower = text.lower().strip()

    # 1. Weather detection
    weather_patterns = [
        r"\bweather\b",
        r"\btemperature in\b",
        r"\bforecast in\b",
    ]
    for pattern in weather_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["weather_tool"],
                "reasoning": "Detected meteorological or weather inquiry.",
            }

    # 2. Long-term memory management detection
    memory_patterns = [
        r"\bremember that\b",
        r"\bsave to (?:my )?memory\b",
        r"\bstore in (?:my )?memory\b",
        r"\bmy preferences?\b",
        r"\bmy stored preferences?\b",
        r"\brecall (?:my )?memory\b",
        r"\bforget\b",
        r"\bwhat (?:do you|have you) (?:remember|stored) about me\b",
    ]
    for pattern in memory_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["manage_user_memory"],
                "reasoning": "Detected request to store, recall, list, or delete long-term user memories.",
            }

    # 3. Email sending detection
    email_patterns = [
        r"\bemail\b",
        r"\bsend (?:an )?email\b",
        r"\bmail (?:to|the|a|report)\b",
        r"\b[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b",
    ]
    for pattern in email_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["send_email"],
                "reasoning": "Detected request to dispatch an external email or notification.",
            }

    # 4. Database mutation detection
    db_mutation_patterns = [
        r"\bupdate (?:the )?(?:database|record|project)\b",
        r"\bmodify (?:the )?(?:database|record|project)\b",
        r"\binsert (?:into )?(?:database|record|project)\b",
        r"\bdelete (?:from )?(?:database|record|project)\b",
        r"\barchive (?:the )?(?:project|record)\b",
        r"\bpromote record\b",
        r"\bchange (?:the )?status\b",
    ]
    for pattern in db_mutation_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["database_mutation"],
                "reasoning": "Detected request to insert, update, or delete database records.",
            }

    # 5. External action detection
    external_action_patterns = [
        r"\btrigger webhook\b",
        r"\bdispatch webhook\b",
        r"\bdeploy service\b",
        r"\bcloud deploy\b",
        r"\bdeploy\b",
        r"\bexternal action\b",
        r"\bsync dataset\b",
    ]
    for pattern in external_action_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["external_action"],
                "reasoning": "Detected request for third-party cloud deployment or external action.",
            }

    # 6. Python execution detection
    python_patterns = [
        r"\brun python\b",
        r"\bexecute python\b",
        r"\bpython code\b",
        r"\bpython interpreter\b",
    ]
    for pattern in python_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["python_interpreter"],
                "reasoning": "Detected request for sandboxed Python code execution.",
            }

    # 3. Database search detection
    database_patterns = [
        r"\bdatabase\b",
        r"\bmy projects\b",
        r"\bresearch projects\b",
        r"\bresearch records\b",
    ]
    for pattern in database_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["database_search"],
                "reasoning": "Detected request for authorized application database records.",
            }

    # 4. Web search detection
    web_patterns = [
        r"\blatest python\b",
        r"\blatest version\b",
        r"\bsearch the web\b",
        r"\bsearch the internet\b",
    ]
    for pattern in web_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["web_search"],
                "reasoning": "Detected request requiring public internet / live web search.",
            }

    # 5. Summarization & Document RAG detection
    if re.search(r"\b(summarize|summary)\b", lower):
        if has_documents or re.search(r"\b(uploaded|document|pdf|file)\b", lower):
            return {
                "intent": "document_rag",
                "suggested_tools": ["document_search", "text_summarizer"],
                "reasoning": "Detected request to summarize uploaded PDF documents.",
            }
        return {
            "intent": "tool_call",
            "suggested_tools": ["text_summarizer"],
            "reasoning": "Detected text summarization request.",
        }

    # 6. Document RAG detection
    if has_documents or re.search(r"\b(uploaded|document|pdf|file|page \d+|compare .* pdf)\b", lower):
        return {
            "intent": "document_rag",
            "suggested_tools": ["document_search"],
            "reasoning": "Detected query referencing uploaded documents or PDFs.",
        }

    # 7. Date and Time detection (checked before arithmetic to prevent ISO dates YYYY-MM-DD matching subtraction)
    datetime_patterns = [
        r"\bcurrent time\b",
        r"\bcurrent date\b",
        r"\bwhat time\b",
        r"\bwhat date\b",
        r"\btoday's date\b",
        r"\bwhat day is\b",
        r"\bday of the week\b",
        r"\bdays between\b",
        r"\bhow many days\b",
        r"\bdate difference\b",
    ]
    for pattern in datetime_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["datetime_tool"],
                "reasoning": "Detected date, time, weekday, or calendar difference request.",
            }

    # 8. Math & Calculation detection
    math_patterns = [
        r"\b\d+\s*[%]\s*(?:of|\*)\s*\d+",         # 25% of 5000
        r"(?<!\d{4}-)\b\d+\s*[\+\*\/]\s*\d+",      # 10 + 20, 50 * 4 (exclude ISO dates)
        r"(?<!\d{4}-)\b\d+\s+\-\s+\d+",           # explicit spaces around subtraction: 10 - 4
        r"\bcalculate\b",
        r"\bpercentage\b",
        r"\bsqrt\b",
        r"\bhow much is\b.*\d+",
        r"\bwhat is\b.*\d+\s*[\+\-\*\/%]",
    ]
    for pattern in math_patterns:
        if re.search(pattern, lower):
            return {
                "intent": "tool_call",
                "suggested_tools": ["calculator"],
                "reasoning": "Detected arithmetic, percentage, or mathematical calculation request.",
            }

    # Direct Answer detection (greetings, conceptual questions like 'What is LangGraph?')
    return {
        "intent": "direct_answer",
        "suggested_tools": [],
        "reasoning": "General knowledge, conceptual query, or conversational turn.",
    }


async def analyzer_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
) -> Dict[str, Any]:
    """Analyze user intent, context, and determine workflow routing path."""
    messages = state.get("messages", [])
    if not messages:
        return {
            "execution_status": "error",
            "error": "No messages present in state for analysis.",
        }

    last_user_message = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_user_message = msg.content
            break
        elif isinstance(msg, tuple) and msg[0] == "human":
            last_user_message = msg[1]
            break

    has_documents = bool(state.get("uploaded_document_ids"))
    analysis = analyze_intent(last_user_message, has_documents=has_documents)

    logger.info(
        f"[AnalyzerNode] Intent: {analysis['intent']} | Tools: {analysis['suggested_tools']}"
    )

    intermediate = dict(state.get("intermediate_results", {}))
    intermediate["analysis"] = analysis
    intermediate["intent"] = analysis["intent"]

    return {
        "execution_status": "analyzed",
        "intermediate_results": intermediate,
    }


async def direct_answer_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
) -> Dict[str, Any]:
    """Fast-path generation for general conversational and conceptual queries without tool overhead."""
    logger.info("[DirectAnswerNode] Generating response without tool binding.")
    llm_factory = get_llm_factory()
    llm = llm_factory.create_resilient_llm()

    user_id = state.get("user_id")
    memory_context = ""
    if user_id:
        try:
            from app.memory.service import get_memory_service
            last_user_msg = ""
            for msg in reversed(state.get("messages", [])):
                if isinstance(msg, HumanMessage):
                    last_user_msg = msg.content
                    break
            mem_service = get_memory_service()
            memory_context = await mem_service.get_user_memory_context_for_prompt(
                user_id=user_id,
                query=last_user_msg,
            )
        except Exception as e:
            logger.debug(f"Memory context enrichment skipped: {e}")

    effective_prompt = SYSTEM_PROMPT + (f"\n{memory_context}" if memory_context else "")
    messages = [SystemMessage(content=effective_prompt)] + list(state["messages"])
    try:
        response = await llm.ainvoke(messages, config=config)
        return {
            "messages": [response],
            "execution_status": "direct_answered",
        }
    except Exception as e:
        logger.error(f"[DirectAnswerNode] Error: {e}", exc_info=True)
        return {
            "execution_status": "error",
            "error": f"Failed in direct answer generation: {e}",
        }


async def agent_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
) -> Dict[str, Any]:
    """Primary reasoning node that evaluates questions, binds registered tools, and triggers tool execution."""
    logger.info("[AgentNode] Reasoning with tool binding.")
    llm_factory = get_llm_factory()
    tool_registry = get_tool_registry()

    available_tools = tool_registry.get_all_tools()
    suggested_names = (
        state.get("intermediate_results", {})
        .get("analysis", {})
        .get("suggested_tools", [])
    )
    if suggested_names:
        tools_to_bind = [
            tool_registry.get_tool(name)
            for name in suggested_names
            if tool_registry.get_tool(name) is not None
        ]
        if not tools_to_bind:
            tools_to_bind = available_tools
    else:
        tools_to_bind = available_tools

    llm = llm_factory.create_resilient_llm()
    llm_with_tools = llm.bind_tools(tools_to_bind)

    user_id = state.get("user_id")
    memory_context = ""
    if user_id:
        try:
            from app.memory.service import get_memory_service
            last_user_msg = ""
            for msg in reversed(state.get("messages", [])):
                if isinstance(msg, HumanMessage):
                    last_user_msg = msg.content
                    break
            mem_service = get_memory_service()
            memory_context = await mem_service.get_user_memory_context_for_prompt(
                user_id=user_id,
                query=last_user_msg,
            )
        except Exception as e:
            logger.debug(f"Memory context enrichment skipped: {e}")

    effective_prompt = SYSTEM_PROMPT + (f"\n{memory_context}" if memory_context else "")
    messages = [SystemMessage(content=effective_prompt)] + list(state["messages"])

    try:
        response = await llm_with_tools.ainvoke(messages, config=config)
        selected_tools = list(state.get("selected_tools", []))

        # Check if the LLM emitted tool calls
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                tool_name = tc.get("name")
                if tool_name and tool_name not in selected_tools:
                    selected_tools.append(tool_name)
            logger.info(f"[AgentNode] Emitted tool calls: {[tc.get('name') for tc in response.tool_calls]}")
            status = "calling_tools"
        else:
            status = "agent_answered"

        return {
            "messages": [response],
            "selected_tools": selected_tools,
            "execution_status": status,
        }
    except Exception as e:
        logger.error(f"[AgentNode] Error: {e}", exc_info=True)
        return {
            "execution_status": "error",
            "error": f"Failed in agent reasoning node: {e}",
        }


async def synthesizer_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
) -> Dict[str, Any]:
    """Synthesize final output, strip internal reasoning tokens, and finalize execution state."""
    logger.info("[SynthesizerNode] Finalizing agent response.")
    messages = state.get("messages", [])
    
    print("messages:::::", messages)

    # If the execution was rejected by a human reviewer, synthesize rejection feedback
    if state.get("execution_status") == "rejected":
        rejection_reason = "Operation cancelled by human operator."
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                rejection_reason = msg.content
                break
        logger.info(f"[SynthesizerNode] Synthesized rejection notice: {rejection_reason}")

        structured_dict = None
        try:
            from app.structured.service import get_structured_output_service
            structured_svc = get_structured_output_service()
            state_copy = dict(state)
            state_copy["final_answer"] = rejection_reason
            structured_dict = structured_svc.build_agent_response(state_copy).model_dump()
        except Exception as e:
            logger.debug(f"Structured response generation skipped for rejection: {e}")

        return {
            "final_answer": rejection_reason,
            "structured_response": structured_dict,
            "execution_status": "completed",
        }

    # Look for the last AIMessage in reverse order
    ai_content = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            ai_content = msg.content
            break
        elif isinstance(msg, tuple) and msg[0] == "ai":
            ai_content = msg[1]
            break

    if ai_content is not None:
        cleaned_content = _clean_reasoning_tokens(ai_content)
    elif state.get("final_answer"):
        cleaned_content = state["final_answer"]
    else:
        cleaned_content = "No response was generated."

    user_id = state.get("user_id")
    conv_id = state.get("conversation_id")
    if user_id and conv_id:
        try:
            from app.memory.short_term import get_short_term_memory_manager
            short_term_mgr = get_short_term_memory_manager()
            await short_term_mgr.record_turn(
                conversation_id=conv_id,
                user_id=user_id,
                last_message=cleaned_content[:200],
                message_count=len(messages),
            )
        except Exception as e:
            logger.debug(f"Session turn recording skipped: {e}")

    # Build typed structured response
    structured_dict = None
    try:
        from app.structured.service import get_structured_output_service
        structured_svc = get_structured_output_service()
        state_copy = dict(state)
        state_copy["final_answer"] = cleaned_content
        state_copy["execution_status"] = "completed"
        structured_dict = structured_svc.build_agent_response(state_copy).model_dump()
    except Exception as e:
        logger.debug(f"Structured response generation skipped: {e}")

    return {
        "final_answer": cleaned_content,
        "structured_response": structured_dict,
        "execution_status": "completed",
    }


async def error_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
) -> Dict[str, Any]:
    """Graceful error recovery node providing diagnostic feedback without graph termination crash."""
    error_detail = state.get("error", "An unknown error occurred during execution.")
    logger.warning(f"[ErrorNode] Handling state error: {error_detail}")

    error_message = (
        f"I encountered a problem while processing your request: {error_detail}\n"
        "Please rephrase your question or verify the system configurations."
    )

    structured_dict = None
    try:
        from app.structured.service import get_structured_output_service
        structured_svc = get_structured_output_service()
        state_copy = dict(state)
        state_copy["final_answer"] = error_message
        state_copy["execution_status"] = "failed"
        structured_dict = structured_svc.build_agent_response(state_copy).model_dump()
    except Exception as e:
        logger.debug(f"Structured response generation skipped for error: {e}")

    return {
        "final_answer": error_message,
        "structured_response": structured_dict,
        "execution_status": "failed",
    }

