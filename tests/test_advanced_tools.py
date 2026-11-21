"""Unit tests for Phase 4 advanced tools and Feature 4 routing scenarios."""

import pytest
from app.agent.nodes import analyze_intent
from app.tools.database_search import database_search_tool, search_database_records
from app.tools.python_exec import execute_restricted_python, python_execution_tool
from app.tools.registry import get_tool_registry
from app.tools.summarization import SummaryFormat, summarize_text, text_summarization_tool
from app.tools.weather import execute_weather_lookup, weather_tool
from app.tools.web_search import execute_web_search, web_search_tool


def test_tool_registry_contains_all_8_tools():
    registry = get_tool_registry()
    names = registry.get_tool_names()
    expected = [
        "calculator",
        "datetime_tool",
        "document_search",
        "web_search",
        "python_interpreter",
        "weather_tool",
        "database_search",
        "text_summarizer",
    ]
    for exp in expected:
        assert exp in names, f"Missing tool: {exp}"
    assert len(names) >= 8


def test_web_search_execution():
    res = execute_web_search("latest Python version", max_results=2)
    assert "Web Search Results" in res
    assert "Python" in res


def test_python_restricted_execution_stats():
    code = """
import_forbidden = False
nums = [10, 20, 30, 40, 50]
avg = statistics.mean(nums)
print(f"Mean is {avg}")
"""
    # Should catch forbidden import in text or ast
    res = execute_restricted_python("nums = [10, 20, 30, 40, 50]\nprint('Mean is', statistics.mean(nums))")
    assert "Mean is 30" in res


def test_python_security_disallowed_imports():
    res = execute_restricted_python("import os\nprint(os.listdir('.'))")
    assert "Security Violation" in res
    assert "forbidden" in res.lower()


def test_python_security_disallowed_dunders():
    res = execute_restricted_python("x = ().__class__.__bases__[0].__subclasses__()")
    assert "Security Violation" in res


def test_python_execution_timeout():
    # Infinite loop must timeout within 1 second
    res = execute_restricted_python("while True: pass", timeout_seconds=0.5)
    assert "Timeout" in res


def test_weather_tool_lookup():
    res = execute_weather_lookup("Delhi")
    assert "Weather Report" in res
    assert "Delhi" in res


def test_database_search_authorized_and_isolated():
    # Researcher 1 query
    res_1 = search_database_records(query="Quantum", user_id="researcher-1")
    assert "Topological Quantum Computing" in res_1

    # Isolation check: Researcher 1 cannot see Researcher 2's records
    res_iso = search_database_records(query="Trading", user_id="researcher-1")
    assert "No records found" in res_iso

    # Researcher 2 can see Trading records
    res_2 = search_database_records(query="Trading", user_id="researcher-2")
    assert "High-Frequency Algorithmic Trading" in res_2


@pytest.mark.asyncio
async def test_text_summarization_extractive():
    long_text = (
        "LangGraph enables developers to build sophisticated multi-agent architectures. "
        "It supports cyclic graph execution, checkpoint memory, and human-in-the-loop workflows. "
        "Agents can call external tools dynamically, inspect intermediate states, and recover gracefully from errors. "
        "This makes it the industry standard for production-grade autonomous agent applications."
    )
    res = await summarize_text(long_text, format_type=SummaryFormat.KEY_POINTS)
    assert len(res) > 0


def test_feature_4_intent_routing_scenarios():
    """Verify exact routing specified in Feature 4 requirements."""

    # 1. Calculator
    q1 = analyze_intent("What is 25% of 5000?")
    assert q1["intent"] == "tool_call"
    assert "calculator" in q1["suggested_tools"]

    # 2. Summarize uploaded PDF
    q2 = analyze_intent("Summarize the uploaded PDF.", has_documents=True)
    assert q2["intent"] == "document_rag"
    assert "document_search" in q2["suggested_tools"]

    # 3. Page-aware PDF query
    q3 = analyze_intent("What does page 10 of my uploaded document say?", has_documents=True)
    assert q3["intent"] == "document_rag"
    assert "document_search" in q3["suggested_tools"]

    # 4. Weather in Delhi
    q4 = analyze_intent("What is the weather in Delhi?")
    assert q4["intent"] == "tool_call"
    assert "weather_tool" in q4["suggested_tools"]

    # 5. Compare two uploaded PDFs
    q5 = analyze_intent("Compare the two uploaded PDFs.", has_documents=True)
    assert q5["intent"] == "document_rag"
    assert "document_search" in q5["suggested_tools"]

    # 6. Conceptual LangGraph question -> Direct answer
    q6 = analyze_intent("What is LangGraph?")
    assert q6["intent"] == "direct_answer"

    # 7. Latest Python version -> Web search
    q7 = analyze_intent("What is the latest Python version?")
    assert q7["intent"] == "tool_call"
    assert "web_search" in q7["suggested_tools"]

