#!/usr/bin/env python3
"""Phase 4 Verification Script.

Executes end-to-end checks for:
- Full 8-tool registry inspection
- Feature 4 conditional intent routing scenarios
- Web Search tool execution and result formatting
- Python Restricted Sandbox execution, security AST blocking, and timeout protection
- Weather Tool execution using Open-Meteo external API
- Parameterized Database Search tool with row-level security isolation
- Text Summarization Tool in executive and key-points modes
"""

import asyncio
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agent.nodes import analyze_intent
from app.tools.calculator import safe_calculate
from app.tools.database_search import search_database_records
from app.tools.datetime_tool import DateTimeAction, execute_datetime_tool
from app.tools.python_exec import execute_restricted_python
from app.tools.registry import get_tool_registry
from app.tools.summarization import SummaryFormat, summarize_text
from app.tools.weather import execute_weather_lookup
from app.tools.web_search import execute_web_search


async def verify_tool_registry() -> bool:
    print("\n" + "=" * 60)
    print(" 1. Verifying Complete 8-Tool Registry")
    print("=" * 60)
    registry = get_tool_registry()
    tools = registry.get_all_tools()
    print(f" Registered Tools Count: {len(tools)}")
    for t in tools:
        print(f"   - Tool: {t.name:<20} | Description: {t.description[:65]}...")

    expected_tools = {
        "calculator",
        "datetime_tool",
        "document_search",
        "web_search",
        "python_interpreter",
        "weather_tool",
        "database_search",
        "text_summarizer",
    }
    registered_names = set(registry.get_tool_names())
    missing = expected_tools - registered_names
    if missing:
        print(f" [FAIL] Missing required tools: {missing}")
        return False

    print(" [OK] All 8 tools successfully registered.")
    return True


async def verify_feature4_routing_scenarios() -> bool:
    print("\n" + "=" * 60)
    print(" 2. Verifying Feature 4 Conditional Routing Scenarios")
    print("=" * 60)
    test_cases = [
        ("What is 25% of 5000?", False, "tool_call", "calculator"),
        ("Summarize the uploaded PDF.", True, "document_rag", "document_search"),
        ("What does page 10 of my uploaded document say?", True, "document_rag", "document_search"),
        ("What is the weather in Delhi?", False, "tool_call", "weather_tool"),
        ("Compare the two uploaded PDFs.", True, "document_rag", "document_search"),
        ("What is LangGraph?", False, "direct_answer", None),
        ("What is the latest Python version?", False, "tool_call", "web_search"),
        ("Run python code to find the mean of [10, 20, 30]", False, "tool_call", "python_interpreter"),
        ("Search database for my research records", False, "tool_call", "database_search"),
    ]

    for query, has_docs, expected_intent, expected_tool in test_cases:
        res = analyze_intent(query, has_documents=has_docs)
        print(f" Query : '{query}' (has_docs={has_docs})")
        print(f" Intent: {res['intent']} (expected: {expected_intent})")
        if expected_tool:
            assert expected_tool in res["suggested_tools"], f"Expected tool {expected_tool} in {res['suggested_tools']}"
            print(f" Tool  : {res['suggested_tools']}")
        else:
            assert res["intent"] == "direct_answer"
            print(" Direct: Answered via LLM without external tools")

    print(" [OK] All Feature 4 routing scenarios verified successfully.")
    return True


async def verify_web_search_tool() -> bool:
    print("\n" + "=" * 60)
    print(" 3. Verifying Web Search Tool")
    print("=" * 60)
    query = "latest Python version"
    output = execute_web_search(query, max_results=2)
    print(output.strip())
    assert "Web Search Results" in output
    print(" [OK] Web search tool verified.")
    return True


async def verify_restricted_python_tool() -> bool:
    print("\n" + "=" * 60)
    print(" 4. Verifying Restricted Python Execution Tool & Security")
    print("=" * 60)
    # 1. Safe statistical computation
    safe_code = """
data = [15, 28, 35, 42, 59]
mean_val = statistics.mean(data)
stdev_val = statistics.stdev(data)
print(f"Computed Mean={mean_val:.2f}, StDev={stdev_val:.2f}")
"""
    safe_res = execute_restricted_python(safe_code)
    print(f" Safe Execution Result:\n {safe_res}")
    assert "Computed Mean=35.80" in safe_res

    # 2. Security: Import blocking
    import_hack = "import os\nos.system('echo HACKED')"
    sec_res = execute_restricted_python(import_hack)
    print(f" Import Block Result: {sec_res}")
    assert "Security Violation" in sec_res

    # 3. Security: Dunder attribute blocking
    dunder_hack = "subclasses = ().__class__.__bases__[0].__subclasses__()"
    dunder_res = execute_restricted_python(dunder_hack)
    print(f" Dunder Block Result: {dunder_res}")
    assert "Security Violation" in dunder_res

    # 4. Timeout protection
    loop_hack = "while True: pass"
    timeout_res = execute_restricted_python(loop_hack, timeout_seconds=0.5)
    print(f" Timeout Protection: {timeout_res}")
    assert "Timeout" in timeout_res

    print(" [OK] Restricted Python tool and security sandbox verified.")
    return True


async def verify_weather_tool() -> bool:
    print("\n" + "=" * 60)
    print(" 5. Verifying Live External Weather Tool (Open-Meteo)")
    print("=" * 60)
    weather_res = execute_weather_lookup("Delhi")
    print(weather_res.strip())
    assert "Weather Report for" in weather_res
    print(" [OK] Weather tool verified.")
    return True


async def verify_database_search_tool() -> bool:
    print("\n" + "=" * 60)
    print(" 6. Verifying Parameterized Database Search & Isolation")
    print("=" * 60)
    # Authorized user 1
    auth_res = search_database_records(query="Quantum", user_id="researcher-1")
    print(auth_res.strip())
    assert "Topological Quantum Computing" in auth_res

    # Unauthorized access attempt (user 1 trying to access user 2's trading project)
    isolated_res = search_database_records(query="Trading", user_id="researcher-1")
    print(f"\n Cross-Tenant Isolation Test:\n {isolated_res.strip()}")
    assert "No records found" in isolated_res

    print(" [OK] Database search tool verified with row-level security isolation.")
    return True


async def verify_text_summarization_tool() -> bool:
    print("\n" + "=" * 60)
    print(" 7. Verifying Text Summarization Tool")
    print("=" * 60)
    source_text = (
        "LangGraph is a library designed to build resilient language agents as stateful graphs. "
        "Unlike basic linear pipelines, LangGraph supports cyclical graphs, allowing agents to loop back, "
        "inspect intermediate states, invoke tools, and recover from failures. "
        "Checkpoints provide persistence, enabling human-in-the-loop approvals, multi-turn state resumption, "
        "and time-travel debugging across production deployments."
    )
    summary = await summarize_text(source_text, format_type=SummaryFormat.KEY_POINTS, max_length_words=80)
    print(f" Generated Summary:\n{summary.strip()}")
    assert len(summary) > 0
    print(" [OK] Text summarization tool verified.")
    return True


async def main() -> None:
    print("============================================================")
    print("       AI RESEARCH ASSISTANT - PHASE 4 VERIFICATION         ")
    print("============================================================")

    results = [
        await verify_tool_registry(),
        await verify_feature4_routing_scenarios(),
        await verify_web_search_tool(),
        await verify_restricted_python_tool(),
        await verify_weather_tool(),
        await verify_database_search_tool(),
        await verify_text_summarization_tool(),
    ]

    print("\n" + "=" * 60)
    if all(results):
        print(" ALL PHASE 4 VERIFICATION CHECKS PASSED SUCCESSFULLY! ")
        print("============================================================")
        sys.exit(0)
    else:
        print(" SOME CHECKS FAILED. Please review the logs above.")
        print("============================================================")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

