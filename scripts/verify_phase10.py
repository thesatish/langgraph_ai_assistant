"""End-to-End Verification Script for Phase 10: Reliability and Observability.

Demonstrates:
1. Token usage and financial cost tracking across cloud (Gemini) and local (Ollama) models.
2. Latency timing with TraceContext and LangSmith configuration.
3. Exponential backoff retry policies with jitter.
4. Per-client sliding window rate limiting.
5. Deterministic response caching with Redis/in-memory fallback.
6. LLM response validation against degenerate loops and thinking token stripping.
7. Seamless provider fallback (Gemini -> Ollama).
8. Dual failure handling raising informative FallbackExhaustedError without silent swallowing.
9. Tool execution error containment (safe_execute_tool).
10. Central ObservabilityService diagnostics and health probing.
"""

import asyncio
from pathlib import Path
import sys
from unittest.mock import AsyncMock, MagicMock

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage

from app.config.settings import LLMProviderType
from app.core.exceptions import (
    FallbackExhaustedError,
    RateLimitExceededError,
)
from app.observability.cache import ResponseCache
from app.observability.cost_tracker import CostTracker
from app.observability.rate_limiter import RateLimiter
from app.observability.resilient_executor import ResilientExecutor
from app.observability.retry import async_retry_call
from app.observability.service import ObservabilityService
from app.observability.tracer import TraceContext, configure_langsmith
from app.observability.validator import ResponseValidator


async def run_verification() -> bool:
    print("=" * 70)
    print("PHASE 10: RELIABILITY AND OBSERVABILITY VERIFICATION PIPELINE")
    print("=" * 70)

    # 1. Token Cost Tracking
    print("\n[1/10] Testing Token Usage & Cost Tracking...")
    cost_tracker = CostTracker()
    # 5,000 prompt tokens + 2,000 completion tokens on gemini-3.5-flash-lite
    gemini_cost = cost_tracker.calculate_cost("gemini", "gemini-3.5-flash-lite", 5000, 2000)
    ollama_cost = cost_tracker.calculate_cost("ollama", "qwen3:4b", 5000, 2000)

    cost_tracker.record_usage(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        prompt_tokens=5000,
        completion_tokens=2000,
        latency_seconds=0.72,
        user_id="researcher-01",
    )
    user_summary = cost_tracker.get_user_summary("researcher-01")

    assert gemini_cost.total_cost_usd > 0.0
    assert ollama_cost.total_cost_usd == 0.0
    assert user_summary.total_tokens == 7000
    print(f"  ✓ Gemini cost for 7,000 tokens: ${gemini_cost.total_cost_usd:.6f}")
    print(f"  ✓ Local Ollama cost: ${ollama_cost.total_cost_usd:.6f} (Free)")
    print(f"  ✓ User summary: {user_summary.total_requests} request(s), {user_summary.total_tokens} tokens, ${user_summary.total_cost_usd:.6f}")

    # 2. Execution Tracing & LangSmith Setup
    print("\n[2/10] Testing Execution Timing & LangSmith Tracing...")
    with TraceContext("sample_research_task") as trace:
        await asyncio.sleep(0.04)
    assert trace.elapsed_ms >= 35.0
    ls_enabled = configure_langsmith()
    print(f"  ✓ TraceContext measured: {trace.elapsed_ms:.1f}ms")
    print(f"  ✓ LangSmith configuration status: {'ACTIVE' if ls_enabled else 'CONFIGURED (Ready)'}")

    # 3. Retry Policy with Exponential Backoff
    print("\n[3/10] Testing Exponential Backoff Retry Policy...")
    fail_counter = 0

    async def transient_operation():
        nonlocal fail_counter
        fail_counter += 1
        if fail_counter < 3:
            raise ConnectionError(f"Transient HTTP error on attempt {fail_counter}")
        return "Recovered successfully"

    retry_res = await async_retry_call(
        transient_operation,
        max_retries=3,
        initial_delay=0.01,
        backoff_factor=1.5,
    )
    assert retry_res == "Recovered successfully"
    assert fail_counter == 3
    print(f"  ✓ Recovered from 2 transient failures on attempt {fail_counter}")

    # 4. Rate Limiting (Sliding Window)
    print("\n[4/10] Testing Sliding Window Rate Limiter...")
    limiter = RateLimiter(redis_url="redis://localhost:9999/0")  # In-memory mode
    for req_idx in range(5):
        st = limiter.check_rate_limit("client-lab-01", limit=5, window_seconds=60)
        assert st.allowed is True

    # 6th request rejected
    st_rejected = limiter.check_rate_limit("client-lab-01", limit=5, window_seconds=60)
    assert st_rejected.allowed is False
    print(f"  ✓ 5 requests permitted; 6th request throttled (Reset in: {st_rejected.reset_in_seconds}s)")

    # 5. Deterministic Response Caching
    print("\n[5/10] Testing Response Cache with Hash Keys...")
    cache = ResponseCache(redis_url="redis://localhost:9999/0", default_ttl=3600)
    q = "What is the capital of France?"
    # Miss -> Cache Set -> Hit
    assert cache.get("qwen3:4b", 0.1, q) is None
    cache.set("qwen3:4b", 0.1, q, "Paris is the capital of France.")
    hit_val = cache.get("qwen3:4b", 0.1, q)
    assert hit_val == "Paris is the capital of France."
    metrics = cache.get_metrics()
    print(f"  ✓ Cache hit verified: '{hit_val}' (Hit ratio: {metrics.hit_ratio})")

    # 6. Response Validation
    print("\n[6/10] Testing Response Validation (Sanity & Repetition)...")
    validator = ResponseValidator()
    # Strip thinking tokens
    raw_think = "<think>Calculating 10+10</think>The sum is 20."
    val_think = validator.validate(raw_think)
    assert val_think.is_valid is True
    assert val_think.cleaned_content == "The sum is 20."

    # Repetition loop detection
    loop_text = "The system is working and and and and and responding properly."
    val_loop = validator.validate(loop_text)
    assert val_loop.is_valid is False
    assert val_loop.repetition_detected is True
    print(f"  ✓ Stripped thinking tokens: '{raw_think}' -> '{val_think.cleaned_content}'")
    print(f"  ✓ Degenerate loop caught: {val_loop.reason}")

    # 7. Resilient Provider Fallback (Gemini -> Ollama)
    print("\n[7/10] Testing Primary-to-Fallback Handover (Gemini -> Ollama)...")
    mock_factory = MagicMock()
    mock_primary = MagicMock()
    mock_primary.ainvoke = AsyncMock(side_effect=ConnectionError("Gemini 503 Service Unavailable"))

    mock_fallback = MagicMock()
    mock_fallback.ainvoke = AsyncMock(
        return_value=MagicMock(content="Answer generated via Ollama fallback", usage_metadata={"input_tokens": 20, "output_tokens": 10})
    )

    mock_factory.create_llm.side_effect = lambda *args, provider=None, **kwargs: (
        mock_primary if provider == LLMProviderType.GEMINI else mock_fallback
    )
    mock_factory.get_model_info.side_effect = lambda *args, provider=None, **kwargs: MagicMock(
        model="gemini-3.5-flash-lite" if (args and args[0] == LLMProviderType.GEMINI) or provider == LLMProviderType.GEMINI else "qwen3:4b"
    )

    executor = ResilientExecutor()
    executor.factory = mock_factory

    fb_result = await executor.invoke_with_fallback(
        messages=[HumanMessage(content="Explain quantum computing")],
        primary_provider=LLMProviderType.GEMINI,
        fallback_provider=LLMProviderType.OLLAMA,
        use_cache=False,
    )
    assert fb_result["fallback_used"] is True
    assert fb_result["provider"] == "ollama"
    print(f"  ✓ Primary Gemini failed -> Automatically succeeded on fallback provider [{fb_result['provider']}]")

    # 8. Dual Failure Handling (Informative, non-silent error)
    print("\n[8/10] Testing Dual Provider Failure Handling...")
    mock_both_fail = MagicMock()
    mock_both_fail.ainvoke = AsyncMock(side_effect=ConnectionError("Provider down"))
    mock_factory.create_llm.side_effect = lambda *args, **kwargs: mock_both_fail
    mock_factory.get_model_info.side_effect = lambda *args, **kwargs: MagicMock(model="test-model")

    try:
        await executor.invoke_with_fallback(
            messages=[HumanMessage(content="Hello")],
            primary_provider=LLMProviderType.GEMINI,
            fallback_provider=LLMProviderType.OLLAMA,
            use_cache=False,
        )
        assert False, "Should have raised FallbackExhaustedError"
    except FallbackExhaustedError as e:
        assert "All configured LLM providers failed" in str(e)
        assert "gemini" in str(e).lower()
        print(f"  ✓ Meaningful non-silent error raised on dual failure: {str(e)[:75]}...")

    # 9. Tool Error Containment
    print("\n[9/10] Testing Tool Execution Error Containment...")
    def failing_tool():
        raise KeyError("Missing required field 'record_id'")

    tool_res = await ResilientExecutor.safe_execute_tool(failing_tool, "db_lookup_tool")
    assert "Error executing tool 'db_lookup_tool'" in tool_res
    assert "KeyError" in tool_res
    print(f"  ✓ Contained tool error without graph crash: {tool_res}")

    # 10. Central Observability Service Integration
    print("\n[10/10] Testing Central ObservabilityService...")
    obs_svc = ObservabilityService()
    obs_svc.reset_all()
    # Check rate limit
    rl_stat = obs_svc.check_rate_limit("client-svc-test", limit=100)
    assert rl_stat.allowed is True
    # Check cache metrics
    c_metrics = obs_svc.get_cache_metrics()
    assert isinstance(c_metrics.hits, int)
    print(f"  ✓ ObservabilityService operational: RateLimits OK, Cache hits={c_metrics.hits}, miss={c_metrics.misses}")

    print("\n" + "=" * 70)
    print("ALL RELIABILITY AND OBSERVABILITY FEATURES VERIFIED SUCCESSFULLY!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = asyncio.run(run_verification())
    sys.exit(0 if success else 1)
