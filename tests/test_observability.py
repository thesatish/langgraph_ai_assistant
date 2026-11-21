"""Unit tests for Phase 10: Reliability and Observability features.

Tests all reliability and observability components:
1. Token usage and financial cost tracking (CostTracker)
2. Execution time tracking and LangSmith tracing setup (TraceContext, ObservabilityCallbackHandler)
3. Retry policies with exponential backoff and jitter (with_retry, async_retry_call)
4. Sliding window rate limiting with Redis/in-memory fallback (RateLimiter)
5. Response caching with TTL and hit/miss metrics (ResponseCache)
6. Response validation against loops, empty answers, and think tags (ResponseValidator)
7. Resilient execution with fallback from Gemini to Ollama and dual failure handling (ResilientExecutor)
8. Tool execution error handling and containment (safe_execute_tool)
9. Central ObservabilityService integration and health probing
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import LLMResult

from app.config.settings import LLMProviderType
from app.core.exceptions import (
    FallbackExhaustedError,
    LLMAuthenticationError,
    LLMTimeoutError,
    RateLimitExceededError,
    ResponseValidationError,
)
from app.observability.cache import ResponseCache
from app.observability.cost_tracker import CostTracker
from app.observability.rate_limiter import RateLimiter
from app.observability.resilient_executor import ResilientExecutor
from app.observability.retry import async_retry_call, with_retry
from app.observability.service import ObservabilityService
from app.observability.tracer import (
    ObservabilityCallbackHandler,
    TraceContext,
    configure_langsmith,
)
from app.observability.validator import ResponseValidator


# =====================================================================
# 1. CostTracker Tests
# =====================================================================

def test_cost_tracker_gemini_pricing():
    tracker = CostTracker()
    # 10,000 prompt tokens and 5,000 completion tokens on gemini-3.5-flash-lite
    # Input rate: $0.075 / 1M => $0.00075
    # Output rate: $0.30 / 1M => $0.00150
    # Total: $0.00225
    estimate = tracker.calculate_cost(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        prompt_tokens=10_000,
        completion_tokens=5_000,
    )
    assert estimate.prompt_cost_usd == pytest.approx(0.00075, rel=1e-3)
    assert estimate.completion_cost_usd == pytest.approx(0.00150, rel=1e-3)
    assert estimate.total_cost_usd == pytest.approx(0.00225, rel=1e-3)
    assert estimate.currency == "USD"


def test_cost_tracker_local_ollama_free():
    tracker = CostTracker()
    estimate = tracker.calculate_cost(
        provider="ollama",
        model="qwen3:4b",
        prompt_tokens=50_000,
        completion_tokens=25_000,
    )
    assert estimate.total_cost_usd == 0.0


def test_cost_tracker_user_aggregation():
    tracker = CostTracker()
    tracker.record_usage(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        prompt_tokens=1000,
        completion_tokens=500,
        latency_seconds=0.45,
        user_id="user-alice",
    )
    tracker.record_usage(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        prompt_tokens=2000,
        completion_tokens=1000,
        latency_seconds=0.85,
        user_id="user-alice",
    )
    summary = tracker.get_user_summary("user-alice")
    assert summary.total_requests == 2
    assert summary.total_prompt_tokens == 3000
    assert summary.total_completion_tokens == 1500
    assert summary.total_tokens == 4500
    assert summary.total_cost_usd > 0.0
    assert summary.total_latency_seconds == pytest.approx(1.30, rel=1e-2)


# =====================================================================
# 2. Execution Tracing Tests
# =====================================================================

@pytest.mark.asyncio
async def test_trace_context_timing():
    with TraceContext("sync_test_span") as trace:
        await asyncio.sleep(0.05)
    assert trace.elapsed_seconds >= 0.04
    assert trace.elapsed_ms >= 40.0

    async with TraceContext("async_test_span") as async_trace:
        await asyncio.sleep(0.05)
    assert async_trace.elapsed_seconds >= 0.04


def test_langsmith_configuration():
    with patch("app.observability.tracer.get_settings") as mock_settings:
        mock_settings.return_value.LANGCHAIN_TRACING_V2 = False
        assert configure_langsmith() is False


# =====================================================================
# 3. Retry Policy Tests
# =====================================================================

@pytest.mark.asyncio
async def test_retry_success_after_transient_failure():
    attempts = 0

    async def flaky_operation():
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise ConnectionError("Network blip")
        return "success"

    result = await async_retry_call(
        flaky_operation,
        max_retries=3,
        initial_delay=0.01,
        backoff_factor=1.0,
    )
    assert result == "success"
    assert attempts == 2


@pytest.mark.asyncio
async def test_retry_exhausted_raises_exception():
    attempts = 0

    async def persistent_failure():
        nonlocal attempts
        attempts += 1
        raise ConnectionError("Permanent outage")

    with pytest.raises(ConnectionError):
        await async_retry_call(
            persistent_failure,
            max_retries=2,
            initial_delay=0.01,
            backoff_factor=1.0,
        )
    assert attempts == 3  # Initial attempt + 2 retries


@pytest.mark.asyncio
async def test_retry_non_retryable_fails_immediately():
    attempts = 0

    async def auth_failure():
        nonlocal attempts
        attempts += 1
        raise LLMAuthenticationError(message="Invalid API Key", provider="gemini")

    with pytest.raises(LLMAuthenticationError):
        await async_retry_call(
            auth_failure,
            max_retries=3,
            initial_delay=0.01,
        )
    assert attempts == 1  # No useless retries on auth errors


# =====================================================================
# 4. Rate Limiter Tests
# =====================================================================

def test_rate_limiter_in_memory_sliding_window():
    limiter = RateLimiter(redis_url="redis://localhost:9999/0")  # Invalid redis forces in-memory
    client_id = "test-client-123"

    # Allow 3 requests in a 10s window
    s1 = limiter.check_rate_limit(client_id, limit=3, window_seconds=10)
    assert s1.allowed is True
    assert s1.remaining_requests == 2

    s2 = limiter.check_rate_limit(client_id, limit=3, window_seconds=10)
    assert s2.allowed is True
    assert s2.remaining_requests == 1

    s3 = limiter.check_rate_limit(client_id, limit=3, window_seconds=10)
    assert s3.allowed is True
    assert s3.remaining_requests == 0

    # 4th request exceeds limit
    s4 = limiter.check_rate_limit(client_id, limit=3, window_seconds=10)
    assert s4.allowed is False
    assert s4.remaining_requests == 0

    # enforce_rate_limit raises RateLimitExceededError
    with pytest.raises(RateLimitExceededError) as exc_info:
        limiter.enforce_rate_limit(client_id, limit=3, window_seconds=10)
    assert exc_info.value.status_code == 429


# =====================================================================
# 5. Response Cache Tests
# =====================================================================

def test_response_cache_hit_and_miss():
    cache = ResponseCache(redis_url="redis://localhost:9999/0", default_ttl=3600)
    prompt = "What is the capital of France?"

    # Initial lookup is a miss
    assert cache.get("qwen3:4b", 0.1, prompt) is None

    # Set response
    cache.set("qwen3:4b", 0.1, prompt, "Paris")

    # Second lookup is a hit
    assert cache.get("qwen3:4b", 0.1, prompt) == "Paris"

    # High temperature bypasses cache
    assert cache.get("qwen3:4b", 0.9, prompt) is None

    metrics = cache.get_metrics()
    assert metrics.hits == 1
    assert metrics.misses == 2
    assert metrics.hit_ratio > 0.0


# =====================================================================
# 6. Response Validator Tests
# =====================================================================

def test_response_validator_clean_thinking_tokens():
    validator = ResponseValidator()
    raw = "<think>Let me evaluate the calculation. 25 percent of 5000 is 1250.</think>The result is 1250."
    res = validator.validate(raw)
    assert res.is_valid is True
    assert res.has_thinking_tags is True
    assert res.cleaned_content == "The result is 1250."


def test_response_validator_empty_response():
    validator = ResponseValidator()
    res = validator.validate("   ")
    assert res.is_valid is False
    assert "empty" in res.reason.lower()


def test_response_validator_repetition_loop():
    validator = ResponseValidator()
    # Repetitive loop: word repeated 5 consecutive times
    looping_text = "The model predicted that it would be sunny and and and and and outside today."
    res = validator.validate(looping_text)
    assert res.is_valid is False
    assert res.repetition_detected is True


def test_response_validator_json_validation():
    validator = ResponseValidator()
    valid_json = '{"name": "Alice", "role": "researcher"}'
    res = validator.validate(valid_json, expected_json=True)
    assert res.is_valid is True

    invalid_json = 'Not a json document {broken'
    res_bad = validator.validate(invalid_json, expected_json=True)
    assert res_bad.is_valid is False


# =====================================================================
# 7. Resilient Executor & Fallback Tests
# =====================================================================

@pytest.mark.asyncio
async def test_resilient_executor_primary_success():
    mock_factory = MagicMock()
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(
        return_value=MagicMock(content="Primary LLM answer", usage_metadata={"input_tokens": 10, "output_tokens": 5})
    )
    mock_factory.create_llm.return_value = mock_llm
    mock_factory.get_model_info.return_value = MagicMock(model="gemini-3.5-flash-lite")

    executor = ResilientExecutor()
    executor.factory = mock_factory

    result = await executor.invoke_with_fallback(
        messages=[HumanMessage(content="Hello")],
        primary_provider=LLMProviderType.GEMINI,
        use_cache=False,
    )
    assert result["content"] == "Primary LLM answer"
    assert result["fallback_used"] is False
    assert result["provider"] == "gemini"


@pytest.mark.asyncio
async def test_resilient_executor_fallback_on_primary_failure():
    mock_factory = MagicMock()

    # Primary fails with 500 server error
    mock_primary_llm = MagicMock()
    mock_primary_llm.ainvoke = AsyncMock(side_effect=ConnectionError("Gemini endpoint unreachable"))

    # Fallback succeeds
    mock_fallback_llm = MagicMock()
    mock_fallback_llm.ainvoke = AsyncMock(
        return_value=MagicMock(content="Ollama fallback answer", usage_metadata={"input_tokens": 12, "output_tokens": 6})
    )

    def mock_create_llm(provider, **kwargs):
        if provider == LLMProviderType.GEMINI:
            return mock_primary_llm
        return mock_fallback_llm

    mock_factory.create_llm.side_effect = mock_create_llm
    mock_factory.get_model_info.side_effect = lambda p: MagicMock(
        model="gemini-3.5-flash-lite" if p == LLMProviderType.GEMINI else "qwen3:4b"
    )

    executor = ResilientExecutor()
    executor.factory = mock_factory

    result = await executor.invoke_with_fallback(
        messages=[HumanMessage(content="Hello")],
        primary_provider=LLMProviderType.GEMINI,
        fallback_provider=LLMProviderType.OLLAMA,
        use_cache=False,
    )
    assert result["content"] == "Ollama fallback answer"
    assert result["fallback_used"] is True
    assert result["provider"] == "ollama"


@pytest.mark.asyncio
async def test_resilient_executor_dual_failure_raises_meaningful_error():
    mock_factory = MagicMock()

    # Both providers fail
    mock_primary = MagicMock()
    mock_primary.ainvoke = AsyncMock(side_effect=ConnectionError("Gemini down"))

    mock_fallback = MagicMock()
    mock_fallback.ainvoke = AsyncMock(side_effect=ConnectionError("Ollama down"))

    mock_factory.create_llm.side_effect = lambda provider, **kwargs: (
        mock_primary if provider == LLMProviderType.GEMINI else mock_fallback
    )
    mock_factory.get_model_info.side_effect = lambda p: MagicMock(model="test-model")

    executor = ResilientExecutor()
    executor.factory = mock_factory

    with pytest.raises(FallbackExhaustedError) as exc_info:
        await executor.invoke_with_fallback(
            messages=[HumanMessage(content="Hello")],
            primary_provider=LLMProviderType.GEMINI,
            fallback_provider=LLMProviderType.OLLAMA,
            use_cache=False,
        )

    # Must contain informative non-silent message describing both failures
    err_text = str(exc_info.value)
    assert "All configured LLM providers failed" in err_text
    assert "gemini" in err_text
    assert "ollama" in err_text


# =====================================================================
# 8. Tool Execution Error Handling Tests
# =====================================================================

@pytest.mark.asyncio
async def test_safe_execute_tool_contains_errors():
    def broken_tool(x: int):
        raise ZeroDivisionError("division by zero in tool calculation")

    output = await ResilientExecutor.safe_execute_tool(broken_tool, "calc_tool", x=0)
    assert "Error executing tool 'calc_tool'" in output
    assert "ZeroDivisionError" in output


# =====================================================================
# 9. Observability Service Integration Tests
# =====================================================================

@pytest.mark.asyncio
async def test_observability_service_integration():
    service = ObservabilityService()
    service.reset_all()

    # Record usage
    service.cost_tracker.record_usage(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        prompt_tokens=5000,
        completion_tokens=2500,
        user_id="user-bob",
    )

    summary = service.get_user_usage_summary("user-bob")
    assert summary.total_requests == 1
    assert summary.total_tokens == 7500

    # Rate limiting
    status = service.check_rate_limit("client-bob", limit=10, window_seconds=60)
    assert status.allowed is True

    # Cache metrics
    cache_metrics = service.get_cache_metrics()
    assert isinstance(cache_metrics.hit_ratio, float)

