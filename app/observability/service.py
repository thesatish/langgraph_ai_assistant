"""Central Observability and Reliability Service uniting telemetry, caching, rate limiting, and execution."""

from typing import Any, Dict, List, Optional
from langchain_core.messages import BaseMessage

from app.config.settings import LLMProviderType, get_settings
from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.observability.cache import ResponseCache
from app.observability.cost_tracker import CostTracker
from app.observability.rate_limiter import RateLimiter
from app.observability.resilient_executor import ResilientExecutor
from app.observability.schemas import (
    CacheMetrics,
    HealthStatus,
    RateLimitStatus,
    UserUsageSummary,
)
from app.observability.tracer import ObservabilityCallbackHandler, configure_langsmith
from app.observability.validator import ResponseValidator


class ObservabilityService:
    """Unified service for telemetry, resilience, token cost accounting, and distributed tracing."""

    def __init__(
        self,
        cost_tracker: Optional[CostTracker] = None,
        rate_limiter: Optional[RateLimiter] = None,
        cache: Optional[ResponseCache] = None,
        validator: Optional[ResponseValidator] = None,
    ) -> None:
        self.settings = get_settings()
        self.cost_tracker = cost_tracker or CostTracker()
        self.rate_limiter = rate_limiter or RateLimiter()
        self.cache = cache or ResponseCache()
        self.validator = validator or ResponseValidator()
        self.executor = ResilientExecutor(
            cost_tracker=self.cost_tracker,
            cache=self.cache,
            validator=self.validator,
        )
        # Initialize LangSmith tracing status
        self.langsmith_enabled = configure_langsmith()

    def get_callback_handler(
        self, user_id: Optional[str] = None, session_id: Optional[str] = None
    ) -> ObservabilityCallbackHandler:
        """Create an ObservabilityCallbackHandler linked to the shared cost tracker."""
        return ObservabilityCallbackHandler(
            cost_tracker=self.cost_tracker,
            user_id=user_id,
            session_id=session_id,
        )

    def check_rate_limit(
        self,
        client_id: str,
        limit: int = 60,
        window_seconds: int = 60,
    ) -> RateLimitStatus:
        """Check if client request is within rate limits."""
        return self.rate_limiter.check_rate_limit(
            client_id=client_id, limit=limit, window_seconds=window_seconds
        )

    def enforce_rate_limit(
        self,
        client_id: str,
        limit: int = 60,
        window_seconds: int = 60,
    ) -> RateLimitStatus:
        """Enforce rate limits, raising RateLimitExceededError on violation."""
        return self.rate_limiter.enforce_rate_limit(
            client_id=client_id, limit=limit, window_seconds=window_seconds
        )

    async def invoke_resilient_llm(
        self,
        messages: List[BaseMessage],
        primary_provider: Optional[LLMProviderType] = None,
        fallback_provider: Optional[LLMProviderType] = None,
        temperature: float = 0.1,
        timeout: Optional[float] = None,
        use_cache: bool = True,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Invoke resilient LLM pipeline with retries, caching, validation, and fallback."""
        return await self.executor.invoke_with_fallback(
            messages=messages,
            primary_provider=primary_provider,
            fallback_provider=fallback_provider,
            temperature=temperature,
            timeout=timeout,
            use_cache=use_cache,
            user_id=user_id,
            session_id=session_id,
        )

    def get_user_usage_summary(self, user_id: str) -> UserUsageSummary:
        """Retrieve token usage and financial cost summary for a user."""
        return self.cost_tracker.get_user_summary(user_id)

    def get_cache_metrics(self) -> CacheMetrics:
        """Retrieve response cache hit/miss statistics."""
        return self.cache.get_metrics()

    async def check_health(self) -> HealthStatus:
        """Run system-wide health checks across LLM providers and cache."""
        factory = get_llm_factory()
        primary_health = await factory.check_health(self.settings.DEFAULT_LLM_PROVIDER)

        overall_status = "healthy" if primary_health.get("status") == "healthy" else "degraded"
        details: Dict[str, Any] = {
            "primary": primary_health,
            "cache": self.cache.get_metrics().model_dump(),
        }

        # Check fallback if enabled
        if self.settings.ENABLE_LLM_FALLBACK:
            fb_health = await factory.check_health(self.settings.FALLBACK_LLM_PROVIDER)
            details["fallback"] = fb_health
            if primary_health.get("status") != "healthy" and fb_health.get("status") == "healthy":
                overall_status = "degraded_fallback_operational"
            elif primary_health.get("status") != "healthy" and fb_health.get("status") != "healthy":
                overall_status = "unhealthy"

        return HealthStatus(
            status=overall_status,
            primary_provider=self.settings.DEFAULT_LLM_PROVIDER.value,
            fallback_provider=self.settings.FALLBACK_LLM_PROVIDER.value if self.settings.ENABLE_LLM_FALLBACK else None,
            redis_connected=self.cache._is_redis_connected,
            langsmith_enabled=self.langsmith_enabled,
            details=details,
        )

    def reset_all(self) -> None:
        """Reset cost tracker, rate limiter, and response cache (useful for clean testing)."""
        self.cost_tracker.reset()
        self.rate_limiter.reset()
        self.cache.clear()


_default_observability_service: Optional[ObservabilityService] = None


def get_observability_service() -> ObservabilityService:
    """Dependency injection helper for obtaining singleton ObservabilityService."""
    global _default_observability_service
    if _default_observability_service is None:
        _default_observability_service = ObservabilityService()
    return _default_observability_service

