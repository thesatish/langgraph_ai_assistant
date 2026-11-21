"""Token Cost Calculation and Telemetry Tracker for LLM Invocations."""

import uuid
from typing import Dict, List, Optional
from app.core.logging import logger
from app.observability.schemas import (
    CostEstimate,
    TokenUsageMetrics,
    UsageRecord,
    UserUsageSummary,
)

# Pricing table: (input_cost_per_million_usd, output_cost_per_million_usd)
PRICING_TABLE: Dict[str, tuple[float, float]] = {
    # Local models: free
    "qwen3:4b": (0.0, 0.0),
    "qwen3-embedding:0.6b": (0.0, 0.0),
    "ollama": (0.0, 0.0),
    # Gemini models
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-2.0-pro": (1.25, 5.00),
    # OpenAI models
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}


class CostTracker:
    """Tracks token consumption and calculates monetary costs across LLM providers."""

    def __init__(self) -> None:
        self._records: List[UsageRecord] = []
        self._user_records: Dict[str, List[UsageRecord]] = {}

    @staticmethod
    def get_model_rates(model_name: str, provider: str) -> tuple[float, float]:
        """Lookup input/output rates per million tokens."""
        clean_model = model_name.lower().strip()
        clean_provider = provider.lower().strip()

        if clean_provider == "ollama" or "qwen" in clean_model:
            return (0.0, 0.0)

        for key, rates in PRICING_TABLE.items():
            if key in clean_model:
                return rates

        # Default fallback pricing if unrecognized cloud model
        if clean_provider in ["gemini", "google"]:
            return (0.075, 0.30)
        return (0.0, 0.0)

    def calculate_cost(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> CostEstimate:
        """Calculate estimated USD cost based on token counts."""
        input_rate_per_m, output_rate_per_m = self.get_model_rates(model, provider)

        prompt_cost = (prompt_tokens / 1_000_000.0) * input_rate_per_m
        completion_cost = (completion_tokens / 1_000_000.0) * output_rate_per_m
        total_cost = prompt_cost + completion_cost

        return CostEstimate(
            prompt_cost_usd=round(prompt_cost, 7),
            completion_cost_usd=round(completion_cost, 7),
            total_cost_usd=round(total_cost, 7),
            currency="USD",
            model_name=model,
            provider=provider,
        )

    def record_usage(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_seconds: float = 0.0,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> UsageRecord:
        """Record an LLM invocation event with usage metrics and cost calculation."""
        total_tokens = prompt_tokens + completion_tokens
        tokens = TokenUsageMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=round(latency_seconds, 4),
        )

        cost = self.calculate_cost(
            provider=provider,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        record = UsageRecord(
            record_id=f"rec-{uuid.uuid4().hex[:8]}",
            user_id=user_id,
            session_id=session_id,
            provider=provider,
            model=model,
            tokens=tokens,
            cost=cost,
        )

        self._records.append(record)
        uid = user_id or "anonymous"
        if uid not in self._user_records:
            self._user_records[uid] = []
        self._user_records[uid].append(record)

        logger.debug(
            f"Recorded usage: provider={provider} model={model} tokens={total_tokens} "
            f"cost=${cost.total_cost_usd:.6f} latency={latency_seconds:.2f}s"
        )
        return record

    def get_user_summary(self, user_id: str) -> UserUsageSummary:
        """Aggregate total token usage and financial cost for a specific user."""
        records = self._user_records.get(user_id, [])

        total_reqs = len(records)
        total_prompt = sum(r.tokens.prompt_tokens for r in records)
        total_comp = sum(r.tokens.completion_tokens for r in records)
        total_toks = sum(r.tokens.total_tokens for r in records)
        total_cost = sum(r.cost.total_cost_usd for r in records)
        total_latency = sum(r.tokens.latency_seconds for r in records)

        return UserUsageSummary(
            user_id=user_id,
            total_requests=total_reqs,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_comp,
            total_tokens=total_toks,
            total_cost_usd=round(total_cost, 6),
            total_latency_seconds=round(total_latency, 3),
        )

    def get_all_records(self) -> List[UsageRecord]:
        """Return all tracked usage records."""
        return list(self._records)

    def reset(self) -> None:
        """Reset all in-memory usage records."""
        self._records.clear()
        self._user_records.clear()

