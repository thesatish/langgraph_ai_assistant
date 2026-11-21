"""Execution Tracing, Latency Timers, and LangSmith Observability Integration."""

import os
import time
from typing import Any, Dict, List, Optional
from uuid import UUID
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from app.config.settings import get_settings
from app.core.logging import logger
from app.observability.cost_tracker import CostTracker
from app.observability.schemas import TokenUsageMetrics, UsageRecord


def configure_langsmith() -> bool:
    """Configure LangSmith tracing environment variables based on application settings."""
    settings = get_settings()

    if settings.LANGCHAIN_TRACING_V2:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT

        if settings.LANGCHAIN_API_KEY and settings.LANGCHAIN_API_KEY.get_secret_value():
            os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY.get_secret_value()
            logger.info(
                f"LangSmith distributed tracing ENABLED: project='{settings.LANGCHAIN_PROJECT}'"
            )
            return True
        else:
            logger.warning(
                "LANGCHAIN_TRACING_V2 is True but LANGCHAIN_API_KEY is not set. LangSmith tracing disabled."
            )
            os.environ["LANGCHAIN_TRACING_V2"] = "false"
            return False
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        logger.debug("LangSmith distributed tracing is disabled.")
        return False


class TraceContext:
    """Context manager measuring execution time of code blocks, nodes, or tool calls."""

    def __init__(self, name: str = "execution_span", metadata: Optional[Dict[str, Any]] = None) -> None:
        self.name = name
        self.metadata = metadata or {}
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_seconds: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "TraceContext":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.end_time = time.perf_counter()
        self.elapsed_seconds = round(self.end_time - self.start_time, 4)
        self.elapsed_ms = round(self.elapsed_seconds * 1000.0, 2)
        if exc_val:
            logger.debug(
                f"[Trace: {self.name}] Failed after {self.elapsed_ms}ms: {exc_val}"
            )
        else:
            logger.debug(
                f"[Trace: {self.name}] Completed in {self.elapsed_ms}ms"
            )

    async def __aenter__(self) -> "TraceContext":
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


class ObservabilityCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler recording tokens, execution times, and financial costs."""

    def __init__(
        self,
        cost_tracker: Optional[CostTracker] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.cost_tracker = cost_tracker or CostTracker()
        self.user_id = user_id
        self.session_id = session_id
        self._start_time: float = 0.0
        self.last_record: Optional[UsageRecord] = None
        self.tool_latencies: Dict[str, float] = {}

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self._start_time = time.perf_counter()

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        latency = round(time.perf_counter() - self._start_time, 4)
        prompt_tokens = 0
        completion_tokens = 0

        # Extract tokens from llm_output or generation info
        llm_output = response.llm_output or {}
        token_usage_dict = llm_output.get("token_usage", {})

        if not token_usage_dict and response.generations:
            for gen_list in response.generations:
                for gen in gen_list:
                    usage = getattr(gen, "generation_info", {}) or {}
                    if "usage_metadata" in usage:
                        u_meta = usage["usage_metadata"]
                        prompt_tokens += u_meta.get("input_tokens", 0)
                        completion_tokens += u_meta.get("output_tokens", 0)

        if token_usage_dict:
            prompt_tokens = token_usage_dict.get("prompt_tokens", 0)
            completion_tokens = token_usage_dict.get("completion_tokens", 0)

        # Infer model and provider
        model_name = llm_output.get("model_name", "unknown")
        provider = "gemini" if "gemini" in model_name.lower() else "ollama"

        # Record usage and cost
        self.last_record = self.cost_tracker.record_usage(
            provider=provider,
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_seconds=latency,
            user_id=self.user_id,
            session_id=self.session_id,
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        latency = round(time.perf_counter() - self._start_time, 4)
        logger.error(f"[LLM Invocation Failed] run_id={run_id} latency={latency}s error={error}")

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        tool_name = serialized.get("name", "unknown_tool")
        self.tool_latencies[str(run_id)] = time.perf_counter()
        logger.debug(f"[Tool Start] name='{tool_name}' run_id={run_id}")

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        start = self.tool_latencies.pop(str(run_id), None)
        elapsed = round(time.perf_counter() - start, 4) if start else 0.0
        logger.debug(f"[Tool End] run_id={run_id} latency={elapsed}s")

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        start = self.tool_latencies.pop(str(run_id), None)
        elapsed = round(time.perf_counter() - start, 4) if start else 0.0
        logger.error(f"[Tool Error] run_id={run_id} latency={elapsed}s error={error}")

