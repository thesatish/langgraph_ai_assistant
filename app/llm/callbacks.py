"""Custom LangChain callbacks for token tracking, latency recording, and execution observability."""

import time
from typing import Any, Dict, List, Optional
from uuid import UUID
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from app.core.logging import logger
from app.llm.schemas import TokenUsage


class MetricsCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that measures execution latency and tracks token counts."""

    def __init__(self) -> None:
        super().__init__()
        self._start_time: float = 0.0
        self.last_usage: TokenUsage = TokenUsage()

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
        name = serialized.get("name") or serialized.get("id", ["Unknown"])[-1]
        logger.debug(f"[LLM Start] run_id={run_id} model_class={name}")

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
        total_tokens = 0

        # Extract token usage metadata if provided by provider
        llm_output = response.llm_output or {}
        token_usage_dict = llm_output.get("token_usage", {})

        if not token_usage_dict and response.generations:
            # Check generation message metadata (e.g. OpenAI/Ollama returns usage in generation_info)
            for gen_list in response.generations:
                for gen in gen_list:
                    usage = getattr(gen, "generation_info", {}) or {}
                    if "usage_metadata" in usage:
                        u_meta = usage["usage_metadata"]
                        prompt_tokens += u_meta.get("input_tokens", 0)
                        completion_tokens += u_meta.get("output_tokens", 0)
                        total_tokens += u_meta.get("total_tokens", 0)

        if token_usage_dict:
            prompt_tokens = token_usage_dict.get("prompt_tokens", 0)
            completion_tokens = token_usage_dict.get("completion_tokens", 0)
            total_tokens = token_usage_dict.get("total_tokens", prompt_tokens + completion_tokens)

        self.last_usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=latency,
        )

        logger.info(
            f"[LLM Completed] run_id={run_id} latency={latency}s "
            f"prompt_tokens={prompt_tokens} completion_tokens={completion_tokens} "
            f"total_tokens={total_tokens}"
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
        logger.error(f"[LLM Error] run_id={run_id} latency={latency}s error={str(error)}")

