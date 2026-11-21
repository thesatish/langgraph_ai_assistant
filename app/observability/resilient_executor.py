"""Resilient LLM Execution Engine with Automatic Fallback, Caching, Retries, and Error Containment."""

import asyncio
import time
from typing import Any, Callable, Dict, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage

from app.config.settings import LLMProviderType, get_settings
from app.core.exceptions import (
    AppException,
    FallbackExhaustedError,
    LLMAuthenticationError,
    LLMProviderError,
    LLMTimeoutError,
    ResponseValidationError,
)
from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.observability.cache import ResponseCache
from app.observability.cost_tracker import CostTracker
from app.observability.retry import async_retry_call
from app.observability.validator import ResponseValidator


class ResilientExecutor:
    """Executes LLM calls with automatic fallback from Gemini to Ollama, retries, caching, and validation."""

    def __init__(
        self,
        cost_tracker: Optional[CostTracker] = None,
        cache: Optional[ResponseCache] = None,
        validator: Optional[ResponseValidator] = None,
    ) -> None:
        self.settings = get_settings()
        self.cost_tracker = cost_tracker or CostTracker()
        self.cache = cache or ResponseCache()
        self.validator = validator or ResponseValidator()
        self.factory = get_llm_factory()

    async def invoke_with_fallback(
        self,
        messages: List[BaseMessage],
        primary_provider: Optional[LLMProviderType] = None,
        fallback_provider: Optional[LLMProviderType] = None,
        temperature: float = 0.1,
        timeout: Optional[float] = None,
        use_cache: bool = True,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Invoke primary LLM with fallback, caching, retries, and comprehensive error handling.

        Raises FallbackExhaustedError if both providers fail.
        """
        primary = primary_provider or self.settings.DEFAULT_LLM_PROVIDER
        fallback = fallback_provider or self.settings.FALLBACK_LLM_PROVIDER
        eff_timeout = timeout or self.settings.LLM_TIMEOUT

        # 1. Check response cache
        primary_info = self.factory.get_model_info(primary)
        if use_cache:
            prompt_str = "\n".join(str(m.content) for m in messages)
            cached_val = self.cache.get(primary_info.model, temperature, prompt_str)
            if cached_val is not None:
                logger.info(f"Served response from cache for model={primary_info.model}")
                return {
                    "content": cached_val,
                    "provider": primary.value,
                    "model": primary_info.model,
                    "cached": True,
                    "latency_seconds": 0.0,
                    "cost_usd": 0.0,
                    "fallback_used": False,
                }

        errors: Dict[str, str] = {}

        # 2. Attempt Primary Provider with retries
        try:
            logger.info(f"Invoking primary LLM provider: {primary.value} ({primary_info.model})")
            llm = self.factory.create_llm(
                provider=primary,
                temperature=temperature,
                timeout=eff_timeout,
                max_retries=0,  # We manage retries via async_retry_call
            )

            async def _call_primary():
                t0 = time.perf_counter()
                res = await asyncio.wait_for(llm.ainvoke(messages), timeout=eff_timeout)
                t_elapsed = time.perf_counter() - t0
                return res, t_elapsed

            response, latency = await async_retry_call(
                _call_primary,
                max_retries=max_retries,
                initial_delay=0.5,
            )

            raw_content = response.content if hasattr(response, "content") else str(response)
            validation = self.validator.validate(raw_content)

            if not validation.is_valid:
                raise ResponseValidationError(validation.reason or "Invalid LLM output")

            # Extract tokens and record cost
            usage = getattr(response, "usage_metadata", {}) or {}
            p_toks = usage.get("input_tokens", len(str(messages)) // 4)
            c_toks = usage.get("output_tokens", len(validation.cleaned_content) // 4)

            usage_record = self.cost_tracker.record_usage(
                provider=primary.value,
                model=primary_info.model,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                latency_seconds=latency,
                user_id=user_id,
                session_id=session_id,
            )

            # Write to cache
            if use_cache:
                self.cache.set(primary_info.model, temperature, prompt_str, validation.cleaned_content)

            return {
                "content": validation.cleaned_content,
                "provider": primary.value,
                "model": primary_info.model,
                "cached": False,
                "latency_seconds": round(latency, 4),
                "cost_usd": usage_record.cost.total_cost_usd,
                "tokens": usage_record.tokens.model_dump(),
                "fallback_used": False,
            }

        except Exception as e:
            err_msg = str(e)
            logger.warning(
                f"Primary provider [{primary.value}] failed ({type(e).__name__}: {err_msg}). "
                f"Initiating fallback to [{fallback.value}]..."
            )
            errors[primary.value] = err_msg

        # 3. Attempt Fallback Provider if primary failed and fallback is enabled
        if self.settings.ENABLE_LLM_FALLBACK and fallback != primary:
            fallback_info = self.factory.get_model_info(fallback)
            try:
                logger.info(
                    f"Invoking fallback LLM provider: {fallback.value} ({fallback_info.model})"
                )
                fb_llm = self.factory.create_llm(
                    provider=fallback,
                    temperature=temperature,
                    timeout=eff_timeout,
                    max_retries=0,
                )

                async def _call_fallback():
                    t0 = time.perf_counter()
                    res = await asyncio.wait_for(fb_llm.ainvoke(messages), timeout=eff_timeout)
                    t_elapsed = time.perf_counter() - t0
                    return res, t_elapsed

                fb_response, fb_latency = await async_retry_call(
                    _call_fallback,
                    max_retries=max_retries,
                    initial_delay=0.5,
                )

                fb_raw = fb_response.content if hasattr(fb_response, "content") else str(fb_response)
                fb_val = self.validator.validate(fb_raw)

                if not fb_val.is_valid:
                    raise ResponseValidationError(fb_val.reason or "Invalid fallback LLM output")

                fb_usage = getattr(fb_response, "usage_metadata", {}) or {}
                fb_p_toks = fb_usage.get("input_tokens", len(str(messages)) // 4)
                fb_c_toks = fb_usage.get("output_tokens", len(fb_val.cleaned_content) // 4)

                fb_record = self.cost_tracker.record_usage(
                    provider=fallback.value,
                    model=fallback_info.model,
                    prompt_tokens=fb_p_toks,
                    completion_tokens=fb_c_toks,
                    latency_seconds=fb_latency,
                    user_id=user_id,
                    session_id=session_id,
                )

                if use_cache:
                    self.cache.set(fallback_info.model, temperature, prompt_str, fb_val.cleaned_content)

                logger.info(f"Fallback to [{fallback.value}] succeeded in {fb_latency:.2f}s")
                return {
                    "content": fb_val.cleaned_content,
                    "provider": fallback.value,
                    "model": fallback_info.model,
                    "cached": False,
                    "latency_seconds": round(fb_latency, 4),
                    "cost_usd": fb_record.cost.total_cost_usd,
                    "tokens": fb_record.tokens.model_dump(),
                    "fallback_used": True,
                    "primary_error": errors.get(primary.value),
                }

            except Exception as fb_err:
                errors[fallback.value] = str(fb_err)
                logger.error(f"Fallback provider [{fallback.value}] also failed: {fb_err}")

        # 4. If BOTH providers failed, raise non-silent, descriptive error
        error_details = {
            "primary_provider": primary.value,
            "fallback_provider": fallback.value if self.settings.ENABLE_LLM_FALLBACK else None,
            "errors": errors,
        }
        msg = (
            f"All configured LLM providers failed to generate a response. "
            f"Primary [{primary.value}]: {errors.get(primary.value, 'Unknown')}. "
            f"Fallback [{fallback.value}]: {errors.get(fallback.value, 'Not attempted or failed')}."
        )
        logger.critical(msg)
        raise FallbackExhaustedError(message=msg, details=error_details)

    @staticmethod
    async def safe_execute_tool(
        tool_fn: Callable[..., Any],
        tool_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        """Safely execute a tool function, catching all exceptions and returning formatted error message.

        Prevents agent crashes while giving the LLM actionable error feedback.
        """
        t0 = time.perf_counter()
        try:
            if asyncio.iscoroutinefunction(tool_fn):
                res = await tool_fn(*args, **kwargs)
            else:
                res = tool_fn(*args, **kwargs)
            elapsed = round(time.perf_counter() - t0, 4)
            logger.debug(f"Tool '{tool_name}' executed safely in {elapsed}s")
            return str(res)
        except Exception as e:
            elapsed = round(time.perf_counter() - t0, 4)
            logger.error(
                f"Safe tool execution caught error in '{tool_name}' after {elapsed}s: {e}",
                exc_info=True,
            )
            return f"Error executing tool '{tool_name}': {type(e).__name__} - {str(e)}"

