"""Retry Policies with Exponential Backoff, Jitter, and Exception Filtering."""

import asyncio
import functools
import random
import time
from typing import Any, Callable, Optional, Sequence, Tuple, Type
import httpx

from app.core.exceptions import AppException, LLMAuthenticationError, LLMTimeoutError
from app.core.logging import logger

DEFAULT_RETRYABLE_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    LLMTimeoutError,
    ConnectionError,
    TimeoutError,
)


def is_retryable_exception(exc: BaseException) -> bool:
    """Determine whether an exception is considered transient and safe to retry."""
    # Never retry authentication or permanent client errors
    if isinstance(exc, (LLMAuthenticationError, ValueError, KeyError, TypeError)):
        return False

    if isinstance(exc, DEFAULT_RETRYABLE_EXCEPTIONS):
        return True

    # Check for HTTP 429 (rate limit) or 5xx server errors
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code in [429, 500, 502, 503, 504]

    if isinstance(exc, AppException):
        return exc.status_code in [429, 500, 502, 503, 504]

    return False


async def async_retry_call(
    func: Callable[..., Any],
    *args: Any,
    max_retries: int = 3,
    initial_delay: float = 0.5,
    backoff_factor: float = 2.0,
    max_delay: float = 10.0,
    jitter: bool = True,
    retryable_exceptions: Optional[Sequence[Type[BaseException]]] = None,
    **kwargs: Any,
) -> Any:
    """Execute an async callable with exponential backoff and jitter."""
    attempt = 0
    delay = initial_delay

    while True:
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            attempt += 1
            is_retryable = (
                any(isinstance(e, ex_cls) for ex_cls in retryable_exceptions)
                if retryable_exceptions
                else is_retryable_exception(e)
            )

            if not is_retryable or attempt > max_retries:
                logger.error(
                    f"[Retry Exhausted] Operation '{func.__name__}' failed after {attempt} attempt(s): {e}"
                )
                raise e

            sleep_time = min(delay, max_delay)
            if jitter:
                sleep_time += random.uniform(0.0, 0.2 * sleep_time)

            logger.warning(
                f"[Retry Attempt {attempt}/{max_retries}] Operation '{func.__name__}' encountered "
                f"{type(e).__name__}: {e}. Retrying in {sleep_time:.2f}s..."
            )
            await asyncio.sleep(sleep_time)
            delay *= backoff_factor


def with_retry(
    max_retries: int = 3,
    initial_delay: float = 0.5,
    backoff_factor: float = 2.0,
    max_delay: float = 10.0,
    jitter: bool = True,
    retryable_exceptions: Optional[Sequence[Type[BaseException]]] = None,
) -> Callable:
    """Decorator applying exponential backoff retry policy to async functions."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await async_retry_call(
                fn,
                *args,
                max_retries=max_retries,
                initial_delay=initial_delay,
                backoff_factor=backoff_factor,
                max_delay=max_delay,
                jitter=jitter,
                retryable_exceptions=retryable_exceptions,
                **kwargs,
            )

        return wrapper

    return decorator

