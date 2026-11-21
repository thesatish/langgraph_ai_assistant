"""LLM Factory for instantiating and configuring Ollama and Google Gemini models."""

from typing import Any, Dict, List, Optional
import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from app.config.settings import LLMProviderType, Settings, get_settings
from app.core.exceptions import (
    ConfigurationError,
    LLMAuthenticationError,
    LLMProviderError,
    LLMTimeoutError,
)
from app.core.logging import logger
from app.llm.callbacks import MetricsCallbackHandler
from app.llm.schemas import ModelInfo


class LLMFactory:
    """Factory responsible for instantiating ChatOpenAI instances configured for

    either local Ollama or Google Gemini via OpenAI-compatible endpoints.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def get_model_info(self, provider: Optional[LLMProviderType] = None) -> ModelInfo:
        """Return standardized model information for a given provider."""
        target_provider = provider or self.settings.DEFAULT_LLM_PROVIDER

        if target_provider == LLMProviderType.OLLAMA:
            return ModelInfo(
                provider="ollama",
                model=self.settings.MODEL,
                base_url=self.settings.BASE_URL,
                temperature=self.settings.LLM_TEMPERATURE,
                timeout=self.settings.LLM_TIMEOUT,
                supports_tools=True,
                supports_streaming=True,
            )
        elif target_provider == LLMProviderType.GEMINI:
            return ModelInfo(
                provider="gemini",
                model=self.settings.GEMINI_MODEL,
                base_url=self.settings.GEMINI_BASE_URL,
                temperature=self.settings.LLM_TEMPERATURE,
                timeout=self.settings.LLM_TIMEOUT,
                supports_tools=True,
                supports_streaming=True,
            )
        else:
            raise ConfigurationError(f"Unsupported LLM provider: {target_provider}")

    def create_llm(
        self,
        provider: Optional[LLMProviderType] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        max_tokens: Optional[int] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> BaseChatModel:
        """Instantiate a BaseChatModel for the requested provider without fallbacks."""
        target_provider = provider or self.settings.DEFAULT_LLM_PROVIDER
        temp = temperature if temperature is not None else self.settings.LLM_TEMPERATURE
        to = timeout if timeout is not None else self.settings.LLM_TIMEOUT
        retries = max_retries if max_retries is not None else self.settings.LLM_MAX_RETRIES

        if target_provider == LLMProviderType.OLLAMA:
            logger.info(
                f"Initializing Ollama LLM: model={self.settings.MODEL} "
                f"base_url={self.settings.BASE_URL} temp={temp}"
            )
            return ChatOpenAI(
                base_url=self.settings.BASE_URL,
                api_key=self.settings.API_KEY,
                model=self.settings.MODEL,
                temperature=temp,
                timeout=to,
                max_retries=retries,
                max_tokens=max_tokens,
                callbacks=callbacks,
            )

        elif target_provider == LLMProviderType.GEMINI:
            if not self.settings.GEMINI_API_KEY or not self.settings.GEMINI_API_KEY.get_secret_value():
                raise LLMAuthenticationError(
                    message="GEMINI_API_KEY environment variable is not set or empty.",
                    provider="gemini",
                )

            logger.info(
                f"Initializing Gemini LLM: model={self.settings.GEMINI_MODEL} "
                f"base_url={self.settings.GEMINI_BASE_URL} temp={temp}"
            )
            return ChatOpenAI(
                base_url=self.settings.GEMINI_BASE_URL,
                api_key=self.settings.GEMINI_API_KEY.get_secret_value(),
                model=self.settings.GEMINI_MODEL,
                temperature=temp,
                timeout=to,
                max_retries=retries,
                max_tokens=max_tokens,
                callbacks=callbacks,
            )

        else:
            raise ConfigurationError(f"Unsupported LLM provider requested: {target_provider}")

    def create_resilient_llm(
        self,
        primary_provider: Optional[LLMProviderType] = None,
        fallback_provider: Optional[LLMProviderType] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
        max_tokens: Optional[int] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> BaseChatModel:
        """Create a primary LLM configured with automatic fallback to secondary provider."""
        primary_type = primary_provider or self.settings.DEFAULT_LLM_PROVIDER
        fallback_type = fallback_provider or self.settings.FALLBACK_LLM_PROVIDER

        primary_llm = self.create_llm(
            provider=primary_type,
            temperature=temperature,
            timeout=timeout,
            max_tokens=max_tokens,
            callbacks=callbacks,
        )

        if not self.settings.ENABLE_LLM_FALLBACK or primary_type == fallback_type:
            return primary_llm

        try:
            fallback_llm = self.create_llm(
                provider=fallback_type,
                temperature=temperature,
                timeout=timeout,
                max_tokens=max_tokens,
                callbacks=callbacks,
            )
            logger.info(
                f"Configured resilient LLM pipeline: Primary [{primary_type.value}] -> "
                f"Fallback [{fallback_type.value}]"
            )
            return primary_llm.with_fallbacks([fallback_llm])
        except LLMAuthenticationError as e:
            logger.warning(
                f"Fallback provider [{fallback_type.value}] could not be configured "
                f"({e.message}). Proceeding with primary provider only."
            )
            return primary_llm

    async def check_health(self, provider: Optional[LLMProviderType] = None) -> Dict[str, Any]:
        """Perform a live health probe against the target provider."""
        target_provider = provider or self.settings.DEFAULT_LLM_PROVIDER
        info = self.get_model_info(target_provider)

        metrics = MetricsCallbackHandler()
        try:
            llm = self.create_llm(provider=target_provider, timeout=10.0, callbacks=[metrics])
            response = await llm.ainvoke([HumanMessage(content="Respond with: PING_OK")])
            content = response.content.strip() if isinstance(response.content, str) else str(response.content)

            return {
                "provider": target_provider.value,
                "model": info.model,
                "status": "healthy",
                "sample_response": content,
                "latency_seconds": metrics.last_usage.latency_seconds,
            }
        except httpx.ConnectError as e:
            return {
                "provider": target_provider.value,
                "model": info.model,
                "status": "unreachable",
                "error": f"Connection refused to {info.base_url}: {str(e)}",
            }
        except Exception as e:
            return {
                "provider": target_provider.value,
                "model": info.model,
                "status": "degraded",
                "error": str(e),
            }


# Default singleton instance
_factory_instance: Optional[LLMFactory] = None


def get_llm_factory() -> LLMFactory:
    """Dependency injection helper for obtaining LLMFactory instance."""
    global _factory_instance
    if _factory_instance is None:
        _factory_instance = LLMFactory()
    return _factory_instance
