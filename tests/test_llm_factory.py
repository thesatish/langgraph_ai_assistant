"""Tests for LLM Factory, callback handling, and fallback behavior."""

import pytest
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from app.config.settings import LLMProviderType, Settings
from app.core.exceptions import LLMAuthenticationError
from app.llm.callbacks import MetricsCallbackHandler
from app.llm.factory import LLMFactory


def test_ollama_llm_instantiation(llm_factory: LLMFactory):
    """Verify Ollama ChatOpenAI model is initialized with correct parameters."""
    llm = llm_factory.create_llm(provider=LLMProviderType.OLLAMA)
    assert isinstance(llm, ChatOpenAI)
    assert str(llm.openai_api_base).rstrip("/") == "http://localhost:11434/v1"
    assert llm.model_name == "qwen3:4b"


def test_gemini_missing_api_key_raises_auth_error(llm_factory: LLMFactory):
    """Verify requesting Gemini without an API key raises LLMAuthenticationError."""
    with pytest.raises(LLMAuthenticationError) as exc_info:
        llm_factory.create_llm(provider=LLMProviderType.GEMINI)
    assert "GEMINI_API_KEY" in exc_info.value.message


def test_gemini_instantiation_with_key():
    """Verify Gemini ChatOpenAI model is initialized when API key is provided."""
    settings = Settings(
        GEMINI_API_KEY="test_gemini_key",
        GEMINI_MODEL="gemini-3.5-flash-lite",
    )
    factory = LLMFactory(settings=settings)
    llm = factory.create_llm(provider=LLMProviderType.GEMINI)
    assert isinstance(llm, ChatOpenAI)
    assert "googleapis.com" in str(llm.openai_api_base)
    assert llm.model_name == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_ollama_live_invocation(llm_factory: LLMFactory):
    """Verify live invocation of local Ollama model and callback metrics."""
    metrics = MetricsCallbackHandler()
    llm = llm_factory.create_llm(
        provider=LLMProviderType.OLLAMA,
        timeout=300.0,
        max_retries=0,
        callbacks=[metrics],
    )

    response = await llm.ainvoke([HumanMessage(content="Return the single word: VERIFIED")])
    assert response is not None
    assert len(response.content) > 0
    assert metrics.last_usage.latency_seconds > 0.0


def test_resilient_llm_configuration(llm_factory: LLMFactory):
    """Verify resilient LLM wraps providers properly."""
    resilient_llm = llm_factory.create_resilient_llm(
        primary_provider=LLMProviderType.OLLAMA,
        fallback_provider=LLMProviderType.OLLAMA,
    )
    assert resilient_llm is not None
