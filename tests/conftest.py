"""Pytest fixtures for Phase 1 tests."""

import pytest
from app.config.settings import Settings
from app.llm.factory import LLMFactory
from app.embeddings.factory import EmbeddingFactory


@pytest.fixture
def test_settings() -> Settings:
    """Fixture providing isolated Settings instance."""
    return Settings(
        ENVIRONMENT="testing",
        LOG_LEVEL="DEBUG",
        DEFAULT_LLM_PROVIDER="ollama",
        BASE_URL="http://localhost:11434/v1",
        API_KEY="ollama",
        MODEL="qwen3:4b",
        LLM_TEMPERATURE=0.0,
        LLM_TIMEOUT=120.0,
        LLM_MAX_RETRIES=2,
        GEMINI_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/",
        GEMINI_API_KEY=None,
        GEMINI_MODEL="gemini-3.5-flash-lite",
        ENABLE_LLM_FALLBACK=True,
        FALLBACK_LLM_PROVIDER="ollama",
        EMBEDDING_PROVIDER="ollama",
        EMBEDDING_BASE_URL="http://localhost:11434",
        EMBEDDING_MODEL="qwen3-embedding:0.6b",
    )


@pytest.fixture
def llm_factory(test_settings: Settings) -> LLMFactory:
    """Fixture providing LLMFactory using test_settings."""
    return LLMFactory(settings=test_settings)


@pytest.fixture
def embedding_factory(test_settings: Settings) -> EmbeddingFactory:
    """Fixture providing EmbeddingFactory using test_settings."""
    return EmbeddingFactory(settings=test_settings)
