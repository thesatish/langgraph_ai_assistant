"""Tests for environment and configuration loading."""

import pytest
from pydantic import ValidationError
from app.config.settings import Settings, LLMProviderType, EmbeddingProviderType


def test_default_settings_loading():
    """Verify that default settings instantiate with expected values."""
    settings = Settings()
    assert settings.DEFAULT_LLM_PROVIDER in (LLMProviderType.OLLAMA, LLMProviderType.GEMINI)
    assert settings.BASE_URL.startswith("http")
    assert settings.MODEL == "qwen3:4b"
    assert settings.EMBEDDING_PROVIDER == EmbeddingProviderType.OLLAMA
    assert settings.EMBEDDING_MODEL == "qwen3-embedding:0.6b"


def test_log_level_validation():
    """Verify that invalid log level raises ValueError."""
    with pytest.raises(ValidationError):
        Settings(LOG_LEVEL="INVALID_LEVEL")


def test_custom_settings_override():
    """Verify that configuration attributes can be overridden cleanly."""
    settings = Settings(
        MODEL="custom-model",
        LLM_TEMPERATURE=0.7,
        LLM_TIMEOUT=45.0,
    )
    assert settings.MODEL == "custom-model"
    assert settings.LLM_TEMPERATURE == 0.7
    assert settings.LLM_TIMEOUT == 45.0

