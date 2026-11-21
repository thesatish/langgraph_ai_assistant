"""Application configuration management using Pydantic Settings."""

from enum import Enum
from functools import lru_cache
from typing import Optional
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProviderType(str, Enum):
    """Supported LLM providers."""
    OLLAMA = "ollama"
    GEMINI = "gemini"


class EmbeddingProviderType(str, Enum):
    """Supported Embedding providers."""
    OLLAMA = "ollama"
    OPENAI = "openai"


class VectorDBType(str, Enum):
    """Supported vector database backends."""
    CHROMA = "chroma"
    MONGODB = "mongodb"


class Settings(BaseSettings):
    """Central application configuration loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # General App Settings
    ENVIRONMENT: str = Field(default="development", description="Runtime environment")
    LOG_LEVEL: str = Field(default="INFO", description="Application log level")
    DEBUG: bool = Field(default=False, description="Debug mode")

    # Primary LLM Configuration (Ollama - Default Local)
    DEFAULT_LLM_PROVIDER: LLMProviderType = Field(
        default=LLMProviderType.OLLAMA,
        description="Active LLM provider for the agent (ollama or gemini)",
    )
    BASE_URL: str = Field(
        default="http://localhost:11434/v1",
        description="Base URL for local Ollama OpenAI-compatible endpoint",
    )
    API_KEY: str = Field(
        default="ollama",
        description="API Key for Ollama OpenAI compatibility layer",
    )
    MODEL: str = Field(
        default="qwen3:4b",
        description="Model identifier for Ollama LLM",
    )
    LLM_TEMPERATURE: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for LLM responses",
    )
    LLM_TIMEOUT: float = Field(
        default=120.0,
        gt=0.0,
        description="HTTP request timeout in seconds for LLM calls (120s accommodates CPU inference for local models)",
    )
    LLM_MAX_RETRIES: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum retry attempts on transient network or rate-limit errors",
    )

    # Provider 2: Google Gemini (OpenAI-compatible endpoint)
    GEMINI_BASE_URL: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        description="OpenAI-compatible base URL for Google Gemini",
    )
    GEMINI_API_KEY: Optional[SecretStr] = Field(
        default=None,
        description="API Key for Google Gemini. Kept as a SecretStr to prevent accidental leaks.",
    )
    GEMINI_MODEL: str = Field(
        default="gemini-3.5-flash-lite",
        description="Model identifier for Google Gemini",
    )

    # Reliability & Fallback
    ENABLE_LLM_FALLBACK: bool = Field(
        default=True,
        description="Automatically fallback to secondary provider if primary fails",
    )
    FALLBACK_LLM_PROVIDER: LLMProviderType = Field(
        default=LLMProviderType.OLLAMA,
        description="Fallback provider if primary provider encounters an unrecoverable failure",
    )

    # Embedding Configuration (Independent from LLM)
    EMBEDDING_PROVIDER: EmbeddingProviderType = Field(
        default=EmbeddingProviderType.OLLAMA,
        description="Active embedding provider for RAG",
    )
    EMBEDDING_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Base URL for embedding model service",
    )
    EMBEDDING_MODEL: str = Field(
        default="qwen3-embedding:0.6b",
        description="Model identifier for vector embeddings",
    )

    # Vector Database & Persistence
    VECTOR_DB_TYPE: VectorDBType = Field(
        default=VectorDBType.CHROMA,
        description="Vector database backend abstraction",
    )
    CHROMA_PERSIST_DIRECTORY: str = Field(
        default="./data/chroma",
        description="Directory for local ChromaDB persistent index storage",
    )
    DATABASE_URL: str = Field(
        default="sqlite+aiosqlite:///./data/app.db",
        description="Database URL for application metadata and long term memory",
    )
    REDIS_URL: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL for caching and state management",
    )

    # Observability (LangSmith)
    LANGCHAIN_TRACING_V2: bool = Field(
        default=False,
        description="Enable LangSmith distributed tracing",
    )
    LANGCHAIN_ENDPOINT: str = Field(
        default="https://api.smith.langchain.com",
        description="LangSmith API endpoint",
    )
    LANGCHAIN_API_KEY: Optional[SecretStr] = Field(
        default=None,
        description="LangSmith API key",
    )
    LANGCHAIN_PROJECT: str = Field(
        default="ai-research-assistant",
        description="LangSmith tracking project name",
    )

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper_v = v.upper()
        if upper_v not in valid_levels:
            raise ValueError(f"Invalid LOG_LEVEL '{v}'. Must be one of {valid_levels}")
        return upper_v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Dependency injection helper to obtain cached application settings."""
    return Settings()
