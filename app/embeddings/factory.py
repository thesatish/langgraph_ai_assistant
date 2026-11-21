"""Embedding Factory for initializing vector embedding models independently of LLMs."""

from typing import Any, Dict, Optional
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from app.config.settings import EmbeddingProviderType, Settings, get_settings
from app.core.exceptions import ConfigurationError, EmbeddingProviderError
from app.core.logging import logger
from app.embeddings.schemas import EmbeddingInfo


class EmbeddingFactory:
    """Factory for creating LangChain Embeddings instances based on independent configuration."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def get_embedding_info(self) -> EmbeddingInfo:
        """Return metadata for the currently configured embedding model."""
        return EmbeddingInfo(
            provider=self.settings.EMBEDDING_PROVIDER.value,
            model=self.settings.EMBEDDING_MODEL,
            base_url=self.settings.EMBEDDING_BASE_URL,
        )

    def create_embeddings(
        self,
        provider: Optional[EmbeddingProviderType] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> Embeddings:
        """Instantiate an Embeddings client for vector search and document indexing."""
        target_provider = provider or self.settings.EMBEDDING_PROVIDER
        target_model = model or self.settings.EMBEDDING_MODEL
        target_base_url = base_url or self.settings.EMBEDDING_BASE_URL

        if target_provider == EmbeddingProviderType.OLLAMA:
            logger.info(
                f"Initializing Ollama Embeddings: model={target_model} "
                f"base_url={target_base_url}"
            )
            try:
                return OllamaEmbeddings(
                    base_url=target_base_url,
                    model=target_model,
                )
            except Exception as e:
                raise EmbeddingProviderError(
                    message=f"Failed to initialize Ollama embeddings: {str(e)}",
                    provider="ollama",
                ) from e

        else:
            raise ConfigurationError(
                f"Unsupported embedding provider: {target_provider}. Only 'ollama' is supported at present."
            )

    async def check_health(self) -> Dict[str, Any]:
        """Perform a test embedding computation to verify service connectivity."""
        info = self.get_embedding_info()
        try:
            emb = self.create_embeddings()
            # embed a short probe token
            vector = await emb.aembed_query("test-connectivity-probe")
            return {
                "provider": info.provider,
                "model": info.model,
                "status": "healthy",
                "embedding_dimension": len(vector),
            }
        except Exception as e:
            return {
                "provider": info.provider,
                "model": info.model,
                "status": "unhealthy",
                "error": str(e),
            }


_embedding_factory: Optional[EmbeddingFactory] = None


def get_embedding_factory() -> EmbeddingFactory:
    """Dependency injection helper for obtaining EmbeddingFactory singleton."""
    global _embedding_factory
    if _embedding_factory is None:
        _embedding_factory = EmbeddingFactory()
    return _embedding_factory

