"""Tests for independent Embedding Factory."""

import pytest
from langchain_ollama import OllamaEmbeddings
from app.embeddings.factory import EmbeddingFactory


def test_embedding_factory_initialization(embedding_factory: EmbeddingFactory):
    """Verify embedding factory returns OllamaEmbeddings with correct settings."""
    embeddings = embedding_factory.create_embeddings()
    assert isinstance(embeddings, OllamaEmbeddings)
    assert embeddings.model == "qwen3-embedding:0.6b"


@pytest.mark.asyncio
async def test_live_embedding_generation(embedding_factory: EmbeddingFactory):
    """Verify live embedding generation with local Ollama qwen3-embedding model."""
    embeddings = embedding_factory.create_embeddings()
    vector = await embeddings.aembed_query("LangGraph Agent State")
    assert isinstance(vector, list)
    assert len(vector) == 1024
    assert all(isinstance(val, float) for val in vector)

