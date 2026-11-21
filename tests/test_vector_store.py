"""Unit tests for ChromaVectorStore adapter."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from app.vector_store.chroma import ChromaVectorStore


@pytest.fixture
def fake_vector_store(tmp_path):
    """Fixture providing an isolated ChromaVectorStore instance for testing."""
    fake_embeddings = FakeEmbeddings(size=1024)
    store = ChromaVectorStore(
        collection_name="test_ai_research",
        persist_directory=str(tmp_path / "chroma_test"),
        embeddings=fake_embeddings,
    )
    return store


@pytest.mark.asyncio
async def test_add_and_similarity_search(fake_vector_store: ChromaVectorStore):
    docs = [
        Document(
            page_content="LangGraph is a library for building stateful, multi-agent applications with LLMs.",
            metadata={"document_id": "doc-lg", "filename": "langgraph.pdf", "page_number": 1},
        ),
        Document(
            page_content="PyMuPDF provides high-performance PDF text and metadata extraction.",
            metadata={"document_id": "doc-mupdf", "filename": "pymupdf.pdf", "page_number": 1},
        ),
    ]

    added_ids = await fake_vector_store.add_documents(docs)
    assert len(added_ids) == 2

    # Perform similarity search
    results = await fake_vector_store.similarity_search_with_score(
        query="LangGraph multi-agent",
        k=2,
    )
    assert len(results) == 2
    assert isinstance(results[0], tuple)
    assert isinstance(results[0][0], Document)
    assert isinstance(results[0][1], float)


@pytest.mark.asyncio
async def test_mmr_search(fake_vector_store: ChromaVectorStore):
    docs = [
        Document(
            page_content="Machine learning model training requires stochastic gradient descent.",
            metadata={"document_id": "doc-ml", "filename": "ml.pdf", "page_number": 1},
        ),
        Document(
            page_content="Deep learning architectures rely on multi-layer perceptrons and attention.",
            metadata={"document_id": "doc-dl", "filename": "dl.pdf", "page_number": 2},
        ),
    ]
    await fake_vector_store.add_documents(docs)

    mmr_results = await fake_vector_store.max_marginal_relevance_search(
        query="deep learning architectures",
        k=1,
    )
    assert len(mmr_results) == 1
    assert isinstance(mmr_results[0], Document)


@pytest.mark.asyncio
async def test_document_specific_filtering(fake_vector_store: ChromaVectorStore):
    docs = [
        Document(
            page_content="Chapter 1: Agent State and Memory.",
            metadata={"document_id": "doc-A", "filename": "book_a.pdf", "page_number": 1},
        ),
        Document(
            page_content="Chapter 1: Vector Search and ChromaDB.",
            metadata={"document_id": "doc-B", "filename": "book_b.pdf", "page_number": 1},
        ),
    ]
    await fake_vector_store.add_documents(docs)

    # Filter only for document_id == "doc-B"
    results = await fake_vector_store.similarity_search_with_score(
        query="Chapter 1",
        k=2,
        filters={"document_id": "doc-B"},
    )
    assert len(results) == 1
    assert results[0][0].metadata["document_id"] == "doc-B"
    assert "Vector Search" in results[0][0].page_content


@pytest.mark.asyncio
async def test_delete_by_document_id(fake_vector_store: ChromaVectorStore):
    docs = [
        Document(
            page_content="Doc 1 Chunk 1",
            metadata={"document_id": "doc-to-delete", "filename": "delete_me.pdf", "page_number": 1},
        ),
        Document(
            page_content="Doc 1 Chunk 2",
            metadata={"document_id": "doc-to-delete", "filename": "delete_me.pdf", "page_number": 2},
        ),
        Document(
            page_content="Doc 2 Chunk 1",
            metadata={"document_id": "doc-keep", "filename": "keep.pdf", "page_number": 1},
        ),
    ]
    await fake_vector_store.add_documents(docs)

    # Verify initial count
    chunks_before = await fake_vector_store.get_document_chunks("doc-to-delete")
    assert len(chunks_before) == 2

    # Delete doc-to-delete
    deleted = await fake_vector_store.delete_by_document_id("doc-to-delete")
    assert deleted is True

    # Verify doc-to-delete chunks are gone
    chunks_after = await fake_vector_store.get_document_chunks("doc-to-delete")
    assert len(chunks_after) == 0

    # Verify doc-keep remains
    keep_chunks = await fake_vector_store.get_document_chunks("doc-keep")
    assert len(keep_chunks) == 1

