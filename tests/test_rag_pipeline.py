"""Unit tests for RAGService and document_search tool."""

import pytest
import pymupdf
from langchain_core.embeddings import FakeEmbeddings

from app.rag.pdf_processor import PDFProcessor
from app.rag.retriever import RAGService
from app.rag.schemas import RetrievedChunk
from app.tools.document_search import document_search_tool
from app.vector_store.chroma import ChromaVectorStore


def _create_sample_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 100), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def rag_service(tmp_path):
    store = ChromaVectorStore(
        collection_name="test_rag_collection",
        persist_directory=str(tmp_path / "rag_chroma"),
        embeddings=FakeEmbeddings(size=1024),
    )
    processor = PDFProcessor(chunk_size=200, chunk_overlap=20)
    return RAGService(vector_store=store, pdf_processor=processor)


@pytest.mark.asyncio
async def test_rag_ingest_and_retrieve(rag_service: RAGService):
    pdf_bytes = _create_sample_pdf([
        "Page 1: Artificial intelligence research assistant architecture using LangGraph.",
        "Page 2: Vector embeddings are generated with Ollama and stored in ChromaDB.",
    ])

    ingestion = await rag_service.ingest_pdf(
        source=pdf_bytes,
        document_id="doc-research-1",
        filename="research_assistant.pdf",
        user_id="user-1",
    )
    assert ingestion.status == "success"
    assert ingestion.total_pages == 2
    assert ingestion.total_chunks >= 2

    # Retrieve chunks
    results = await rag_service.retrieve_chunks(
        query="LangGraph architecture",
        document_ids=["doc-research-1"],
        k=2,
    )
    assert len(results.chunks) >= 1
    chunk = results.chunks[0]
    assert chunk.document_id == "doc-research-1"
    assert chunk.filename == "research_assistant.pdf"
    assert chunk.page_number in (1, 2)


def test_format_context_with_citations(rag_service: RAGService):
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            content="Stateful multi-agent execution.",
            document_id="doc-1",
            filename="intro.pdf",
            page_number=1,
            score=0.12,
        ),
        RetrievedChunk(
            chunk_id="c2",
            content="Contextual compression reduces prompt tokens.",
            document_id="doc-1",
            filename="intro.pdf",
            page_number=3,
            score=0.25,
        ),
    ]
    formatted = rag_service.format_context_with_citations(chunks)
    assert "[Source: intro.pdf, Page: 1]" in formatted
    assert "[Source: intro.pdf, Page: 3]" in formatted
    assert "Stateful multi-agent execution." in formatted


@pytest.mark.asyncio
async def test_document_replacement(rag_service: RAGService):
    pdf_v1 = _create_sample_pdf(["Document Version 1 content."])
    pdf_v2 = _create_sample_pdf(["Document Version 2 updated content."])

    # Ingest version 1
    await rag_service.ingest_pdf(
        source=pdf_v1,
        document_id="doc-replace-test",
        filename="version_doc.pdf",
    )
    chunks_v1 = await rag_service.vector_store.get_document_chunks("doc-replace-test")
    assert len(chunks_v1) == 1
    assert "Version 1" in chunks_v1[0]["content"]

    # Replace with version 2
    await rag_service.replace_document(
        source=pdf_v2,
        document_id="doc-replace-test",
        filename="version_doc.pdf",
    )
    chunks_v2 = await rag_service.vector_store.get_document_chunks("doc-replace-test")
    assert len(chunks_v2) == 1
    assert "Version 2 updated" in chunks_v2[0]["content"]


def test_document_search_tool_schema():
    assert document_search_tool.name == "document_search"
    schema = document_search_tool.args_schema.model_json_schema()
    assert "query" in schema["properties"]
    assert "document_id" in schema["properties"]
    assert "use_mmr" in schema["properties"]

