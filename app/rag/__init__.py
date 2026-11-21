"""RAG pipeline package for PDF ingestion, semantic chunking, and grounded retrieval."""

from app.rag.pdf_processor import PDFProcessingError, PDFProcessor
from app.rag.retriever import RAGError, RAGService, get_rag_service
from app.rag.schemas import (
    DocumentMetadata,
    IngestionResult,
    RAGSearchFilter,
    RAGSearchResult,
    RetrievedChunk,
)

__all__ = [
    "PDFProcessor",
    "PDFProcessingError",
    "RAGService",
    "RAGError",
    "get_rag_service",
    "DocumentMetadata",
    "IngestionResult",
    "RetrievedChunk",
    "RAGSearchFilter",
    "RAGSearchResult",
]

