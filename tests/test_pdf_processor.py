"""Unit tests for PDFProcessor validation, extraction, and chunking."""

import pytest
import pymupdf
from app.rag.pdf_processor import PDFProcessingError, PDFProcessor


def _create_sample_pdf_bytes(pages_text: list[str]) -> bytes:
    """Helper to synthesize an in-memory PDF with specified text per page."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 100), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_pdf_validation_success():
    processor = PDFProcessor()
    pdf_bytes = _create_sample_pdf_bytes(["Test Page 1"])
    validated = processor.validate_pdf(pdf_bytes, filename="sample.pdf")
    assert validated.startswith(b"%PDF-")


def test_pdf_validation_empty_bytes():
    processor = PDFProcessor()
    with pytest.raises(PDFProcessingError) as exc_info:
        processor.validate_pdf(b"", filename="empty.pdf")
    assert "empty" in exc_info.value.message


def test_pdf_validation_invalid_header():
    processor = PDFProcessor()
    with pytest.raises(PDFProcessingError) as exc_info:
        processor.validate_pdf(b"NOT_A_PDF_CONTENT", filename="corrupt.pdf")
    assert "Missing %PDF-" in exc_info.value.message


def test_pdf_validation_size_limit():
    processor = PDFProcessor(max_file_size_bytes=100)
    pdf_bytes = _create_sample_pdf_bytes(["Large PDF page exceeding limit"])
    with pytest.raises(PDFProcessingError) as exc_info:
        processor.validate_pdf(pdf_bytes, filename="large.pdf")
    assert "exceeds maximum allowed size" in exc_info.value.message


def test_pdf_page_extraction():
    processor = PDFProcessor()
    pages_input = [
        "Page 1: Introduction to Quantum Mechanics.",
        "Page 2: Wave-Particle Duality and Schrödinger Equation.",
        "Page 3: Quantum Superposition and Entanglement.",
    ]
    pdf_bytes = _create_sample_pdf_bytes(pages_input)
    extracted = processor.extract_pages(pdf_bytes, filename="quantum.pdf")

    assert len(extracted) == 3
    assert extracted[0][0] == 1
    assert "Introduction to Quantum Mechanics" in extracted[0][1]
    assert extracted[1][0] == 2
    assert "Schrödinger" in extracted[1][1]
    assert extracted[2][0] == 3
    assert "Entanglement" in extracted[2][1]


def test_pdf_processing_and_chunking():
    processor = PDFProcessor(chunk_size=100, chunk_overlap=20)
    long_text = "LangGraph provides cyclic stateful agent execution. " * 10
    pdf_bytes = _create_sample_pdf_bytes([long_text, "Page 2: Additional context."])

    documents = processor.process_pdf(
        source=pdf_bytes,
        document_id="doc-quantum-01",
        filename="quantum.pdf",
        user_id="user-123",
    )

    assert len(documents) > 1
    # Check first chunk metadata
    first_doc = documents[0]
    assert first_doc.metadata["document_id"] == "doc-quantum-01"
    assert first_doc.metadata["filename"] == "quantum.pdf"
    assert first_doc.metadata["page_number"] == 1
    assert first_doc.metadata["user_id"] == "user-123"
    assert first_doc.metadata["total_pages"] == 2

    # Check page 2 document
    page2_docs = [d for d in documents if d.metadata["page_number"] == 2]
    assert len(page2_docs) == 1
    assert "Page 2: Additional context" in page2_docs[0].page_content

