"""PDF validation, text extraction, and chunking pipeline."""

from pathlib import Path
from typing import List, Optional, Union
import pymupdf  # PyMuPDF
import pypdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import AppException
from app.core.logging import logger
from app.rag.schemas import DocumentMetadata


class PDFProcessingError(AppException):
    """Exception raised during PDF validation or extraction."""
    def __init__(self, message: str, details: Optional[dict] = None) -> None:
        super().__init__(message=message, status_code=400, details=details)


class PDFProcessor:
    """Extracts text page-by-page from PDF documents and generates chunked documents with citations."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        max_file_size_bytes: int = 50 * 1024 * 1024,  # 50 MB
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_file_size_bytes = max_file_size_bytes
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

    def validate_pdf(
        self,
        source: Union[str, Path, bytes],
        filename: str = "document.pdf",
    ) -> bytes:
        """Validate file size and magic byte signatures."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise PDFProcessingError(f"File not found: {path}")
            file_bytes = path.read_bytes()
        elif isinstance(source, bytes):
            file_bytes = source
        else:
            raise PDFProcessingError(f"Unsupported source type: {type(source).__name__}")

        # Check size
        if len(file_bytes) == 0:
            raise PDFProcessingError(f"File '{filename}' is empty (0 bytes).")
        if len(file_bytes) > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            size_mb = len(file_bytes) / (1024 * 1024)
            raise PDFProcessingError(
                f"File '{filename}' exceeds maximum allowed size: {size_mb:.2f}MB > {max_mb:.2f}MB"
            )

        # Check PDF magic bytes (%PDF-)
        if not file_bytes.startswith(b"%PDF-"):
            raise PDFProcessingError(
                f"File '{filename}' is not a valid PDF. Missing %PDF- header magic bytes."
            )

        return file_bytes

    def extract_pages(
        self,
        file_bytes: bytes,
        filename: str,
    ) -> List[tuple[int, str]]:
        """Extract text from PDF page-by-page, returning list of (page_number, text)."""
        pages: List[tuple[int, str]] = []

        # 1. Primary extractor: PyMuPDF (fitz)
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            total_pages = len(doc)
            for page_index in range(total_pages):
                page = doc[page_index]
                text = page.get_text()
                if text.strip():
                    pages.append((page_index + 1, text.strip()))
            doc.close()
            if pages:
                return pages
        except Exception as e:
            logger.warning(f"PyMuPDF extraction failed for '{filename}', falling back to PyPDF: {e}")

        # 2. Secondary fallback extractor: PyPDF
        try:
            import io
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            for page_index, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append((page_index + 1, text.strip()))
            if pages:
                return pages
        except Exception as e:
            logger.error(f"PyPDF fallback extraction also failed for '{filename}': {e}")
            raise PDFProcessingError(f"Failed to extract readable text from '{filename}': {e}")

        if not pages:
            logger.warning(f"No extractable text found in '{filename}'. It may contain scanned images only.")
        return pages

    def process_pdf(
        self,
        source: Union[str, Path, bytes],
        document_id: str,
        filename: str,
        user_id: Optional[str] = None,
    ) -> List[Document]:
        """Validate, extract, and chunk a PDF into LangChain Document instances with provenance metadata."""
        file_bytes = self.validate_pdf(source, filename=filename)
        pages = self.extract_pages(file_bytes, filename=filename)

        if not pages:
            raise PDFProcessingError(
                f"No readable text could be extracted from '{filename}'. Please ensure the PDF is not password-protected or empty."
            )

        total_pages = len(pages)
        chunk_documents: List[Document] = []
        global_chunk_idx = 0

        for page_number, page_text in pages:
            text_chunks = self.splitter.split_text(page_text)
            for chunk_text in text_chunks:
                metadata = DocumentMetadata(
                    document_id=document_id,
                    filename=filename,
                    file_type="pdf",
                    file_size_bytes=len(file_bytes),
                    page_number=page_number,
                    total_pages=total_pages,
                    chunk_index=global_chunk_idx,
                    user_id=user_id,
                ).model_dump()

                doc = Document(
                    page_content=chunk_text,
                    metadata=metadata,
                )
                chunk_documents.append(doc)
                global_chunk_idx += 1

        logger.info(
            f"Processed '{filename}': {total_pages} page(s) -> {len(chunk_documents)} chunk(s) (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return chunk_documents
