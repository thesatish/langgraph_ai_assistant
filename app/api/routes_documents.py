"""Document Management routes (Upload PDF, List, Inspect, and Delete)."""

import uuid
from typing import List
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.api.dependencies import (
    DocumentCatalogManager,
    get_current_user_id,
    get_pdf_processor,
)
from app.api.schemas import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListItem,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.core.logging import logger
from app.rag.pdf_processor import PDFProcessingError, PDFProcessor
from app.vector_store.chroma import ChromaVectorStore, get_vector_store

router = APIRouter(prefix="/documents", tags=["Document Management"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    current_user_id: str = Depends(get_current_user_id),
    pdf_processor: PDFProcessor = Depends(get_pdf_processor),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> DocumentUploadResponse:
    """Upload and index a PDF research document into the vector database."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF documents are supported (.pdf format)."
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes)."
        )

    document_id = f"doc_{uuid.uuid4().hex[:12]}"
    try:
        # 1. Validate PDF signature and extract chunks
        chunks = pdf_processor.process_pdf(
            source=file_bytes,
            filename=file.filename,
            document_id=document_id,
            user_id=current_user_id,
        )
    except PDFProcessingError as pe:
        logger.warning(f"PDF validation failed for '{file.filename}': {pe}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(pe))
    except Exception as e:
        logger.error(f"Unexpected error processing PDF '{file.filename}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process PDF: {e}"
        )

    # 2. Index chunks into persistent Chroma vector store
    try:
        if chunks:
            await vector_store.add_documents(chunks)
    except Exception as e:
        logger.error(f"Failed to vectorize chunks for doc '{document_id}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document chunks into vector database: {e}"
        )

    # 3. Determine total pages
    total_pages = 1
    if chunks:
        total_pages = max(c.metadata.get("page_number", 1) for c in chunks)

    # 4. Record in document catalog
    DocumentCatalogManager.add_document(
        document_id=document_id,
        filename=file.filename,
        file_size_bytes=len(file_bytes),
        total_pages=total_pages,
        total_chunks=len(chunks),
        user_id=current_user_id,
    )

    logger.info(
        f"Indexed PDF '{file.filename}' (doc_id={document_id}) with {len(chunks)} chunks for user='{current_user_id}'"
    )

    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename,
        file_size_bytes=len(file_bytes),
        total_pages=total_pages,
        total_chunks=len(chunks),
        status="indexed",
        message=f"Successfully extracted {len(chunks)} chunks across {total_pages} page(s)."
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    current_user_id: str = Depends(get_current_user_id),
) -> DocumentListResponse:
    """List all indexed documents for the authenticated user."""
    docs = DocumentCatalogManager.list_documents(current_user_id)
    items = [DocumentListItem.model_validate(d) for d in docs]
    return DocumentListResponse(documents=items, total=len(items))


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document_details(
    document_id: str,
    current_user_id: str = Depends(get_current_user_id),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> DocumentDetailResponse:
    """Retrieve document metadata and indexed chunk previews."""
    doc = DocumentCatalogManager.get_document(document_id, user_id=current_user_id)
    if not doc:
        # Check without user_id if default_user
        doc = DocumentCatalogManager.get_document(document_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found."
            )

    sample_chunks = []
    try:
        sample_chunks = await vector_store.get_document_chunks(document_id)
    except Exception as e:
        logger.warning(f"Could not load chunks preview for '{document_id}': {e}")

    return DocumentDetailResponse(
        document_id=doc["document_id"],
        filename=doc["filename"],
        file_size_bytes=doc["file_size_bytes"],
        total_pages=doc["total_pages"],
        total_chunks=doc["total_chunks"],
        user_id=doc["user_id"],
        uploaded_at=doc["uploaded_at"],
        sample_chunks=sample_chunks[:5],
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    document_id: str,
    current_user_id: str = Depends(get_current_user_id),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> DocumentDeleteResponse:
    """Delete a document and all associated vector embeddings."""
    doc = DocumentCatalogManager.get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found."
        )

    # Delete embeddings from vector store
    try:
        await vector_store.delete_by_document_id(document_id)
    except Exception as e:
        logger.warning(f"Error deleting chunks from ChromaDB for '{document_id}': {e}")

    # Delete from catalog
    deleted = DocumentCatalogManager.delete_document(document_id)
    logger.info(f"Deleted document '{document_id}' (filename='{doc['filename']}')")

    return DocumentDeleteResponse(
        document_id=document_id,
        success=deleted,
        message=f"Document '{doc['filename']}' and its vector embeddings were removed."
    )

