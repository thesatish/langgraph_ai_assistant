#!/usr/bin/env python3
"""Phase 3 Verification Script.

Executes end-to-end checks for:
- PDF document validation, text extraction, and page-aware chunking
- ChromaDB vector store indexing with live Ollama embeddings (qwen3-embedding:0.6b)
- Semantic similarity search with score and MMR (Maximal Marginal Relevance) retrieval
- Multi-document indexing, document-specific filtering, and document deletion
- Grounded question answering with source and page citations
- Ungrounded query rejection ("insufficient information")
"""

import asyncio
import sys
from pathlib import Path

# Ensure root workspace directory is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pymupdf

from app.rag.pdf_processor import PDFProcessor
from app.rag.retriever import get_rag_service
from app.tools.document_search import document_search_tool


def _create_sample_research_pdf() -> bytes:
    """Generate a realistic 2-page research PDF using PyMuPDF."""
    doc = pymupdf.open()

    # Page 1
    p1 = doc.new_page()
    p1.insert_text(
        (50, 80),
        "Title: Quantum Computing and LangGraph Architectures\n"
        "Author: AI Research Lab\n\n"
        "Quantum superposition allows qubits to represent linear combinations of |0> and |1> states simultaneously.\n"
        "In artificial intelligence systems, LangGraph coordinates stateful, cyclical multi-agent workflows.\n"
        "Agents can pause, resume, and communicate state transitions across structured graph checkpoints.",
        fontsize=11,
    )

    # Page 2
    p2 = doc.new_page()
    p2.insert_text(
        (50, 80),
        "Section: Topological Quantum Fault Tolerance\n\n"
        "Topological quantum computers utilize two-dimensional quasiparticles known as non-Abelian anyons.\n"
        "Braiding anyons creates quantum logic gates that are topologically protected from environmental decoherence.\n"
        "This architectural paradigm significantly lowers quantum error correction overhead compared to surface codes.",
        fontsize=11,
    )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


async def verify_pdf_processing() -> tuple[bool, bytes]:
    print("\n" + "=" * 60)
    print(" 1. Verifying PDF Validation, Extraction & Chunking")
    print("=" * 60)
    pdf_bytes = _create_sample_research_pdf()
    processor = PDFProcessor(chunk_size=300, chunk_overlap=50)

    # Validate
    validated = processor.validate_pdf(pdf_bytes, filename="quantum_research.pdf")
    print(f" PDF Validation : Valid %PDF- stream ({len(validated)} bytes)")

    # Extract & Chunk
    chunks = processor.process_pdf(
        source=validated,
        document_id="doc-quantum-2026",
        filename="quantum_research.pdf",
        user_id="researcher-1",
    )
    print(f" Chunks Created : {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"   Chunk {i+1}: Page {c.metadata['page_number']} | Length: {len(c.page_content)} chars")

    if len(chunks) < 2:
        print(" [FAIL] Expected at least 2 chunks across 2 pages.")
        return False, pdf_bytes

    print(" [OK] PDF successfully extracted and chunked with page metadata.")
    return True, pdf_bytes


async def verify_chroma_indexing_and_similarity(pdf_bytes: bytes) -> bool:
    print("\n" + "=" * 60)
    print(" 2. Verifying ChromaDB Indexing & Similarity Search")
    print("=" * 60)
    rag_service = get_rag_service()

    # Ingest PDF into ChromaDB with live Ollama embeddings
    print(" Ingesting PDF into ChromaDB using Ollama embeddings...")
    ingestion = await rag_service.ingest_pdf(
        source=pdf_bytes,
        document_id="doc-quantum-2026",
        filename="quantum_research.pdf",
        user_id="researcher-1",
    )
    print(f" Ingestion Result: status={ingestion.status}, chunks={ingestion.total_chunks}, pages={ingestion.total_pages}")
    assert ingestion.status == "success"

    # Similarity search
    query = "How does LangGraph coordinate agents?"
    print(f" Query: '{query}'")
    search_res = await rag_service.retrieve_chunks(
        query=query,
        document_ids=["doc-quantum-2026"],
        k=2,
    )
    print(f" Retrieved {len(search_res.chunks)} chunk(s):")
    for chunk in search_res.chunks:
        print(f"   - [Source: {chunk.filename}, Page: {chunk.page_number}] Distance: {chunk.score:.4f}")
        print(f"     Preview: {chunk.content[:90]}...")

    if not search_res.chunks:
        print(" [FAIL] No chunks retrieved for similarity query.")
        return False

    # Check page attribution
    assert search_res.chunks[0].page_number == 1
    print(" [OK] Similarity search successfully retrieved relevant chunk with Page 1 citation.")
    return True


async def verify_mmr_retrieval() -> bool:
    print("\n" + "=" * 60)
    print(" 3. Verifying Maximal Marginal Relevance (MMR) Search")
    print("=" * 60)
    rag_service = get_rag_service()
    query = "quantum error correction and topological decoherence"
    print(f" Query: '{query}'")

    mmr_res = await rag_service.retrieve_chunks(
        query=query,
        document_ids=["doc-quantum-2026"],
        k=2,
        use_mmr=True,
    )
    print(f" MMR Retrieved {len(mmr_res.chunks)} chunk(s):")
    for chunk in mmr_res.chunks:
        print(f"   - [Source: {chunk.filename}, Page: {chunk.page_number}]")
        print(f"     Preview: {chunk.content[:90]}...")

    if not mmr_res.chunks:
        print(" [FAIL] MMR retrieval returned 0 chunks.")
        return False

    print(" [OK] MMR search successfully executed.")
    return True


async def verify_multi_doc_filtering_and_deletion() -> bool:
    print("\n" + "=" * 60)
    print(" 4. Verifying Multi-Document Filtering & Deletion")
    print("=" * 60)
    rag_service = get_rag_service()

    # Create & Ingest a secondary finance PDF
    doc2 = pymupdf.open()
    p = doc2.new_page()
    p.insert_text((50, 100), "Financial Report 2026: Operating revenue increased 18% year-over-year.")
    doc2_bytes = doc2.tobytes()
    doc2.close()

    await rag_service.ingest_pdf(
        source=doc2_bytes,
        document_id="doc-finance-2026",
        filename="finance_report.pdf",
    )
    print(" Ingested secondary document 'finance_report.pdf' (ID: doc-finance-2026).")

    # Document-specific filtering for finance document
    fin_res = await rag_service.retrieve_chunks(
        query="operating revenue",
        document_ids=["doc-finance-2026"],
        k=1,
    )
    assert len(fin_res.chunks) == 1
    assert fin_res.chunks[0].document_id == "doc-finance-2026"
    print(f" Verified filtering: Retrieved chunk from '{fin_res.chunks[0].filename}'.")

    # Delete finance document
    print(" Deleting document 'doc-finance-2026' from ChromaDB...")
    deleted = await rag_service.delete_document("doc-finance-2026")
    assert deleted is True

    # Confirm deletion
    chunks_after = await rag_service.vector_store.get_document_chunks("doc-finance-2026")
    assert len(chunks_after) == 0
    print(" Verified deletion: 'doc-finance-2026' chunks count is 0.")

    # Confirm primary document is intact
    primary_chunks = await rag_service.vector_store.get_document_chunks("doc-quantum-2026")
    assert len(primary_chunks) > 0
    print(f" Primary document 'doc-quantum-2026' remains intact with {len(primary_chunks)} chunks.")

    print(" [OK] Multi-document filtering and deletion verified.")
    return True


async def verify_grounded_qa_and_citations() -> bool:
    print("\n" + "=" * 60)
    print(" 5. Verifying Grounded RAG QA & Source/Page Citations")
    print("=" * 60)
    rag_service = get_rag_service()

    query = "What protects quantum information from decoherence according to the document?"
    print(f" Question: '{query}'")
    print(" Synthesizing grounded answer with Ollama LLM...")

    try:
        qa_result = await rag_service.answer_with_rag(
            query=query,
            document_ids=["doc-quantum-2026"],
            k=2,
        )
        print(f"\n Grounded Answer:\n{qa_result['answer']}\n")
        print(f" Sources Cited: {qa_result['sources']}")

        assert len(qa_result["sources"]) > 0
        assert qa_result["sources"][0]["page_number"] == 2
        print(" [OK] Grounded QA accurately answered and cited Page 2.")
        return True
    except Exception as e:
        print(f" [ERROR] Grounded QA failed: {e}")
        return False


async def verify_ungrounded_query_rejection() -> bool:
    print("\n" + "=" * 60)
    print(" 6. Verifying Ungrounded Query Rejection ('Insufficient Info')")
    print("=" * 60)
    rag_service = get_rag_service()

    query = "What is the capital city of planet Neptune and who is the governor?"
    print(f" Question: '{query}'")
    print(" Asking question completely absent from uploaded documents...")

    try:
        qa_result = await rag_service.answer_with_rag(
            query=query,
            document_ids=["doc-quantum-2026"],
            k=2,
        )
        print(f"\n Response:\n{qa_result['answer']}\n")
        # Verify assistant does not fabricate facts or citations
        lower_ans = qa_result["answer"].lower()
        is_grounded_rejection = (
            "not contain" in lower_ans
            or "sufficient information" in lower_ans
            or "cannot" in lower_ans
            or "does not mention" in lower_ans
            or "no information" in lower_ans
        )
        assert is_grounded_rejection
        print(" [OK] Ungrounded query correctly rejected without hallucination.")
        return True
    except Exception as e:
        print(f" [ERROR] Query rejection test failed: {e}")
        return False


async def main() -> None:
    print("============================================================")
    print("       AI RESEARCH ASSISTANT - PHASE 3 VERIFICATION         ")
    print("============================================================")

    step1_ok, pdf_bytes = await verify_pdf_processing()
    if not step1_ok:
        sys.exit(1)

    results = [
        await verify_chroma_indexing_and_similarity(pdf_bytes),
        await verify_mmr_retrieval(),
        await verify_multi_doc_filtering_and_deletion(),
        await verify_grounded_qa_and_citations(),
        await verify_ungrounded_query_rejection(),
    ]

    print("\n" + "=" * 60)
    if all(results):
        print(" ALL PHASE 3 VERIFICATION CHECKS PASSED SUCCESSFULLY! ")
        print("============================================================")
        sys.exit(0)
    else:
        print(" SOME CHECKS FAILED. Please review the logs above.")
        print("============================================================")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

