"""Parent-Child Hierarchical Document Indexing and Retrieval."""

import uuid
from typing import Any, Dict, List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.logging import logger
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.schemas import AdvancedRAGResult, ParentChildPassage, RAGStrategy
from app.rag.schemas import RetrievedChunk
from app.vector_store.chroma import ChromaVectorStore, get_vector_store


class ParentChildRetriever:
    """Indexes small child chunks for semantic matching, retrieving full parent context."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        parent_chunk_size: int = 1000,
        parent_overlap: int = 100,
        child_chunk_size: int = 250,
        child_overlap: int = 50,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_overlap,
            separators=["\n", ". ", " "],
        )

    def prepare_parent_child_documents(
        self,
        full_text: str,
        document_id: str,
        filename: str,
        page_number: int = 1,
        user_id: Optional[str] = None,
    ) -> tuple[List[ParentChildPassage], List[Document]]:
        """Split document text into parent passages and fine-grained child chunks."""
        parent_texts = self.parent_splitter.split_text(full_text)
        parent_passages: List[ParentChildPassage] = []
        child_docs: List[Document] = []

        for p_idx, p_text in enumerate(parent_texts):
            parent_id = f"parent-{document_id}-p{page_number}-{p_idx}-{uuid.uuid4().hex[:6]}"
            child_subtexts = self.child_splitter.split_text(p_text)
            child_ids: List[str] = []

            for c_idx, c_text in enumerate(child_subtexts):
                child_id = f"{parent_id}-c{c_idx}"
                child_ids.append(child_id)

                metadata: Dict[str, Any] = {
                    "chunk_id": child_id,
                    "parent_id": parent_id,
                    "parent_content": p_text,
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": page_number,
                    "is_child_chunk": True,
                }
                if user_id:
                    metadata["user_id"] = user_id

                child_docs.append(Document(page_content=c_text, metadata=metadata))

            parent_passages.append(
                ParentChildPassage(
                    parent_id=parent_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=page_number,
                    content=p_text,
                    child_chunk_ids=child_ids,
                    metadata={"child_count": len(child_ids)},
                )
            )

        logger.info(
            f"Prepared ParentChild for '{filename}': {len(parent_passages)} parent passage(s), {len(child_docs)} child chunk(s)"
        )
        return parent_passages, child_docs

    async def index_parent_child(
        self,
        full_text: str,
        document_id: str,
        filename: str,
        page_number: int = 1,
        user_id: Optional[str] = None,
    ) -> List[str]:
        """Index child chunks with parent metadata into ChromaDB."""
        _, child_docs = self.prepare_parent_child_documents(
            full_text=full_text,
            document_id=document_id,
            filename=filename,
            page_number=page_number,
            user_id=user_id,
        )
        ids = [doc.metadata["chunk_id"] for doc in child_docs]
        return await self.vector_store.add_documents(documents=child_docs, ids=ids)

    async def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        candidate_k: int = 12,
    ) -> AdvancedRAGResult:
        """Search child vectors and resolve to unique, complete parent passages."""
        filters = MetadataFilterBuilder.build_filter(document_ids=document_ids, user_id=user_id)

        results = await self.vector_store.similarity_search_with_score(
            query=query,
            k=candidate_k,
            filters=filters,
        )

        seen_parents: set = set()
        resolved_chunks: List[RetrievedChunk] = []

        for doc, score in results:
            meta = doc.metadata or {}
            parent_id = meta.get("parent_id")
            parent_content = meta.get("parent_content")

            # If this is a parent-child indexed chunk and parent hasn't been seen yet
            if parent_id and parent_content:
                if parent_id not in seen_parents:
                    seen_parents.add(parent_id)
                    parent_meta = dict(meta)
                    parent_meta["resolved_from_child_id"] = meta.get("chunk_id")
                    resolved_chunks.append(
                        RetrievedChunk(
                            chunk_id=parent_id,
                            content=parent_content,
                            document_id=str(meta.get("document_id", "unknown")),
                            filename=str(meta.get("filename", "unknown")),
                            page_number=int(meta.get("page_number", 1)),
                            score=float(score),
                            metadata=parent_meta,
                        )
                    )
            else:
                # Regular chunk fallback if parent metadata not present
                cid = meta.get("chunk_id", str(uuid.uuid4()))
                if cid not in seen_parents:
                    seen_parents.add(cid)
                    resolved_chunks.append(
                        RetrievedChunk(
                            chunk_id=cid,
                            content=doc.page_content,
                            document_id=str(meta.get("document_id", "unknown")),
                            filename=str(meta.get("filename", "unknown")),
                            page_number=int(meta.get("page_number", 1)),
                            score=float(score),
                            metadata=meta,
                        )
                    )

            if len(resolved_chunks) >= k:
                break

        logger.info(
            f"ParentChildRetriever: retrieved {len(resolved_chunks)} parent passages for '{query[:50]}'"
        )
        return AdvancedRAGResult(
            query=query,
            strategy_used=RAGStrategy.PARENT_CHILD,
            chunks=resolved_chunks,
            total_found=len(resolved_chunks),
            applied_filters=filters,
            metadata={"unique_parents_matched": len(resolved_chunks)},
        )

