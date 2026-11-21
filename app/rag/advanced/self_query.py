"""Self-Query Retrieval module for extracting metadata filters from natural language queries."""

import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.schemas import (
    AdvancedRAGResult,
    RAGStrategy,
    SelfQueryParseResult,
)
from app.rag.schemas import RetrievedChunk
from app.vector_store.chroma import ChromaVectorStore, get_vector_store


class SelfQueryRetriever:
    """Parses natural language queries to extract metadata filters and pure semantic queries."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        llm: Optional[Any] = None,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.llm = llm

    def parse_query_heuristic(self, query: str) -> SelfQueryParseResult:
        """Extract metadata filters (page, document ID, filename) using deterministic patterns."""
        filters: Dict[str, Any] = {}
        cleaned_query = query.strip()

        # 1. Page range extraction: "pages 3 to 7", "page 3-7", "pages 3 through 7"
        range_match = re.search(
            r"\b(?:pages?|pgs?\.?)\s+(\d+)\s*(?:to|-|through)\s*(\d+)\b",
            cleaned_query,
            flags=re.IGNORECASE,
        )
        if range_match:
            min_p = int(range_match.group(1))
            max_p = int(range_match.group(2))
            filters["page_number"] = {"$gte": min_p, "$lte": max_p}
            cleaned_query = re.sub(
                r"\b(?:on|in|from)?\s*(?:pages?|pgs?\.?)\s+\d+\s*(?:to|-|through)\s*\d+\b",
                "",
                cleaned_query,
                flags=re.IGNORECASE,
            )
        else:
            # Single page extraction: "page 10", "page: 10", "pg 4"
            page_match = re.search(
                r"\b(?:page|pg\.?)\s*[:#]?\s*(\d+)\b", cleaned_query, flags=re.IGNORECASE
            )
            if page_match:
                filters["page_number"] = int(page_match.group(1))
                cleaned_query = re.sub(
                    r"\b(?:on|in|from|at)?\s*(?:page|pg\.?)\s*[:#]?\s*\d+\b",
                    "",
                    cleaned_query,
                    flags=re.IGNORECASE,
                )

        # 2. Filename extraction: e.g. "report.pdf", "quarterly_2024.pdf"
        file_match = re.search(
            r"\b([\w\-_\.]+\.pdf)\b", cleaned_query, flags=re.IGNORECASE
        )
        if file_match:
            filters["filename"] = file_match.group(1)
            cleaned_query = re.sub(
                r"\b(?:in|from|of|file|document)?\s*[\w\-_\.]+\.pdf\b",
                "",
                cleaned_query,
                flags=re.IGNORECASE,
            )

        # 3. Document ID extraction: e.g. "doc-12345" or "doc_abc123"
        doc_id_match = re.search(
            r"\b(?:doc(?:ument)?[-_]id|doc[-_])[:#]?\s*([a-zA-Z0-9_\-]+)\b",
            cleaned_query,
            flags=re.IGNORECASE,
        )
        if doc_id_match:
            filters["document_id"] = doc_id_match.group(1)
            cleaned_query = re.sub(
                r"\b(?:doc(?:ument)?[-_]id|doc[-_])[:#]?\s*[a-zA-Z0-9_\-]+\b",
                "",
                cleaned_query,
                flags=re.IGNORECASE,
            )

        # Clean excess spaces and punctuation
        cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip()
        cleaned_query = re.sub(r"^[,\.;\s]+|[,\.;\s]+$", "", cleaned_query).strip()

        # If stripping left empty query, fallback to original query
        final_query = cleaned_query if len(cleaned_query) >= 3 else query.strip()

        return SelfQueryParseResult(
            semantic_query=final_query,
            extracted_filters=filters,
            filter_reasoning=f"Extracted {len(filters)} metadata constraint(s) deterministically",
        )

    async def retrieve(
        self,
        query: str,
        user_id: Optional[str] = None,
        base_document_ids: Optional[List[str]] = None,
        k: int = 4,
    ) -> AdvancedRAGResult:
        """Parse query, combine extracted filters with user constraints, and retrieve chunks."""
        parse_result = self.parse_query_heuristic(query)
        extracted = parse_result.extracted_filters

        # Merge extracted filters with explicit filters
        target_doc_ids = base_document_ids or []
        if "document_id" in extracted:
            target_doc_ids.append(extracted["document_id"])

        extra_filters = {}
        if "filename" in extracted:
            extra_filters["filename"] = extracted["filename"]

        min_page = None
        max_page = None
        single_page = None
        if "page_number" in extracted:
            p_val = extracted["page_number"]
            if isinstance(p_val, int):
                single_page = p_val
            elif isinstance(p_val, dict):
                min_page = p_val.get("$gte")
                max_page = p_val.get("$lte")

        filters = MetadataFilterBuilder.build_filter(
            document_ids=target_doc_ids or None,
            user_id=user_id,
            page_numbers=single_page,
            min_page=min_page,
            max_page=max_page,
            extra_filters=extra_filters or None,
        )

        results = await self.vector_store.similarity_search_with_score(
            query=parse_result.semantic_query,
            k=k,
            filters=filters,
        )

        chunks: List[RetrievedChunk] = []
        for i, (doc, score) in enumerate(results):
            meta = doc.metadata or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", f"selfquery-{i}")),
                    content=doc.page_content,
                    document_id=str(meta.get("document_id", "unknown")),
                    filename=str(meta.get("filename", "unknown")),
                    page_number=int(meta.get("page_number", meta.get("page", 1))),
                    score=float(score),
                    metadata=meta,
                )
            )

        logger.info(
            f"SelfQueryRetriever: '{query}' -> semantic='{parse_result.semantic_query}', filters={filters}, returned {len(chunks)} chunks"
        )
        return AdvancedRAGResult(
            query=parse_result.semantic_query,
            original_query=query,
            strategy_used=RAGStrategy.SELF_QUERY,
            chunks=chunks,
            total_found=len(chunks),
            applied_filters=filters,
            metadata={"extracted_filters": extracted},
        )

