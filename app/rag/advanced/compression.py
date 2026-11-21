"""Contextual Compression module for noise reduction and passage distillation."""

import re
from typing import Any, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.advanced.schemas import AdvancedRAGResult, RAGStrategy
from app.rag.schemas import RetrievedChunk

COMPRESSION_SYSTEM_PROMPT = """You are an expert context compression engine for an AI Research Assistant.
Given a user query and a document chunk, extract ONLY the sentences or statements directly relevant to answering the query.
Discard boilerplate, headers, irrelevant context, and conversational filler.

Rules:
1. Do not rewrite or alter the facts. Retain the exact original phrasing.
2. If the chunk contains no relevant information, output: "[NO_RELEVANT_CONTEXT]".
3. Output ONLY the extracted relevant text.
"""


class ContextualCompressor:
    """Compresses retrieved chunks by filtering out irrelevant sentences and noise."""

    def __init__(self, llm: Optional[Any] = None, relevance_threshold: float = 0.15) -> None:
        self.llm = llm
        self.relevance_threshold = relevance_threshold

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return get_llm_factory().create_resilient_llm()

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split text into sentences cleanly."""
        raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in raw_sentences if s.strip()]

    def compress_chunk_heuristic(
        self, chunk: RetrievedChunk, query: str
    ) -> RetrievedChunk:
        """Heuristic sentence-level compression based on query term overlap."""
        sentences = self._split_sentences(chunk.content)
        if len(sentences) <= 1:
            return chunk

        query_terms = set(re.findall(r"\w+", query.lower()))
        # Filter out very common stopwords
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "for", "of", "to", "and", "or", "what", "how", "why"}
        query_terms = {t for t in query_terms if t not in stopwords and len(t) > 2}

        scored_sentences: List[tuple[str, float]] = []
        for s in sentences:
            s_terms = set(re.findall(r"\w+", s.lower()))
            if not query_terms or not s_terms:
                score = 0.0
            else:
                intersection = query_terms.intersection(s_terms)
                score = len(intersection) / len(query_terms)
            scored_sentences.append((s, score))

        # Select sentences exceeding threshold
        selected = [s for s, sc in scored_sentences if sc >= self.relevance_threshold]

        # If none exceeded, take the top 1 scoring sentence so we don't discard everything
        if not selected:
            best_s = max(scored_sentences, key=lambda x: x[1])[0]
            selected = [best_s]

        compressed_text = " ".join(selected)
        orig_len = len(chunk.content)
        comp_len = len(compressed_text)
        ratio = round(comp_len / max(1, orig_len), 3)

        updated_meta = dict(chunk.metadata)
        updated_meta["original_char_count"] = orig_len
        updated_meta["compressed_char_count"] = comp_len
        updated_meta["compression_ratio"] = ratio
        updated_meta["sentences_retained"] = len(selected)
        updated_meta["sentences_total"] = len(sentences)

        return RetrievedChunk(
            chunk_id=chunk.chunk_id,
            content=compressed_text,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
            score=chunk.score,
            metadata=updated_meta,
        )

    async def compress_chunk_llm(
        self, chunk: RetrievedChunk, query: str
    ) -> RetrievedChunk:
        """LLM-guided contextual compression extracting exact relevant facts."""
        prompt = f"Query: {query}\n\nDocument Passage:\n{chunk.content}"
        try:
            llm = self._get_llm()
            messages = [
                SystemMessage(content=COMPRESSION_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
            response = await llm.ainvoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            cleaned = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()

            if cleaned and "[NO_RELEVANT_CONTEXT]" not in cleaned:
                orig_len = len(chunk.content)
                comp_len = len(cleaned)
                updated_meta = dict(chunk.metadata)
                updated_meta["original_char_count"] = orig_len
                updated_meta["compressed_char_count"] = comp_len
                updated_meta["compression_ratio"] = round(comp_len / max(1, orig_len), 3)
                updated_meta["compressed_via"] = "llm"

                return RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    content=cleaned,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    score=chunk.score,
                    metadata=updated_meta,
                )
        except Exception as e:
            logger.warning(f"LLM compression failed, falling back to heuristic: {e}")

        return self.compress_chunk_heuristic(chunk, query)

    async def compress_chunks(
        self, chunks: List[RetrievedChunk], query: str, use_llm: bool = False
    ) -> List[RetrievedChunk]:
        """Compress a list of retrieved chunks."""
        compressed_chunks: List[RetrievedChunk] = []
        for chunk in chunks:
            if use_llm:
                comp = await self.compress_chunk_llm(chunk, query)
            else:
                comp = self.compress_chunk_heuristic(chunk, query)
            compressed_chunks.append(comp)
        return compressed_chunks

