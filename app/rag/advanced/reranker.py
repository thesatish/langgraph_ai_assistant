"""Two-stage Document Reranker for high-precision context re-ordering."""

import json
import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.advanced.schemas import (
    ChunkRelevanceScore,
    DocumentRelevanceGrade,
)
from app.rag.schemas import RetrievedChunk

RERANK_SYSTEM_PROMPT = """You are an expert search relevance grader.
Your task is to evaluate the relevance of document passages with respect to a user query.
For each passage, assign:
- score: float between 0.0 (completely irrelevant) and 1.0 (directly answers query)
- grade: "relevant", "ambiguous", or "irrelevant"
- rationale: brief 1-sentence reason

Output format: ONLY a valid JSON list of objects matching:
[
  {"chunk_id": "<id>", "score": 0.95, "grade": "relevant", "rationale": "..."},
  ...
]
Do not include markdown fences or other commentary.
"""


class DocumentReranker:
    """Reranks retrieved candidate chunks using cross-scoring to select top high-quality passages."""

    def __init__(self, llm: Optional[Any] = None) -> None:
        self.llm = llm

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return get_llm_factory().create_resilient_llm()

    @staticmethod
    def _heuristic_score(query: str, content: str) -> float:
        """Cross-scoring heuristic: query term overlap and density."""
        q_terms = set(re.findall(r"\w+", query.lower()))
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "for", "of", "to", "and", "or"}
        q_terms = {t for t in q_terms if t not in stopwords and len(t) > 2}

        if not q_terms:
            return 0.5

        c_terms = re.findall(r"\w+", content.lower())
        c_set = set(c_terms)

        matched = q_terms.intersection(c_set)
        term_overlap_ratio = len(matched) / len(q_terms)

        # Term frequency bonus
        freq_count = sum(c_terms.count(t) for t in matched)
        density = min(0.3, freq_count / max(1, len(c_terms)))

        raw_score = (term_overlap_ratio * 0.7) + (density * 1.0)
        return round(min(1.0, max(0.0, raw_score)), 3)

    async def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 4,
        use_llm: bool = False,
    ) -> List[RetrievedChunk]:
        """Rerank candidate chunks and return top_k sorted chunks."""
        if not chunks:
            return []

        scored_records: Dict[str, ChunkRelevanceScore] = {}

        if use_llm and len(chunks) > 0:
            try:
                llm = self._get_llm()
                prompt_items = [
                    f"Chunk ID: {c.chunk_id}\nContent: {c.content[:400]}"
                    for c in chunks[:12]  # Limit to 12 candidates for LLM prompt context
                ]
                prompt = (
                    f"User Query: {query}\n\n"
                    f"Candidate Passages:\n"
                    + "\n---\n".join(prompt_items)
                    + "\n\nProvide the JSON list of relevance evaluations."
                )

                messages = [
                    SystemMessage(content=RERANK_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
                response = await llm.ainvoke(messages)
                raw = response.content if hasattr(response, "content") else str(response)
                cleaned = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()

                json_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group(0))
                    for item in parsed:
                        cid = str(item.get("chunk_id", ""))
                        score = float(item.get("score", 0.5))
                        grade_str = str(item.get("grade", "relevant")).lower()
                        grade = (
                            DocumentRelevanceGrade(grade_str)
                            if grade_str in ["relevant", "ambiguous", "irrelevant"]
                            else DocumentRelevanceGrade.RELEVANT
                        )
                        scored_records[cid] = ChunkRelevanceScore(
                            chunk_id=cid,
                            score=score,
                            grade=grade,
                            rationale=item.get("rationale"),
                        )
            except Exception as e:
                logger.warning(f"LLM reranking failed, falling back to heuristic: {e}")

        # Compute heuristic scores for any unscored chunks
        for c in chunks:
            if c.chunk_id not in scored_records:
                h_score = self._heuristic_score(query, c.content)
                grade = (
                    DocumentRelevanceGrade.RELEVANT
                    if h_score >= 0.5
                    else (
                        DocumentRelevanceGrade.AMBIGUOUS
                        if h_score >= 0.2
                        else DocumentRelevanceGrade.IRRELEVANT
                    )
                )
                scored_records[c.chunk_id] = ChunkRelevanceScore(
                    chunk_id=c.chunk_id,
                    score=h_score,
                    grade=grade,
                )

        # Update chunk scores and metadata
        reranked_chunks: List[RetrievedChunk] = []
        for c in chunks:
            rec = scored_records.get(c.chunk_id)
            new_score = rec.score if rec else c.score
            updated_meta = dict(c.metadata)
            updated_meta["original_score"] = c.score
            updated_meta["rerank_score"] = new_score
            updated_meta["relevance_grade"] = rec.grade.value if rec else "relevant"
            if rec and rec.rationale:
                updated_meta["rerank_rationale"] = rec.rationale

            reranked_chunks.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    content=c.content,
                    document_id=c.document_id,
                    filename=c.filename,
                    page_number=c.page_number,
                    score=round(new_score, 4),
                    metadata=updated_meta,
                )
            )

        # Sort descending by reranked score
        reranked_chunks.sort(key=lambda c: c.score, reverse=True)
        top_results = reranked_chunks[:top_k]
        logger.info(
            f"DocumentReranker: reranked {len(chunks)} candidates, returning top {len(top_results)}"
        )
        return top_results
