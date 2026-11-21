"""Retrieval and Generation Evaluation Module for Advanced RAG."""

import json
import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.advanced.schemas import RetrievalEvaluationMetrics
from app.rag.schemas import RetrievedChunk

EVAL_SYSTEM_PROMPT = """You are a rigorous AI RAG evaluation benchmark engine.
Evaluate the retrieved context and synthesized answer against the user's question across 4 core metrics:

1. context_relevance (0.0 to 1.0): Proportion of retrieved context that is directly relevant to answering the question.
2. context_sufficiency (0.0 to 1.0): Does the retrieved context contain enough factual information to answer the question?
3. citation_precision (0.0 to 1.0): Are the citations accurate and grounded in the retrieved chunks?
4. faithfulness_score (0.0 to 1.0): Is every factual claim in the answer strictly supported by the context without hallucination?

Output ONLY a JSON object:
{
  "context_relevance": float,
  "context_sufficiency": float,
  "citation_precision": float,
  "faithfulness_score": float,
  "reasoning": "brief explanation"
}
"""


class RetrievalEvaluator:
    """Evaluates context relevance, sufficiency, citation precision, and answer faithfulness."""

    def __init__(self, llm: Optional[Any] = None) -> None:
        self.llm = llm

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return get_llm_factory().create_resilient_llm()

    @staticmethod
    def _extract_content(c: Any) -> str:
        """Extract text content from RetrievedChunk or LangChain Document."""
        if hasattr(c, "content"):
            return str(c.content)
        if hasattr(c, "page_content"):
            return str(c.page_content)
        return str(c)

    @staticmethod
    def _extract_signature(c: Any) -> tuple[str, int]:
        """Extract (filename, page_number) tuple from chunk or document."""
        if hasattr(c, "filename") and hasattr(c, "page_number"):
            return (str(c.filename).strip().lower(), int(c.page_number))
        meta = getattr(c, "metadata", {}) or {}
        fname = meta.get("filename", "unknown")
        page = meta.get("page_number", meta.get("page", 1))
        return (str(fname).strip().lower(), int(page))

    @staticmethod
    def evaluate_citation_precision(
        answer: str, chunks: List[Any]
    ) -> float:
        """Measure whether citations in answer correspond to actual retrieved chunks."""
        citation_pattern = re.compile(
            r"\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]", re.IGNORECASE
        )
        matches = citation_pattern.findall(answer)
        if not matches:
            # If no citations were made, check if answer is a disclaimer
            lower_ans = answer.lower()
            if "sufficient information" in lower_ans or "insufficient" in lower_ans:
                return 1.0
            return 0.5  # Neutral or missing citation penalty

        valid_count = 0
        chunk_signatures = {RetrievalEvaluator._extract_signature(c) for c in chunks}

        for fname, page_str in matches:
            sig = (fname.strip().lower(), int(page_str))
            if sig in chunk_signatures:
                valid_count += 1

        return round(valid_count / len(matches), 3)

    @staticmethod
    def evaluate_heuristically(
        query: str,
        chunks: List[Any],
        answer: str,
    ) -> RetrievalEvaluationMetrics:
        """Compute fast, deterministic baseline metrics for testing and continuous monitoring."""
        if not chunks:
            # If chunks are empty, check if model correctly stated insufficient info
            lower_ans = answer.lower()
            stated_insufficient = "sufficient information" in lower_ans or "insufficient" in lower_ans
            return RetrievalEvaluationMetrics(
                context_relevance=0.0,
                context_sufficiency=0.0,
                citation_precision=1.0 if stated_insufficient else 0.0,
                faithfulness_score=1.0 if stated_insufficient else 0.0,
                overall_score=0.5 if stated_insufficient else 0.0,
            )

        # 1. Context relevance via query term overlap across chunks
        q_terms = set(re.findall(r"\w+", query.lower()))
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "for", "of", "to", "and", "or"}
        q_terms = {t for t in q_terms if t not in stopwords and len(t) > 2}

        all_context_terms = set(
            re.findall(
                r"\w+",
                " ".join(RetrievalEvaluator._extract_content(c) for c in chunks).lower(),
            )
        )
        if q_terms:
            overlap = len(q_terms.intersection(all_context_terms)) / len(q_terms)
        else:
            overlap = 1.0
        context_relevance = round(min(1.0, max(0.1, overlap)), 3)

        # 2. Context sufficiency: do we have enough content and term overlap?
        total_chars = sum(len(RetrievalEvaluator._extract_content(c)) for c in chunks)
        length_factor = min(1.0, total_chars / 300.0)
        context_sufficiency = round(min(1.0, (overlap * 0.7) + (length_factor * 0.3)), 3)

        # 3. Citation precision
        citation_precision = RetrievalEvaluator.evaluate_citation_precision(answer, chunks)

        # 4. Faithfulness: answer terms present in context vs novel hallucinated terms
        ans_terms = set(re.findall(r"\w+", answer.lower())) - stopwords
        ans_terms = {t for t in ans_terms if len(t) > 2}
        if ans_terms and all_context_terms:
            grounded_terms = ans_terms.intersection(all_context_terms)
            faithfulness = round(min(1.0, max(0.2, len(grounded_terms) / len(ans_terms))), 3)
        else:
            faithfulness = 0.8

        overall = round(
            (context_relevance * 0.25)
            + (context_sufficiency * 0.25)
            + (citation_precision * 0.25)
            + (faithfulness * 0.25),
            3,
        )

        return RetrievalEvaluationMetrics(
            context_relevance=context_relevance,
            context_sufficiency=context_sufficiency,
            citation_precision=citation_precision,
            faithfulness_score=faithfulness,
            overall_score=overall,
        )

    async def evaluate(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        answer: str,
        use_llm: bool = False,
    ) -> RetrievalEvaluationMetrics:
        """Run comprehensive evaluation of retrieved context and answer quality."""
        if not use_llm:
            return self.evaluate_heuristically(query, chunks, answer)

        try:
            llm = self._get_llm()
            context_preview = "\n\n".join(
                [f"Chunk [{c.filename}, Page {c.page_number}]: {c.content[:400]}" for c in chunks]
            )
            prompt = (
                f"User Question: {query}\n\n"
                f"Retrieved Context:\n{context_preview}\n\n"
                f"Synthesized Answer:\n{answer}\n\n"
                "Provide the evaluation JSON object."
            )
            messages = [
                SystemMessage(content=EVAL_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
            response = await llm.ainvoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            cleaned = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()

            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                rel = float(data.get("context_relevance", 0.8))
                suf = float(data.get("context_sufficiency", 0.8))
                cit = float(data.get("citation_precision", 0.9))
                fai = float(data.get("faithfulness_score", 0.9))
                overall = round((rel + suf + cit + fai) / 4.0, 3)

                return RetrievalEvaluationMetrics(
                    context_relevance=rel,
                    context_sufficiency=suf,
                    citation_precision=cit,
                    faithfulness_score=fai,
                    overall_score=overall,
                )
        except Exception as e:
            logger.warning(f"LLM RAG evaluation failed, falling back to heuristic: {e}")

        return self.evaluate_heuristically(query, chunks, answer)
