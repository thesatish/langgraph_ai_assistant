"""Query Rewriting module for conversational reformulation and semantic optimization."""

import re
from typing import Any, List, Optional, Union
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory

REWRITE_SYSTEM_PROMPT = """You are an expert search query optimization engine for an AI Research Assistant.
Your task is to take a user's question—along with prior conversation context if provided—and rewrite it into a single, self-contained, unambiguous search query optimized for vector document retrieval.

Rules:
1. Resolve all ambiguous pronouns (e.g., "it", "they", "that document", "the previous result") to their explicit referents from context.
2. Remove conversational pleasantries, greetings, and meta-instructions (e.g., "can you search for", "please tell me", "I want to know").
3. Preserve specific technical terms, entities, acronyms, page numbers, and dates.
4. Output ONLY the rewritten search query with NO introductory text, NO quotes, and NO explanations.
"""


class QueryRewriter:
    """Rewrites queries into self-contained, semantically optimal vector search inputs."""

    def __init__(self, llm: Optional[Any] = None) -> None:
        self.llm = llm

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return get_llm_factory().create_resilient_llm()

    async def rewrite_query(
        self,
        query: str,
        conversation_history: Optional[List[Union[str, BaseMessage]]] = None,
    ) -> str:
        """Rewrite user query into a standalone, disambiguated search query."""
        clean_query = query.strip()
        if not clean_query:
            return query

        # Build context string from history if present
        context_str = ""
        if conversation_history:
            history_lines: List[str] = []
            for item in conversation_history[-6:]:  # Use last 6 turns for recency
                if isinstance(item, BaseMessage):
                    sender = "User" if item.type == "human" else "Assistant"
                    history_lines.append(f"{sender}: {item.content}")
                else:
                    history_lines.append(str(item))
            if history_lines:
                context_str = "\n".join(history_lines)

        prompt = f"Original Query: {clean_query}"
        if context_str:
            prompt = f"Recent Conversation History:\n{context_str}\n\n{prompt}"

        try:
            llm = self._get_llm()
            messages = [
                SystemMessage(content=REWRITE_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
            response = await llm.ainvoke(messages)
            raw_text = response.content if hasattr(response, "content") else str(response)

            # Strip thinking tags if present
            cleaned = re.sub(r"<think>.*?</think>\s*", "", raw_text, flags=re.DOTALL).strip()
            # Strip outer quotes or markdown
            cleaned = re.sub(r'^["\']|["\']$', "", cleaned).strip()

            if cleaned and len(cleaned) > 2:
                logger.info(f"QueryRewriter: '{clean_query}' -> '{cleaned}'")
                return cleaned
        except Exception as e:
            logger.warning(f"Query rewriting LLM failed, using heuristic fallback: {e}")

        # Heuristic fallback if LLM is unavailable
        return self._heuristic_rewrite(clean_query)

    @staticmethod
    def _heuristic_rewrite(query: str) -> str:
        """Heuristic rule-based query cleaner."""
        text = query.strip()
        # Remove conversational fluff
        fluff_patterns = [
            r"^(?:could|can|would) you (?:please )?(?:tell me|explain|find|search for|summarize)\s+",
            r"^(?:please )?(?:find|search|tell me|show me|look up|what is|what are)\s+",
            r"^(?:i want to know|i would like to know)\s+",
        ]
        for pattern in fluff_patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
        # Remove trailing punctuation like '?'
        text = re.sub(r"\?+$", "", text).strip()
        return text or query

