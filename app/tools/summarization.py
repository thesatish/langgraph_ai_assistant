"""Text Summarization Tool providing executive, key-point, and structured summaries."""

from enum import Enum
import re
from typing import Optional, Type
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.logging import logger
from app.llm.factory import get_llm_factory


class SummaryFormat(str, Enum):
    EXECUTIVE = "executive"
    KEY_POINTS = "key_points"
    STRUCTURED = "structured"


class SummarizationInput(BaseModel):
    """Input parameters for Text Summarization Tool."""
    text: str = Field(
        description="The source text or document passage to summarize."
    )
    format_type: SummaryFormat = Field(
        default=SummaryFormat.KEY_POINTS,
        description="Format of the summary: 'executive' (concise paragraph), 'key_points' (bullet points), or 'structured' (executive overview + key takeaways + conclusions).",
    )
    max_length_words: int = Field(
        default=150,
        ge=30,
        le=500,
        description="Approximate maximum word length for the summary.",
    )


def _extractive_fallback_summary(text: str, format_type: SummaryFormat) -> str:
    """Algorithmic extractive fallback when LLM is unreachable."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]
    if not sentences:
        return text[:200]

    if format_type == SummaryFormat.EXECUTIVE:
        return " ".join(sentences[:2])
    elif format_type == SummaryFormat.KEY_POINTS:
        bullets = [f"- {s}" for s in sentences[:4]]
        return "Key Takeaways:\n" + "\n".join(bullets)
    else:
        bullets = [f"- {s}" for s in sentences[1:4]]
        return (
            f"### Overview\n{sentences[0]}\n\n"
            f"### Key Findings\n" + "\n".join(bullets)
        )


async def summarize_text(
    text: str,
    format_type: SummaryFormat = SummaryFormat.KEY_POINTS,
    max_length_words: int = 150,
) -> str:
    """Generate structured summary using resilient LLM with algorithmic fallback."""
    if len(text.strip().split()) < 25:
        return f"Summary:\n{text.strip()}"

    system_prompt = (
        f"You are an expert technical summarizer. Provide a high-quality {format_type.value} "
        f"summary of the provided text in approximately {max_length_words} words or fewer."
    )

    if format_type == SummaryFormat.KEY_POINTS:
        instructions = "Format the output as clear, prioritized bullet points highlighting the core concepts."
    elif format_type == SummaryFormat.EXECUTIVE:
        instructions = "Format the output as a concise, high-impact executive summary paragraph."
    else:
        instructions = "Format the output with markdown headings: ### Executive Overview, ### Key Findings, and ### Strategic Implications."

    user_prompt = f"Instructions: {instructions}\n\nSource Text:\n{text}"

    try:
        llm = get_llm_factory().create_resilient_llm()
        response = await llm.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        raw_content = response.content if hasattr(response, "content") else str(response)
        cleaned = re.sub(r"<think>.*?</think>\s*", "", raw_content, flags=re.DOTALL).strip()
        return cleaned
    except Exception as e:
        logger.warning(f"LLM summarization failed, applying extractive fallback: {e}")
        return _extractive_fallback_summary(text, format_type)


class TextSummarizationTool(BaseTool):
    """Tool that produces structured, executive, or bullet-point summaries of long texts."""
    name: str = "text_summarizer"
    description: str = (
        "Useful for condensing long passages, research papers, articles, or notes into "
        "structured summaries, executive overviews, or actionable key bullet points."
    )
    args_schema: Type[BaseModel] = SummarizationInput

    def _run(
        self,
        text: str,
        format_type: SummaryFormat = SummaryFormat.KEY_POINTS,
        max_length_words: int = 150,
    ) -> str:
        import asyncio
        return asyncio.run(self._arun(text=text, format_type=format_type, max_length_words=max_length_words))

    async def _arun(
        self,
        text: str,
        format_type: SummaryFormat = SummaryFormat.KEY_POINTS,
        max_length_words: int = 150,
    ) -> str:
        return await summarize_text(text=text, format_type=format_type, max_length_words=max_length_words)


text_summarization_tool = TextSummarizationTool()

