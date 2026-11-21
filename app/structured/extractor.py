"""Structured extraction engine with Pydantic validation, repair loop, and graceful fallbacks."""

import json
from typing import Any, Dict, Optional, Type, TypeVar
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.core.exceptions import AppException
from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.structured.cleaner import extract_json_string, parse_loose_json

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(AppException):
    """Raised when structured response parsing or validation fails."""


class StructuredExtractor:
    """Extracts, validates, and self-corrects Pydantic schema instances from text or LLMs."""

    def __init__(self) -> None:
        pass

    def parse_to_schema(self, schema: Type[T], raw_text: str) -> T:
        """Parse text into the target Pydantic schema, raising StructuredOutputError on invalidity."""
        data, parse_err = parse_loose_json(raw_text)
        if parse_err:
            raise StructuredOutputError(f"Failed to parse JSON: {parse_err}")

        if not isinstance(data, dict):
            raise StructuredOutputError(f"Expected JSON object dict, got {type(data).__name__}")

        try:
            return schema.model_validate(data)
        except ValidationError as e:
            logger.warning(f"[StructuredExtractor] Schema validation error: {e}")
            raise StructuredOutputError(f"Schema validation error: {e}") from e

    def extract_with_fallback(
        self,
        schema: Type[T],
        raw_text: str,
        fallback_data: Optional[Dict[str, Any]] = None,
    ) -> T:
        """Parse text into schema, falling back to a safe partial instance on failure."""
        try:
            return self.parse_to_schema(schema, raw_text)
        except Exception as e:
            logger.warning(
                f"[StructuredExtractor] Primary parsing failed ({e}). Constructing fallback schema."
            )
            data, _ = parse_loose_json(raw_text)
            merged = dict(fallback_data or {})
            if isinstance(data, dict):
                merged.update(data)

            # Try validating merged or fallback
            try:
                return schema.model_validate(merged)
            except Exception:
                # Construct minimal valid schema using model_construct
                return schema.model_construct(**merged)

    async def extract_with_llm(
        self,
        schema: Type[T],
        prompt: str,
        system_prompt: Optional[str] = None,
        max_retries: int = 2,
    ) -> T:
        """Prompt LLM for structured output with a self-correction repair loop on validation failure."""
        llm_factory = get_llm_factory()
        llm = llm_factory.create_resilient_llm()

        # Step 1: Attempt native LangChain with_structured_output
        try:
            structured_runnable = llm.with_structured_output(schema)
            messages = []
            if system_prompt:
                messages.append(SystemMessage(content=system_prompt))
            messages.append(HumanMessage(content=prompt))

            response = await structured_runnable.ainvoke(messages)
            if isinstance(response, schema):
                logger.info(f"[StructuredExtractor] Successfully extracted {schema.__name__} via native LLM.")
                return response
            elif isinstance(response, dict):
                return schema.model_validate(response)
        except Exception as e:
            logger.debug(
                f"[StructuredExtractor] Native with_structured_output yielded: {e}. Falling back to explicit schema prompting."
            )

        # Step 2: Explicit schema prompting with repair loop
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        guidance = (
            f"You are an expert structured data extraction engine.\n"
            f"Respond ONLY with a valid JSON object matching this JSON Schema:\n"
            f"```json\n{schema_json}\n```\n"
            f"Do not include any explanation or commentary outside the JSON."
        )

        effective_sys = (system_prompt + "\n\n" + guidance) if system_prompt else guidance
        conversation = [
            SystemMessage(content=effective_sys),
            HumanMessage(content=prompt),
        ]

        last_error = None
        last_raw_output = ""

        for attempt in range(max_retries + 1):
            try:
                llm_resp = await llm.ainvoke(conversation)
                last_raw_output = (
                    llm_resp.content if hasattr(llm_resp, "content") else str(llm_resp)
                )
                return self.parse_to_schema(schema, last_raw_output)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    f"[StructuredExtractor] Attempt {attempt + 1}/{max_retries + 1} failed: {exc}"
                )

                if attempt < max_retries:
                    # Self-correction repair turn: feed validation error back to LLM
                    repair_prompt = (
                        f"Your previous output failed validation with the following error:\n"
                        f"{str(exc)}\n\n"
                        f"Previous invalid output:\n"
                        f"```json\n{last_raw_output[:500]}\n```\n\n"
                        f"Please rectify the schema violation and emit the corrected, valid JSON object strictly matching:\n"
                        f"```json\n{schema_json}\n```"
                    )
                    conversation.append(HumanMessage(content=repair_prompt))

        logger.error(
            f"[StructuredExtractor] All {max_retries + 1} extraction attempts failed. Applying fallback."
        )
        return self.extract_with_fallback(
            schema=schema,
            raw_text=last_raw_output,
            fallback_data={"answer": last_raw_output[:500], "confidence": 0.5},
        )


# Global singleton instance
_extractor: Optional[StructuredExtractor] = None


def get_structured_extractor() -> StructuredExtractor:
    """Dependency injection helper returning singleton StructuredExtractor."""
    global _extractor
    if _extractor is None:
        _extractor = StructuredExtractor()
    return _extractor
