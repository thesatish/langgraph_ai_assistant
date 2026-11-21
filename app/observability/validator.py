"""LLM Response Validation and Content Sanity Verification."""

import json
import re
from typing import Any, Optional
from app.core.exceptions import ResponseValidationError
from app.core.logging import logger
from app.observability.schemas import ValidationResult


class ResponseValidator:
    """Validates raw LLM outputs against degeneracy, repetition, and empty responses."""

    @staticmethod
    def strip_thinking_tokens(content: str) -> tuple[str, bool]:
        """Strip internal chain-of-thought tokens while returning clean user-facing content."""
        has_thinking = bool(re.search(r"<think>.*?</think>", content, flags=re.DOTALL))
        cleaned = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()
        return cleaned, has_thinking

    @staticmethod
    def detect_repetitive_loop(content: str, max_phrase_repetitions: int = 4) -> bool:
        """Detect degenerate looping behavior (e.g. repeated sentences, tokens, or phrases)."""
        words = re.findall(r"\w+", content.lower())
        if len(words) < 5:
            return False

        # 1. Check for consecutive identical words repeated >= 5 times (e.g. "and and and and and")
        for i in range(len(words) - 4):
            if words[i] == words[i + 1] == words[i + 2] == words[i + 3] == words[i + 4]:
                return True

        # 2. Check for repeated 3-to-5 word phrases occurring excessively
        for n in [3, 4, 5]:
            ngrams = {}
            for i in range(len(words) - n + 1):
                phrase = " ".join(words[i : i + n])
                ngrams[phrase] = ngrams.get(phrase, 0) + 1
                if ngrams[phrase] >= max_phrase_repetitions and len(content) < 500:
                    return True

        return False

    def validate(
        self,
        content: Any,
        expected_json: bool = False,
        raise_on_invalid: bool = False,
    ) -> ValidationResult:
        """Validate LLM output and return cleaned content."""
        raw_text = str(content) if content is not None else ""

        # 1. Check for empty response
        if not raw_text.strip():
            reason = "LLM returned empty or whitespace-only response"
            logger.warning(f"Validation failed: {reason}")
            if raise_on_invalid:
                raise ResponseValidationError(reason)
            return ValidationResult(
                is_valid=False,
                cleaned_content="",
                reason=reason,
            )

        # 2. Strip thinking tokens
        cleaned, has_thinking = self.strip_thinking_tokens(raw_text)

        if not cleaned:
            reason = "Response contained only <think> tokens with no actual answer"
            logger.warning(f"Validation failed: {reason}")
            if raise_on_invalid:
                raise ResponseValidationError(reason)
            return ValidationResult(
                is_valid=False,
                cleaned_content="",
                reason=reason,
                has_thinking_tags=has_thinking,
            )

        # 3. Check for degenerate repetition loop
        is_loop = self.detect_repetitive_loop(cleaned)
        if is_loop:
            reason = "Detected degenerate repetitive looping behavior in model response"
            logger.warning(f"Validation failed: {reason}")
            if raise_on_invalid:
                raise ResponseValidationError(reason)
            return ValidationResult(
                is_valid=False,
                cleaned_content=cleaned,
                reason=reason,
                repetition_detected=True,
                has_thinking_tags=has_thinking,
            )

        # 4. JSON validation if requested
        if expected_json:
            try:
                # Search for JSON object or array
                match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
                if not match:
                    raise ValueError("No JSON structure detected")
                json.loads(match.group(0))
            except Exception as e:
                reason = f"Response did not contain valid JSON: {e}"
                logger.warning(f"Validation failed: {reason}")
                if raise_on_invalid:
                    raise ResponseValidationError(reason)
                return ValidationResult(
                    is_valid=False,
                    cleaned_content=cleaned,
                    reason=reason,
                    has_thinking_tags=has_thinking,
                )

        return ValidationResult(
            is_valid=True,
            cleaned_content=cleaned,
            has_thinking_tags=has_thinking,
        )
