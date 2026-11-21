"""Utilities for extracting and sanitizing JSON from messy or markdown-wrapped LLM text."""

import json
import re
from typing import Any, Dict, Optional, Tuple

from app.core.logging import logger

JSON_CODE_BLOCK_PATTERN = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
TRAILING_COMMA_PATTERN = re.compile(r",\s*([\]}])")


def extract_json_string(text: str) -> str:
    """Extract and sanitize a candidate JSON string from raw model text.

    Handles:
    - Markdown code fences (```json ... ```)
    - Preamble and postscript conversational filler
    - Trailing commas before closing braces
    - Unescaped whitespace and line breaks
    """
    if not isinstance(text, str):
        text = str(text)

    cleaned = text.strip()

    # 1. Try markdown code block extraction
    match = JSON_CODE_BLOCK_PATTERN.search(cleaned)
    if match:
        cleaned = match.group(1).strip()

    # 2. If not enclosed in braces, find outer JSON boundaries
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")

    first_bracket = cleaned.find("[")
    last_bracket = cleaned.rfind("]")

    # Determine if object or array is the primary structure
    if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
        if last_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]
    elif first_bracket != -1:
        if last_bracket != -1 and last_bracket > first_bracket:
            cleaned = cleaned[first_bracket : last_bracket + 1]

    # 3. Clean syntax flaws: trailing commas (e.g. [1, 2, ])
    cleaned = TRAILING_COMMA_PATTERN.sub(r"\1", cleaned)

    return cleaned


def parse_loose_json(text: str) -> Tuple[Optional[Any], Optional[str]]:
    """Attempt to parse JSON from text, returning (parsed_data, error_message)."""
    candidate = extract_json_string(text)
    if not candidate:
        return None, "No JSON candidate found in text."

    try:
        data = json.loads(candidate)
        return data, None
    except json.JSONDecodeError as exc:
        logger.debug(f"[parse_loose_json] Standard JSON parse failed: {exc}. Trying fallback sanitization.")

        # Additional repair: remove single-line comments // ...
        repaired = re.sub(r"//.*?\n", "\n", candidate)
        # Remove multiline comments /* ... */
        repaired = re.sub(r"/\*[\s\S]*?\*/", "", repaired)
        repaired = TRAILING_COMMA_PATTERN.sub(r"\1", repaired).strip()

        try:
            data = json.loads(repaired)
            return data, None
        except Exception as e:
            return None, f"JSON parse error at line {exc.lineno}, col {exc.colno}: {exc.msg}"

