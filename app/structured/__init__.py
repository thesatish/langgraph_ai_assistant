"""Structured Output and Schema-Based Response Generation module."""

from app.structured.cleaner import extract_json_string, parse_loose_json
from app.structured.extractor import (
    StructuredExtractor,
    StructuredOutputError,
    get_structured_extractor,
)
from app.structured.schemas import (
    AgentResponse,
    FactExtractionResult,
    FactItem,
    ResearchReport,
    SourceCitation,
)
from app.structured.service import (
    StructuredOutputService,
    get_structured_output_service,
)

__all__ = [
    "AgentResponse",
    "FactExtractionResult",
    "FactItem",
    "ResearchReport",
    "SourceCitation",
    "StructuredExtractor",
    "StructuredOutputError",
    "StructuredOutputService",
    "extract_json_string",
    "get_structured_extractor",
    "get_structured_output_service",
    "parse_loose_json",
]

