"""Application-wide typed domain exceptions."""

from typing import Any, Dict, Optional


class AppException(Exception):
    """Base exception class for application errors."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": self.__class__.__name__,
            "message": self.message,
            "status_code": self.status_code,
            "details": self.details,
        }


class ConfigurationError(AppException):
    """Raised when application configuration or environment variables are invalid."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message=message, status_code=500, details=details)


class LLMProviderError(AppException):
    """Raised when an LLM provider encounters an execution or connectivity error."""

    def __init__(
        self,
        message: str,
        provider: str,
        status_code: int = 502,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        d = details or {}
        d["provider"] = provider
        super().__init__(message=message, status_code=status_code, details=d)


class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM provider invocation times out."""

    def __init__(
        self,
        message: str,
        provider: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message=message, provider=provider, status_code=504, details=details)


class LLMAuthenticationError(LLMProviderError):
    """Raised when API credentials for an LLM provider fail validation."""

    def __init__(
        self,
        message: str,
        provider: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message=message, provider=provider, status_code=401, details=details)


class FallbackExhaustedError(AppException):
    """Raised when all configured LLM providers (primary and fallback) fail."""

    def __init__(
        self,
        message: str = "All configured LLM providers failed to generate a response.",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message=message, status_code=503, details=details)


class EmbeddingProviderError(AppException):
    """Raised when an embedding provider fails to generate vector representations."""

    def __init__(
        self,
        message: str,
        provider: str,
        status_code: int = 502,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        d = details or {}
        d["provider"] = provider
        super().__init__(message=message, status_code=status_code, details=d)



class RateLimitExceededError(AppException):
    """Raised when client exceeds allowed request rate limit."""

    def __init__(
        self,
        message: str = "Rate limit exceeded. Please retry after the reset interval.",
        retry_after: float = 60.0,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        d = details or {}
        d["retry_after_seconds"] = retry_after
        super().__init__(message=message, status_code=429, details=d)


class ResponseValidationError(AppException):
    """Raised when an LLM response fails validation (empty, degenerate, or invalid)."""

    def __init__(
        self,
        message: str = "LLM response failed validation checks.",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message=message, status_code=502, details=details)
