"""LLM call timeout + retry helpers.

Used by `streaming.run_agent_streaming` so every agent shares the same policy.
"""

from __future__ import annotations

import asyncio
from typing import TypeAlias

import httpx
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

Retryable: TypeAlias = (
    asyncio.TimeoutError
    | TimeoutError
    | httpx.TimeoutException
    | httpx.NetworkError
    | ModelAPIError
)

# Substrings that mark a transient provider failure when the error arrives as a
# plain ``ModelAPIError`` (no HTTP status code). The Anthropic streaming path maps
# 'overloaded_error' / 5xx to ``ModelAPIError`` instead of ``ModelHTTPError``, so a
# status-code-only check would miss them and (wrongly) escalate to a human.
_TRANSIENT_API_MARKERS = (
    "overloaded",
    "rate_limit",
    "rate limit",
    "service_unavailable",
    "service unavailable",
    "timeout",
    "timed out",
    "internal server error",
    "api_error",
    "502",
    "503",
    "504",
    "529",
)


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    # ModelHTTPError is a subclass of ModelAPIError, so check it first (status code).
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in {408, 429, 500, 502, 503, 504, 529}
    if isinstance(exc, ModelAPIError):
        msg = (getattr(exc, "message", "") or str(exc)).lower()
        return any(marker in msg for marker in _TRANSIENT_API_MARKERS)
    return False


def is_structured_output_error(exc: BaseException) -> bool:
    """True when the model returned a malformed union envelope (e.g. kind='Need More Info')."""
    if isinstance(exc, KeyError):
        return True
    if isinstance(exc, ValidationError):
        return True
    return False


def should_retry_agent_call(exc: BaseException) -> bool:
    return is_retryable(exc) or is_structured_output_error(exc)
