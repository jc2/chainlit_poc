"""Logfire is the app's ONLY observability/debugging surface.

Everything the UI used to display (reasoning, tool calls, token usage, latency,
cost) now lives in Logfire:
- ``instrument_pydantic_ai`` traces every agent run: model requests, extended
  thinking, structured outputs, tool calls and token usage (with full prompt
  and completion content via ``include_content=True``).
- ``instrument_mcp`` traces the EHR MCP sessions and each tool call/result.
- ``instrument_httpx`` traces every HTTP request/response body to the LiteLLM
  proxy and the EHR MCP server, so the raw payloads are visible even when the
  higher-level instrumentors summarize them.
- The orchestrator wraps each turn in a ``turn`` span and logs its routing
  decisions, so a whole conversation reads as one trace tree.
"""

from __future__ import annotations

import logfire

from src.config import get_settings

_configured = False


def setup_observability() -> None:
    """Idempotently configure Logfire and instrument the agent stack."""
    global _configured
    if _configured:
        return
    logfire.configure(
        token=get_settings().logfire_token or None,
        service_name="chainlit-poc",
        send_to_logfire="if-token-present",
    )
    logfire.instrument_pydantic_ai(include_content=True)
    logfire.instrument_mcp()
    logfire.instrument_httpx(capture_request_body=True, capture_response_body=True)
    _configured = True
