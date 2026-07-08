"""Logfire is the app's ONLY observability/debugging surface.

Everything the UI used to display (reasoning, tool calls, token usage, latency,
cost) now lives in Logfire:
- ``instrument_pydantic_ai`` traces every agent run: model requests, extended
  thinking, structured outputs, tool calls and token usage.
- ``instrument_mcp`` traces the EHR MCP sessions and each tool call/result.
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
    logfire.instrument_pydantic_ai()
    logfire.instrument_mcp()
    _configured = True
