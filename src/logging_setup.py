"""Console logging for the agent flow.

Gives a single, readable trace of what the orchestration is doing at each moment
(identification -> triage -> specialist -> MCP/tool calls -> reply), so when the
system "stops responding" you can see exactly which step it is blocked on (almost
always either the EHR MCP connection or the LiteLLM proxy call).

Verbosity is controlled by the ``LOG_LEVEL`` env var (default ``INFO``; use
``DEBUG`` for the chatty per-event detail). We attach our own handler to the
``src`` logger namespace (and silence noisy third-party debug logs), so this is
independent of however Chainlit configures the root logger.
"""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False


def setup_logging(level: str | None = None) -> None:
    """Idempotently attach a stdout handler to the ``src`` logger namespace."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    resolved = (level or os.getenv("LOG_LEVEL", "INFO")).upper()

    logger = logging.getLogger("src")
    logger.setLevel(resolved)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logger.addHandler(handler)
    # Don't double-print through Chainlit's root handler.
    logger.propagate = False

    # Keep third-party DEBUG noise out even when we run our code at DEBUG.
    for noisy in ("httpx", "httpcore", "openai", "litellm", "mcp", "asyncpg"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the configured ``src`` namespace."""
    setup_logging()
    return logging.getLogger(name)
