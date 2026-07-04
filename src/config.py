"""Centralized runtime configuration.

Framework-agnostic: only reads environment variables. No Chainlit imports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv(override=False)


@dataclass(frozen=True)
class Settings:
    llm_model: str
    litellm_proxy_url: str
    litellm_api_key: str
    reasoning_effort: str
    temperature: float
    # EHREngine MCP (Streamable HTTP). Patient identity travels in X-Patient-Id.
    ehr_mcp_url: str
    # Wall-clock cap per agent.iter() run (thinking + tools). Retry on timeout.
    llm_run_timeout_s: float
    # Total attempts per agent call (1 = no retry).
    llm_max_retries: int
    # Seconds to wait before retrying (linear backoff: wait * attempt).
    llm_retry_wait_s: float
    # Pydantic AI output-validation retries inside a single run.
    llm_output_retries: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        llm_model=os.getenv("LLM_MODEL", "anthropic/haiku-4.5"),
        litellm_proxy_url=os.getenv("LITELLM_PROXY_URL", "http://localhost:8787"),
        litellm_api_key=os.getenv("LITELLM_API_KEY", ""),
        reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "medium"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
        ehr_mcp_url=os.getenv("EHR_MCP_URL", "http://127.0.0.1:8010/mcp"),
        llm_run_timeout_s=float(os.getenv("LLM_RUN_TIMEOUT_S", "180")),
        llm_max_retries=max(1, int(os.getenv("LLM_MAX_RETRIES", "2"))),
        llm_retry_wait_s=float(os.getenv("LLM_RETRY_WAIT_S", "2")),
        llm_output_retries=max(0, int(os.getenv("LLM_OUTPUT_RETRIES", "2"))),
    )
