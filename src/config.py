"""Centralized runtime configuration.

Framework-agnostic: only reads environment variables. No Chainlit imports.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

load_dotenv(override=False)

# Committed on purpose (POC): the project's Logfire write token, so observability
# works out of the box. Override with LOGFIRE_TOKEN in .env if needed.
_DEFAULT_LOGFIRE_TOKEN = (
    "pylf_v2_us_ff900267-3a15-4e8f-81fd-bc34d78950c0_"
    "5Mg18dsXtGy6CbZXZxQnYmyd7NKKgDZtf7mzlswKwLZM"
)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    llm_model: str
    # Model TIERS: three capability/cost levels the agents are mapped onto.
    # Which agent uses which tier lives in AGENT_MODEL_TIERS
    # (src/orchestration/agent_common.py); these settings only say WHICH model
    # id backs each tier. All three default to LLM_MODEL, so with no extra env
    # vars the whole app runs on one model (today's setup) — upgrading e.g.
    # the tool-calling specialists is then a one-line .env change.
    #   tier1: fast/cheap — classification-style agents with no tools.
    #   tier2: standard  — tool-calling agents (the default workhorse).
    #   tier3: strongest — complex / safety-critical flows.
    llm_model_tier1: str
    llm_model_tier2: str
    llm_model_tier3: str
    litellm_proxy_url: str
    litellm_api_key: str
    temperature: float
    # EHREngine MCP (Streamable HTTP): online, in-session tools. Patient identity
    # travels in X-Patient-Id.
    ehr_mcp_url: str
    # CollaborationWorkflow MCP (Streamable HTTP): offline task workflows for
    # whatever EHREngine cannot resolve in-session (escalations, refill reviews).
    collab_mcp_url: str
    # Registered WorkflowUser every CollaborationWorkflow action is attributed
    # to. Injected deterministically into each tool call (never LLM-supplied).
    collab_username: str
    # Logfire write token: the app's only observability/debugging surface.
    logfire_token: str
    # Wall-clock cap per agent run (LLM + tools). Retried on timeout.
    llm_run_timeout_s: float
    # Total attempts per agent call (1 = no retry).
    llm_max_retries: int
    # Seconds to wait before retrying (linear backoff: wait * attempt).
    llm_retry_wait_s: float
    # Pydantic AI output-validation retries inside a single run.
    llm_output_retries: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    default_model = os.getenv("LLM_MODEL", "anthropic/haiku-4.5")
    return Settings(
        llm_model=default_model,
        llm_model_tier1=os.getenv("LLM_MODEL_TIER1", default_model),
        llm_model_tier2=os.getenv("LLM_MODEL_TIER2", default_model),
        llm_model_tier3=os.getenv("LLM_MODEL_TIER3", default_model),
        litellm_proxy_url=os.getenv("LITELLM_PROXY_URL", "http://localhost:8787"),
        litellm_api_key=os.getenv("LITELLM_API_KEY", ""),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
        ehr_mcp_url=os.getenv("EHR_MCP_URL", "http://localhost:8010/mcp/public"),
        collab_mcp_url=os.getenv(
            "COLLAB_MCP_URL", "http://localhost:8020/mcp/workflow-creator"
        ),
        collab_username=os.getenv("COLLAB_MCP_USERNAME", "agent-health-tech"),
        logfire_token=os.getenv("LOGFIRE_TOKEN", _DEFAULT_LOGFIRE_TOKEN),
        llm_run_timeout_s=float(os.getenv("LLM_RUN_TIMEOUT_S", "180")),
        llm_max_retries=max(1, int(os.getenv("LLM_MAX_RETRIES", "2"))),
        llm_retry_wait_s=float(os.getenv("LLM_RETRY_WAIT_S", "2")),
        llm_output_retries=max(0, int(os.getenv("LLM_OUTPUT_RETRIES", "2"))),
    )
