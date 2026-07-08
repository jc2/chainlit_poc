"""LiteLLM proxy model wiring for all Pydantic AI agents.

Shared by the orchestration agents (identification, triage, specialists). Each
agent run passes `model=get_model(...)` and `model_settings=build_model_settings(...)`
into `agent.iter()` — the model instance is cached per id.

Traffic goes through the Headroom LiteLLM proxy (default http://localhost:8787).
The upstream proxy on :4000 is not contacted directly from this app.
"""

from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.litellm import LiteLLMProvider

load_dotenv(override=False)

DEFAULT_MODEL = os.getenv("LLM_MODEL", "anthropic/haiku-4.5")

# The POC runs ONE fixed model (LLM_MODEL in .env) — there is no model picker.
# The list keeps the AgentRunner `models` contract meaningful; deriving it from
# LLM_MODEL means the runner (and the integration tests that take models[0])
# always use the model the proxy key actually accepts.
AVAILABLE_MODELS = [
    {
        "name": DEFAULT_MODEL,
        "label": DEFAULT_MODEL.rsplit("/", 1)[-1],
        "description": "Fixed via LLM_MODEL in .env.",
        "reasoning": True,
    },
]

# Extended thinking budget (tokens). Multi-step tool agents need headroom.
# Thinking budget defines the maximum tokens allotted for reasoning step processing.
# 'low' is used for fast/simple responses, 'medium' is the default for standard reasoning,
# and 'high' provides a substantial budget for complex, multi-step problem solving.
_THINKING_BUDGET = {"low": 2048, "medium": 6144, "high": 12288}

# Default maximum tokens to request when thinking is disabled or not applicable.
_DEFAULT_MAX_TOKENS = 8192

# Additional token headroom guaranteed for the final answer text in addition to the thinking budget.
_ANSWER_HEADROOM = 8192


def _proxy_base_url() -> str:
    """Normalize the LiteLLM proxy URL for the OpenAI-compatible client."""
    url = os.getenv("LITELLM_PROXY_URL", "http://localhost:8787").rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _proxy_api_key() -> str:
    return os.getenv("LITELLM_API_KEY") or "litellm-placeholder"


# Connect must fail fast; read is uncapped so extended-thinking streams aren't cut
# mid-thought — wall-clock timeout lives in run_agent_streaming (asyncio.wait_for).
_http_client = httpx.AsyncClient(
    timeout=httpx.Timeout(connect=15.0, read=None, write=30.0, pool=10.0)
)
_provider = LiteLLMProvider(
    api_base=_proxy_base_url(),
    api_key=_proxy_api_key(),
    http_client=_http_client,
)
_model_cache: dict[str, OpenAIChatModel] = {}


def get_model(name: str) -> OpenAIChatModel:
    if name not in _model_cache:
        _model_cache[name] = OpenAIChatModel(name, provider=_provider)
    return _model_cache[name]


def build_model_settings(
    reasoning_effort: str = "low",
    temperature: float = 0.7,
    *,
    for_tool_agent: bool = False,
) -> OpenAIChatModelSettings:
    """Map UI knobs to LiteLLM/Anthropic settings.

    Extended thinking is incompatible with tool-forced structured output (Anthropic
    rejects ``thinking`` when ``tool_choice`` forces tool use). LiteLLM proxy may
    return an empty stream instead of a clear 400 — specialists must pass
    ``for_tool_agent=True`` so thinking stays off.
    """
    if reasoning_effort == "off" or for_tool_agent:
        return OpenAIChatModelSettings(
            max_tokens=_DEFAULT_MAX_TOKENS, temperature=temperature
        )

    budget = _THINKING_BUDGET.get(reasoning_effort, _THINKING_BUDGET["medium"])
    return OpenAIChatModelSettings(
        max_tokens=max(_DEFAULT_MAX_TOKENS, budget + _ANSWER_HEADROOM),
        temperature=1.0,
        extra_body={
            "thinking": {"type": "enabled", "budget_tokens": budget},
        },
    )
