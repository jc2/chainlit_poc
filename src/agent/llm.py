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

AVAILABLE_MODELS = [
    {
        "name": "anthropic/haiku-4.5",
        "label": "Claude Haiku 4.5",
        "description": "Fast and cheap, with extended thinking. (default)",
        "reasoning": True,
    },
    {
        "name": "anthropic/sonnet-4.5",
        "label": "Claude Sonnet 4.5",
        "description": "Balanced flagship model with strong reasoning.",
        "reasoning": True,
    },
    {
        "name": "anthropic/opus-4.1",
        "label": "Claude Opus 4.1",
        "description": "Most capable (and most expensive) model.",
        "reasoning": True,
    },
]

# Extended thinking budget (tokens). Multi-step tool agents need headroom.
_THINKING_BUDGET = {"low": 2048, "medium": 6144, "high": 12288}
_DEFAULT_MAX_TOKENS = 8192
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
