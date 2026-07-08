"""LiteLLM proxy model wiring shared by all Pydantic AI agents.

The POC runs ONE fixed model (``LLM_MODEL`` in .env) through the Headroom
LiteLLM proxy (default http://localhost:8787). Each agent run passes
``model=get_model()`` and ``model_settings=build_model_settings()``.
"""

from __future__ import annotations

from functools import lru_cache

import httpx
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.litellm import LiteLLMProvider

from src.config import get_settings

_MAX_TOKENS = 8192


def _proxy_base_url() -> str:
    """Normalize the LiteLLM proxy URL for the OpenAI-compatible client."""
    url = get_settings().litellm_proxy_url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


# Connect must fail fast; read is uncapped so long agent runs aren't cut short —
# the wall-clock timeout lives in run_agent (asyncio.wait_for).
_http_client = httpx.AsyncClient(
    timeout=httpx.Timeout(connect=15.0, read=None, write=30.0, pool=10.0)
)


@lru_cache(maxsize=1)
def get_model() -> OpenAIChatModel:
    provider = LiteLLMProvider(
        api_base=_proxy_base_url(),
        api_key=get_settings().litellm_api_key or "litellm-placeholder",
        http_client=_http_client,
    )
    return OpenAIChatModel(get_settings().llm_model, provider=provider)


def build_model_settings() -> OpenAIChatModelSettings:
    return OpenAIChatModelSettings(
        max_tokens=_MAX_TOKENS, temperature=get_settings().temperature
    )
