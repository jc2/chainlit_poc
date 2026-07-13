"""Eval-side models (simulated user + LLM judge), through the LiteLLM proxy.

These are independent from the app's tier registry on purpose: the app under
test keeps its own models, while the eval harness picks
- a fast, capable conversational model to ROLE-PLAY the patient, and
- the strongest model in the catalog to JUDGE the conversation
(the judge must be at least as smart as the agents it grades).

Defaults come from the LiteLLM proxy catalog and can be overridden per run:

    EVAL_USER_MODEL=openrouter/qwen3.7-plus EVAL_JUDGE_MODEL=openrouter/opus-4.8 \
        make test-evals

Determinism: both models run at temperature 0 with a fixed sampling seed.
Providers are free to ignore `seed`, so this bounds — not eliminates —
nondeterminism; the layered strategy is described in tests/evals/README.md.
"""

from __future__ import annotations

import os

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.litellm import LiteLLMProvider
from pydantic_ai.settings import ModelSettings

from src.config import get_settings

# tier-2: "best speed/intelligence ratio in this catalog".
DEFAULT_USER_MODEL = "vertex/gemini-3.5-flash"
# tier-3: int 5 at the lowest cost of the top-intelligence entries.
DEFAULT_JUDGE_MODEL = "openrouter/glm-5.2"

# One fixed seed for every eval-side sampling call.
EVAL_SEED = 20260710


def _proxy_model(model_id: str) -> OpenAIChatModel:
    """An OpenAI-compatible Pydantic AI model served by the LiteLLM proxy
    (same wiring as the app's agent_common.get_model, but eval-owned)."""
    settings = get_settings()
    base = settings.litellm_proxy_url.rstrip("/")
    provider = LiteLLMProvider(
        api_base=base if base.endswith("/v1") else f"{base}/v1",
        api_key=settings.litellm_api_key or "litellm-placeholder",
    )
    return OpenAIChatModel(model_id, provider=provider)


def user_model() -> OpenAIChatModel:
    return _proxy_model(os.getenv("EVAL_USER_MODEL", DEFAULT_USER_MODEL))


def judge_model() -> OpenAIChatModel:
    return _proxy_model(os.getenv("EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL))


def deterministic_settings() -> ModelSettings:
    """temperature 0 + fixed seed for the eval-side models."""
    return ModelSettings(temperature=0.0, seed=EVAL_SEED)
