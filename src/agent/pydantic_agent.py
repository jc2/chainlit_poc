"""The concrete Pydantic AI agent: model wiring, reasoning settings and tools.

Part of the PRODUCER layer (`src/agent`). `pydantic_runner.py` drives this agent
and turns its streaming events into the `src/core` contract. It talks to a local
LiteLLM proxy through the OpenAI-compatible API. POC-specific points:

* A custom ``http_client`` (from ``src/agent/pricing.py``) instruments every call
  so we can show provider metadata in the debug panel.
* ``get_model()`` builds (and caches) one model per proxy model id, so the user
  can switch models live via Chainlit Chat Profiles.
* ``build_model_settings()`` lets the Settings panel tune ``reasoning_effort``
  and ``temperature`` per turn without rebuilding the agent.
"""

import os

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider

from src.agent.pricing import create_http_client
from src.agent.tools import ALL_TOOLS

load_dotenv()

DEFAULT_MODEL = os.getenv("LLM_MODEL", "vertex/gemini-3.1-pro-preview")
DEFAULT_REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")

# Models offered in the UI (Chat Profiles). `name` must match a model id served
# by the LiteLLM proxy. `reasoning` flags models that emit a thinking phase.
AVAILABLE_MODELS = [
    {
        "name": "vertex/gemini-3.1-pro-preview",
        "label": "Gemini 3.1 Pro",
        "description": "Google's flagship **reasoning** model. Emits a visible thinking phase. (default)",
        "reasoning": True,
    },
    {
        "name": "openrouter/deepseek-v4-pro",
        "label": "DeepSeek V4 Pro",
        "description": "Strong open **reasoning** model via OpenRouter.",
        "reasoning": True,
    },
    {
        "name": "vertex/gemini-3.5-flash",
        "label": "Gemini 3.5 Flash",
        "description": "Fast and cheap. Good to feel the latency/cost difference.",
        "reasoning": True,
    },
]
_MODEL_NAMES = {m["name"] for m in AVAILABLE_MODELS}

# OpenAI-compatible provider pointing at the LiteLLM proxy. The custom
# http_client routes every request through our metadata-capturing hook.
provider = OpenAIProvider(
    base_url=os.getenv("LITELLM_BASE_URL", "http://localhost:4000"),
    api_key=os.getenv("POC_API_KEY", "sk-REPLACE_WITH_YOUR_VIRTUAL_KEY"),
    http_client=create_http_client(),
)

# One model instance per id, cached so switching profiles is cheap.
_model_cache: dict[str, OpenAIChatModel] = {}


def get_model(name: str) -> OpenAIChatModel:
    """Return a cached OpenAIChatModel for a proxy model id."""
    if name not in _model_cache:
        _model_cache[name] = OpenAIChatModel(name, provider=provider)
    return _model_cache[name]


def build_model_settings(
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    temperature: float = 0.7,
) -> OpenAIChatModelSettings:
    """Build per-turn model settings.

    ``openai_reasoning_effort`` is what ACTIVATES the model's thinking phase via
    the proxy (verified: without it the model does not emit reasoning_content).
    It maps to the ``reasoning_effort`` field LiteLLM forwards upstream.
    """
    return OpenAIChatModelSettings(
        openai_reasoning_effort=reasoning_effort,
        temperature=temperature,
    )


# System prompt. The assistant replies in the user's language; reasoning tokens
# come back in English (that's what the model emits) and that's fine for the demo.
SYSTEM_PROMPT = (
    "You are a helpful, clear and honest AI assistant. Think step by step before "
    "answering. Always reply in the SAME language the user writes in. When a "
    "question involves arithmetic, the current time, the weather, or rolling a "
    "die, USE the available tools instead of guessing. After using a tool, weave "
    "its result into a natural, well-formatted Markdown answer (use lists, bold, "
    "tables or code blocks when they help). Do NOT use LaTeX or $-delimited math "
    "notation; write any math in plain text or inline code (e.g. `x = 0.05`)."
)

# The shared agent. Its default model is overridden per-turn by the runner via
# `agent.iter(..., model=get_model(selected))`. Tools come from src/agent/tools.py.
agent = Agent(
    get_model(DEFAULT_MODEL),
    system_prompt=SYSTEM_PROMPT,
    tools=ALL_TOOLS,
    model_settings=build_model_settings(),
)
