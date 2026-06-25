"""Layer: the producer (src/agents/pydantic_runner).

Two kinds of test:
  * pure  — the runner advertises its models (no network).
  * integration — the runner actually drives the agent and emits a correct
    AgentEvent stream. Hits the live LiteLLM proxy; auto-skipped if unreachable.
"""

import os

import httpx
import pytest
from dotenv import load_dotenv

from src.agent import PydanticAIRunner
from src.core import ConversationTurn, ModelInfo, RunFinished, RunOptions, RunStarted

load_dotenv()


def _proxy_available() -> bool:
    key = os.getenv("POC_API_KEY")
    base = os.getenv("LITELLM_BASE_URL", "http://localhost:4000").rstrip("/")
    if not key:
        return False
    try:
        r = httpx.get(f"{base}/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=5)
        return r.status_code == 200
    except Exception:
        return False


requires_proxy = pytest.mark.skipif(
    not _proxy_available(), reason="LiteLLM proxy not reachable / POC_API_KEY unset"
)


# --- pure -------------------------------------------------------------------
def test_runner_advertises_models():
    runner = PydanticAIRunner()
    models = runner.models
    assert models and all(isinstance(m, ModelInfo) for m in models)
    assert sum(m.is_default for m in models) >= 1  # at least one default


# --- integration ------------------------------------------------------------
async def _collect(runner, message, history=None, model=None):
    opts = RunOptions(model=model or runner.models[0].id, reasoning_effort="low")
    events = []
    async for ev in runner.run(message, history or [], opts):
        events.append(ev)
    return events


@pytest.mark.integration
@requires_proxy
async def test_runner_emits_well_formed_stream():
    runner = PydanticAIRunner()
    events = await _collect(runner, "Reply with the single word: pong")

    assert isinstance(events[0], RunStarted)
    assert isinstance(events[-1], RunFinished)

    final = events[-1]
    assert final.answer.strip() != ""
    assert final.metrics.usage.input_tokens > 0
    assert final.metrics.usage.total_tokens > 0
    assert final.metrics.cost.total_usd >= 0.0


@pytest.mark.integration
@requires_proxy
async def test_runner_streams_tool_events():
    runner = PydanticAIRunner()
    events = await _collect(runner, "What is 128 * 64? Use the calculator tool.")
    types = [e.type for e in events]

    assert "tool_started" in types
    assert "tool_finished" in types
    tool_started = next(e for e in events if e.type == "tool_started")
    assert tool_started.name == "calculator"
    assert events[-1].metrics.tool_calls >= 1
