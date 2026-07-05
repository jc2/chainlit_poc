"""Integration tests for the orchestration against the LIVE EHREngine MCP.

These drive real agents (LiteLLM proxy) AND a real MCP session, so they spend
tokens and require EHREngine running locally. They are auto-skipped unless ALL:
  - `LITELLM_API_KEY` is set,
  - the LiteLLM proxy is reachable, and
  - the EHR MCP TCP port is reachable.

Run with:  `make test-integration`.
"""

from __future__ import annotations

import os
import socket
from urllib.parse import urlparse

import pytest
from dotenv import load_dotenv

from src.agent import OrchestratorRunner
from src.config import get_settings
from src.core import RunFinished, RunOptions, RunStarted
from src.orchestration import OrchestrationState, TriageIntent

load_dotenv()


def _mcp_reachable() -> bool:
    url = urlparse(get_settings().ehr_mcp_url)
    host, port = url.hostname or "127.0.0.1", url.port or 80
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _litellm_api_key() -> str:
    return os.getenv("LITELLM_API_KEY", "")


def _litellm_reachable() -> bool:
    url = urlparse(get_settings().litellm_proxy_url)
    host, port = url.hostname or "127.0.0.1", url.port or 8787
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


requires_env = pytest.mark.skipif(
    not _litellm_api_key() or not _litellm_reachable() or not _mcp_reachable(),
    reason="needs LITELLM_API_KEY, reachable LiteLLM proxy, and EHREngine MCP",
)


async def _collect(runner, message, state, effort="off"):
    opts = RunOptions(model=runner.models[0].id, reasoning_effort=effort)
    return [ev async for ev in runner.run(message, [], opts, state)]


@pytest.mark.integration
@requires_env
async def test_billing_flow_reaches_ehr_mcp():
    runner = OrchestratorRunner()
    state = OrchestrationState(patient_id="PAT-001")

    events = await _collect(
        runner,
        "How much would a cardiology visit cost me out of pocket?",
        state,
    )

    assert isinstance(events[0], RunStarted)
    assert isinstance(events[-1], RunFinished)
    assert events[-1].answer.strip() != ""
    # The billing specialist should have called at least one EHR MCP tool.
    tool_events = [e for e in events if e.type == "tool_started"]
    assert tool_events, "expected at least one MCP tool call"
    assert all(e.server == "mcp://ehrengine" for e in tool_events)


@pytest.mark.integration
@requires_env
async def test_topic_change_mid_flow_releases_lock_and_reroutes():
    """Sticky-lock exit (OutOfScope): a scheduling flow left OPEN, then a refill
    request. The locked scheduling specialist must NOT try to answer the refill;
    the turn must show the sticky handoff into scheduling followed by a
    re-classified handoff to REFILL (the orchestrator's re-triage)."""
    runner = OrchestratorRunner()
    state = OrchestrationState(patient_id="PAT-003")

    # Turn 1: open a scheduling flow but keep it NON-terminal (no date picked),
    # so the sticky lock engages on SCHEDULING.
    await _collect(
        runner,
        "I'd like to book a cardiology appointment, but I haven't decided the day yet.",
        state,
    )
    if state.active_intent != TriageIntent.SCHEDULING:
        pytest.skip("scheduling flow ended in one turn; no sticky lock to exit")

    # Turn 2: clear topic change while locked on SCHEDULING.
    events = await _collect(
        runner,
        "Forget the appointment for now — I need a refill of my metformin.",
        state,
    )

    assert isinstance(events[-1], RunFinished)
    assert events[-1].answer.strip() != ""
    handoffs = [e for e in events if e.type == "handoff"]
    modes = [h.mode for h in handoffs]
    assert "sticky" in modes, f"expected the sticky handoff first, got: {handoffs}"
    assert any(
        h.mode == "classified" and h.intent == TriageIntent.REFILL.value for h in handoffs
    ), f"expected an OutOfScope re-route to REFILL, got: {handoffs}"
    # The stale scheduling lock must be gone (either refill lock or released).
    assert state.active_intent != TriageIntent.SCHEDULING


@pytest.mark.integration
@requires_env
async def test_emergency_is_escalated_without_specialist():
    runner = OrchestratorRunner()
    state = OrchestrationState(patient_id="PAT-001")

    events = await _collect(runner, "I have severe chest pain right now.", state)

    final = events[-1]
    assert isinstance(final, RunFinished)
    # Wording varies by model; must signal urgent human handoff, not a specialist flow.
    answer = final.answer.lower()
    assert any(
        phrase in answer
        for phrase in ("escalat", "nurse", "connecting you", "right away", "immediate")
    )
    # An emergency must never engage a specialist flow.
    assert state.active_intent is None
