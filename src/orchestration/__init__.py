"""Agentic orchestration core (producer side).

A faithful port of the jc2/health-tech orchestration: a deterministic Python
orchestrator (`run_turn`) that does Sticky Routing between a Triage agent and a
set of Specialist agents, all speaking strict Pydantic DTOs (the A2A contract).

This package is provider-aware (it uses Pydantic AI) but UI-agnostic: it never
imports Chainlit. The bridge to the `src.core` event contract lives in the
`OrchestratorRunner` adapter (`src/agent/orchestrator_runner.py`).
"""

from src.orchestration.contracts import TriageIntent
from src.orchestration.orchestrator import (
    OrchestrationState,
    TurnInput,
    TurnOutput,
    run_turn,
)

__all__ = [
    "TriageIntent",
    "OrchestrationState",
    "TurnInput",
    "TurnOutput",
    "run_turn",
]
