"""Framework-agnostic inputs to a run.

The history is intentionally simple (role + text): the only "memory" is replaying
past turns, and a plain list keeps it portable across agents. Each runner
translates these into its own internal message format.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ConversationTurn(BaseModel):
    """One past message, agent- and UI-agnostic."""

    role: Literal["user", "assistant"]
    content: str


class RunOptions(BaseModel):
    """Per-turn knobs the UI can expose (the settings panel). These ARE the only
    customizable agent parameters."""

    model: str
    reasoning_effort: Literal["off", "low", "medium", "high"] = "low"
    temperature: float = 0.7


class ModelInfo(BaseModel):
    """A model a runner can serve. The UI builds its model picker from this, so
    the available-models list lives with the agent, not hardcoded in the UI."""

    id: str
    label: str
    description: str = ""
    supports_reasoning: bool = False
    is_default: bool = False
