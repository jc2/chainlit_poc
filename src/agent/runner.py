"""The producer side of the contract.

An ``AgentRunner`` turns a user message into an async stream of ``AgentEvent``.
Implement one subclass per agent framework (Pydantic AI today, LangChain or a
raw HTTP agent tomorrow). The runner knows its agent library; it must NOT import
anything UI-related - its only output is the event stream defined in ``src.core``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

from src.core import AgentEvent, ConversationTurn, ModelInfo, RunOptions


class AgentRunner(ABC):
    @property
    @abstractmethod
    def models(self) -> list[ModelInfo]:
        """Models this runner can serve (the UI builds its picker from this)."""

    @abstractmethod
    def run(
        self,
        user_message: str,
        history: list[ConversationTurn],
        options: RunOptions,
        state: Any = None,
    ) -> AsyncIterator[AgentEvent]:
        """Stream the events for one turn.

        Implementations are async generators: ``async def run(...)`` that
        ``yield`` events. The contract is the only thing the UI sees.

        ``state`` is an optional mutable, runner-specific memory object the UI
        persists across turns (e.g. the orchestrator's Sticky-Routing lock and
        isolated histories). Runners that only need the plain ``history`` ignore
        it.
        """
