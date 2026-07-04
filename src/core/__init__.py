"""The framework-agnostic contract between agents (producers) and UIs (consumers).

Import everything you need from here:

    from src.core import AgentEvent, RunOptions, TurnMetrics, ReasoningDelta, ...
"""

from src.core.events import (
    AgentEvent,
    AgentStarted,
    Escalation,
    Handoff,
    MilestoneCard,
    PatientIdentified,
    ReasoningDelta,
    ReasoningFinished,
    ReasoningStarted,
    RunFailed,
    RunFinished,
    RunStarted,
    TextDelta,
    ToolFinished,
    ToolStarted,
)
from src.core.metrics import CostBreakdown, TokenUsage, TurnMetrics
from src.core.session import ConversationTurn, ModelInfo, RunOptions

__all__ = [
    # events
    "AgentEvent",
    "RunStarted",
    "ReasoningStarted",
    "ReasoningDelta",
    "ReasoningFinished",
    "TextDelta",
    "ToolStarted",
    "ToolFinished",
    "RunFinished",
    "RunFailed",
    "AgentStarted",
    "PatientIdentified",
    "Handoff",
    "Escalation",
    "MilestoneCard",
    # metrics
    "TokenUsage",
    "CostBreakdown",
    "TurnMetrics",
    # session
    "ConversationTurn",
    "RunOptions",
    "ModelInfo",
]
