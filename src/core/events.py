"""The agent -> UI event contract.

This is THE decoupling point. A producer (any agent) emits an async stream of
these events; a consumer (any UI) renders them. Neither side imports the other.

Each event is a Pydantic model with a literal ``type`` field, so the stream is a
self-describing protocol: a Python consumer can ``match`` on the class, and a
JavaScript/React consumer can ``switch (event.type)`` over the same JSON.

Lifecycle of a typical turn:

    RunStarted
    (AgentStarted)?                                           # which sub-agent acts
    (ReasoningStarted, ReasoningDelta*, ReasoningFinished)?   # may repeat
    (ToolStarted, ToolFinished)*                              # MCP / tool calls
    (Handoff | Escalation | MilestoneCard)*                   # orchestration UI
    RunFinished(metrics)                                      # answer + cost
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field

from src.core.metrics import TurnMetrics


class RunStarted(BaseModel):
    type: Literal["run_started"] = "run_started"
    model: str


class ReasoningStarted(BaseModel):
    """A new reasoning ("thinking") block begins. The UI can open a fresh step."""

    type: Literal["reasoning_started"] = "reasoning_started"


class ReasoningDelta(BaseModel):
    type: Literal["reasoning_delta"] = "reasoning_delta"
    delta: str


class ReasoningFinished(BaseModel):
    type: Literal["reasoning_finished"] = "reasoning_finished"


class TextDelta(BaseModel):
    """Chunk of visible answer text. Unused in the clinic flow: we emit the final
    answer only in RunFinished to avoid racing the structured DTO reply."""

    type: Literal["text_delta"] = "text_delta"
    delta: str


class ToolStarted(BaseModel):
    type: Literal["tool_started"] = "tool_started"
    call_id: str
    name: str
    args: Any = None
    # The logical "server" the tool belongs to (our tools mimic MCP grouping).
    server: str = "local"


class ToolFinished(BaseModel):
    type: Literal["tool_finished"] = "tool_finished"
    call_id: str
    result: str
    is_error: bool = False


class RunFinished(BaseModel):
    """Terminal event: the full answer text and the turn's metrics."""

    type: Literal["run_finished"] = "run_finished"
    answer: str
    metrics: TurnMetrics


class RunFailed(BaseModel):
    type: Literal["run_failed"] = "run_failed"
    error: str


# --- Orchestration-visibility events (multi-agent routing) ------------------
# These make the otherwise-invisible orchestration legible in the UI: who we are
# talking to, when control is handed from one agent to another, and exactly what
# context travels across that hand-off.
class AgentStarted(BaseModel):
    """A given agent (identification / triage / a specialist) starts acting this
    turn. The UI uses it to label the reasoning/tool steps that follow."""

    type: Literal["agent_started"] = "agent_started"
    agent: str


class PatientIdentified(BaseModel):
    """Front desk established who we are talking to (replaces the login)."""

    type: Literal["patient_identified"] = "patient_identified"
    patient_id: str


class Handoff(BaseModel):
    """Control moves to a specialist: either a fresh classification (Context
    Seeding) or resuming a locked specialist (Sticky Routing). ``context`` is the
    exact text handed to the specialist."""

    type: Literal["handoff"] = "handoff"
    source: str = Field(description="The agent initiating the handoff (e.g., triage / router).")
    target: str = Field(description="The target specialist agent receiving control.")
    intent: str | None = Field(default=None, description="The detected user intent or reason for handoff.")
    mode: Literal["classified", "sticky"] = Field(
        default="classified",
        description="Routing mode: 'classified' for dynamic context seeding, 'sticky' for resuming a locked agent.",
    )
    context: str = Field(default="", description="The exact text or conversation segment passed to the specialist.")
    patient_id: str | None = Field(default=None, description="The ID of the patient being handoff'ed, if established.")


class Escalation(BaseModel):
    """Warm hand-off to a human (nurse/front desk)."""

    type: Literal["escalation"] = "escalation"
    source: str
    reason: str
    context_summary: str = ""
    patient_id: str | None = None


class MilestoneCard(BaseModel):
    """A rich, inline UI card for a key moment (patient identified, appointment
    booked, refill approved, cost estimated). ``kind`` selects the React element;
    ``props`` are its data."""

    type: Literal["milestone_card"] = "milestone_card"
    kind: Literal["patient", "appointment", "refill", "cost", "escalation"]
    props: dict[str, Any] = Field(default_factory=dict)


# Discriminated union: consumers switch on `.type`. `Annotated[..., Field(
# discriminator="type")]` also makes Pydantic able to parse raw JSON back into
# the right class (handy when the producer lives behind a network boundary).
AgentEvent = Annotated[
    Union[
        RunStarted,
        ReasoningStarted,
        ReasoningDelta,
        ReasoningFinished,
        TextDelta,
        ToolStarted,
        ToolFinished,
        RunFinished,
        RunFailed,
        AgentStarted,
        PatientIdentified,
        Handoff,
        Escalation,
        MilestoneCard,
    ],
    Field(discriminator="type"),
]
