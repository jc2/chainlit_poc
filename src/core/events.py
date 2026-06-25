"""The agent → UI event contract.

This is THE decoupling point. A producer (any agent) emits an async stream of
these events; a consumer (any UI) renders them. Neither side imports the other.

Each event is a Pydantic model with a literal ``type`` field, so the stream is a
self-describing protocol: a Python consumer can ``match`` on the class, and a
JavaScript/React consumer can ``switch (event.type)`` over the same JSON.

Lifecycle of a typical turn:

    RunStarted
    (ReasoningStarted, ReasoningDelta*, ReasoningFinished)?   # may repeat
    (ToolStarted, ToolFinished)*                              # zero or more
    TextDelta*                                                # the answer
    RunFinished(metrics)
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
    """A chunk of the visible answer (drives the "typing" effect)."""

    type: Literal["text_delta"] = "text_delta"
    delta: str


class ToolStarted(BaseModel):
    type: Literal["tool_started"] = "tool_started"
    call_id: str
    name: str
    args: Any = None
    # How the tool is exposed; lets the UI badge MCP tools differently.
    transport: Literal["native", "mcp"] = "native"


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
    ],
    Field(discriminator="type"),
]
