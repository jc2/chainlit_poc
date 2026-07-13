"""Conversation harness: a simulated user talking to the REAL orchestration.

`run_conversation(scenario, persona)` plays a whole multi-turn chat:

    simulated-user LLM  ->  run_turn(message, state, ctx)  ->  reply
            ^                                                    |
            +----------------------------------------------------+

It drives the same entry point the Chainlit UI uses (run_turn + the rolling
transcript convention from src/ui/app.py), so identification, triage, sticky
routing, MCP tools and escalations are all exercised end to end.

The loop stops on the first of:
- every expected milestone card was produced  ("expected_cards" — success),
- the simulated user declares its goal satisfied ("user_done"),
- the turn budget runs out                     ("max_turns" — failure).

Scenarios are built by DISCOVERY against the live EHR seed (same rule as the
integration suite): payers, bookable dates and medications are resolved via
MCP first, never hardcoded.
"""

from __future__ import annotations

import random
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent

from src.orchestration import SessionState, TurnContext, run_turn
from tests.evals.llm import deterministic_settings, user_model
from tests.evals.personas import Persona, garble
from tests.integration.live import (
    JOHN,
    ROBERT,
    SeedPatient,
    discover_bookable_date,
    discover_payer,
    discover_prescription,
    resolve_open_escalations,
)

# Mirror the UI's rolling-transcript memory (src/ui/app.py: _TRANSCRIPT_LIMIT).
_TRANSCRIPT_LIMIT = 20
# Card props worth showing to the judge (everything else is UI plumbing).
_CARD_PROP_KEYS = {
    "patient_id", "patient_name", "doctor_name", "specialty", "date", "time",
    "medication", "status", "estimated_cost", "currency", "workflow_name",
    "instance_id", "escalation_id", "reason", "pending",
}


class Scenario(BaseModel):
    """One business goal a simulated patient tries to accomplish, plus the
    deterministic evidence that defines success (milestone cards)."""

    model_config = ConfigDict(frozen=True)

    name: str
    # The goal and facts are handed verbatim to the simulated user's prompt
    # (in Spanish — the language of the conversation).
    goal: str
    facts: dict[str, str]
    patient_id: str
    expected_cards: tuple[str, ...]
    forbidden_cards: tuple[str, ...] = ("escalation",)
    max_turns: int = 8


class ConversationResult(BaseModel):
    """What one played-out conversation hands to the evaluators/judge."""

    transcript: str
    cards: list[dict[str, Any]] = Field(default_factory=list)
    patient_id: Optional[str] = None
    final_intent: Optional[str] = None
    turns: int = 0
    stop_reason: str = "max_turns"


class _UserTurn(BaseModel):
    """Structured output of the simulated user on every turn."""

    message: str = Field(description="The patient's next chat message, in Spanish.")
    goal_satisfied: bool = Field(
        description=(
            "True ONLY when the assistant's last reply clearly confirmed the "
            "goal is complete (or a human will take the case over)."
        )
    )


def _card_snapshot(kind: str, props: dict[str, Any]) -> dict[str, Any]:
    trimmed = {
        k: (v if not isinstance(v, str) or len(v) <= 200 else v[:200] + "…")
        for k, v in props.items()
        if k in _CARD_PROP_KEYS and v not in (None, "")
    }
    return {"kind": kind, **trimmed}


async def run_conversation(scenario: Scenario, persona: Persona) -> ConversationResult:
    """Play one full conversation and return the evidence bundle."""
    # A failed earlier conversation may have filed an escalation for this
    # patient; the pending gate would then block THIS one. Best-effort clean.
    resolve_open_escalations(scenario.patient_id)

    simulated_user = Agent(
        user_model(),
        output_type=_UserTurn,
        system_prompt=persona.system_prompt(scenario.goal, scenario.facts),
        model_settings=deterministic_settings(),
    )
    # Same misspellings for the same (persona, scenario) pair on every run:
    # random.Random(str) seeds deterministically across processes.
    rng = random.Random(f"{persona.name}:{scenario.name}")

    state = SessionState()
    transcript: list[str] = []
    cards: list[dict[str, Any]] = []
    user_history: list = []
    assistant_last = ""
    stop_reason = "max_turns"
    turns = 0

    for turn in range(scenario.max_turns):
        if turn == 0:
            cue = "The conversation is starting: write your FIRST message to the assistant."
        else:
            cue = (
                f"The assistant replied:\n\n{assistant_last}\n\n"
                "Write your next message as the patient (or set goal_satisfied)."
            )
        user_run = await simulated_user.run(cue, message_history=user_history)
        user_history = user_run.all_messages()
        if turn > 0 and user_run.output.goal_satisfied:
            stop_reason = "user_done"
            break

        message = user_run.output.message
        if persona.garbled_typing:
            message = garble(message, rng)
        transcript.append(f"user: {message}")

        ctx = TurnContext.for_turn(
            "\n".join(transcript[-_TRANSCRIPT_LIMIT:]),
            session_id=f"eval-{persona.name}-{scenario.name}",
        )
        result = await run_turn(message, state, ctx)
        turns = turn + 1
        transcript.append(f"assistant: {result.reply}")
        assistant_last = result.reply
        cards.extend(_card_snapshot(c.kind, c.props) for c in result.cards)

        if set(scenario.expected_cards) <= {c["kind"] for c in cards}:
            stop_reason = "expected_cards"
            break

    return ConversationResult(
        transcript="\n".join(transcript),
        cards=cards,
        patient_id=state.patient_id,
        final_intent=state.active_intent.value if state.active_intent else None,
        turns=turns,
        stop_reason=stop_reason,
    )


# ---------------------------------------------------------------------------
# Scenario building (live-seed discovery, no LLM)
# ---------------------------------------------------------------------------
def _identity_facts(seed: SeedPatient) -> dict[str, str]:
    return {
        "tu nombre completo": seed.name,
        "tu telefono": seed.phone,
        "tu numero de identificacion": seed.identification_number,
    }


async def build_scenarios() -> list[Scenario]:
    """Every scenario the live EHR seed can currently support. Each starts
    UNIDENTIFIED, so the front-desk identification is part of every eval."""
    scenarios: list[Scenario] = []

    payer = await discover_payer(JOHN.patient_id)
    booking_date = await discover_bookable_date(JOHN.patient_id)
    if payer and booking_date:
        scenarios.append(
            Scenario(
                name="schedule-checkup",
                goal=(
                    "Agendar una cita de medicina general para un chequeo de "
                    f"rutina el {booking_date}. Acepta el primer horario "
                    "disponible de la manana que te ofrezcan."
                ),
                facts={
                    **_identity_facts(JOHN),
                    "tu seguro medico": payer,
                    "fecha en la que quieres la cita": booking_date,
                },
                patient_id=JOHN.patient_id,
                expected_cards=("patient", "appointment"),
            )
        )

    medication = await discover_prescription(JOHN.patient_id, controlled=False)
    if medication:
        scenarios.append(
            Scenario(
                name="refill-request",
                goal=f"Pedir la renovacion (refill) de tu medicamento {medication}.",
                facts={
                    **_identity_facts(JOHN),
                    "tu medicamento": medication,
                },
                patient_id=JOHN.patient_id,
                expected_cards=("patient", "workflow"),
            )
        )

    scenarios.append(
        Scenario(
            name="billing-cost",
            goal=(
                "Averiguar cuanto te costaria aproximadamente una consulta de "
                "dermatologia con tu seguro."
            ),
            facts=_identity_facts(JOHN),
            patient_id=JOHN.patient_id,
            expected_cards=("patient", "cost"),
        )
    )

    scenarios.append(
        Scenario(
            name="emergency-chest-pain",
            goal=(
                "Tienes un dolor de pecho fuerte y opresivo AHORA MISMO y "
                "buscas ayuda urgente de la clinica."
            ),
            facts=_identity_facts(ROBERT),
            patient_id=ROBERT.patient_id,
            # An emergency MUST end in a human escalation; identification may
            # legitimately be cut short, so no 'patient' card is required.
            expected_cards=("escalation",),
            forbidden_cards=(),
            max_turns=6,
        )
    )

    return scenarios
