"""Chainlit entrypoint: a thin UI over the orchestration.

Run with:  `chainlit run src/ui/app.py -w`

This is a customer-service channel for a health clinic:
- No login. It is the AGENT's job to get the patient to identify themselves
  (the front-desk Identification step); there is no auth and no session
  persistence.
- No model picker, no settings panel. The model and temperature are fixed via
  `.env` (`LLM_MODEL`, `LLM_TEMPERATURE`).
- One turn = one user message in, one assistant message out (plus milestone
  cards). All debugging/observability lives in Logfire, not in the UI.
"""

from __future__ import annotations

import pathlib
import sys

# parents[2] == repo root (this file is src/ui/app.py); needed for `import src.*`.
_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import chainlit as cl  # noqa: E402
from chainlit.config import FILES_DIRECTORY  # noqa: E402

from src.observability import setup_observability  # noqa: E402
from src.orchestration import SessionState, TurnContext, run_turn  # noqa: E402

setup_observability()

# Milestone kind -> the React CustomElement (public/elements/<Name>.jsx) shown inline.
_MILESTONE_ELEMENTS = {
    "patient": "PatientCard",
    "appointment": "AppointmentCardV2",
    "refill": "RefillCardV2",
    "cost": "CostCard",
    "escalation": "EscalationCard",
}

# How many recent transcript lines the agents get as cross-turn memory.
_TRANSCRIPT_LIMIT = 20

# Health-center greeting. Shown before the patient writes anything (so before we
# know their language); kept short and bilingual. From the first message on, the
# agent mirrors the patient's language.
GREETING = (
    "Hola, soy el asistente virtual de la clinica. Puedo ayudarte a **agendar "
    "citas**, **renovar medicamentos**, resolver **dudas de cobertura o costos** "
    "y gestionar **consultas para el mismo dia**. Para verificar tu identidad, "
    "por favor comparteme tu **nombre completo**, **telefono** y **numero de "
    "identificacion**.\n\n"
    "Hi, I'm the clinic's virtual assistant. I can help you **book appointments**, "
    "**refill medications**, answer **coverage or cost questions** and handle "
    "**same-day visits**. To verify your identity, please share your **full name**, "
    "**phone number** and **identification number**."
)


def ensure_files_dir() -> None:
    """Chainlit persists CustomElement content under `.files/<session>/` using
    mkdir(exist_ok=True) WITHOUT parents=True; if `.files/` is missing at runtime
    that raises and widgets vanish. Recreate it defensively."""
    try:
        FILES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


@cl.on_chat_start
async def on_chat_start() -> None:
    ensure_files_dir()
    # Per-conversation agentic state: patient identity, Sticky-Routing lock and
    # the three isolated LLM histories. Mutated in place by run_turn.
    cl.user_session.set("state", SessionState())
    # Rolling plain-text conversation ("role: text" lines), injected into every
    # agent's prompt as cross-agent memory. No DB persistence.
    cl.user_session.set("transcript", [])
    await cl.Message(content=GREETING).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    ensure_files_dir()
    state: SessionState = cl.user_session.get("state") or SessionState()
    transcript: list[str] = cl.user_session.get("transcript") or []

    ctx = TurnContext.for_turn("\n".join(transcript[-_TRANSCRIPT_LIMIT:]))
    try:
        result = await run_turn(message.content, state, ctx)
    except Exception as exc:  # noqa: BLE001 - even the escalation fallback failed
        await cl.Message(content=f"An error occurred: `{exc}`").send()
        return

    elements = [
        cl.CustomElement(name=_MILESTONE_ELEMENTS[card.kind], props=card.props, display="inline")
        for card in result.cards
    ]
    await cl.Message(content=result.reply, elements=elements).send()

    # Grow the rolling transcript with this exchange (memory for the next turns).
    transcript += [f"user: {message.content}", f"assistant: {result.reply}"]
    cl.user_session.set("transcript", transcript)
    cl.user_session.set("state", state)
