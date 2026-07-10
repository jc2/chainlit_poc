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

Everything agentic lives in src/orchestration — this file should stay boring.
docs/walkthrough.md §2.1 explains the little this layer does do (session state,
rolling transcript, the shared per-turn clock, and Logfire session grouping).
"""

from __future__ import annotations

import pathlib
import sys

# parents[2] == repo root (this file is src/ui/app.py); needed for `import src.*`.
_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import chainlit as cl  # noqa: E402
import logfire  # noqa: E402
from chainlit.config import FILES_DIRECTORY  # noqa: E402

from src.observability import setup_observability  # noqa: E402
from src.orchestration import SessionState, TurnContext, run_turn  # noqa: E402
from src.orchestration.agent_common import load_tool_catalog  # noqa: E402

setup_observability()

# Milestone kind -> the React CustomElement (public/elements/<Name>.jsx) shown inline.
_MILESTONE_ELEMENTS = {
    "patient": "PatientCard",
    "appointment": "AppointmentCardV2",
    "refill": "RefillCardV2",
    "cost": "CostCard",
    "escalation": "EscalationCard",
    "workflow": "WorkflowCard",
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


def _session_id() -> str:
    """The Chainlit chat-session id (one per browser conversation). It is
    attached to every Logfire span of the conversation, so all its turns group
    under one `session_id` attribute in the Logfire UI."""
    try:
        return str(cl.context.session.id)
    except Exception:  # noqa: BLE001 - never break a turn over telemetry
        return ""


@cl.on_chat_start
async def on_chat_start() -> None:
    ensure_files_dir()
    # Load-and-cache both MCPs' tool catalogs once per process (idempotent):
    # prompts advertise only tools that really exist, and registry drift is
    # surfaced in Logfire at startup instead of mid-conversation.
    await load_tool_catalog()
    # Per-conversation agentic state: patient identity, Sticky-Routing lock and
    # the three isolated LLM histories. Mutated in place by run_turn.
    cl.user_session.set("state", SessionState())
    # Rolling plain-text conversation ("role: text" lines), injected into every
    # agent's prompt as cross-agent memory. No DB persistence.
    cl.user_session.set("transcript", [])
    logfire.info("chat session started", session_id=_session_id())
    await cl.Message(content=GREETING).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    ensure_files_dir()
    state: SessionState = cl.user_session.get("state") or SessionState()
    transcript: list[str] = cl.user_session.get("transcript") or []
    session_id = _session_id()

    ctx = TurnContext.for_turn(
        "\n".join(transcript[-_TRANSCRIPT_LIMIT:]), session_id=session_id
    )
    try:
        # set_baggage propagates session_id as an attribute onto EVERY span
        # opened inside (agent runs, MCP tool calls, HTTP requests), so a whole
        # conversation can be grouped/filtered by session_id in Logfire —
        # not just the top-level `turn` span.
        with logfire.set_baggage(session_id=session_id):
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
