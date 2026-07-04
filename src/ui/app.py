"""Chainlit entrypoint and lifecycle hooks (the consumer wiring).

Run with:  `chainlit run src/ui/app.py -w`

This is a customer-service channel for a health clinic:
- No login. It is the AGENT's job to get the patient to identify themselves
  (the front-desk Identification step); there is no auth and no session
  persistence.
- No model picker. The single model is fixed via `LLM_MODEL` in the environment.
- No starters/shortcuts. The patient just starts talking and the agent figures
  out what they need.

The hooks build a `RunOptions` from settings, ask the `AgentRunner` for the event
stream and hand it to the `ChainlitTurnRenderer`. They never import Pydantic AI.
"""

from __future__ import annotations

import pathlib
import sys

# parents[2] == repo root (this file is src/ui/app.py); needed for `import src.*`.
_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from typing import Any  # noqa: E402

import chainlit as cl  # noqa: E402

from src.agent import OrchestratorRunner  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.core import ConversationTurn, RunOptions  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402
from src.orchestration import OrchestrationState  # noqa: E402
from src.ui.renderer import (  # noqa: E402
    ChainlitTurnRenderer,
    accumulate_usage,
    ensure_files_dir,
    settings_panel,
    update_usage_sidebar,
)

# Console logging for the agent flow (level via LOG_LEVEL env; default INFO).
setup_logging()

# The runner is stateless. Per-conversation agentic state lives in the session:
# - OrchestrationState: patient_id, sticky-routing lock, 3 isolated LLM histories
# - transcript: cross-agent plain-text memory (not the raw Pydantic AI logs)
_runner = OrchestratorRunner()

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


def _default_settings() -> dict[str, Any]:
    s = get_settings()
    return {
        "reasoning_effort": s.reasoning_effort,
        "temperature": s.temperature,
        "debug": False,
    }


def _options() -> RunOptions:
    s = {**_default_settings(), **(cl.user_session.get("settings") or {})}
    # The model is fixed (no in-UI picker): always the one configured in LLM_MODEL.
    return RunOptions(
        model=get_settings().llm_model,
        reasoning_effort=s["reasoning_effort"],
        temperature=float(s["temperature"]),
    )


@cl.on_chat_start
async def on_chat_start() -> None:
    ensure_files_dir()
    cl.user_session.set("settings", _default_settings())
    # patient_id starts unknown: the agent's Identification step collects it.
    cl.user_session.set("orchestration", OrchestrationState())
    # Rolling plain-text conversation, used as cross-agent memory (injected into
    # every agent's prompt). Kept here in the session; no DB persistence.
    cl.user_session.set("transcript", [])
    # Cumulative token/cost totals for the whole session (shown in the sidebar).
    cl.user_session.set("usage_totals", {})
    await settings_panel(_default_settings())
    await update_usage_sidebar({})
    await cl.Message(content=GREETING).send()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, Any]) -> None:
    merged = {**_default_settings(), **(cl.user_session.get("settings") or {}), **settings}
    cl.user_session.set("settings", merged)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    ensure_files_dir()
    state: OrchestrationState = cl.user_session.get("orchestration") or OrchestrationState()
    transcript: list[ConversationTurn] = cl.user_session.get("transcript") or []
    options = _options()
    debug = bool((cl.user_session.get("settings") or {}).get("debug"))

    renderer = ChainlitTurnRenderer(debug=debug)
    # The runner mutates `state` in place (identity, Sticky-Routing lock + isolated
    # histories); the `transcript` is the cross-agent memory woven into prompts.
    await renderer.consume(_runner.run(message.content, transcript, options, state))
    cl.user_session.set("orchestration", state)

    # Grow the rolling transcript with this exchange (memory for the next turns).
    transcript.append(ConversationTurn(role="user", content=message.content))
    transcript.append(ConversationTurn(role="assistant", content=renderer.answer_text))
    cl.user_session.set("transcript", transcript)

    # Accumulate this turn's tokens/cost into the session totals and refresh the
    # sidebar.
    if renderer.metrics is not None:
        totals = accumulate_usage(cl.user_session.get("usage_totals") or {}, renderer.metrics)
        cl.user_session.set("usage_totals", totals)
        await update_usage_sidebar(totals)
