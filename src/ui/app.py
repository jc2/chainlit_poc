"""Chainlit entrypoint — thin wiring between a producer and a consumer.

This file deliberately knows very little: it does NOT import Pydantic AI or touch
the agent graph, and it does NOT build Chainlit Steps/widgets by hand. It only:

  * picks a producer  -> RUNNER: AgentRunner   (src/agent)
  * picks a consumer  -> ChainlitTurnRenderer  (src/ui/renderer)
  * keeps per-session state (history, settings, stats) and pipes one into the
    other: ``renderer.consume(RUNNER.run(message, history, options))``.

Swap RUNNER for another AgentRunner to change agent frameworks; swap the renderer
(or this whole file) to change UIs. The contract in src/core is the only glue.
"""

from typing import Any, Optional

import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

from src.agent import PydanticAIRunner
from src.core import ConversationTurn, RunOptions
from src.ui.database import DATABASE_URL, init_db
from src.ui.renderer import (
    ChainlitTurnRenderer,
    build_chat_profiles,
    ensure_files_dir,
    session_stats_element,
    settings_panel,
)

# The single producer. This is the ONLY agent-framework reference in the UI layer.
RUNNER = PydanticAIRunner()


# ===========================================================================
# Data layer + auth (persistence and resumable, per-user sessions)
# ===========================================================================
@cl.data_layer
def get_data_layer() -> Any:
    return SQLAlchemyDataLayer(conninfo=DATABASE_URL)


@cl.password_auth_callback
async def auth_callback(username: str, password: str) -> Optional[cl.User]:
    return cl.User(identifier=username or "demo", metadata={"role": "user"})


# Model picker is built from whatever models the runner advertises.
@cl.set_chat_profiles
async def chat_profiles() -> list[cl.ChatProfile]:
    return build_chat_profiles(RUNNER.models)


@cl.set_starters
async def set_starters() -> list[cl.Starter]:
    return [
        cl.Starter(
            label="🧮 Riddle (reasoning)",
            message="A bat and a ball cost $1.10 in total. The bat costs $1.00 more "
            "than the ball. How much does the ball cost? Reason carefully.",
        ),
        cl.Starter(
            label="🔧 Time + dice (tools)",
            message="What time is it in Madrid right now? And roll me a 20-sided die.",
        ),
        cl.Starter(
            label="🌦️ Weather table",
            message="Give me the weather for Bogotá and Tokyo and compare them in a Markdown table.",
        ),
        cl.Starter(
            label="📊 Rich formatting",
            message="Show me an answer with a heading, a list, a table, a Python code block and a block quote.",
        ),
    ]


# ===========================================================================
# Per-session state helpers
# ===========================================================================
def _default_settings() -> dict[str, Any]:
    return {"reasoning_effort": "low", "temperature": 0.7, "debug": False}


def _default_model() -> str:
    for m in RUNNER.models:
        if m.is_default:
            return m.id
    return RUNNER.models[0].id


def _selected_model() -> str:
    return cl.user_session.get("chat_profile") or _default_model()


def _new_stats(model: str) -> dict[str, Any]:
    return {
        "model": model,
        "total_tokens": 0,
        "total_reasoning_tokens": 0,
        "total_cost": 0.0,
        "n_messages": 0,
        "n_tool_calls": 0,
    }


def _get_stats() -> dict[str, Any]:
    """Get the session stats, initializing them if missing.

    Defensive: with `chainlit run -w`, a code change reloads the server and
    wipes user_session without re-firing on_chat_start, so callbacks must not
    assume the session was bootstrapped."""
    stats = cl.user_session.get("stats")
    if stats is None:
        stats = _new_stats(_selected_model())
        cl.user_session.set("stats", stats)
    return stats


async def _show_sidebar() -> None:
    """Render the cumulative-stats panel and (re)open it.

    Chainlit's ElementSidebar has no header toggle, so once the user closes it
    only the server can reopen it. We therefore re-open it every turn (with a
    per-turn `key` so the content actually refreshes) — this keeps the panel
    reachable instead of disappearing for the rest of the chat."""
    ensure_files_dir()
    stats = _get_stats()
    element = session_stats_element(stats)
    await cl.ElementSidebar.set_title("📊 Session metrics (running totals)")
    await cl.ElementSidebar.set_elements([element], key=f"stats-{stats['n_messages']}")


# ===========================================================================
# Lifecycle
# ===========================================================================
@cl.on_chat_start
async def on_chat_start() -> None:
    ensure_files_dir()
    await init_db()
    cl.user_session.set("history", [])  # list[ConversationTurn]
    cl.user_session.set("settings", _default_settings())
    cl.user_session.set("stats", _new_stats(_selected_model()))
    await settings_panel(_default_settings())
    await _show_sidebar()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, Any]) -> None:
    merged = {**_default_settings(), **cl.user_session.get("settings", {}), **settings}
    merged["temperature"] = float(merged["temperature"])
    cl.user_session.set("settings", merged)


@cl.on_chat_resume
async def on_chat_resume(thread: dict[str, Any]) -> None:
    ensure_files_dir()
    cl.user_session.set("settings", _default_settings())
    cl.user_session.set("stats", _new_stats(_selected_model()))

    # Rebuild the agnostic history from persisted user/assistant messages.
    history: list[ConversationTurn] = []
    for step in thread.get("steps", []):
        stype, content = step.get("type"), step.get("output") or ""
        if stype == "user_message" and content:
            history.append(ConversationTurn(role="user", content=content))
        elif stype == "assistant_message" and content:
            history.append(ConversationTurn(role="assistant", content=content))
    cl.user_session.set("history", history)

    await settings_panel(cl.user_session.get("settings"))
    await _show_sidebar()


# ===========================================================================
# One turn: pipe the producer's event stream into the consumer
# ===========================================================================
@cl.on_message
async def on_message(message: cl.Message) -> None:
    ensure_files_dir()
    settings = cl.user_session.get("settings", _default_settings())
    history: list[ConversationTurn] = cl.user_session.get("history", [])

    options = RunOptions(
        model=_selected_model(),
        reasoning_effort=settings["reasoning_effort"],
        temperature=settings["temperature"],
    )

    # The whole turn: producer -> contract -> consumer.
    renderer = ChainlitTurnRenderer(debug=settings.get("debug", False))
    metrics = await renderer.consume(RUNNER.run(message.content, history, options))

    # Append this turn to the agnostic history (the only "memory").
    history = history + [
        ConversationTurn(role="user", content=message.content),
        ConversationTurn(role="assistant", content=renderer.answer_text),
    ]
    cl.user_session.set("history", history)

    # Update cumulative session stats from the turn's metrics.
    if metrics is not None:
        stats = _get_stats()
        stats["model"] = metrics.model
        stats["total_tokens"] += metrics.usage.total_tokens
        stats["total_reasoning_tokens"] += metrics.usage.reasoning_tokens
        stats["total_cost"] += metrics.cost.total_usd
        stats["n_messages"] += 1
        stats["n_tool_calls"] += metrics.tool_calls
        cl.user_session.set("stats", stats)
        await _show_sidebar()
