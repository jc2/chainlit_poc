"""Chainlit front-end: the heart of the POC.

It wires Pydantic AI's streaming graph to Chainlit's UI so the user can SEE what
the model does: reasoning live, tool calls, token usage, cost, and provider
internals. Per-turn flow:

    agent.iter(prompt)              # walk the agent graph
      ├─ ModelRequestNode.stream()  # -> reasoning step + final text streaming
      ├─ CallToolsNode.stream()     # -> tool steps (input/output)
      └─ End                        # -> UsageCard widget + sidebar stats + debug

Chainlit concepts used: data layer (persistence), auth (resumable sessions),
Steps (chain-of-thought), Message.stream_token (typing), CustomElement (widgets),
ElementSidebar (side panel), ChatSettings (live controls), ChatProfiles (model
picker) and Starters.
"""

import json
import time
from typing import Any, Optional

import chainlit as cl
from chainlit.config import FILES_DIRECTORY
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.input_widget import Select, Slider, Switch
from pydantic_ai import Agent
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    UserPromptPart,
)

from src.agent import AVAILABLE_MODELS, DEFAULT_MODEL, agent, build_model_settings, get_model
from src.cost import estimate_cost, get_litellm_meta, reset_turn
from src.database import DATABASE_URL, init_db

ASSISTANT = "Reasoning Lab"


# ---------------------------------------------------------------------------
# Bug fix: ensure Chainlit's local file dir exists.
# Chainlit persists each CustomElement's content via session.persist_file(),
# which does `(.files/<session_id>).mkdir(exist_ok=True)` WITHOUT parents=True.
# If `.files/` itself is missing at runtime, that raises FileNotFoundError and
# our token/cost widgets never render. We defensively (re)create it per callback.
# ---------------------------------------------------------------------------
def _ensure_files_dir() -> None:
    try:
        FILES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    except Exception:  # never let this break a turn
        pass


# ===========================================================================
# [Chainlit Concept: Data Layer] persists threads/steps so sessions resume.
# ===========================================================================
@cl.data_layer
def get_data_layer() -> Any:
    return SQLAlchemyDataLayer(conninfo=DATABASE_URL)


# ===========================================================================
# [Chainlit Concept: Auth] required for per-user resumable history.
# Demo only: any username is accepted and the password is ignored on purpose.
# ===========================================================================
@cl.password_auth_callback
async def auth_callback(username: str, password: str) -> Optional[cl.User]:
    return cl.User(identifier=username or "demo", metadata={"role": "user"})


# ===========================================================================
# [Chainlit Concept: Chat Profiles] the model picker shown above the chat.
# Each profile is one model id served by the LiteLLM proxy.
# ===========================================================================
@cl.set_chat_profiles
async def chat_profiles() -> list[cl.ChatProfile]:
    return [
        cl.ChatProfile(
            name=m["name"],
            display_name=m["label"],
            markdown_description=m["description"],
            default=(m["name"] == DEFAULT_MODEL),
        )
        for m in AVAILABLE_MODELS
    ]


# ===========================================================================
# [Chainlit Concept: Starters] clickable prompts, each showing off a capability.
# ===========================================================================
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
# Session bootstrap, settings panel and stats helpers
# ===========================================================================
def _default_settings() -> dict[str, Any]:
    return {"reasoning_effort": "low", "temperature": 0.7, "debug": False}


def _new_stats(model_name: str) -> dict[str, Any]:
    return {
        "model": model_name,
        "total_tokens": 0,
        "total_reasoning_tokens": 0,
        "total_cost": 0.0,
        "n_messages": 0,
        "n_tool_calls": 0,
    }


def _selected_model() -> str:
    """The model id chosen in the profile picker (falls back to default)."""
    return cl.user_session.get("chat_profile") or DEFAULT_MODEL


async def _render_settings_panel(current: dict[str, Any]) -> None:
    """[Chainlit Concept: ChatSettings] a side form with live controls."""
    await cl.ChatSettings(
        [
            Select(
                id="reasoning_effort",
                label="🧠 Reasoning effort",
                values=["low", "medium", "high"],
                initial_index=["low", "medium", "high"].index(current["reasoning_effort"]),
            ),
            Slider(
                id="temperature",
                label="🌡️ Temperature",
                initial=current["temperature"],
                min=0.0,
                max=1.0,
                step=0.1,
            ),
            Switch(id="debug", label="🐞 Debug mode (show internals)", initial=current["debug"]),
        ]
    ).send()


async def _ensure_sidebar() -> None:
    """[Chainlit Concept: ElementSidebar] mount the cumulative-stats panel once.

    set_elements() opens the panel, so we do it a single time per chat; later
    updates go through _update_sidebar() which mutates the existing element, so
    the panel doesn't pop back open on every turn.
    """
    _ensure_files_dir()
    element = cl.CustomElement(name="SessionStats", props=dict(cl.user_session.get("stats")))
    cl.user_session.set("stats_element", element)
    await cl.ElementSidebar.set_title("📊 Session metrics")
    await cl.ElementSidebar.set_elements([element], key="session-stats")


async def _update_sidebar() -> None:
    """Refresh the stats element in place (does NOT force the panel open)."""
    element = cl.user_session.get("stats_element")
    if element is None:
        await _ensure_sidebar()
        return
    element.props = dict(cl.user_session.get("stats"))
    await element.update()


@cl.on_chat_start
async def on_chat_start() -> None:
    _ensure_files_dir()
    await init_db()  # idempotent: ensures tables exist

    # Per-session state: history (re-sent every turn — the only "memory" by
    # design), UI settings, and cumulative metrics for the selected model.
    cl.user_session.set("message_history", [])
    cl.user_session.set("settings", _default_settings())
    cl.user_session.set("stats", _new_stats(_selected_model()))

    await _render_settings_panel(_default_settings())
    await _ensure_sidebar()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, Any]) -> None:
    """Persist the panel values; they take effect on the next message."""
    merged = {**_default_settings(), **cl.user_session.get("settings", {}), **settings}
    merged["temperature"] = float(merged["temperature"])  # may arrive as str
    cl.user_session.set("settings", merged)


# ===========================================================================
# [Chainlit Concept: on_chat_resume] rebuild a textual history when the user
# reopens a past conversation, so context survives reloads. (Approximate:
# reconstructs user/assistant text turns, not tool/thinking parts.)
# ===========================================================================
@cl.on_chat_resume
async def on_chat_resume(thread: dict[str, Any]) -> None:
    _ensure_files_dir()
    cl.user_session.set("settings", _default_settings())
    cl.user_session.set("stats", _new_stats(_selected_model()))

    history: list[Any] = []
    for step in thread.get("steps", []):
        stype, content = step.get("type"), step.get("output") or ""
        if stype == "user_message" and content:
            history.append(ModelRequest(parts=[UserPromptPart(content=content)]))
        elif stype == "assistant_message" and content:
            history.append(ModelResponse(parts=[TextPart(content=content)]))
    cl.user_session.set("message_history", history)

    await _render_settings_panel(cl.user_session.get("settings"))
    await _ensure_sidebar()


# ===========================================================================
# The main turn handler
# ===========================================================================
def _tool_args_to_str(args: Any) -> str:
    """Render tool-call arguments nicely for a step's input box."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return args
    try:
        return json.dumps(args, ensure_ascii=False, indent=2)
    except Exception:
        return str(args)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    _ensure_files_dir()
    reset_turn()  # fresh provider-metadata bucket for this turn

    settings = cl.user_session.get("settings", _default_settings())
    history = cl.user_session.get("message_history", [])
    model_name = _selected_model()
    model_settings = build_model_settings(settings["reasoning_effort"], settings["temperature"])

    # The assistant's final answer. Sent lazily (on first text token) so the
    # reasoning/tool steps render above it in chronological order.
    answer = cl.Message(content="", author=ASSISTANT)
    answer_started = False
    turn_tool_calls = 0
    tool_steps: dict[str, cl.Step] = {}

    start = time.time()
    try:
        async with agent.iter(
            message.content,
            message_history=history,
            model=get_model(model_name),
            model_settings=model_settings,
        ) as run:
            async for node in run:
                # ---- The model is thinking / writing ------------------------
                if Agent.is_model_request_node(node):
                    thinking_step: Optional[cl.Step] = None
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:
                            if isinstance(event, PartStartEvent):
                                part = event.part
                                if isinstance(part, ThinkingPart):
                                    thinking_step = cl.Step(type="llm", name="🧠 Reasoning")
                                    await thinking_step.send()
                                    if part.content:
                                        await thinking_step.stream_token(part.content)
                                elif isinstance(part, TextPart) and part.content:
                                    if not answer_started:
                                        await answer.send()
                                        answer_started = True
                                    await answer.stream_token(part.content)
                            elif isinstance(event, PartDeltaEvent):
                                delta = event.delta
                                # Reasoning tokens -> collapsible thinking step.
                                if isinstance(delta, ThinkingPartDelta) and delta.content_delta:
                                    if thinking_step is None:
                                        thinking_step = cl.Step(type="llm", name="🧠 Reasoning")
                                        await thinking_step.send()
                                    await thinking_step.stream_token(delta.content_delta)
                                # Answer tokens -> the visible message ("typing").
                                elif isinstance(delta, TextPartDelta) and delta.content_delta:
                                    if not answer_started:
                                        await answer.send()
                                        answer_started = True
                                    await answer.stream_token(delta.content_delta)
                    if thinking_step is not None:
                        await thinking_step.update()

                # ---- Tools are being executed -------------------------------
                elif Agent.is_call_tools_node(node):
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:
                            if isinstance(event, FunctionToolCallEvent):
                                part = event.part
                                tool_step = cl.Step(type="tool", name=f"🔧 {part.tool_name}")
                                tool_step.input = _tool_args_to_str(part.args)
                                await tool_step.send()
                                tool_steps[part.tool_call_id] = tool_step
                                turn_tool_calls += 1
                            elif isinstance(event, FunctionToolResultEvent):
                                tcid = getattr(event, "tool_call_id", None) or getattr(
                                    event.result, "tool_call_id", None
                                )
                                tool_step = tool_steps.get(tcid)
                                if tool_step is not None:
                                    result_content = getattr(event.result, "content", event.result)
                                    tool_step.output = str(result_content)
                                    await tool_step.update()
    except Exception as exc:  # surface errors in the chat rather than crashing
        await cl.Message(content=f"⚠️ An error occurred: `{exc}`", author=ASSISTANT).send()
        return

    elapsed = time.time() - start
    result = run.result
    usage = run.usage  # property in pydantic-ai 1.x

    # Persist the full message history (re-sent next turn -> conversational memory).
    cl.user_session.set("message_history", result.all_messages())

    # If the model produced no streamed text (rare), fall back to result.output.
    if not answer_started:
        answer.content = result.output or "(no answer)"
        await answer.send()

    # ---- Cost + token breakdown --------------------------------------------
    details = usage.details or {}
    reasoning_tokens = int(details.get("reasoning_tokens", 0))
    text_tokens = int(details.get("text_tokens", max(usage.output_tokens - reasoning_tokens, 0)))
    cost = estimate_cost(model_name, usage.input_tokens, usage.output_tokens)

    # [Chainlit Concept: CustomElement] a React widget attached to the answer.
    usage_card = cl.CustomElement(
        name="UsageCard",
        props={
            "model": model_name,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "text_tokens": text_tokens,
            "total_tokens": usage.input_tokens + usage.output_tokens,
            "cost_total": cost["total_usd"],
            "cost_input": cost["input_usd"],
            "cost_output": cost["output_usd"],
            "price_input_1m": cost["price_input_1m"],
            "price_output_1m": cost["price_output_1m"],
            "latency_s": round(elapsed, 2),
            "requests": getattr(usage, "requests", 1),
            "tool_calls": turn_tool_calls,
        },
    )
    answer.elements = [usage_card]
    await answer.update()

    # ---- Update cumulative session stats + sidebar -------------------------
    stats = cl.user_session.get("stats")
    stats["model"] = model_name
    stats["total_tokens"] += usage.input_tokens + usage.output_tokens
    stats["total_reasoning_tokens"] += reasoning_tokens
    stats["total_cost"] += cost["total_usd"]
    stats["n_messages"] += 1
    stats["n_tool_calls"] += turn_tool_calls
    cl.user_session.set("stats", stats)
    await _update_sidebar()

    # ---- Debug step (only when the toggle is ON) ---------------------------
    if settings.get("debug"):
        debug_payload = {
            "model": model_name,
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "details": details,
                "requests": getattr(usage, "requests", None),
                "tool_calls": turn_tool_calls,
            },
            "cost_usd": cost,
            "latency_s": round(elapsed, 3),
            "litellm_headers_per_request": get_litellm_meta(),
            "message_history_len": len(result.all_messages()),
        }
        async with cl.Step(type="run", name="🐞 Debug · internals") as dbg:
            dbg.output = "```json\n" + json.dumps(debug_payload, ensure_ascii=False, indent=2) + "\n```"
