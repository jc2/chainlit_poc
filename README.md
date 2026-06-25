# 🧠 Reasoning Lab — Chainlit POC

A POC that **pushes Chainlit's capabilities** as a chat front-end for a
[Pydantic AI](https://ai.pydantic.dev) agent. The goal is to **make visible**
what a chatbot normally hides: the model's reasoning, the tools it uses, the
tokens, the cost in money, and the internals of every call.

> Default model: `vertex/gemini-3.1-pro-preview` through a **LiteLLM proxy**
> (OpenAI-compatible). Text + voice input. No fancy memory: every turn re-sends
> the whole history to the agent.

## Capabilities → how they're implemented

| What you see in the UI | How |
|---|---|
| 🧠 **Live reasoning** (collapsible, streaming) | `agent.iter()` → `ThinkingPartDelta` → `cl.Step(type="llm")` + `cot="full"` |
| ✍️ **"Typing" / streamed text** | `TextPartDelta` → `cl.Message.stream_token()` |
| 🔧 **Tools used** (input + output) | `FunctionToolCall/ResultEvent` → `cl.Step(type="tool")` |
| 📊 **Tokens & USD cost** (donut widget) | `run.usage` + `src/agent/pricing.py` → `cl.CustomElement` (`UsageCard.jsx`) |
| 📈 **Session metrics** (side panel) | `cl.ElementSidebar` + `SessionStats.jsx` |
| 🐞 **Debug** (internals JSON) | `cl.Step(type="run")` with `usage`, costs and `x-litellm-*` headers |
| 💾 **Persistent / resumable sessions** | `SQLAlchemyDataLayer` (Postgres) + auth + `@cl.on_chat_resume` |
| 🤖 **Model picker** | `@cl.set_chat_profiles` → per-turn `agent.iter(model=...)` override |
| 🎙️ **Voice input** | browser Web Speech API (`public/voice.js`) → composer |
| ⚙️ **Live controls** | `cl.ChatSettings` (reasoning effort, temperature, debug) |

## Architecture — decoupled producer / contract / consumer

The agent and the UI never touch each other. A **producer** turns a message into
an async stream of events; a **consumer** renders that stream. The only shared
thing is the contract in `src/core`. Swap either side independently.

```
                       ┌──────────────────────────────────────────┐
   user message ─────► │  PRODUCER  (src/agent)                     │
                       │  AgentRunner.run() -> AsyncIterator[Event] │
                       │  PydanticAIRunner: agent.iter() → events   │
                       └─────────────────────┬────────────────────-┘
                                             │  AgentEvent stream
                            ┌────────────────▼─────────────────┐
                            │  CONTRACT  (src/core) — Pydantic, │
                            │  JSON-serializable, no deps:      │
                            │  RunStarted · ReasoningDelta ·    │
                            │  TextDelta · Tool{Started,Finished}│
                            │  · RunFinished(TurnMetrics)       │
                            └────────────────┬─────────────────┘
                                             │  consumed by
                       ┌─────────────────────▼────────────────────┐
   Chainlit UI ◄────── │  CONSUMER  (src/ui)                       │
                       │  ChainlitTurnRenderer.consume(stream)     │
                       │  → reasoning step · tools · UsageCard     │
                       └───────────────────────────────────────────┘

   src/ui/app.py = thin wiring: renderer.consume(RUNNER.run(msg, history, options))
```

Dependencies point one way: `agent → core ← ui`. `agent` never imports
`chainlit`; `ui` never imports `pydantic_ai`. To change the **agent framework**,
write a new `AgentRunner` (e.g. `LangChainRunner`) — the UI is untouched. To
change the **frontend** (say, React over SSE), write a new consumer of the same
JSON events — the agent is untouched.

```
Browser ──► Chainlit (src/ui/app.py) ──► PydanticAIRunner ──► Pydantic AI Agent
                  │                                               ├─ tools (src/agent/tools.py)
                  └─ Data Layer (Postgres)                        └─ cost hook (src/agent/pricing.py)
                                                          LiteLLM proxy (localhost:4000)
```

## Run it

Requirements: `uv`, Docker (for Postgres) and a reachable **LiteLLM** proxy.

```bash
uv sync                                   # 1. deps (Python 3.13)
cp .env.example .env                      # 2. set POC_API_KEY (model already set)
make db-up                                # 3. Postgres + pgweb (:8081) for persistence
PYTHONPATH=. uv run chainlit run src/ui/app.py -w --port 8001   # 4. run
# open http://localhost:8001  (login: any username/password)
```

Handy: `make list-models` (list the proxy's models) ·
`PYTHONPATH=. uv run python scripts/smoke_reasoning.py` (smoke test that verifies
reasoning + tool events arrive while streaming).

## What to ask — getting the most out of it

Try these to exercise each capability:

**Reasoning (watch the 🧠 step).** Riddles and logic puzzles make the model think:
- `A bat and a ball cost $1.10. The bat is $1.00 more than the ball. How much is the ball?`
- `I have 3 boxes; one has 2 coins, the others 1 each. If I remove a box at random, what's the expected number of coins left? Reason it out.`
- Bump **Reasoning effort** to `high` in ⚙️ and re-ask to see more thinking tokens.

**Tools (watch the 🔧 steps).** The agent has 4 fake, local tools:
- `What time is it in Tokyo and in Madrid?` → `current_time`
- `Roll three 20-sided dice and add them up` → `roll_dice` + `calculator`
- `What's the weather in Bogotá vs Oslo? Put it in a table` → `fake_weather`
- `What is (345 * 89) / 4.5?` → `calculator`

**Tokens & cost.** Ask the same question, then switch the **model** (top selector)
from *Gemini 3.1 Pro* to *Gemini 3.5 Flash* and compare the UsageCard cost/latency.

**Rich formatting.** `Show a heading, a list, a table, a Python code block and a quote.`

**Debug.** Turn on **Debug mode** in ⚙️, ask anything, and expand the 🐞 step to see
the raw `usage`, the computed cost and the proxy's `x-litellm-*` headers.

**Voice.** Click the 🎙️ mic next to the send button and dictate your message
(browser speech recognition; works best in Chrome).

**Persistence.** Reload or pick a past chat from the left history — the context is
restored.

## How to read this project

This is a **Ports & Adapters** (a.k.a. *hexagonal*) layout: a small, pure
**contract** in the middle, with an agent **adapter** that produces events on one
side and a UI **adapter** that consumes them on the other. Read it in this order:

1. **The contract first — [`src/core/`](src/core/).** This is the whole
   vocabulary the two sides share. Start with `events.py` (the `AgentEvent`
   types — reasoning, text, tools, finish) and skim `metrics.py` / `session.py`.
   Everything else only *produces* or *consumes* these objects.

2. **One producer — [`src/agent/pydantic_runner.py`](src/agent/pydantic_runner.py).**
   See how Pydantic AI's `agent.iter()` events (`ThinkingPartDelta`,
   `FunctionToolCallEvent`, …) get translated into the generic `AgentEvent`
   stream. This is the only file that knows Pydantic AI exists.

3. **One consumer — [`src/ui/renderer.py`](src/ui/renderer.py).** The `match ev:`
   block is the mirror image: each `AgentEvent` becomes a Chainlit `Step` or
   widget. This is the only file (besides `app.py`) that knows Chainlit exists.

4. **The wiring — [`src/ui/app.py`](src/ui/app.py).** ~10 meaningful lines that
   connect a producer to a consumer: `renderer.consume(RUNNER.run(...))`, plus
   the Chainlit lifecycle callbacks.

**The golden rule:** arrows point inward to `core`. `agent/` never imports
`chainlit`; `ui/` never imports `pydantic_ai` (the tests in `tests/test_runner.py`
and `tests/test_ui_helpers.py` lean on this). Break that and you've re-coupled
the two halves.

**Mental model:** `core` = the *language*, `agent` = the *mouth* (produces it),
`ui` = the *ears* (consumes it). To swap a framework on either side, you rewrite
only that side — that's the whole point of the split.

## Layout

```
src/
  core/                    # THE CONTRACT — pure Pydantic, no project deps
    events.py              #   AgentEvent union (the protocol; each has a `type`)
    metrics.py             #   TokenUsage · CostBreakdown · TurnMetrics
    session.py             #   ConversationTurn · RunOptions · ModelInfo
  agent/                   # PRODUCER — knows Pydantic AI, never Chainlit
    runner.py              #   AgentRunner ABC (the port a producer fulfills)
    pydantic_runner.py     #   PydanticAIRunner: agent.iter() → events
    pydantic_agent.py      #   the concrete agent: model, settings
    tools.py               #   the chat's callable functions (fake, local)
    pricing.py             #   token usage → USD + proxy metadata capture
  ui/                      # CONSUMER — knows Chainlit, never Pydantic AI
    app.py                 #   `chainlit run` entrypoint + wiring
    renderer.py            #   AgentEvent stream → Steps/widgets + UI helpers
    database.py            #   SQLAlchemy data layer (session persistence)
public/
  elements/*.jsx           # React widgets (UsageCard donut, SessionStats panel)
  voice.js                 # voice-input button (Web Speech API)
.chainlit/config.toml      # cot="full", dark theme, wide layout, custom JS/CSS
tests/                     # one file per layer (see test_*.py)
```

> Note: cost is **computed** from tokens (prices calibrated against the proxy's real
> `x-litellm-response-cost` header) because that header is empty while streaming.
