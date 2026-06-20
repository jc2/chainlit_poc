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
| 📊 **Tokens & USD cost** (donut widget) | `run.usage` + `src/cost.py` → `cl.CustomElement` (`UsageCard.jsx`) |
| 📈 **Session metrics** (side panel) | `cl.ElementSidebar` + `SessionStats.jsx` |
| 🐞 **Debug** (internals JSON) | `cl.Step(type="run")` with `usage`, costs and `x-litellm-*` headers |
| 💾 **Persistent / resumable sessions** | `SQLAlchemyDataLayer` (Postgres) + auth + `@cl.on_chat_resume` |
| 🤖 **Model picker** | `@cl.set_chat_profiles` → per-turn `agent.iter(model=...)` override |
| 🎙️ **Voice input** | browser Web Speech API (`public/voice.js`) → composer |
| ⚙️ **Live controls** | `cl.ChatSettings` (reasoning effort, temperature, debug) |

## Architecture

```
Browser ──HTTP──> Chainlit (src/chat.py) ──> Pydantic AI Agent (src/agent.py)
                       │                              │
                       │                              ├─ tools (src/tools.py, fake)
                       │                              └─ httpx cost hook (src/cost.py)
                       │                                         │
                       └─ Data Layer (Postgres) <───────────────┘
                                                       LiteLLM proxy (localhost:4000)
```

## Run it

Requirements: `uv`, Docker (for Postgres) and a reachable **LiteLLM** proxy.

```bash
uv sync                                   # 1. deps (Python 3.13)
cp .env.example .env                      # 2. set POC_API_KEY (model already set)
make db-up                                # 3. Postgres + pgweb (:8081) for persistence
PYTHONPATH=. uv run chainlit run src/chat.py -w --port 8001   # 4. run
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

## Layout

- `src/chat.py` — the core: maps agent events to Chainlit UI.
- `src/agent.py` — agent, models, reasoning settings, tools, model picker list.
- `src/tools.py` — deterministic fake tools (no external calls).
- `src/cost.py` — cost from `usage` + proxy metadata capture.
- `public/elements/*.jsx` — React widgets (`UsageCard`, `SessionStats`).
- `public/voice.js` — voice-input button.
- `.chainlit/config.toml` — `cot="full"`, theme, layout, custom JS/CSS.

> Note: cost is **computed** from tokens (prices calibrated against the proxy's real
> `x-litellm-response-cost` header) because that header is empty while streaming.
