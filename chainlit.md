# 🧠 Reasoning Lab — Chainlit POC

A demo to **show off Chainlit** as an advanced chat front-end over a Pydantic AI
agent. It surfaces what a normal chatbot usually hides.

## What this demo shows

- **🧠 Live reasoning** — the model's "thinking" (`reasoning_content`) streams
  token by token in a collapsible step.
- **🔧 Tools** — every tool call shows up as a step with its arguments and result.
- **📊 Tokens & cost** — a per-answer card breaking down tokens (prompt /
  reasoning / output) and the **cost in USD**.
- **📈 Session metrics** — a side panel with running totals.
- **🐞 Debug mode** — toggle it in ⚙️ to see the raw JSON: `usage`, costs and the
  proxy headers.
- **💾 Persistent sessions** — your chats are saved; reopen them from the history.
- **🤖 Model picker** — switch model from the profile selector at the top.
- **🎙️ Voice input** — click the mic to dictate instead of typing.

## Getting started

1. Type any message, or click one of the **starters** on the welcome screen.
2. Open the **⚙️** gear to tune *reasoning effort*, *temperature* or *debug mode*.
3. Login: any username/password works (it's a demo).

> Default model: `vertex/gemini-3.1-pro-preview` via a LiteLLM proxy. Text + voice.
