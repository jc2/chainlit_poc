# Chainlit POC — Clinic Virtual Assistant

A proof of concept for a **health-clinic customer-service channel** built with
[Chainlit](https://docs.chainlit.io) and a **multi-agent orchestration** layer.
The patient talks freely (no login); agents identify them against an EHR, triage
intent, and route to specialists that call **real MCP tools** on EHREngine.

The UI consumes a framework-agnostic `AgentEvent` stream — it never imports
Pydantic AI. Swap Chainlit for SSE/React and the agent side stays the same.

> Stack: Chainlit · Pydantic AI · LiteLLM proxy (Headroom) · EHREngine MCP · Python 3.13 (uv) · Docker · Make · Playwright

---

## What it does

| Capability | How |
| --- | --- |
| Patient identification | Front-desk agent collects demographics → `identify_patient` via EHR MCP |
| Intent routing | Triage agent classifies into scheduling, refill, billing, same-day sick |
| Specialist flows | Each intent has a dedicated agent with scoped MCP tools |
| Visible reasoning | Extended thinking streamed into collapsible steps |
| Tool transparency | MCP calls shown as Chainlit tool steps |
| Milestone cards | React cards for patient verified, appointment booked, refill approved, cost estimate |
| Session usage | Cumulative token/cost sidebar (`SessionUsageCard`) |
| Voice input | Browser Web Speech API (`public/voice.js`) |

There is **no login**, **no chat persistence**, and **no model picker** — the
model is fixed via `LLM_MODEL` in `.env`.

---

## Architecture

```
src/
├── core/                   # AgentEvent contract (producer ↔ consumer seam)
├── agent/
│   ├── runner.py           #   AgentRunner ABC
│   ├── orchestrator_runner.py  #   production adapter: orchestration → events
│   ├── llm.py              #   LiteLLM proxy model + settings (shared by all agents)
│   └── pricing.py          #   token cost estimation
├── orchestration/          # Multi-agent core (deterministic router + LLM agents)
│   ├── orchestrator.py     #   run_turn(): identification → triage → specialist
│   ├── identification_agent.py
│   ├── triage_agent.py
│   ├── specialists.py
│   ├── agent_common.py     #   prompt policies + validators shared by all agents
│   ├── tool_results.py     #   typed parsing of MCP tool-result payloads
│   ├── streaming.py        #   Pydantic AI graph → AgentEvent
│   ├── contracts.py        #   structured output DTOs (A2A pattern)
│   ├── mcp.py              #   EHREngine MCPToolset + X-Patient-Id header
│   └── context_assembler.py
├── ui/
│   ├── app.py              #   Chainlit entrypoint
│   └── renderer.py         #   AgentEvent → Chainlit UI
└── config.py
```

```mermaid
flowchart TB
    subgraph UI
        APP[app.py]
        REN[renderer.py]
    end

    subgraph Agent
        OR[OrchestratorRunner]
    end

    subgraph Orch["orchestration/"]
        RT[orchestrator.py]
        AGENTS[identification · triage · specialists]
        ST[streaming.py]
    end

    subgraph External
        CL[Chainlit]
        EHR[(EHREngine MCP)]
        LLM[LiteLLM proxy]
    end

    CL --> APP --> OR --> RT --> AGENTS --> ST
    ST --> EHR
    ST --> LLM
    ST --> REN --> CL
```

### Key agentic patterns

1. **Deterministic orchestrator** — Python (not an LLM) decides which agent runs
   and branches on typed DTOs (`isinstance`), not parsed text.
2. **Structured outputs** — every agent returns a Pydantic model; the
   `patient_reply` field carries the user-facing text in their language.
3. **Sticky routing with a topic-change exit** — once a specialist owns the
   session, triage is skipped until the flow completes or escalates; if the
   patient changes topic mid-flow the specialist returns `OutOfScope`, and the
   orchestrator releases the lock and re-triages the same message.
4. **Context isolation** — identification, triage and specialist each keep a
   separate Pydantic AI message history; a plain-text `transcript` provides
   cheap cross-agent memory.
5. **Zero-trust patient id** — `X-Patient-Id` is set on the MCP HTTP header, not
   passed as an LLM argument.

---

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- Python 3.13 (`uv python install 3.13`)
- **LiteLLM API key** — token accepted by the Headroom proxy (`LITELLM_API_KEY` in `.env`)
- **EHREngine MCP** running locally (default `http://127.0.0.1:8010/mcp`)
- `make`

---

## Quick start

```bash
cp .env.example .env
# Edit .env: set LITELLM_API_KEY and LITELLM_PROXY_URL
make install
make run          # hot reload at http://localhost:8000
```

With Docker:

```bash
cp .env.example .env
# set LITELLM_API_KEY
make up           # builds and starts the app container
make logs
make down
```

Open the chat and share your **full name**, **phone number** and **ID number**
to get identified. Then ask for appointments, refills, billing questions, or
same-day sick visits.

### Example prompts

| Intent | Try |
| --- | --- |
| Scheduling | `I'd like to book a cardiology appointment next week.` |
| Refill | `I need a refill for my blood pressure medication.` |
| Billing | `How much would a dermatology visit cost out of pocket?` |
| Same-day sick | `I've had a fever since yesterday and need to be seen today.` |
| Spanish | `Quiero agendar una cita con el cardiólogo.` |

Tweak **reasoning effort**, **temperature** and **debug mode** from the ⚙️
settings panel (top-right).

---

## EHREngine MCP

Specialists call EHREngine over Streamable HTTP. The orchestrator injects the
verified patient id as `X-Patient-Id` on every MCP request — the model cannot
spoof it.

Start EHREngine separately (see its own repo/docs). Integration tests and the
live e2e UI tests auto-skip if the MCP port is unreachable.

---

## Custom UI elements

React cards in `public/elements/`:

| Element | When shown |
| --- | --- |
| `PatientCard` | Patient identified |
| `AppointmentCard` | Appointment booked |
| `RefillCard` | Refill approved |
| `CostCard` | Cost estimated |
| `SessionUsageCard` | Sidebar — cumulative session usage |

---

## Voice input

Speech-to-text runs in the browser via the Web Speech API (`public/voice.js`).
Click the mic next to send, speak, review the transcript, then send. No backend
STT. Best in Chromium browsers.

---

## Make targets

| Target | Description |
| --- | --- |
| `make help` | List all targets |
| `make install` | Create venv and install deps (`uv sync`) |
| `make run` | Run locally with hot reload |
| `make up` | Build + start app (Docker) |
| `make down` | Stop containers |
| `make logs` / `make ps` | Tail logs / show status |
| `make clean` | Stop and remove the local image |
| `make test-install` | Install Playwright Chromium |
| `make test-unit` | Unit tests (no network, no cost) |
| `make test-integration` | Live API + MCP tests (costs $) |
| `make test` | All tests (integration auto-skips without key/MCP) |
| `make test-view` | Watch e2e UI tests in a real browser |

---

## Tests

| Suite | What it covers |
| --- | --- |
| `tests/unit/` | Event contract, orchestrator routing (mocked), contracts, pricing, UI helpers |
| `tests/integration/test_ehr_flow.py` | Live agents + EHREngine MCP |
| `tests/integration/test_ui_e2e.py` | Playwright: full UI flows per feature |

```bash
make test-install      # one-time: Chromium for Playwright
make test-unit         # fast, free
make test-integration  # needs LITELLM_API_KEY + EHREngine MCP
make test-view         # headed browser, slow-mo
```

---

## Notes & limitations

- Each turn calls the **LiteLLM proxy** (model `anthropic/haiku-4.5` by default) and may call **real EHR tools** —
  both cost money (tokens + your infra).
- Token cost in the UI is **estimated** from `src/agent/pricing.py`.
- Chat history lives in the Chainlit **in-memory session** only; closing the
  browser tab loses orchestration state.
- Extended thinking forces `temperature=1` on Anthropic; the adapter handles
  this automatically when reasoning is enabled.
- LLM calls retry on timeout / 429 / 5xx (`LLM_MAX_RETRIES`, `LLM_RUN_TIMEOUT_S`
  in `.env`). Tune if specialists with extended thinking need more wall clock.
- `README` and `Makefile` assume EHREngine is started outside this repo.
