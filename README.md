# Chainlit POC — Clinic Virtual Assistant

A proof of concept for a **health-clinic customer-service channel** built with
[Chainlit](https://docs.chainlit.io) and a **multi-agent orchestration** layer.
The patient talks freely (no login); agents identify them against an EHR, triage
intent, and route to specialists that call **real MCP tools** on two servers:
**EHREngine** for everything resolvable ONLINE during the session, and
**CollaborationWorkflow** for everything else — requests are delegated as
OFFLINE workflow instances (refill reviews, human escalations) that staff/bots
resolve later.

The UI is deliberately minimal: one message in, one reply out (plus milestone
cards). All debugging — reasoning, tool calls, token usage, latency — lives in
**[Logfire](https://logfire.pydantic.dev)**, not in the chat.

> **Learning this codebase?** Start with the guided tour:
> [docs/walkthrough.md](docs/walkthrough.md) — life of a turn, delegation,
> handoff guarantees, identity channels, the two MCPs, and a reading order.

> Stack: Chainlit · Pydantic AI · Logfire · LiteLLM proxy (Headroom) · EHREngine MCP · CollaborationWorkflow MCP · Python 3.13 (uv) · Docker · Make · Playwright

---

## What it does

| Capability | How |
| --- | --- |
| Patient identification | Front-desk agent collects demographics → `identify_patient` via EHR MCP |
| Intent routing | Triage agent classifies into scheduling, refill, billing, same-day sick, other task |
| Specialist flows | Each intent has a dedicated agent with scoped MCP tools |
| Offline delegation | What EHREngine can't do in-session becomes a CollaborationWorkflow instance (`start_workflow`): refill reviews, human escalations, back-office tasks |
| Milestone cards | React cards for patient verified, appointment booked, refill status, cost estimate, escalation, workflow started |
| Observability | Every turn is a Logfire trace: agent runs, MCP tool calls, tokens |
| Voice input | Browser Web Speech API (`public/voice.js`) |

There is **no login**, **no chat persistence**, **no settings panel** and **no
model picker** — the model and temperature are fixed via `.env`.

---

## Architecture

```
src/
├── config.py               # env settings (LLM, MCP, retries, Logfire token)
├── observability.py        # Logfire setup: the app's only debugging surface
├── orchestration/          # Multi-agent core (deterministic router + LLM agents)
│   ├── orchestrator.py     #   run_turn(): identification → triage → specialist
│   ├── identification_agent.py
│   ├── triage_agent.py
│   ├── specialists.py
│   ├── agent_common.py     #   ALL shared plumbing: LLM + MCP wiring, retries,
│   │                       #   tool-result parsing, TurnContext, run_agent, policies
│   └── contracts.py        #   structured output DTOs (A2A) + milestone cards + MCP_TOOLS
└── ui/
    └── app.py              #   Chainlit entrypoint (renders reply + cards)
```

```mermaid
flowchart TB
    subgraph UI
        APP[app.py]
    end

    subgraph Orch["orchestration/"]
        RT[orchestrator.py]
        AGENTS[identification · triage · specialists]
    end

    subgraph External
        CL[Chainlit]
        EHR[(EHREngine MCP<br/>online tools)]
        WF[(CollaborationWorkflow MCP<br/>offline workflows)]
        LLM[LiteLLM proxy]
        LF[(Logfire)]
    end

    CL --> APP -->|run_turn| RT --> AGENTS
    AGENTS --> EHR
    AGENTS --> WF
    AGENTS --> LLM
    RT -->|reply + cards| APP --> CL
    RT -.traces.-> LF
    AGENTS -.traces.-> LF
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
5. **Zero-trust identities** — the EHR patient id travels in the `X-Patient-Id`
   HTTP header and the CollaborationWorkflow `username` (`agent-health-tech`) is
   injected into every tool call by a deterministic hook; neither is an LLM
   argument the model could spoof.
6. **Honest milestones** — output validators only admit a terminal DTO after the
   real MCP tool succeeded (e.g. `AppointmentBooked` requires a successful
   `schedule_appointment`; `WorkflowStarted` requires a successful
   `start_workflow`), so a card is proof of a real side effect.
7. **Online first, offline fallback** — specialists resolve everything they can
   with EHREngine tools; what they can't gets delegated by discovering a
   matching CollaborationWorkflow template (`list_workflows`), collecting its
   required inputs, and starting an instance. Both MCPs' tool catalogs are
   fetched once at startup and cached (drift vs. `MCP_TOOLS` is logged).
8. **Model tiers** — each agent role maps to a capability/cost tier
   (`AGENT_MODEL_TIERS` in `agent_common.py`): tier 1 for the tool-less
   classifier, tier 2 for tool-calling agents, tier 3 for the safety-critical
   clinical screen. Which model backs each tier is `.env`
   (`LLM_MODEL_TIER1..3`, all defaulting to `LLM_MODEL`).

---

## Observability (Logfire)

The old in-chat debugging (reasoning steps, tool steps, token/cost sidebar) was
replaced by Logfire. `src/observability.py` configures it and instruments both
Pydantic AI and MCP, so each conversation turn appears as one trace:

```
turn (patient_id, intent, session_id)
├── agent run: Identification / Triage / Specialist
│   ├── chat <model>            # prompts, structured outputs, token usage
│   └── running tool: <tool>    # MCP calls with args + results
└── routing decisions (handoffs, escalations, pending gate)
```

Every span of a conversation also carries a `session_id` attribute (the
Chainlit chat session, propagated via Logfire baggage), so a whole session can
be grouped or filtered in the Logfire explorer.

A default project token ships in `src/config.py` (POC); override it with
`LOGFIRE_TOKEN` in `.env`.

---

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- Python 3.13 (`uv python install 3.13`)
- **LiteLLM API key** — token accepted by the Headroom proxy (`LITELLM_API_KEY` in `.env`)
- **EHREngine MCP** running locally (default `http://localhost:8010/mcp/public`)
- **CollaborationWorkflow MCP** running locally (default `http://localhost:8020/mcp/workflow-creator`)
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

---

## The two MCPs

**EHREngine (online)** — specialists call it over Streamable HTTP for everything
resolvable in-session: identification, insurance checks, availability, booking,
prescriptions, refill status, cost estimates, the pending-escalation gate. The
orchestrator injects the verified patient id as `X-Patient-Id` on every request
— the model cannot spoof it.

**CollaborationWorkflow (offline)** — a workflow service where templates are
defined (e.g. `medication-refill-review`, `human-escalation-triage`), each
declaring the typed inputs needed to start it. When a request can't be completed
with EHR tools, the agent discovers a matching template via `list_workflows`,
gathers the required inputs (asking the patient only for what's missing) and
calls `start_workflow`. Every call runs as the registered WorkflowUser
`agent-health-tech` (`COLLAB_MCP_USERNAME`), injected deterministically.

Start both servers separately (see their own repos/docs). Integration tests and
the live e2e UI tests auto-skip if either MCP port is unreachable.

---

## Custom UI elements

React cards in `public/elements/`:

| Element | When shown |
| --- | --- |
| `PatientCard` | Patient identified |
| `AppointmentCardV2` | Appointment booked |
| `RefillCardV2` | Refill status (approved / pending review) |
| `CostCard` | Cost estimated |
| `EscalationCard` | Case escalated to a human (or pending gate) |
| `WorkflowCard` | Request delegated to an offline workflow instance |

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
| `make test-evals` | Simulated-user evals + LLM judge (costs $$) |

---

## Tests

| Suite | What it covers |
| --- | --- |
| `tests/unit/` | Orchestrator routing (mocked agents), contracts, escalations, tool-result parsing |
| `tests/integration/test_ehr_flow.py` | Live agents + EHREngine and CollaborationWorkflow MCPs |
| `tests/integration/test_ui_e2e.py` | Playwright: full UI flows per feature |
| `tests/evals/` | Simulated-user conversations (easy + erratic personas) graded by deterministic checks + an LLM judge, with per-persona success-rate bars (see `tests/evals/README.md`) |

```bash
make test-install      # one-time: Chromium for Playwright
make test-unit         # fast, free
make test-integration  # needs LITELLM_API_KEY + both MCPs
make test-view         # headed browser, slow-mo
make test-evals        # simulated users + LLM judge (RUN_EVALS=1)
```

---

## Notes & limitations

- Each turn calls the **LiteLLM proxy** (model `anthropic/haiku-4.5` by default) and may call **real MCP tools**
  (EHR side effects, workflow instances) — both cost money (tokens + your infra).
- Chat history lives in the Chainlit **in-memory session** only; closing the
  browser tab loses orchestration state.
- LLM calls retry on timeout / 429 / 5xx (`LLM_MAX_RETRIES`, `LLM_RUN_TIMEOUT_S`
  in `.env`).
- The EHR pending-escalation gate only sees EHR-side cases: an escalation filed
  as a workflow instance blocks nothing until (or unless) its offline tasks
  create a case in the EHR.
- `README` and `Makefile` assume EHREngine and CollaborationWorkflow are started
  outside this repo.
