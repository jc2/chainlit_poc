# Architecture

Macro-level component map of the Clinic Virtual Assistant POC. The system is a
thin Chainlit UI over a deterministic multi-agent orchestration core. There is
**no** separate `src/core` contract layer or `src/agent` producer layer anymore
(those existed in the legacy `main`/`langgraph` branches and were consolidated
into `src/orchestration` on `simple_flow`). All shared plumbing — LLM wiring,
MCP wiring, retries, tool-result parsing, `TurnContext`, `run_agent`, and the
cross-agent prompt policies — lives in `agent_common.py`.

```mermaid
flowchart TD
    subgraph Browser["Browser"]
        CL["Chainlit UI<br/>+ voice.js / stylesheet.css / theme.json"]
        COMP["public/elements/<br/>PatientCard · RefillCardV2 · AppointmentCardV2<br/>CostCard · EscalationCard"]
    end

    subgraph UI["CONSUMER · src/ui"]
        APP["app.py<br/>@cl.on_chat_start / @cl.on_message<br/>cl.user_session State + transcript"]
    end

    subgraph ORCH["ORCHESTRATION · src/orchestration"]
        O_PY["orchestrator.py<br/>run_turn → _drive_turn<br/>(Sticky Routing, A2A handler)"]
        CTR["contracts.py<br/>DTOs + MilestoneCard + MCP_TOOLS"]
        AC["agent_common.py<br/>LLM + MCP wiring · retries · run_agent<br/>TurnContext · PatientProfile · policies"]
        ID["identification_agent.py<br/>identify_patient gate"]
        TR["triage_agent.py<br/>classifier (no tools)"]
        SP["specialists.py<br/>scheduling · refill · billing · clinical"]
    end

    subgraph EXT["External / Services"]
        MCP_S[("EHREngine MCP<br/>Streamable HTTP")]
        LLM_GW["LLM Gateway (Headroom)<br/>Claude via LiteLLM proxy"]
        LF[("Logfire")]
    end

    CL <-->|"HTTP / WebSocket"| APP
    APP -->|"run_turn(message, state, ctx)"| O_PY
    O_PY -->|"reply + cards"| APP
    APP -->|"cl.CustomElement"| COMP
    COMP -.->|"render inline"| CL

    O_PY -->|"dispatch + isinstance"| ID
    O_PY -->|"dispatch + isinstance"| TR
    O_PY -->|"dispatch + isinstance"| SP
    O_PY -->|"uses DTOs"| CTR
    O_PY -.->|"call_ehr_tool / _file_escalation"| AC

    ID -->|"run_agent"| AC
    TR -->|"run_agent"| AC
    SP -->|"run_agent"| AC
    ID -->|"build_ehr_toolset(None)"| AC
    SP -->|"build_ehr_toolset(patient_id)"| AC

    AC -->|"OpenAIChatModel + LiteLLMProvider"| LLM_GW
    AC -->|"MCPToolset (X-Patient-Id header)"| MCP_S

    O_PY -.->|"logfire.span('turn')"| LF
    AC -.->|"instruments Pydantic AI + MCP"| LF
    ID -.-> LF
    TR -.-> LF
    SP -.-> LF
```

## Step-by-step code references

- **Chainlit UI + voice.js**: `public/voice.js` (Web Speech API → composer). Styling from `public/stylesheet.css` and `public/theme.json`.
- **Custom Elements**: `public/elements/PatientCard.jsx`, `public/elements/CostCard.jsx`, `public/elements/RefillCardV2.jsx`, `public/elements/AppointmentCardV2.jsx`, `public/elements/EscalationCard.jsx`. React components rendered inline by Chainlit's `cl.CustomElement`.
- **CONSUMER · src/ui — app.py · @cl.on_chat_start / @cl.on_message**: `src/ui/app.py` lines 60-105. `on_chat_start` seeds a fresh `SessionState` and the rolling `transcript` in `cl.user_session`; `on_message` builds a `TurnContext.for_turn(...)`, calls `run_turn`, renders `result.reply` plus one `cl.CustomElement` per `MilestoneCard`, then grows the transcript.
- **ORCHESTRATION · src/orchestration — orchestrator.py · run_turn → _drive_turn (Sticky Routing)**: `src/orchestration/orchestrator.py` lines 146-205. `run_turn` opens a `logfire.span("turn", ...)` and wraps `_drive_turn` in a try/except that routes failures to `_handle_runtime_error`. `_drive_turn` (171) runs the pending-escalation gate, then either classifies (no lock) or routes to the locked specialist (Sticky Routing).
- **contracts.py · DTOs + MilestoneCard + MCP_TOOLS**: `src/orchestration/contracts.py` lines 1-260. Defines `TriageIntent`, `MilestoneCard`, the shared conversational DTOs (`NeedMoreInfo`, `OutOfScope`, `NeedsHumanEscalation`), the per-flow terminal DTOs (`AppointmentBooked`, `RefillApproved`, ...), the `*Output` unions, and `MCP_TOOLS` (least-privilege toolbox per intent).
- **agent_common.py · LLM + MCP wiring · retries · run_agent · TurnContext · PatientProfile · policies**: `src/orchestration/agent_common.py` lines 1-410. `get_model` (57) + `build_model_settings` (66) wire the single LiteLLM proxy model; `build_ehr_toolset` (79) + `call_ehr_tool` (92) wire the Zero-Trust MCP channel; `is_retryable` (129) / `should_retry_agent_call` (146) define the retry policy; `coerce_dict` (156) / `tool_was_called` (179) / `tool_returned_success` (184) parse tool results; `PatientProfile` (207) + `TurnContext` (224) carry per-turn trusted state; `run_agent` (273) is the single runner with timeout + retries; `build_datetime_block` (325) + `build_transcript_block` (339) build shared prompt blocks; `ESCALATION_INSTRUCTION` (362) + `TOPIC_CHANGE_INSTRUCTION` (389) + `require_real_escalation` (401) are the cross-agent policies and their validators.
- **identification_agent.py · identify_patient gate**: `src/orchestration/identification_agent.py` lines 60-105. `_require_verified_identity` (60) rejects `PatientIdentified` unless `identify_patient` really succeeded; `create_identification_agent` (76) builds the agent with an UNSCOPED MCP toolset; `process_identification_message` (95) opens the session and runs the agent.
- **triage_agent.py · classifier (no tools)**: `src/orchestration/triage_agent.py` lines 1-200. `looks_like_billing_question` (regex fast-path), `create_triage_agent` (builds the router-only agent with `_require_router_discipline` validator that blocks billing answers and fabricated costs), `process_triage_message` (the pure interface).
- **specialists.py · scheduling · refill · billing · clinical**: `src/orchestration/specialists.py` lines 115-440. `create_scheduling_agent` (115) + `_require_real_booking` (92); `create_refill_agent` (213); `create_billing_agent` (291) + `_require_real_cost_estimate` (78); `create_clinical_triage_agent` (357). Each `process_*_message` opens a patient-scoped MCP session and runs the agent through `run_agent`.
- **EHREngine MCP (Streamable HTTP)**: external service at `EHR_MCP_URL` (default `http://127.0.0.1:8010/mcp`). Reached via `MCPToolset` with the `X-Patient-Id` header set by `build_ehr_toolset` (`src/orchestration/agent_common.py` lines 79-90).
- **LLM Gateway (Headroom) — Claude via LiteLLM proxy**: `src/orchestration/agent_common.py` lines 40-68. `OpenAIChatModel(LLM_MODEL)` over `LiteLLMProvider(api_base=LITELLM_PROXY_URL/v1, api_key=LITELLM_API_KEY)`.
- **Logfire**: `src/observability.py` configures the Logfire instrumentation of Pydantic AI and MCP so each conversation is one trace (`turn` span → agent runs → tool calls → routing decisions).
