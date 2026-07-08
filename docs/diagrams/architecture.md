# General architecture — Reasoning Lab (Chainlit POC)

Architecture diagram showing the split into three decoupled layers:
**Producer/Orchestration** (`src/agent` and `src/orchestration`), **Contract** (`src/core`) and **Consumer** (`src/ui`).
Dependencies point in a single direction: `agent/orchestration → core ← ui`. The agent and the orchestration never import `chainlit`; the UI never imports `pydantic_ai`.

```mermaid
flowchart TD
    subgraph Browser["Browser"]
        CL["Chainlit UI<br/>+ voice.js / stylesheet.css"]
        COMP["elements/<br/>PatientCard · RefillCardV2 · AppointmentCardV2<br/>CostCard · EscalationCard · SessionUsageDonut"]
    end

    subgraph UI["CONSUMER · src/ui"]
        APP["app.py<br/>@cl.on_message<br/>cl.user_session State"]
        REN["renderer.py<br/>ChainlitTurnRenderer"]
    end

    subgraph CORE["CONTRACT · src/core"]
        EVT["events.py<br/>AgentEvent union"]
        MET["metrics.py<br/>TurnMetrics"]
        SES["session.py<br/>ConversationTurn · RunOptions"]
    end

    subgraph AGENT["PRODUCER · src/agent"]
        OR["orchestrator_runner.py<br/>OrchestratorRunner"]
        PR["pricing.py<br/>estimate_cost"]
        LLM["llm.py<br/>get_model + build_settings"]
    end

    subgraph ORCH["ORCHESTRATION · src/orchestration"]
        O_PY["orchestrator.py<br/>run_turn → _drive_turn<br/>(Sticky Routing)"]
        STR["streaming.py<br/>run_agent_streaming"]
        MCP["mcp.py<br/>build_ehr_toolset"]
        CA["context_assembler.py<br/>build_patient_profile"]
        RES["resilience.py<br/>retry / escalation gates"]
        
        subgraph AGENTS["Sub-agents"]
            ID["identification_agent.py"]
            TR["triage_agent.py"]
            SP["specialists.py<br/>(refill, scheduling, billing, clinical)"]
        end
    end

    subgraph EXT["External / Services"]
        MCP_S["EHREngine MCP<br/>(Doctor/EHR Backend)"]
        LLM_GW["LLM Gateway (Headroom)<br/>Claude via LiteLLM proxy"]
    end

    CL <-->|HTTP / WebSocket| APP
    APP -->|OrchestratorRunner.run| OR
    APP -->|renders via| REN
    
    OR -->|run_turn| O_PY
    OR -->|asyncio.Queue| APP
    
    O_PY -->|dispatch| AGENTS
    O_PY -->|per-turn snapshot| CA
    O_PY -.->|is_retryable / escalate| RES
    AGENTS -->|run_agent_streaming| STR
    STR -->|Agent.iter| LLM_GW
    STR -.->|should_retry_agent_call| RES
    
    AGENTS -->|tool calls| MCP
    MCP <-->|JSON-RPC SSE/HTTP| MCP_S

    OR -->|emits| EVT
    OR -->|builds| MET
    OR -->|reads| SES

    REN -->|consumes| EVT
    REN -->|renders| MET
    REN -->|uses| SES

    REN -->|cl.Message / cl.Step / elements| CL
    REN --> COMP
```

## Code references by component

### Browser
- **Chainlit UI + voice.js**: public/voice.js (Web Speech API → composer). Styling is served from public/stylesheet.css and public/theme.json.
- **Custom Elements**: public/elements/ (PatientCard.jsx, RefillCardV2.jsx, AppointmentCardV2.jsx, CostCard.jsx, EscalationCard.jsx, SessionUsageDonut.jsx) rendered interactively in the chat feed.

### CONSUMER · src/ui
- **app.py · @cl.on_message**: src/ui/app.py lines 109-134. Receives the message, pulls OrchestrationState from cl.user_session, runs the orchestrator and appends the new turns to the thread's local transcript memory.
- **renderer.py · ChainlitTurnRenderer**: src/ui/renderer.py lines 175-283 (consume line 195, _handle line 200). Handles each AgentEvent (`match ev`) to push it to cl.Message, cl.Step, cl.CustomElement and side panels in Chainlit.

### CONTRACT · src/core
- **events.py · AgentEvent union**: src/core/events.py lines 29-142 (the discriminated union is declared at line 142). Definition of the event hierarchy that decouples the streaming pool from the UI (@cl.on_message).
- **metrics.py · TurnMetrics**: src/core/metrics.py lines 14-48. Defines TokenUsage (14), CostBreakdown (28) and TurnMetrics (38) for the standardized collection of per-turn monetary metrics.
- **session.py · ConversationTurn · RunOptions**: src/core/session.py lines 15-31 (ConversationTurn 15, RunOptions 22, ModelInfo 31). Shared control classes and chat threads.

### PRODUCER · src/agent
- **orchestrator_runner.py · OrchestratorRunner**: src/agent/orchestrator_runner.py lines 60-184 (run line 102). As an async adapter, bridges the sync/serializable run_turn loop using asyncio.Queue to relay the streaming logs.
- **pricing.py · estimate_cost**: src/agent/pricing.py lines 33-57. Estimates USD costs from a calibration table for input and output tokens.
- **llm.py · get_model + build_model_settings**: src/agent/llm.py lines 68-99. Builds the client and configures the model-specific settings and cache provisioning.

### ORCHESTRATION · src/orchestration
- **orchestrator.py · run_turn → _drive_turn**: src/orchestration/orchestrator.py lines 226-309 (run_turn 226, _drive_turn 257). Main deterministically-programmed orchestration: enforces the Identification gate, handles the pending-gate, builds the patient snapshot and resolves Sticky Routing. Human escalation and error handling live in `_handle_escalation` (743), `_file_escalation` (685) and `_handle_runtime_error` (789).
- **context_assembler.py · build_patient_profile**: src/orchestration/context_assembler.py lines 18-40. Reducer that, on every turn of an already-identified patient, builds the trusted `PatientProfile` (id + transcript + shared 'now') injected as deps to the specialists before dispatching.
- **streaming.py · run_agent_streaming**: src/orchestration/streaming.py lines 169-320 (_run_agent_streaming_once 224). Drives a sub-agent's execution through agent.iter and translates the graph states (Thinking 259 / Tools 287) into contractual AgentEvent types.
- **resilience.py · retry gates**: src/orchestration/resilience.py lines 44-65. `is_retryable` (44) and `should_retry_agent_call` (65) decide which failures are transient: streaming retries the LLM call and `_handle_runtime_error` distinguishes a patient retry from a human escalation.
- **mcp.py · build_ehr_toolset**: src/orchestration/mcp.py lines 20-51 (call_ehr_tool 37). Builds the MCPToolset setting X-Patient-Id headers for Zero-Trust over the EHREngine's JSON-RPC connection.
- **Sub-agents** (`process_*` entry points, contracts in `contracts.py` · CONTRACT_REGISTRY line 277):
  - `identification_agent.py`: process_identification_message line 97.
  - `triage_agent.py`: process_triage_message line 192; looks_like_billing_question (billing fast-path) line 79.
  - `specialists.py`: process_scheduling_message 200, process_refill_message 284, process_billing_message 351, process_clinical_triage_message 441.

### External / Services
- **EHREngine MCP**: External service provider over a local JSON-RPC API implementing clinical and scheduling reports.
- **LLM Gateway (Headroom)**: liteLLM proxy configured as a local proxy to provide unified access to Anthropic's Claude models.

## Key architectural decisions

1. **Contract as the only glue**: `src/core` is pure Pydantic with no framework dependencies. It lets you swap the agent (`AgentRunner`) or the UI (React over SSE) without touching the other side.
2. **Async, decoupled streaming**: The orchestrator drops events directly into an `event_sink` at runtime. The runner wires this async flow through a queue channel (`asyncio.Queue`) and yields them concurrently to the UI in real time without any coupling to Chainlit.
3. **Cost computed, not read**: While streaming tokens, the calculator estimates costs immediately from the token count using a defined matrix, avoiding the wait for HTTP metadata headers to resolve.
4. **Identification first (Zero-Trust)**: There is no login in the Chainlit frontend. The Identification agent collects and validates the demographics against the EHR MCP and, once the patient is identified, the secure `X-Patient-Id` header is enabled, which prevents LLM-injection attacks from querying other patients' records.
5. **Per-turn Context Assembler (Reducer)**: Before dispatching to any specialist, `build_patient_profile` assembles a fresh trusted `PatientProfile` on every turn (verified id + rolling transcript + shared clock). It is the seam where a future Event Sourcing would hydrate insurance/referrals; today the specialists read live data from the MCP, but the `deps` contract is already fixed.
