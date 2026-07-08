# Chat turn sequence

Sequence diagram of the full flow when the user sends a message: from the browser (Chainlit) to the logical resolution of the distributed orchestration, the calls to external EHR servers via the Model Context Protocol (MCP), and the billing calculations.

```mermaid
sequenceDiagram
    autonumber
    participant U as Browser (User)
    participant App as app.py (@cl.on_message)
    participant Ren as ChainlitTurnRenderer
    participant Run as OrchestratorRunner
    participant Orch as orchestrator.py (run_turn)
    participant Str as streaming.py (run_agent_streaming)
    participant MCP as mcp.py & EHREngine
    participant LLM as LLM Gateway (LiteLLM)

    U->>App: cl.Message (user text)
    App->>App: Retrieve OrchestrationState & transcript memory
    App->>Run: RUNNER.run(content, transcript, options, state)
    Run-->>Ren: yield RunStarted(model)
    Run->>Orch: Start driver task -> run_turn(turn_input, ctx)
    
    rect rgb(240, 240, 255)
        note right of Orch: Core Orchestration Sequence
        alt ID Gate: If patient is not identified
            Orch->>Str: Run identification_agent
            Str->>LLM: Request identity matching
            Str->>MCP: Call identify_patient tool
            MCP-->>Str: Return matches list
            Str-->>Orch: Return PatientIdentified result
            Orch-->>Run: Sink event: PatientIdentified & MilestoneCard
        else Identified: patient already has an ID
            Orch->>MCP: check_pending_escalation (open-case gate)
            MCP-->>Orch: Return pending cases list
            Orch->>Orch: build_patient_profile (Context Assembler: trusted per-turn snapshot)
            alt No Lock: Triage routing (with fast-path billing check)
                Orch->>Str: Run triage_agent
                Str->>LLM: Request class & urgency
                Str-->>Orch: Return classified TriageResult (intent)
                Orch-->>Run: Sink event: Handoff(triage -> specialist)
                Orch->>Str: Delegate to Specialist
            else Sticky Locked: Active Intent Locked
                Orch-->>Run: Sink event: Handoff(sticky -> specialist)
                Orch->>Str: Delegate directly to Specialist
            end
        end
    end

    rect rgb(240, 255, 240)
        note right of Str: Sub-agent Multi-Step execution
        loop Thinking and Tool loops in run_agent_streaming
            Str->>LLM: Stream completion (thinking)
            Str-->>Run: Sink event: ReasoningStarted / ReasoningDelta / ReasoningFinished
            Str->>MCP: Execute EHR clinical tools
            MCP-->>Str: Return clinical DTO result
            Str-->>Run: Sink event: ToolStarted / ToolFinished
        end
        Str-->>Orch: Return terminal/non-terminal specialist DTO
    end

    alt Terminal Specialty Resolution
        Orch->>Orch: Reset active_intent lock
        Orch-->>Run: Sink event: MilestoneCard (Appointment / Refill / Cost)
    else Out Of Scope topic change
        Orch->>Orch: Reset Active lock & Re-Triage in same turn
    else Needs Escape / Runtime Exception
        Orch->>MCP: Deterministic report_human_escalation fallback
        Orch-->>Run: Sink event: Escalation & MilestoneCard(escalation)
    end

    Orch-->>Run: Completed TurnOutput DTO
    Run->>Run: out.apply_to(state) (Persist state)
    Run->>Run: pricing.estimate_cost() & _build_metrics()
    Run-->>Ren: yield RunFinished(answer, metrics)
    Ren-->>U: cl.Message.update() / stream_token() & Milestone cards
    App->>App: Append turns to transcript memory
    App->>App: Accumulate totals to usage_totals
    App->>U: Side bar donut: update_usage_sidebar(totals)
```

## Code references by step

1. **`cl.Message (user text)`**: src/ui/app.py lines 109-110 (`@cl.on_message`). The Chainlit server intercepts the patient's input.
2. **`Retrieve OrchestrationState & transcript memory`**: src/ui/app.py lines 112-115. Retrieves the `OrchestrationState` entity, the `transcript` conversation text memory, and initializes the knob and debug settings.
3. **`RUNNER.run(...)`**: src/ui/app.py line 120 (`renderer.consume(_runner.run(...))`). Invokes the main runner, coordinating the async dispatch.
4. **`yield RunStarted(model)`**: src/agent/orchestrator_runner.py line 109. First immediate event emitted to the renderer.
5. **`Start driver task`**: src/agent/orchestrator_runner.py lines 144-155. Opens the concurrent loop that asynchronously calls `run_turn()`.
6. **`ID Gate`**: src/orchestration/orchestrator.py lines 263-275 (`_drive_turn`, `patient_id is None` branch). Halts higher clinical threads if the patient has no verified ID, routing to the identification agent (`_identify`, 377).
7. **`Run identification_agent`**: src/orchestration/identification_agent.py line 97 (`process_identification_message`). Launches the agent specialized in demographic credentials.
8. **`Call identify_patient tool`**: src/orchestration/streaming.py lines 287-315 (`is_call_tools_node`). Intercepts and runs the tool call over the network connection.
9. **`Sink event: PatientIdentified`**: src/orchestration/orchestrator.py lines 385-401 (`_identify`). Discovers the patient's ID, emits the event and builds a `MilestoneCard(kind="patient")` with demographic milestones.
10. **`Check Block (pending-gate)`**: src/orchestration/orchestrator.py line 837 (`_check_pending`, invoked in `_drive_turn` 271 and 279). Before assembling profiles, it calls `check_pending_escalation` to look for open human cases and, if any, blocks the flow.
11. **`build_patient_profile (Context Assembler)`**: src/orchestration/orchestrator.py lines 285-287, implemented in src/orchestration/context_assembler.py line 18. On every turn of an identified patient it builds the trusted `PatientProfile` (id + transcript + shared clock) injected as deps to the specialists before dispatching.
12. **`No Lock: Triage routing`**: src/orchestration/orchestrator.py lines 312-316 (`_classify_and_dispatch`). With no assigned specialist, it first tries the billing fast-path (`looks_like_billing_question`, lines 317-330) and otherwise delegates classification to the triage agent.
13. **`Run triage_agent`**: src/orchestration/triage_agent.py line 192 (`process_triage_message`). Classifies intents based on urgency rules and the required specialties.
14. **`Handoff(triage -> specialist)`**: src/orchestration/orchestrator.py lines 363-373. Emits the visual cue and injects the information in a distilled "Context Seeding" format toward the specialist.
15. **`Sticky Locked: Active Intent Locked`**: src/orchestration/orchestrator.py lines 293-309 (`_drive_turn`, `active_intent` branch). If there is a previous active assignment, it bypasses triage and routes straight to the specialist with `allow_redirect=True`.
16. **`Thinking and Tool loops`**: src/orchestration/streaming.py lines 259-315. Recurring loop operating with the LLM that captures the sub-streams of clinical reasoning (259) and transactional tool calls (287).
17. **`Execute EHR clinical tools`**: src/orchestration/mcp.py lines 20-51 (`build_ehr_toolset` 20, `call_ehr_tool` 37). Runs specific transactions and queries against the EHREngine MCP's JSON-RPC API.
18. **`Reset active_intent lock`**: src/orchestration/orchestrator.py lines 498-500 (`_route_to_specialist`, terminal resolution). After resolving final states (e.g., confirmed appointment or refilled medication), it releases the Sticky Routing lock by resetting `active_intent = None`.
19. **`Sink event: MilestoneCard`**: src/orchestration/orchestrator.py lines 502-558. Emits the visual component based on the terminal DTO: AppointmentCardV2 (502), RefillCardV2 (517/531) or CostCard (546), attaching the `view_url` links mapped with `_ehr_url`.
20. **`OutOfScope topic change`**: src/orchestration/orchestrator.py lines 469-475 (`_route_to_specialist`). On sticky turns it releases the specialty lock and re-classifies the original message within the same turn call without confusing the patient.
21. **`Deterministic report_human_escalation fallback`**: src/orchestration/orchestrator.py — `_handle_escalation` 743-786, deterministic filing `_file_escalation` 685-713, and `_handle_runtime_error` 789-834. On major failures or support requests, it files the human case in the EHR and emits an `Escalation` milestone + `MilestoneCard(kind="escalation")`.
22. **`out.apply_to(state)`**: src/agent/orchestrator_runner.py line 172. Applies this turn's accumulated changes back to the user's persistent sandbox state.
23. **`pricing.estimate_cost() & _build_metrics()`**: src/agent/orchestrator_runner.py lines 76-100 (and `estimate_cost` at 81). Generates the consolidated reports and monetary estimates associated with the run.
24. **`yield RunFinished(answer, metrics)`**: src/agent/orchestrator_runner.py line 184. Fires the terminal event, delivering the final text answer and the `TurnMetrics` object.
25. **`cl.Message.update() / stream_token() & Milestone cards`**: src/ui/renderer.py lines 175-283 (`RunFinished` render 260-280). Renders the main answer, milestones and dynamic collapsible cards in the UI.
26. **`Append turns to transcript memory`**: src/ui/app.py lines 124-126. Records the text pair in the session's accumulated internal memory.
27. **`Accumulate totals to usage_totals`**: src/ui/app.py lines 128-133. Adds the turn's token and cost consumption to refresh the `SessionUsageDonut` side widget.

## Design notes

- **Isolated message histories + Context Assembler**: Instead of feeding the LLM the full chat memory mixing technical contexts, the specialists operate with "Context Isolation", keeping fully isolated binary histories about themselves and consuming the simplified rolling memory (`transcript`). In addition, on every turn of an already-identified patient the `context_assembler` rebuilds a fresh trusted `PatientProfile` (verified id + transcript + shared clock) injected as `deps`, preventing the LLM from inventing the patient's context.
- **Deterministic transactional control**: Decisions like escalating to a human or evaluating active ticket locks are not left to the LLM's discretion or hallucination. They are routed and executed under deterministic code blocks, ensuring operational consistency.
- **Centralized asset delivery**: The confirmation links and URLs (view_url) returned in transactions are normalized and mapped with absolute prefixes end to end to avoid internal routing inconsistencies in the frontend.
