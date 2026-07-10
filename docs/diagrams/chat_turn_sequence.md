# Chat turn sequence

Sequence diagram of a full chat turn: from the patient's message in the browser
(Chainlit) through the deterministic orchestrator, the identification gate, the
triage classifier (or billing fast-path), the specialist's MCP tool calls against
EHREngine, and finally the milestone card rendered back to the UI.

```mermaid
sequenceDiagram
    autonumber
    participant U as Patient (Browser)
    participant CL as Chainlit
    participant APP as app.py (@cl.on_message)
    participant ORC as orchestrator.py<br/>(run_turn → _drive_turn)
    participant ID as identification_agent.py
    participant TR as triage_agent.py
    participant SP as specialists.py
    participant AC as agent_common.py<br/>(run_agent · MCP · LLM)
    participant MCP as EHREngine MCP
    participant LLM as LLM Gateway (LiteLLM)

    U->>CL: Send message
    CL->>APP: on_message(message)
    APP->>APP: state = cl.user_session.get("state")<br/>transcript = cl.user_session.get("transcript")
    APP->>AC: TurnContext.for_turn(transcript[-20:])
    AC-->>APP: ctx (llm, clock, transcript, cards=[])
    APP->>ORC: run_turn(message.content, state, ctx)

    rect rgb(240, 240, 255)
        Note over ORC: logfire.span("turn", patient_id, active_intent)
        ORC->>ORC: _capture_demographics(state)
        ORC->>AC: call_ehr_tool("check_pending_escalation", {patient_id})
        AC->>MCP: check_pending_escalation (X-Patient-Id)
        MCP-->>AC: {has_pending, cases}
        alt has_pending = true
            ORC->>ORC: drop sticky lock, add escalation card (PENDING)
            ORC-->>APP: reply = _PENDING_BLOCK_MESSAGE
        else no pending case
            alt patient_id is None (unidentified)
                ORC->>ID: _identify(state, message, ctx)
                ID->>AC: build_ehr_toolset(None) + run_agent
                AC->>LLM: chat (collect name/phone/id)
                LLM-->>AC: tool_call: identify_patient
                AC->>MCP: identify_patient(name, phone_number, identification_number)
                MCP-->>AC: {patient_code, ...}
                AC->>LLM: structured output (PatientIdentified | NeedMoreInfo | NeedsHumanEscalation)
                LLM-->>AC: typed DTO
                AC-->>ID: (DTO, id_history)
                alt PatientIdentified
                    ID->>ORC: state.patient_id = patient_code<br/>add "patient" card
                    ORC-->>APP: result.patient_reply
                else NeedsHumanEscalation
                    ID->>ORC: _handle_escalation (start human-escalation-triage workflow)
                    ORC-->>APP: result.patient_reply + escalation card
                else NeedMoreInfo
                    ID-->>ORC: clarification_question
                    ORC-->>APP: clarification_question
                end
            else patient identified, active_intent is None
                ORC->>ORC: _classify_and_dispatch(state, message, ctx)
                alt looks_like_billing_question(message) = true
                    ORC->>ORC: state.active_intent = BILLING_QUESTION
                    ORC->>SP: _route_to_specialist (billing)
                else triage agent
                    ORC->>TR: process_triage_message(patient_id, message, triage_history, ctx, profile)
                    TR->>AC: run_agent (NO tools)
                    AC->>LLM: chat (classify intent + urgency)
                    LLM-->>AC: TriageResult | NeedMoreInfo | NeedsHumanEscalation
                    AC-->>TR: (DTO, triage_history)
                    TR-->>ORC: (DTO, triage_history)
                    alt NeedsHumanEscalation (urgency > 3)
                        ORC->>ORC: _handle_escalation (file + card)
                        ORC-->>APP: patient_reply + escalation card
                    else TriageResult
                        ORC->>ORC: state.active_intent = result.intent<br/>build transition_message
                        ORC->>SP: _route_to_specialist(state, transition_message, ctx)
                    else NeedMoreInfo
                        ORC-->>APP: clarification_question
                    end
                end
            else patient identified, active_intent set (Sticky Routing)
                ORC->>SP: _route_to_specialist(state, message, ctx, allow_redirect=True)
            end
        end
    end

    rect rgb(255, 250, 240)
        Note over SP: Specialist run (scheduling / refill / billing / clinical)
        SP->>AC: build_ehr_toolset(patient_id) + run_agent
        loop MCP tool calls (least privilege per MCP_TOOLS)
            AC->>LLM: chat (decide tool)
            LLM-->>AC: tool_call
            AC->>MCP: call tool (X-Patient-Id header)
            MCP-->>AC: tool result
            AC->>LLM: continue with result
        end
        LLM-->>AC: typed DTO (SchedulingOutput | RefillOutput | BillingOutput | ClinicalTriageOutput)
        AC-->>SP: (DTO, specialist_history)
        SP-->>ORC: (DTO, specialist_history)
        alt OutOfScope (topic change, sticky turn)
            ORC->>ORC: release lock, re-triage same message
            ORC->>TR: _classify_and_dispatch(state, message, ctx)
        else NeedMoreInfo / SlotsOffered (non-terminal)
            ORC-->>APP: keep lock, return clarification / slots
        else NeedsHumanEscalation
            ORC->>ORC: release lock, _handle_escalation
            ORC-->>APP: patient_reply + escalation card
        else Terminal (AppointmentBooked | RefillApproved | RefillPendingReview | RefillDenied | BillingInfo | SchedulingFailed)
            ORC->>ORC: release lock, add milestone card (appointment / refill / cost)
            ORC-->>APP: result.patient_reply + card
        end
    end

    ORC-->>APP: TurnResult(reply, cards)
    APP->>APP: build cl.CustomElement per card
    APP->>CL: cl.Message(content=reply, elements=[...])
    CL-->>U: Render reply + inline cards
    APP->>APP: transcript += [user msg, assistant reply]<br/>cl.user_session.set("state"/"transcript")
```

## Step-by-step code references

1. **`U->>CL: Send message`** — the patient types in the Chainlit composer (optionally via `public/voice.js` Web Speech API).
2. **`CL->>APP: on_message(message)`** — `src/ui/app.py` lines 78-105 (`@cl.on_message`). Chainlit hands the `cl.Message` to the handler.
3. **`APP->>APP: state / transcript`** — `src/ui/app.py` lines 82-83. Pulls the mutable `SessionState` and the rolling `transcript` list from `cl.user_session`.
4. **`APP->>AC: TurnContext.for_turn(transcript[-20:])`** — `src/orchestration/agent_common.py` lines 242-255. Builds one shared clock (`current_datetime`, `current_date`), the resolved LLM model + settings, the transcript slice, and an empty `cards` list.
5. **`APP->>ORC: run_turn(message.content, state, ctx)`** — `src/orchestration/orchestrator.py` lines 146-168. Opens a `logfire.span("turn", ...)` and delegates to `_drive_turn` inside a try/except.
6. **`ORC->>ORC: _capture_demographics(state)`** — `src/orchestration/orchestrator.py` lines 183 and 514-519. Merges any demographics found in `id_history` into `state.demographics` so a later escalation can name the patient.
7. **`ORC->>AC: call_ehr_tool("check_pending_escalation", ...)`** — `src/orchestration/orchestrator.py` lines 185/192 → `_check_pending` (648-685) → `call_ehr_tool` (`src/orchestration/agent_common.py` lines 92-100). Deterministic MCP call (no LLM) to block the flow if the patient already has an open case.
8. **`has_pending = true` branch** — `src/orchestration/orchestrator.py` lines 670-685. Drops any sticky lock, adds an `escalation` card with `status="PENDING"`, returns `_PENDING_BLOCK_MESSAGE`.
9. **`patient_id is None` (identification gate)** — `src/orchestration/orchestrator.py` lines 196-204 → `_identify` (248-279). Runs the front-desk agent until the patient is verified.
10. **`ID->>AC: build_ehr_toolset(None) + run_agent`** — `src/orchestration/identification_agent.py` lines 95-105. Opens an UNSCOPED MCP session (no `X-Patient-Id` yet) and runs the agent through `run_agent`.
11. **`AC->>LLM: chat` / `AC->>MCP: identify_patient`** — `src/orchestration/agent_common.py` `run_agent` (273-323) drives `Agent.run`; the model emits a `tool_call` for `identify_patient` which Pydantic AI routes to the MCP toolset.
12. **`PatientIdentified` branch** — `src/orchestration/orchestrator.py` lines 251-266. Sets `state.patient_id`, builds the patient summary via `_extract_identify_result` (431) + `_identification_summary` (447), adds a `patient` card.
13. **`NeedsHumanEscalation` from identification** — `src/orchestration/orchestrator.py` lines 267-270 → `_handle_escalation` (582-615). Files the case (agent-driven or deterministic fallback) and adds an `escalation` card.
14. **`NeedMoreInfo` from identification** — `src/orchestration/orchestrator.py` lines 271-272. Returns `clarification_question` to keep collecting demographics.
15. **`_classify_and_dispatch`** — `src/orchestration/orchestrator.py` lines 207-246. The un-locked routing entry point.
16. **`looks_like_billing_question(message) = true` (billing fast-path)** — `src/orchestration/triage_agent.py` lines 49-51 + `src/orchestration/orchestrator.py` lines 211-214. High-precision regex match sets `active_intent = BILLING_QUESTION` and jumps straight to the billing specialist (no triage LLM call).
17. **`ORC->>TR: process_triage_message`** — `src/orchestration/triage_agent.py` `process_triage_message` (lines ~190-200). Runs the router-only agent (no MCP tools) via `run_agent`.
18. **`TR->>AC: run_agent (NO tools)`** — `src/orchestration/agent_common.py` lines 273-323. The triage agent has no toolset; it only classifies intent + urgency.
19. **`NeedsHumanEscalation` (urgency > 3) from triage** — `src/orchestration/orchestrator.py` lines 234-235 → `_handle_escalation`. Safety gate: high-urgency cases escalate before any specialist runs.
20. **`TriageResult` branch** — `src/orchestration/orchestrator.py` lines 236-246. Sets `state.active_intent`, builds a `transition_message` (Context Seeding: symptoms, urgency, specialty — NOT the triage transcript), and calls `_route_to_specialist`.
21. **`Sticky Routing` branch** — `src/orchestration/orchestrator.py` lines 198-201. When `active_intent` is already set, the message goes straight to the locked specialist via `_route_to_specialist(..., allow_redirect=True)`.
22. **`SP->>AC: build_ehr_toolset(patient_id) + run_agent`** — `src/orchestration/specialists.py` `process_*_message` (195, 273, 334, 418). Each specialist opens a patient-scoped MCP session (X-Patient-Id header) and runs through `run_agent`.
23. **`loop MCP tool calls`** — `src/orchestration/agent_common.py` `run_agent` (273-323) drives `Agent.run`, which lets the model call the least-privilege tools from `MCP_TOOLS[intent]` (`src/orchestration/contracts.py` lines 235-260).
24. **`typed DTO` returned** — the specialist's `output_type` union (`SchedulingOutput`, `RefillOutput`, `BillingOutput`, `ClinicalTriageOutput`) is enforced by Pydantic AI + the output validators (`_require_real_booking`, `_require_real_cost_estimate`, `require_real_escalation`).
25. **`OutOfScope` (topic change, sticky turn)** — `src/orchestration/orchestrator.py` lines 326-335. Releases the lock and re-triages the SAME message via `_classify_and_dispatch` so the patient lands with the right specialist this very turn (only sticky turns may redirect, and only once).
26. **`NeedMoreInfo / SlotsOffered` (non-terminal)** — `src/orchestration/orchestrator.py` lines 337-345. Keeps the lock and the specialist's history so the multi-turn flow continues in the same agent.
27. **`NeedsHumanEscalation` from specialist** — `src/orchestration/orchestrator.py` lines 346-351 → `_handle_escalation`. Releases the lock, files the case, adds an `escalation` card.
28. **Terminal branch** — `src/orchestration/orchestrator.py` lines 353-429. Releases the lock, emits the matching milestone card (`appointment`, `refill`, `cost`), and returns `result.patient_reply`.
29. **`ORC-->>APP: TurnResult(reply, cards)`** — `src/orchestration/orchestrator.py` line 168. Packs the patient-facing reply and the milestone cards.
30. **`APP->>CL: cl.Message(content=reply, elements=[...])`** — `src/ui/app.py` lines 94-99. Maps each `MilestoneCard.kind` to its React element (`_MILESTONE_ELEMENTS`) and sends one Chainlit message with inline cards.
31. **`APP->>APP: transcript += ...`** — `src/ui/app.py` lines 101-104. Grows the rolling transcript (cross-agent memory for the next turn) and persists `state`/`transcript` back to `cl.user_session`.
```
