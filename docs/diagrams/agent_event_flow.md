# Orchestration event flow

Flow diagram of the internals of `run_turn` / `_drive_turn`: how the deterministic
orchestrator decides who handles a turn, how it interprets each agent's typed
result (the A2A Universal Handler), and how the Sticky-Routing lock, the
pending-escalation gate, and the runtime-error handler interact. This replaces
the legacy `OrchestratorRunner.run()` / `asyncio.Queue` design that existed on
`main`/`langgraph`; on `simple_flow` the flow is a plain `async def` with no
streaming queue.

```mermaid
flowchart TD
    Start([run_turn: message, state, ctx]) --> Span[logfire.span turn]
    Span --> Drive["_drive_turn(state, message, ctx)"]
    Drive --> Capture["_capture_demographics(state)"]
    Capture --> Pending{"_check_pending(state, ctx)<br/>call_ehr_tool check_pending_escalation"}

    Pending -- "has_pending = true" --> Block["Drop sticky lock<br/>add escalation card PENDING<br/>return _PENDING_BLOCK_MESSAGE"]
    Pending -- "no pending / check failed" --> IdGate{"state.patient_id<br/>is None?"}

    IdGate -- "unidentified" --> Identify["_identify(state, message, ctx)<br/>identification_agent (UNSCOPED MCP)"]
    Identify --> IdResult{"isinstance(result)"}
    IdResult -- "PatientIdentified" --> SetId["state.patient_id = patient_code<br/>add 'patient' card"]
    IdResult -- "NeedsHumanEscalation" --> Esc["_handle_escalation<br/>start human-escalation-triage workflow + card"]
    IdResult -- "NeedMoreInfo" --> Clarif["return clarification_question"]
    SetId --> Reply
    Esc --> Reply
    Clarif --> Reply

    IdGate -- "identified" --> Lock{"state.active_intent<br/>is None?"}
    Lock -- "no lock" --> Classify["_classify_and_dispatch(state, message, ctx)"]
    Lock -- "sticky lock" --> StickyRoute["_route_to_specialist(state, message, ctx,<br/>allow_redirect=True)"]

    Classify --> Billing{"looks_like_billing_question(message)"}
    Billing -- "yes (fast-path)" --> SetBilling["state.active_intent = BILLING_QUESTION"]
    SetBilling --> RouteSpec["_route_to_specialist(state, message, ctx)"]
    Billing -- "no" --> Triage["process_triage_message<br/>(router-only, NO tools)"]
    Triage --> TriageResult{"isinstance(result)"}
    TriageResult -- "NeedMoreInfo" --> Clarif
    TriageResult -- "NeedsHumanEscalation<br/>urgency > 3" --> Esc
    TriageResult -- "TriageResult" --> SetIntent["state.active_intent = result.intent<br/>build transition_message"]
    SetIntent --> RouteSpec

    RouteSpec --> Handler["_specialist_handlers().get(intent)"]
    StickyRoute --> Handler
    Handler -- "None (OTHER / small talk)" --> SmallTalk["release lock<br/>return _SMALLTALK_OR_UNSUPPORTED_MESSAGE"]
    Handler -- "wired specialist" --> RunSpec["run process_*_message<br/>(patient-scoped MCP + run_agent)"]
    RunSpec --> A2A{"A2A Universal Handler<br/>isinstance(result)"}

    A2A -- "OutOfScope" --> Release1["release lock"]
    Release1 --> Redirect{"allow_redirect?"}
    Redirect -- "yes (sticky)" --> Classify
    Redirect -- "no" --> SmallTalk
    A2A -- "NeedMoreInfo" --> KeepLock1["keep lock + history<br/>return clarification_question"]
    A2A -- "SlotsOffered" --> KeepLock2["keep lock + history<br/>return patient_reply"]
    A2A -- "NeedsHumanEscalation" --> Release2["release lock"] --> Esc
    A2A -- "Terminal DTO" --> Release3["release lock"]
    Release3 --> Card{"which terminal?"}
    Card -- "AppointmentBooked" --> CardAppt["add 'appointment' card"]
    Card -- "RefillApproved" --> CardRefillA["add 'refill' card APPROVED"]
    Card -- "RefillPendingReview" --> CardRefillP["add 'refill' card PENDING"]
    Card -- "BillingInfo" --> CardCost["add 'cost' card"]
    Card -- "WorkflowStarted" --> CardWf["add 'workflow' card<br/>(offline delegation)"]
    Card -- "SchedulingFailed / RefillDenied" --> NoCard["no card"]
    CardAppt --> ReturnReply["return result.patient_reply"]
    CardRefillA --> ReturnReply
    CardRefillP --> ReturnReply
    CardCost --> ReturnReply
    CardWf --> ReturnReply
    NoCard --> ReturnReply

    KeepLock1 --> Reply
    KeepLock2 --> Reply
    SmallTalk --> Reply
    ReturnReply --> Reply

    Reply["reply = _drive_turn(...)"]
    Reply --> TurnResult(["TurnResult(reply, ctx.cards)"])

    Drive -.->|"raises Exception"| RuntimeErr["_handle_runtime_error(state, ctx, exc)"]
    RuntimeErr --> Retryable{"is_retryable(exc)?"}
    Retryable -- "yes (transient)" --> TransientMsg["return _RUNTIME_TRANSIENT_MESSAGE<br/>keep sticky lock"]
    Retryable -- "no (real failure)" --> FileEsc["_file_escalation + escalation card<br/>return _RUNTIME_ESCALATION_MESSAGE"]
    TransientMsg --> Reply
    FileEsc --> Reply
```

## Step-by-step code references

- **`Start: run_turn(message, state, ctx)`** — `src/orchestration/orchestrator.py` lines 146-168. Public entry point; mutates `state` in place and returns a `TurnResult`.
- **`logfire.span turn`** — `src/orchestration/orchestrator.py` lines 153-157. Opens a Logfire span tagged with `patient_id` and `active_intent` so the whole turn is one trace.
- **`_drive_turn(state, message, ctx)`** — `src/orchestration/orchestrator.py` lines 171-205. The inner driver; any exception it raises propagates to `run_turn`'s try/except → `_handle_runtime_error`.
- **`_capture_demographics(state)`** — `src/orchestration/orchestrator.py` lines 183 and 514-519. Merges demographics from `id_history` into `state.demographics` for later escalation filing.
- **`_check_pending(state, ctx)`** — `src/orchestration/orchestrator.py` lines 185/192 and 648-685. Calls `call_ehr_tool("check_pending_escalation", ...)`; on failure it logs and returns `None` (never blocks the patient on a check failure).
- **`has_pending = true` → block** — `src/orchestration/orchestrator.py` lines 670-685. Drops any sticky lock, adds an `escalation` card with `status="PENDING"`, returns `_PENDING_BLOCK_MESSAGE` (83-91).
- **`IdGate: state.patient_id is None?`** — `src/orchestration/orchestrator.py` lines 196-204. The identification gate: unidentified patients always go to `_identify`.
- **`_identify(state, message, ctx)`** — `src/orchestration/orchestrator.py` lines 248-279. Runs `process_identification_message` (`src/orchestration/identification_agent.py` lines 95-105) with an UNSCOPED MCP toolset.
- **`PatientIdentified`** — `src/orchestration/orchestrator.py` lines 251-266. Sets `state.patient_id`, builds the patient summary (`_extract_identify_result` 431 + `_identification_summary` 447), adds a `patient` card.
- **`NeedsHumanEscalation` (shared handler)** — `src/orchestration/orchestrator.py` (`_handle_escalation`). Ensures the case really exists as a CollaborationWorkflow `human-escalation-triage` instance (agent-driven, with a deterministic fallback in `_file_escalation` that calls `start_workflow_instance`) and adds an `escalation` card — its id is the workflow instance id; offline cases have no public URL.
- **`NeedMoreInfo`** — `src/orchestration/orchestrator.py` lines 271-272. Returns `clarification_question` to keep collecting demographics.
- **`Lock: state.active_intent is None?`** — `src/orchestration/orchestrator.py` lines 197-201. Sticky Routing: a set lock skips triage and goes straight to the specialist.
- **`_classify_and_dispatch(state, message, ctx)`** — `src/orchestration/orchestrator.py` lines 207-246. The un-locked routing entry point.
- **`looks_like_billing_question(message)`** — `src/orchestration/triage_agent.py` lines 49-51 + `src/orchestration/orchestrator.py` lines 211-214. High-precision regex fast-path that sets `active_intent = BILLING_QUESTION` and skips the triage LLM call.
- **`process_triage_message`** — `src/orchestration/triage_agent.py` `process_triage_message` (lines ~190-200). Router-only agent (no MCP tools); `_require_router_discipline` blocks billing answers and fabricated costs.
- **`TriageResult` → `SetIntent`** — `src/orchestration/orchestrator.py` lines 236-246. Sets `state.active_intent` and builds a `transition_message` (Context Seeding: symptoms, urgency, specialty — NOT the triage transcript).
- **`_route_to_specialist`** — `src/orchestration/orchestrator.py` lines 296-429. The A2A Universal Handler: dispatches to the specialist and interprets its typed result.
- **`_specialist_handlers().get(intent)`** — `src/orchestration/orchestrator.py` lines 281-294. The intent → `process_*` map (built at call time so tests can monkeypatch). `OTHER` has no entry → small-talk branch.
- **`None (OTHER / small talk)`** — `src/orchestration/orchestrator.py` lines 316-318. Releases the lock and returns `_SMALLTALK_OR_UNSUPPORTED_MESSAGE` (113-119).
- **`run process_*_message`** — `src/orchestration/specialists.py` `process_scheduling_message` (195), `process_refill_message` (273), `process_billing_message` (334), `process_clinical_triage_message` (418). Each opens a patient-scoped MCP session and runs through `run_agent`.
- **`A2A: OutOfScope`** — `src/orchestration/orchestrator.py` lines 326-335. Releases the lock; on a sticky turn (`allow_redirect=True`) re-triages the SAME message via `_classify_and_dispatch`; otherwise returns small-talk.
- **`A2A: NeedMoreInfo`** — `src/orchestration/orchestrator.py` lines 337-339. Keeps the lock + specialist history; returns `clarification_question`.
- **`A2A: SlotsOffered`** — `src/orchestration/orchestrator.py` lines 340-345. Keeps the lock + history (the offered slots live in the agent's history); returns `patient_reply`.
- **`A2A: NeedsHumanEscalation`** — `src/orchestration/orchestrator.py` lines 346-351. Releases the lock and delegates to `_handle_escalation`.
- **`A2A: Terminal DTO`** — `src/orchestration/orchestrator.py` lines 353-429. Releases the lock, emits the matching milestone card, and returns `result.patient_reply`.
- **`Card: AppointmentBooked`** — `src/orchestration/orchestrator.py` lines 359-372. Adds an `appointment` card (doctor_name, specialty, date, time, provider_id, view_url).
- **`Card: RefillApproved`** — `src/orchestration/orchestrator.py` lines 373-383. Adds a `refill` card with `status="APPROVED"`.
- **`Card: RefillPendingReview`** — `src/orchestration/orchestrator.py` lines 384-395. Adds a `refill` card with `status="PENDING"`, `reason`, `is_controlled_substance`.
- **`Card: BillingInfo`** — `src/orchestration/orchestrator.py` lines 396-405. Adds a `cost` card (estimated_cost, currency, specialty, coverage_details).
- **`SchedulingFailed / RefillDenied`** — `src/orchestration/orchestrator.py` lines 407-429. No card; returns `result.patient_reply`.
- **`_handle_runtime_error(state, ctx, exc)`** — `src/orchestration/orchestrator.py` lines 162 and 617-646. Catches any exception that escaped `_drive_turn`.
- **`is_retryable(exc)`** — `src/orchestration/agent_common.py` lines 129-139. Transient provider blips (timeout/429/5xx/overloaded) are NOT a reason to file a human case: returns `_RUNTIME_TRANSIENT_MESSAGE` and keeps any sticky lock so the flow resumes.
- **`_file_escalation + escalation card`** — `src/orchestration/orchestrator.py` lines 633-646. Genuine failures escalate to a human (deterministic filing + card); returns `_RUNTIME_ESCALATION_MESSAGE`.
- **`TurnResult(reply, ctx.cards)`** — `src/orchestration/orchestrator.py` line 168. Packs the patient-facing reply and the milestone cards for the UI.
