# How to read this project — a guided walkthrough

This document teaches you how the clinic assistant works by walking the same
path a patient message walks. It is written for someone learning **agentic
systems**: every section names the pattern being used, why it exists, and the
exact file/function where you can read it.

> Companion diagrams: [architecture](diagrams/architecture.md) ·
> [event flow](diagrams/agent_event_flow.md) ·
> [turn sequence](diagrams/chat_turn_sequence.md)

---

## 1. The 30-second mental model

```
Browser (Chainlit UI)
   │  one message in, one reply out (+ milestone cards)
   ▼
src/ui/app.py               ← thin glue: session state, transcript, telemetry
   ▼
src/orchestration/orchestrator.py   ← DETERMINISTIC Python router (no LLM)
   ▼
LLM agents (Pydantic AI)    ← identification · triage · specialists
   ▼
Two MCP servers:
   • EHREngine (ONLINE): resolve things now — identify, verify, book, estimate
   • CollaborationWorkflow (OFFLINE): delegate what can't be done now —
     refill reviews, human escalations — as workflow instances staff resolve later
```

Three design decisions drive everything else:

1. **The router is code, not a model.** `run_turn` decides *who* handles a
   turn with plain `if`/`isinstance` — cheap, testable, and it can never
   hallucinate a route. LLMs only do what LLMs are good at: natural language
   understanding and tool use *inside* a bounded role.
2. **Agents talk to the router in typed DTOs, never prose.** Every agent
   returns a Pydantic model from a closed union (`contracts.py`). The router
   branches on the *type* of the result — this is the A2A (agent-to-agent)
   contract.
3. **Online first, offline fallback.** Whatever the EHR tools can complete
   in-session gets done now; everything else becomes a CollaborationWorkflow
   instance with a reference id the patient can track.

---

## 2. Life of a turn

Follow one message end-to-end. Files are ordered exactly as execution flows.

### 2.1 The message arrives — `src/ui/app.py`

`on_message` is deliberately boring (a UI should be): it pulls the
per-conversation `SessionState` and rolling `transcript` from the Chainlit
session, builds a `TurnContext`, calls `run_turn`, renders the reply plus one
React card per milestone, and appends the exchange to the transcript.

Two things worth noticing:

- **`TurnContext.for_turn(...)`** (`agent_common.py`) freezes *one clock
  instant* for the whole turn, so every agent resolves "tomorrow" against the
  same "now"; it also carries the transcript and the chat `session_id`.
- **`logfire.set_baggage(session_id=...)`** wraps the turn so *every* span
  produced inside (agent runs, MCP calls, HTTP requests) carries the session
  id — in Logfire you can group a whole conversation by that attribute.

### 2.2 The router decides — `orchestrator.py :: run_turn → _drive_turn`

`_drive_turn` is a short, readable gauntlet of gates:

1. **Pending-case gate** (`_check_pending`): if the identified patient already
   has an open escalation case in the EHR, the flow is blocked — no new
   requests until a human resolves it. Deterministic MCP call, no LLM.
2. **Identity gate**: while `state.patient_id is None`, the only agent that
   runs is the front-desk **identification agent**. There is no login — the
   agent *is* the login (§4).
3. **No lock → classify**: `_classify_and_dispatch` runs a regex fast-path for
   billing questions (`looks_like_billing_question` — deterministic beats LLM
   when precision is high), otherwise the **triage agent** classifies the
   intent.
4. **Lock → sticky routing**: if a specialist already owns the session
   (`state.active_intent` is set), triage is skipped entirely and the message
   goes straight to that specialist (§3).

### 2.3 An agent runs — `agent_common.py :: run_agent`

Every agent goes through the *same* runner: one wall-clock timeout per attempt
(`LLM_RUN_TIMEOUT_S`), retries for transient provider failures (429/5xx/
timeouts) and malformed structured outputs, linear backoff. The retry *policy*
(`is_retryable`, `should_retry_agent_call`) is separate from the retry *loop*
so it can be unit-tested without a model.

Which model runs? Each agent role is mapped to a **model tier**
(`AGENT_MODEL_TIERS`): tier 1 for the tool-less classifier, tier 2 for
tool-calling agents, tier 3 for the safety-critical clinical screen. Which
model id backs each tier is `.env` (`LLM_MODEL_TIER1..3` — all default to
`LLM_MODEL`, so one model still works). `TurnContext.model_for(role)` resolves
it; `ctx.llm` is a global override for tests.

### 2.4 The result comes back typed — `orchestrator.py :: _route_to_specialist`

The **A2A Universal Handler**: one `isinstance` ladder interprets any
specialist's result identically —

| Result type | Meaning | Lock | Side effect |
| --- | --- | --- | --- |
| `NeedMoreInfo` | agent needs another turn with the patient | **kept** | none |
| `SlotsOffered` | patient must pick a slot | **kept** | none |
| `OutOfScope` | topic change — not my specialty | released | message re-triaged same turn |
| `AppointmentBooked`, `BillingInfo`, `RefillApproved`, … | terminal success | released | milestone card |
| `WorkflowStarted` | delegated offline | released | `workflow` card with the instance id |
| `NeedsHumanEscalation` | warm handoff to staff | released | escalation workflow + card |

Terminal DTOs release the sticky lock and emit a **milestone card** — the UI's
proof that something really happened (§5 explains why cards can be trusted).

---

## 3. Delegation and the sticky lock

**Sticky Routing** solves a multi-turn problem: a scheduling flow takes several
messages ("which day?", "the 8:30 one"). Once triage classifies an intent, the
orchestrator *locks* the session to that specialist (`state.active_intent`),
and subsequent messages skip triage. The lock is released by any terminal
outcome — or by the escape hatch:

**`OutOfScope`** is the specialist saying "this message is not mine". The
orchestrator releases the lock and re-runs classification *on the same
message*, so a patient who pivots mid-flow ("olvida la cita — necesito renovar
mi medicamento") lands with the right specialist in the same turn. The redirect
is single-shot (`allow_redirect`) to make loops impossible.

**Context isolation**: identification, triage and the specialist keep *three
separate* message histories (`SessionState.id_history / triage_history /
specialist_history`). No agent sees another's transcript — smaller prompts,
no leaked instructions, and each agent can be reasoned about alone. What they
*do* share is a plain-text rolling `transcript` (last ~20 lines) injected into
every prompt as cheap cross-agent memory ("the appointment we just booked").

**Handoff seeding**: when triage hands off to a specialist it does NOT forward
its chat history. It builds a one-line `transition_message` with the distilled
facts (intent, symptoms, urgency, specialty + the patient's original message).
The specialist starts clean, with exactly what it needs — nothing more.

---

## 4. How patient data is obtained and transmitted

There is no login. Identity is *earned* through the front-desk agent:

1. **Collection** — `identification_agent.py` asks for full name, phone and ID
   number (in the patient's language) until it has all three.
2. **Verification** — it calls the EHR tool `identify_patient(name, phone,
   identification_number)`. Only a `success=true` match yields a patient code.
3. **Enforcement** — an *output validator* (`_require_verified_identity`)
   rejects any `PatientIdentified` produced without a successful tool call in
   the message history. A patient claiming "soy PAT-001" gets nowhere: the
   model literally cannot return a verified identity without the tool.

From then on the code — never the model — owns the identity:

- `state.patient_id` is stored in `SessionState` (server side, per session).
- Every EHR call carries it in the **`X-Patient-Id` HTTP header**
  (`build_ehr_toolset`), a *trusted channel* the LLM cannot touch. The EHR
  server double-checks that tool arguments match the header. If a prompt
  injection convinced the model to pass someone else's id as an argument, the
  server would reject it — this is the **zero-trust identity** pattern.
- The CollaborationWorkflow side has the same pattern with a different
  identity: every call runs as the registered WorkflowUser
  (`agent-health-tech`), injected deterministically by the gateway
  (`_process_collab_call`) — the model's `username` argument is overwritten.
- A **demographics snapshot** (the args of the last `identify_patient` call)
  is kept in `SessionState.demographics` so that escalations filed by *code*
  (when no agent is in the loop) can still tell staff who the patient is.

---

## 5. How each handoff is guaranteed to carry what it claims

This is the most transferable lesson in the repo. LLMs *will* occasionally
claim work they did not do. Three mechanisms make claims impossible to fake:

1. **Closed unions** — each agent's `output_type` is a union of specific DTOs
   (`SchedulingOutput`, `RefillOutput`, ...). Pydantic AI forces the model's
   final answer to validate against one of them. Free-text answers cannot
   reach the router.

2. **Output validators = honest milestones** — before a terminal DTO is
   accepted, a validator checks the *message history* for proof the real tool
   ran and succeeded:
   - `AppointmentBooked` requires a `schedule_appointment` return with
     `success=true` (`_require_real_booking`);
   - `BillingInfo` requires a real `estimate_visit_cost` call;
   - `WorkflowStarted` requires a `start_workflow` return with `ok=true` *for
     that template* (`require_real_workflow_start` — matched by tool-call args
     so a refill start can't impersonate an escalation);
   - `NeedsHumanEscalation` requires the escalation workflow to have really
     started (`require_real_escalation`).
   A failed check raises `ModelRetry`: the framework sends the complaint back
   to the model and demands a corrected answer. So when the UI shows a card,
   the side effect *happened*.

3. **Deterministic fallbacks** — some agents can't file their own escalation
   (triage has no tools; a crashed turn has no agent at all). The orchestrator
   then files it itself: `_file_escalation` builds the `escalation_context`
   bundle from state and calls `start_workflow_instance` directly. Critical
   paths never depend on a model behaving.

The same philosophy covers *inputs*: a workflow can only be started with the
fields its template declares. The agent discovers them via `list_workflows`,
asks the patient (via `NeedMoreInfo`) only for what is genuinely missing, and
the gateway pre-flights required fields before the server is even called.

---

## 6. The two MCPs — online vs offline

**EHREngine** (`http://localhost:8010/mcp/public`) answers *now*: identify,
verify insurance, list slots, book, list prescriptions, check refill status,
estimate costs, check pending escalations. Specialists get a least-privilege
toolbox from the `MCP_TOOLS` registry (`contracts.py`) — the prompt only
advertises the tools that role should use.

**CollaborationWorkflow** (`http://localhost:8020/mcp/workflow-creator`)
answers *later*: it defines workflow **templates** (today:
`medication-refill-review`, `human-escalation-triage`), each declaring the
typed inputs required to start an instance. The agent flow is always:
`list_workflows` → pick template → gather required inputs → `start_workflow`
(all fields nested in the single `inputs` dict) → return `WorkflowStarted`
with the instance id.

**Startup catalog cache** (`load_tool_catalog`): both MCPs' tool lists and the
workflow template schemas are fetched once per process and cached. Uses:
prompts only advertise tools that really exist; drift against `MCP_TOOLS` is
logged; and the workflow input schemas feed the two hardening layers below.

### The trusted gateway — "learning from errors"

`_process_collab_call` (`agent_common.py`) wraps every LLM call to the
CollaborationWorkflow MCP. It teaches three production lessons:

1. **Repair before rejecting.** Weaker models mangle nested-object arguments:
   fields left at the top level, dot-notation keys (`inputs.patient_code`), a
   JSON string instead of a dict, `version` as `"1"`. The gateway folds all of
   those into the correct shape silently — a call that *can* be fixed
   deterministically should never bounce back to the model.
2. **Errors must be feedback, not results.** The server returns failures as a
   normal payload (`{"ok": false, "error": ..., "details": [...]}`). A model
   can — and did — ignore that and loop. The gateway converts it into
   `ModelRetry`, which Pydantic AI feeds back as a *retry prompt* the model
   must answer, enriched with the exact error details, the payload it sent and
   a correct example. `max_retries=4` gives it room to self-correct.
3. **Sometimes the schema is the problem.** Gemini's function-calling (via the
   LiteLLM translation) drops `additionalProperties`, so a free-form `inputs`
   object arrives with NO declared properties — and the model's constrained
   decoding *cannot emit keys the schema doesn't declare*. No prompt fixes
   that. `_CollabToolset.get_tools` rewrites the schema the model sees,
   declaring the union of real template fields (from the cached catalog).
   Lesson: when a model "refuses to learn", check what schema it actually saw.

---

## 7. Failure handling — the three lanes

`run_turn` wraps everything in one try/except that sorts failures into lanes:

1. **Transient** (provider overloaded, timeouts, 429/5xx): already retried
   inside `run_agent`; if still failing, the patient is asked to try again and
   the sticky lock is *kept* so the flow resumes. No human case is filed for
   an infrastructure blip.
2. **Real failure**: a `human-escalation-triage` workflow instance is filed
   deterministically with the full context bundle, an escalation card is
   shown, and the patient gets an honest apology.
3. **Even the escalation failed**: the exception propagates and the UI shows a
   raw error — the one situation where failing loudly beats failing politely.

---

## 8. Observability — reading a conversation in Logfire

Logfire is the app's *only* debugging surface (`src/observability.py`). One
turn = one trace:

```
turn (patient_id, active_intent, session_id)
├── agent run: Identification / Triage / Specialist
│   ├── chat <model>            ← prompts, structured outputs, token usage
│   └── running tool: <tool>    ← MCP calls with args + results
└── routing decisions (handoffs, escalations, pending gate)
```

Every span in a conversation also carries a **`session_id`** attribute
(propagated via Logfire *baggage* from `app.py`), so you can filter or group a
whole chat session across turns — e.g. query `session_id = '...'` in the
Logfire explorer to see one patient conversation end-to-end.

---

## 9. Suggested reading order

| # | File | What to look for |
| --- | --- | --- |
| 1 | `src/orchestration/contracts.py` | the vocabulary: intents, DTOs, unions, card kinds, `MCP_TOOLS`, workflow names |
| 2 | `src/orchestration/orchestrator.py` | `run_turn` → `_drive_turn` → `_route_to_specialist`: the whole control flow in ~200 readable lines |
| 3 | `src/orchestration/agent_common.py` | the shared machinery, in numbered sections: model tiers, the two MCP channels, the trusted gateway, catalog cache, retry policy, tool-result parsing, `run_agent`, prompt policies + validators |
| 4 | `src/orchestration/identification_agent.py` | the smallest complete agent: prompt + toolset + validator |
| 5 | `src/orchestration/triage_agent.py` | a tool-less classifier with router discipline enforced by a validator |
| 6 | `src/orchestration/specialists.py` | five agents sharing one canonical shape; compare their prompts to see role scoping |
| 7 | `src/ui/app.py` | how thin the UI layer stays |
| 8 | `tests/unit/` | executable documentation: each test pins one behavior of the router/contracts/gateway |

A good exercise: pick a unit test (e.g.
`test_out_of_scope_on_sticky_lock_retriages_same_message`) and predict the
code path before reading the implementation.
