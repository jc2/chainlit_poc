# Orchestration event flow (OrchestratorRunner)

Flow diagram of the internals of `OrchestratorRunner.run()`: how the main orchestrator runs the turn logic (asynchronously via queues) and channels the sub-streams of agents (`agent.iter()`) and EHR MCP tools into event types from `src/core/events.py`.

```mermaid
flowchart TD
    Start([OrchestratorRunner.run]) --> YieldRS[yield RunStarted]
    YieldRS --> InitState[Load OrchestrationState]
    InitState --> Queue[Create asyncio.Queue & event_sink]
    Queue --> BuildCtx[Build TurnContext with event_sink]
    BuildCtx --> Fork[Start concurrent background task: driver]
    
    subgraph BF["Background driver task"]
        RunTurn[run_turn input_dto ctx]
        RunTurn --> RunTNodes[Sequential Agent runs or deterministic routing]
        RunTNodes --> StreamOnce[_run_agent_streaming_once]
        
        StreamOnce --> StreamLoop{Next streaming node}
        StreamLoop -->|is_model_request_node| MR[Thinking/Reasoning loops]
        StreamLoop -->|is_call_tools_node| TL[Tool execution loops]
        StreamLoop -->|Done| EndAgent[Return DTO result]
        
        MR --> emitReasoning[Sink event: ReasoningStarted / ReasoningDelta / ReasoningFinished]
        TL --> emitTool[Sink event: ToolStarted / ToolFinished]
        
        emitReasoning --> SinkPush[queue.put event]
        emitTool --> SinkPush
        
        RunTurn -.->|Handoff / Milestone / Escalation| emitOrch[Sink event: Handoff / MilestoneCard / Escalation]
        emitOrch --> SinkPush
    end
    
    Fork --> ReaderLoop{Get event from queue}
    ReaderLoop -->|event != Sentinel| YieldEv[yield event]
    YieldEv --> ReaderLoop
    
    ReaderLoop -->|Sentinel| DriverCheck{Driver Succeeded?}
    
    BF --> Sentinel[queue.put _SENTINEL]
    
    DriverCheck -->|No: Error| YieldFail[yield RunFailed error]
    YieldFail --> End([End stream])
    
    DriverCheck -->|Yes: Succeeded| StateApply[Persist results: out.apply_to state]
    StateApply --> CalcCost[pricing.estimate_cost]
    CalcCost --> BuildMet[_build_metrics]
    BuildMet --> YieldFin[yield RunFinished response_text metrics]
    YieldFin --> End
```

## Code references by step

- **`OrchestratorRunner.run` (entry)**: src/agent/orchestrator_runner.py line 102 (`async def run(...)`). Receives `user_message`, `history` (unused, since memory lives structured in the isolated session), `options` and `state`.
- **`yield RunStarted`**: src/agent/orchestrator_runner.py line 109. Emits `RunStarted(model=options.model)`.
- **`Load OrchestrationState`**: src/agent/orchestrator_runner.py line 111. Extracts or initializes the persistent Sticky Routing properties and the binary message lists of the specialists' isolated sessions.
- **`Create asyncio.Queue & event_sink`**: src/agent/orchestrator_runner.py lines 113-116. Creates a local event queue and registers the async `sink` callback that enqueues each emitted event.
- **`Build TurnContext with event_sink`**: src/agent/orchestrator_runner.py lines 122-138. Packs the model, the LLM and tool settings, the `sink` callback, the `UsageAcc` token accumulator and the turn's shared clock/transcript into a unified channel for the sub-agents.
- **`Start concurrent background task: driver`**: src/agent/orchestrator_runner.py lines 144-155 (`driver()` 144, `asyncio.create_task` 155). Launches the thread as a non-blocking async task running `driver()` concurrently.
- **`run_turn input_dto ctx`**: src/orchestration/orchestrator.py lines 226-254. Wakes up the main serializable orchestrator; wraps `_drive_turn` in a try/except that escalates to a human on failure (`_handle_runtime_error`, 789) instead of breaking the turn.
- **`Sequential Agent runs / deterministic routing`**: src/orchestration/orchestrator.py lines 257-309 (`_drive_turn`) and 312 (`_classify_and_dispatch`). Runs the sequential logic of Identification, pending-gate, Context Assembler, Triage and Specialists according to the Sticky Routing state.
- **`_run_agent_streaming_once`**: src/orchestration/streaming.py lines 224-320. Runs each sub-agent (`agent.iter()`) and processes its nodes sequentially. The retry policy lives in `run_agent_streaming` (169).
- **`Thinking/Reasoning loops`**: src/orchestration/streaming.py lines 259-284 (`is_model_request_node`). Listens to Anthropic Claude's reasoning threads and progressively emits `ReasoningStarted`, `ReasoningDelta` and `ReasoningFinished` to the queue.
- **`Tool execution loops`**: src/orchestration/streaming.py lines 287-315 (`is_call_tools_node`). Intercepts the MCP tool calls toward EHREngine, emitting `ToolStarted` and `ToolFinished` with their parameters.
- **`Sink event: Handoff / MilestoneCard / Escalation`**: `ctx.emit(...)` throughout the orchestrator — Handoff in `_drive_turn` (293-309) and `_classify_and_dispatch` (320-372); MilestoneCard in `_identify` (392-401) and `_route_to_specialist` (502-558); Escalation/card in `_handle_escalation` (743-786), `_emit_escalation_card` (716) and the pending-gate `_check_pending` (861-880).
- **`ReaderLoop`**: src/agent/orchestrator_runner.py lines 156-163. Main-thread loop that reads from the async queue to `yield` directly and progressively to the UI feed until it receives the `_SENTINEL`.
- **`queue.put _SENTINEL`**: src/agent/orchestrator_runner.py line 151. Adds the exit flag in the driver task's `finally` clause to signal the termination of the internal background thread.
- **`yield RunFailed error`**: src/agent/orchestrator_runner.py lines 165-167. On unexpected failures not caught (not even by the deterministic escalation), emits the failure event.
- **`Persist results: out.apply_to state`**: src/agent/orchestrator_runner.py line 172. Applies the changes committed by the turn (identity, Sticky Routing lock and isolated histories) back to the session's persistent object.
- **`pricing.estimate_cost`**: src/agent/orchestrator_runner.py line 81 (inside `_build_metrics`) and `_cost_total` 188. Estimates the monetary charges from the global parameterized matrix.
- **`_build_metrics`**: src/agent/orchestrator_runner.py lines 76-100. Builds the consolidated `TurnMetrics` report, breaking down input, output and reasoning tokens, recorded latency and MCP execution count.
- **`yield RunFinished response_text metrics`**: src/agent/orchestrator_runner.py line 184. Dispatches the final event, closing the streaming cycle and refreshing the user feed interfaces.

## Design notes

- **Decoupled thread mapping**: Pydantic AI has no direct concept of async queues for streaming graphs across several agents in a synchronous orchestration. The solution in `OrchestratorRunner` separates the execution of the synchronous orchestration logic from the async consumption, fully isolating the business logic from the UI.
- **Context variable management**: Since multiple requests and tool interactions happen within a single turn, the mutable `UsageAcc` accumulator travels across the runs, consolidating the token charges progressively.
- **Functional independence**: The conversion of internal events (like `PartStartEvent`) to the contract interface happens end to end without relying on external dependencies, which allows migrating or coupling new architectures without modifying the final contract.
- **Two levels of error handling**: The diagram's `DriverCheck → RunFailed` is the last resort. Before reaching it, `run_turn` wraps `_drive_turn` in a try/except (`_handle_runtime_error`): transient provider failures (429/5xx/timeout, via `resilience.is_retryable`) ask the patient to retry while keeping the lock, and genuine failures escalate to a human deterministically. `RunFailed` is only emitted if even that escalation filing fails and re-raises.
