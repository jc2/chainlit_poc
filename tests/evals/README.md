# Simulated-user evals (pydantic-evals)

End-to-end conversation quality gates for the agent: two simulated patient
personas play real multi-turn chats against the SAME entry point the UI uses
(`run_turn`), and every conversation is graded twice — by deterministic
evidence checks and by an LLM judge — against a per-persona success-rate bar.

```
                 ┌────────────────────────────────────────────┐
 Persona LLM ───►│ harness.run_conversation                   │──► ConversationResult
 (role-plays     │   loop: user msg -> run_turn() -> reply    │      (transcript, cards,
  the patient)   │   stops on cards / user done / max turns   │       state, stop reason)
                 └────────────────────────────────────────────┘
                                                                    │
                     ┌──────────────────────────────┬───────────────┘
                     ▼                              ▼
        evaluators.ConversationChecks    evaluators.conversation_judge (LLMJudge)
        deterministic: milestone cards   tier-3 model grades behavior along the
        == tool-backed ground truth      way (no invented facts, no loops, ...)
                     └──────────────┬───────────────┘
                                    ▼
             success rate per persona >= its bar  (test_agent_evals.py)
```

## The two personas (`personas.py`)

| Persona | Behavior | Bar |
| --- | --- | --- |
| `easy` | Ideal patient: introduces itself with all demographics, answers exactly what is asked, confirms immediately | >= 95% |
| `erratic` | Vague opening, one fact at a time, partial answers, off-topic remarks, deterministic typos | >= 85% |

Both play the same scenarios (`harness.build_scenarios`): scheduling, refill,
billing and an emergency that MUST end in a human escalation. Scenarios start
UNIDENTIFIED, so front-desk identification is part of every conversation, and
their data (payer, bookable date, medication) is DISCOVERED from the live EHR
seed — a scenario the seed cannot support is silently omitted.

## How success is measured

One conversation succeeds when **all** boolean assertions pass:

- `expected_cards` — the scenario's milestone cards were really produced.
  Cards are trustworthy ground truth: the agents' output validators only admit
  a terminal DTO after the real MCP tool succeeded.
- `no_forbidden_cards` — e.g. no needless human escalation.
- `lock_released` — no specialist lock left dangling.
- `LLMJudge` — a tier-3 model checks what code cannot: no invented
  facts/prices/ids beyond the cards, no loops, no leaked internals, Spanish.

The persona's success rate = passing conversations / total conversations
(crashed conversations count as failures), asserted against its bar.

## Determinism strategy (layered)

LLM conversations cannot be made bit-for-bit reproducible, so determinism is
applied where it is possible and measured statistically where it is not:

1. **Deterministic by construction** — `tests/unit/` (mocked agents) stays the
   fast, free, 100%-reproducible base; these evals do not replace it.
2. **Deterministic inputs** — the erratic persona's typos come from
   `personas.garble()` with a per-(persona, scenario) seeded RNG: the same
   misspellings every run, never left to the LLM. Reference-like tokens
   (IDs, phones, dates) are never corrupted.
3. **Deterministic grading first** — milestone-card checks are pure Python;
   the LLM judge only covers what code cannot express.
4. **Pinned sampling** — the app runs at `LLM_TEMPERATURE=0` during evals, and
   the user/judge models run at temperature 0 with a fixed `seed`
   (providers may still ignore the seed; reasoning models ignore temperature).
5. **Statistical gates for the rest** — pass/fail is a success RATE over
   scenarios x `EVALS_REPEAT`, not a brittle per-conversation assert. Rates
   are only meaningful with `EVALS_REPEAT >= 3`.

## Running

```bash
make test-evals                      # RUN_EVALS=1 pytest tests/evals -v -s
EVALS_REPEAT=3 make test-evals       # statistically meaningful rates
EVAL_JUDGE_MODEL=openrouter/opus-4.8 make test-evals
```

Requires the same live environment as the integration suite (LiteLLM proxy +
both MCPs). Never runs implicitly: without `RUN_EVALS=1` the suite skips.

| Knob | Default | Meaning |
| --- | --- | --- |
| `EVALS_REPEAT` | `1` | conversations per scenario |
| `EVALS_CONCURRENCY` | `1` | parallel conversations (serial is safest: shared seed + escalation gate) |
| `EVALS_EASY_MIN` / `EVALS_ERRATIC_MIN` | `0.95` / `0.85` | success-rate bars |
| `EVAL_USER_MODEL` | `vertex/gemini-3.5-flash` | model role-playing the patient |
| `EVAL_JUDGE_MODEL` | `openrouter/glm-5.2` | model grading the conversation |
