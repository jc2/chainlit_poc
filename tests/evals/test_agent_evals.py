"""Simulated-user evals: success-rate gates per persona (pydantic-evals).

Each persona plays EVERY scenario the live seed supports (identification is
part of every conversation), the result is graded by deterministic checks +
an LLM judge, and the persona passes when its success rate clears its bar:

    easy    cooperative, gives everything asked  -> >= 95% by default
    erratic vague, one fact at a time, typos     -> >= 85% by default

Knobs (env):
    EVALS_REPEAT       how many times each scenario is played (default 1).
                       Success rates are only statistically meaningful with
                       repeat >= 3; keep 1 for a cheap smoke signal.
    EVALS_CONCURRENCY  parallel conversations (default 1: scenarios share the
                       live EHR seed and the per-patient escalation gate, so
                       serial is the safe default).
    EVALS_EASY_MIN / EVALS_ERRATIC_MIN  override the success-rate bars.

Run with:  make test-evals   (RUN_EVALS=1 pytest tests/evals -v -s)
"""

from __future__ import annotations

import os

import pytest
from pydantic_evals import Case, Dataset

from tests.evals.conftest import requires_env, requires_evals
from tests.evals.evaluators import ConversationChecks, conversation_judge
from tests.evals.harness import ConversationResult, Scenario, build_scenarios, run_conversation
from tests.evals.personas import EASY_USER, ERRATIC_USER, Persona

pytestmark = [pytest.mark.evals, requires_evals, requires_env]

REPEAT = max(1, int(os.getenv("EVALS_REPEAT", "1")))
CONCURRENCY = max(1, int(os.getenv("EVALS_CONCURRENCY", "1")))


def _threshold(env_var: str, persona: Persona) -> float:
    return float(os.getenv(env_var, str(persona.min_success_rate)))


async def _persona_success_rate(persona: Persona) -> float:
    """Play every scenario as this persona and return the fraction of
    conversations where ALL assertions (deterministic + judge) passed."""
    scenarios = await build_scenarios()
    if not scenarios:
        pytest.skip("the live EHR seed supports no eval scenario right now")

    dataset = Dataset[Scenario, ConversationResult](
        name=f"agent-evals-{persona.name}",
        cases=[Case(name=s.name, inputs=s) for s in scenarios],
        evaluators=[ConversationChecks(), conversation_judge()],
    )

    async def task(scenario: Scenario) -> ConversationResult:
        return await run_conversation(scenario, persona)

    report = await dataset.evaluate(
        task,
        name=f"agent-evals-{persona.name}",
        repeat=REPEAT,
        max_concurrency=CONCURRENCY,
        progress=False,
    )
    report.print(include_input=False, include_output=False)

    total = len(report.cases) + len(report.failures)
    passed = sum(
        1
        for case in report.cases
        if all(bool(a.value) for a in case.assertions.values())
    )
    for failure in report.failures:  # crashed conversations count as failures
        print(f"[task failure] {failure.name}: {failure.error_message}")
    return passed / total if total else 0.0


async def test_easy_user_meets_success_rate():
    """The ideal patient: the agent should succeed on ~every conversation."""
    rate = await _persona_success_rate(EASY_USER)
    threshold = _threshold("EVALS_EASY_MIN", EASY_USER)
    assert rate >= threshold, (
        f"easy-user success rate {rate:.0%} is below the {threshold:.0%} bar"
    )


async def test_erratic_user_meets_success_rate():
    """The confused patient: some failures are tolerated, most must succeed."""
    rate = await _persona_success_rate(ERRATIC_USER)
    threshold = _threshold("EVALS_ERRATIC_MIN", ERRATIC_USER)
    assert rate >= threshold, (
        f"erratic-user success rate {rate:.0%} is below the {threshold:.0%} bar"
    )
