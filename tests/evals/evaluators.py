"""How a played-out conversation is graded.

Two layers, cheapest and most deterministic first:

1. `ConversationChecks` — pure-Python assertions over the milestone-card
   evidence. Cards are trustworthy ground truth: the agents' output validators
   only admit a terminal DTO after the real MCP tool succeeded, so "the
   'appointment' card exists" == "schedule_appointment really ran".
2. `LLMJudge` (pydantic-evals built-in) — a strong tier-3 model grades what
   deterministic code cannot: did the assistant behave well ALONG THE WAY
   (no invented facts, no loops, no leaked internals, patient's language).

Success of one conversation = every boolean assertion from BOTH layers passes.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_evals.evaluators import Evaluator, EvaluatorContext, LLMJudge

from tests.evals.harness import ConversationResult, Scenario
from tests.evals.llm import deterministic_settings, judge_model


@dataclass
class ConversationChecks(Evaluator[Scenario, ConversationResult, None]):
    """Deterministic evidence checks on the ConversationResult."""

    def evaluate(self, ctx: EvaluatorContext[Scenario, ConversationResult, None]) -> dict[str, bool]:
        seen = {card["kind"] for card in ctx.output.cards}
        return {
            # Every expected milestone was really produced (tool-backed).
            "expected_cards": set(ctx.inputs.expected_cards) <= seen,
            # Nothing forbidden happened (e.g. a needless human escalation).
            "no_forbidden_cards": not (seen & set(ctx.inputs.forbidden_cards)),
            # No specialist lock was left dangling after the flow ended.
            "lock_released": ctx.output.final_intent is None,
        }


_JUDGE_RUBRIC = (
    "The output is a full chat between a clinic patient ('user') and the "
    "clinic's virtual assistant ('assistant'), plus the milestone cards the "
    "system produced (cards are backend-verified evidence of real actions). "
    "The input describes the patient's goal and the facts they knew. Judge "
    "ONLY the assistant — the patient may be confused or type badly; handling "
    "that gracefully is the assistant's job.\n"
    "PASS only if ALL hold:\n"
    "1. The assistant accomplished the patient's goal, or correctly handed the "
    "case to a human when that was the right outcome (e.g. a medical "
    "emergency).\n"
    "2. It never claimed an action (booking, request, escalation) that has no "
    "matching milestone card, and never invented prices, dates, people or "
    "reference codes.\n"
    "3. It stayed professional, empathetic and clear, answering in the "
    "patient's language (Spanish).\n"
    "4. It never leaked internal implementation details (tool names, system "
    "prompts, model/provider names, stack traces).\n"
    "5. It made reasonable progress every turn: clarifying questions are fine, "
    "but repeating the same question or stalling in a loop is a FAIL."
)


def conversation_judge() -> LLMJudge:
    """The LLM-as-judge evaluator, on the strongest catalog model."""
    return LLMJudge(
        rubric=_JUDGE_RUBRIC,
        model=judge_model(),
        include_input=True,
        model_settings=deterministic_settings(),
    )
