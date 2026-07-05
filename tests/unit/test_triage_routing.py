"""Unit tests for triage billing routing signals and orchestrator fast-path."""

from __future__ import annotations

import src.orchestration.orchestrator as orch
from src.orchestration.contracts import BillingInfo
from src.orchestration.orchestrator import TurnInput, run_turn
from src.orchestration.streaming import TurnContext
from src.orchestration.triage_agent import looks_like_billing_question


def _ctx() -> TurnContext:
    return TurnContext(model=None, model_settings=None, event_sink=None)


def _fake_billing(result):
    async def _impl(*args, **kwargs):
        return result, []

    return _impl


def test_looks_like_billing_question_spanish():
    assert looks_like_billing_question("si, que tan costoso seria esta cita?")
    assert looks_like_billing_question("cuanto cuesta una visita de neurologo")
    assert looks_like_billing_question("what is my copay for cardiology")
    # Common LatAm phrasings for cost questions.
    assert looks_like_billing_question("cuanto vale la consulta?")
    assert looks_like_billing_question("cuanto me sale una cita con dermatologia")
    assert looks_like_billing_question("cuanto tengo que pagar por la visita?")


def test_looks_like_billing_question_negative():
    assert not looks_like_billing_question("quiero ver a un neurologo")
    assert not looks_like_billing_question("el 1 de julio")
    # 'pagar'/'pay' alone is NOT a billing question: this is a cancellation and
    # must go through the triage LLM, not lock the billing specialist.
    assert not looks_like_billing_question("ya no quiero pagar la cita, cancelala")
    assert not looks_like_billing_question("I don't want to pay for that visit, cancel it")


async def test_billing_fast_path_skips_triage(monkeypatch):
    async def _boom(*a, **k):
        raise AssertionError("triage must NOT run on billing keywords")

    monkeypatch.setattr(orch, "process_triage_message", _boom)
    monkeypatch.setattr(
        orch,
        "process_billing_message",
        _fake_billing(
            BillingInfo(
                coverage_details="Neurology specialist visit",
                estimated_cost=75.0,
                specialty="NEUROLOGY",
                patient_reply="Tu copago estimado es $75.",
            )
        ),
    )

    out = await run_turn(
        TurnInput(message="que tan costoso seria esta cita?", patient_id="PAT-005"),
        _ctx(),
    )
    assert "75" in out.response_text
    assert out.active_intent is None  # terminal billing flow releases lock
