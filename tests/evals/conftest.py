"""Gating and determinism knobs for the simulated-user evals.

The evals drive FULL live conversations (simulated-user LLM + every agent +
both MCPs) and grade them with an LLM judge, so they are the most expensive
suite in the repo. They only run when EXPLICITLY requested:

    make test-evals            # sets RUN_EVALS=1
    RUN_EVALS=1 pytest tests/evals -v -s

Determinism: evals force the APP's sampling temperature to 0 (the simulated
user and the judge already run at temperature 0 with a fixed seed, see
tests/evals/llm.py). This must happen BEFORE anything imports src.config,
because get_settings() caches the environment on first use.
"""

from __future__ import annotations

import os

import pytest

RUN_EVALS = os.getenv("RUN_EVALS", "").strip().lower() in {"1", "true", "yes"}

if RUN_EVALS:
    # Before the tests.integration.live import below: that module calls
    # get_settings() at import time, freezing the environment.
    os.environ.setdefault("LLM_TEMPERATURE", "0.0")

from tests.integration.live import (  # noqa: E402
    SEED_PATIENTS,
    has_open_escalation,
    requires_env,
    resolve_open_escalations,
)

requires_evals = pytest.mark.skipif(
    not RUN_EVALS,
    reason="simulated-user evals only run with RUN_EVALS=1 (full live conversations; cost $$)",
)


@pytest.fixture(autouse=True)
async def clean_escalation_gate():
    """Same guarantee as the integration suite: a leftover open case makes the
    pending gate block that patient in EVERY conversation, so verify — and
    auto-resolve — before each eval test."""
    if not RUN_EVALS:
        yield
        return
    dirty = [s.patient_id for s in SEED_PATIENTS if await has_open_escalation(s.patient_id)]
    if dirty:
        resolve_open_escalations(*dirty)
        for patient_id in dirty:
            if await has_open_escalation(patient_id):
                pytest.skip(
                    f"{patient_id} has an open escalation case that could not be auto-resolved"
                )
    yield


__all__ = ["requires_env", "requires_evals", "RUN_EVALS"]
