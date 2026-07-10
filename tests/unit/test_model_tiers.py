"""Unit tests for the model-tier machinery: the tier registry, per-tier model
cache, role resolution and the TurnContext override/session plumbing.

No network: OpenAIChatModel construction is local (requests only happen at
run time).
"""

from __future__ import annotations

from src.orchestration.agent_common import (
    AGENT_MODEL_TIERS,
    ModelTier,
    TurnContext,
    get_model,
    get_model_for_role,
)

# Every role the orchestrator's process_* functions resolve through
# TurnContext.model_for — keep in sync with the callers.
EXPECTED_ROLES = {
    "identification",
    "triage",
    "scheduling",
    "refill",
    "billing",
    "clinical_triage",
    "collaboration",
}


def test_registry_covers_every_llm_agent_role():
    assert set(AGENT_MODEL_TIERS) == EXPECTED_ROLES


def test_models_are_cached_per_tier():
    # Same tier -> the SAME model object (lru_cache); different tiers may or
    # may not share the underlying model id, but each tier caches once.
    assert get_model(ModelTier.TIER_1) is get_model(ModelTier.TIER_1)
    assert get_model(ModelTier.TIER_3) is get_model(ModelTier.TIER_3)


def test_all_tiers_default_to_the_single_configured_model():
    # With no LLM_MODEL_TIER* env vars set, every tier resolves to LLM_MODEL —
    # the one-model setup keeps working with zero configuration.
    names = {get_model(tier).model_name for tier in ModelTier}
    assert len(names) == 1


def test_role_resolution_follows_the_registry():
    for role, tier in AGENT_MODEL_TIERS.items():
        assert get_model_for_role(role) is get_model(tier)
    # Unknown roles fall back to the standard tier instead of crashing.
    assert get_model_for_role("future-agent") is get_model(ModelTier.TIER_2)


def test_turn_context_llm_override_beats_the_registry():
    sentinel = object()
    ctx = TurnContext(llm=sentinel)
    assert ctx.model_for("refill") is sentinel
    # Without an override, the registry decides.
    assert TurnContext().model_for("triage") is get_model(ModelTier.TIER_1)


def test_for_turn_carries_the_session_id():
    ctx = TurnContext.for_turn("user: hola", session_id="sess-123")
    assert ctx.session_id == "sess-123"
    assert TurnContext.for_turn().session_id == ""
    # for_turn resolves NO global model: roles pick their tier lazily.
    assert ctx.llm is None
