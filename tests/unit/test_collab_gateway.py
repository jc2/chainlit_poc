"""Unit tests for the CollaborationWorkflow trusted gateway
(``_process_collab_call``): username injection, payload repair, and turning the
server's ok=false results into ModelRetry corrective feedback.

No MCP server: the underlying call_tool is faked.
"""

from __future__ import annotations

import pytest
from pydantic_ai import ModelRetry

from src.config import get_settings
from src.orchestration.agent_common import (
    _normalize_start_workflow_args,
    _process_collab_call,
)

OK_RESULT = {"ok": True, "instance": {"instance_id": 7, "template": "medication-refill-review"}}


def _fake_call(result, captured: dict):
    async def call_tool(name, args, *, metadata=None):
        captured["name"] = name
        captured["args"] = args
        return result

    return call_tool


# ---------------------------------------------------------------------------
# Username injection (trusted channel)
# ---------------------------------------------------------------------------
async def test_gateway_overrides_username_with_the_configured_identity():
    captured: dict = {}
    await _process_collab_call(
        None, _fake_call(OK_RESULT, captured), "list_workflows", {"username": "spoofed-user"}
    )
    assert captured["args"]["username"] == get_settings().collab_username


# ---------------------------------------------------------------------------
# start_workflow payload repair
# ---------------------------------------------------------------------------
def test_normalize_folds_dot_notation_and_stray_top_level_fields():
    fixed = _normalize_start_workflow_args(
        {
            "username": "agent-health-tech",
            "name": "medication-refill-review",
            "version": 1,
            "inputs.patient_code": "PAT-001",  # dot-notation
            "prescription_id": "RX-9",  # stray top-level workflow field
            "inputs": {"medication": "Lisinopril 10mg"},
        }
    )
    assert fixed["inputs"] == {
        "patient_code": "PAT-001",
        "prescription_id": "RX-9",
        "medication": "Lisinopril 10mg",
    }
    # Control args stay top-level.
    assert fixed["name"] == "medication-refill-review"
    assert "prescription_id" not in fixed


def test_normalize_parses_a_json_string_inputs():
    fixed = _normalize_start_workflow_args(
        {"name": "x", "version": 1, "inputs": '{"patient_code": "PAT-001"}'}
    )
    assert fixed["inputs"] == {"patient_code": "PAT-001"}


async def test_gateway_repairs_the_payload_before_calling_the_server():
    captured: dict = {}
    await _process_collab_call(
        None,
        _fake_call(OK_RESULT, captured),
        "start_workflow",
        {"name": "medication-refill-review", "version": 1, "patient_code": "PAT-001"},
    )
    assert captured["args"]["inputs"] == {"patient_code": "PAT-001"}


# ---------------------------------------------------------------------------
# ok=false -> ModelRetry (the model must receive the error as feedback)
# ---------------------------------------------------------------------------
async def test_gateway_turns_ok_false_into_model_retry_with_the_server_details():
    failure = {
        "ok": False,
        "error": "missing required inputs",
        "error_type": "validation_error",
        "details": ["patient_code", "prescription_id", "medication"],
    }
    with pytest.raises(ModelRetry) as exc:
        await _process_collab_call(
            None,
            _fake_call(failure, {}),
            "start_workflow",
            {"name": "medication-refill-review", "version": 1, "inputs": {}},
        )
    message = str(exc.value)
    # The server's own diagnosis reaches the model...
    assert "validation_error" in message and "prescription_id" in message
    # ...along with the correct-shape example and the payload it actually sent.
    assert "inputs" in message and "Do NOT resend" in message


async def test_gateway_passes_ok_true_results_through_unchanged():
    result = await _process_collab_call(
        None,
        _fake_call(OK_RESULT, {}),
        "start_workflow",
        {"name": "medication-refill-review", "version": 1, "inputs": {"patient_code": "P"}},
    )
    assert result == OK_RESULT


async def test_gateway_does_not_retry_non_dict_or_ok_true_free_results():
    # A tool result without the ok envelope must never trip the retry path.
    assert await _process_collab_call(
        None, _fake_call("plain text", {}), "get_workflow_status", {"instance_id": 1}
    ) == "plain text"


# ---------------------------------------------------------------------------
# Workflow catalog: required-inputs pre-flight + start_workflow schema rewrite
# ---------------------------------------------------------------------------
REFILL_TEMPLATE = {
    "version": 1,
    "inputs": {
        "patient_code": {"type": "string", "required": True, "description": None},
        "prescription_id": {"type": "string", "required": True, "description": None},
        "medication": {"type": "string", "required": True, "description": None},
    },
}


@pytest.fixture
def seeded_workflow_catalog(monkeypatch):
    import src.orchestration.agent_common as ac

    monkeypatch.setattr(
        ac, "_workflow_catalog", {"medication-refill-review": dict(REFILL_TEMPLATE)}
    )


async def test_gateway_preflight_rejects_missing_required_inputs(seeded_workflow_catalog):
    async def _must_not_reach_server(name, args, *, metadata=None):
        raise AssertionError("the server must not be called with missing required inputs")

    with pytest.raises(ModelRetry) as exc:
        await _process_collab_call(
            None,
            _must_not_reach_server,
            "start_workflow",
            {"name": "medication-refill-review", "version": 1, "inputs": {"patient_code": "P"}},
        )
    message = str(exc.value)
    # Only the truly missing fields are listed (patient_code was provided).
    assert "prescription_id" in message and "medication" in message
    assert "['prescription_id', 'medication']" in message


async def test_gateway_preflight_lets_complete_calls_through(seeded_workflow_catalog):
    captured: dict = {}
    await _process_collab_call(
        None,
        _fake_call(OK_RESULT, captured),
        "start_workflow",
        {
            "name": "medication-refill-review",
            "version": "1",  # models sometimes send the version as a string
            "inputs": {"patient_code": "P", "prescription_id": "RX", "medication": "M"},
        },
    )
    assert captured["args"]["version"] == 1


async def test_gateway_preflight_skips_unknown_templates(seeded_workflow_catalog):
    # An unknown template must reach the server (its not_found error drives the
    # retry), not be blocked by a catalog miss.
    captured: dict = {}
    await _process_collab_call(
        None, _fake_call(OK_RESULT, captured), "start_workflow",
        {"name": "brand-new-workflow", "version": 1, "inputs": {}},
    )
    assert captured["name"] == "start_workflow"


def test_workflow_inputs_schema_declares_the_real_fields(seeded_workflow_catalog):
    from src.orchestration.agent_common import _workflow_inputs_property

    schema = _workflow_inputs_property()
    assert schema is not None and schema["type"] == "object"
    assert set(schema["properties"]) == {"patient_code", "prescription_id", "medication"}
    assert "REQUIRED by 'medication-refill-review'" in schema["properties"]["medication"]["description"]


def test_workflow_inputs_schema_is_none_without_a_cached_catalog(monkeypatch):
    import src.orchestration.agent_common as ac

    monkeypatch.setattr(ac, "_workflow_catalog", {})
    assert ac._workflow_inputs_property() is None
