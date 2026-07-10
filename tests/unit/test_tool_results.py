"""Unit tests for the shared MCP tool-result parsing helpers.

These pin the ONE implementation the output validators rely on to decide
"did the tool really run and succeed?" (no LLM, no MCP).
"""

from __future__ import annotations

from types import SimpleNamespace

from pydantic_ai.messages import ToolCallPart, ToolReturnPart

from src.orchestration.agent_common import (
    coerce_dict,
    tool_returned_success,
    tool_was_called,
    workflow_started_ok,
)


def _msg(tool_name: str, content) -> SimpleNamespace:
    part = ToolReturnPart(tool_name=tool_name, content=content, tool_call_id="t1")
    return SimpleNamespace(parts=[part])


def _start_workflow_exchange(name: str, content, call_id: str = "t1") -> list:
    """A start_workflow tool-call (with its args) followed by its return."""
    call = ToolCallPart(tool_name="start_workflow", args={"name": name}, tool_call_id=call_id)
    ret = ToolReturnPart(tool_name="start_workflow", content=content, tool_call_id=call_id)
    return [SimpleNamespace(parts=[call]), SimpleNamespace(parts=[ret])]


def test_coerce_dict_handles_dict_json_and_python_repr():
    assert coerce_dict({"success": True}) == {"success": True}
    assert coerce_dict('{"success": true}') == {"success": True}
    # MCP transports sometimes hand back a Python-repr string, not JSON.
    assert coerce_dict("{'success': True}") == {"success": True}
    assert coerce_dict("not a dict") is None


def test_tool_returned_success_parses_every_transport_shape():
    assert tool_returned_success([_msg("schedule_appointment", {"success": True})], "schedule_appointment")
    assert tool_returned_success([_msg("schedule_appointment", '{"success": true}')], "schedule_appointment")
    assert tool_returned_success([_msg("schedule_appointment", "{'success': True}")], "schedule_appointment")


def test_tool_returned_success_rejects_failures_and_other_tools():
    assert not tool_returned_success([_msg("schedule_appointment", {"success": False})], "schedule_appointment")
    assert not tool_returned_success([_msg("schedule_appointment", {"success": True})], "identify_patient")
    assert not tool_returned_success([], "schedule_appointment")


def test_tool_was_called_checks_presence_not_success():
    history = [_msg("estimate_visit_cost", {"estimated_cost": 75.0})]
    assert tool_was_called(history, "estimate_visit_cost")
    assert not tool_was_called(history, "schedule_appointment")


def test_workflow_started_ok_requires_ok_true_for_that_template():
    ok = {"ok": True, "instance": {"instance_id": 7}}
    history = _start_workflow_exchange("human-escalation-triage", ok)
    assert workflow_started_ok(history, "human-escalation-triage")
    # A refill-review start can never be passed off as an escalation.
    assert not workflow_started_ok(history, "medication-refill-review")
    # ok=false (e.g. validation_error) is not a started workflow.
    failed = _start_workflow_exchange("human-escalation-triage", {"ok": False, "error": "bad inputs"})
    assert not workflow_started_ok(failed, "human-escalation-triage")
    assert not workflow_started_ok([], "human-escalation-triage")


def test_workflow_started_ok_falls_back_to_the_instance_payload():
    # No matching tool-call args in the history (e.g. transport dropped them):
    # the template name is read from the returned instance itself.
    ret = _msg(
        "start_workflow",
        {"ok": True, "instance": {"instance_id": 3, "template": "medication-refill-review"}},
    )
    assert workflow_started_ok([ret], "medication-refill-review")
    assert not workflow_started_ok([ret], "human-escalation-triage")
