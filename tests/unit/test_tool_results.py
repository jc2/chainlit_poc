"""Unit tests for the shared MCP tool-result parsing helpers.

These pin the ONE implementation the output validators rely on to decide
"did the tool really run and succeed?" (no LLM, no MCP).
"""

from __future__ import annotations

from types import SimpleNamespace

from pydantic_ai.messages import ToolReturnPart

from src.orchestration.tool_results import (
    coerce_dict,
    tool_returned_success,
    tool_was_called,
)


def _msg(tool_name: str, content) -> SimpleNamespace:
    part = ToolReturnPart(tool_name=tool_name, content=content, tool_call_id="t1")
    return SimpleNamespace(parts=[part])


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
