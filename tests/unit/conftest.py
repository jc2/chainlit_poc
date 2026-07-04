"""Shared fixtures for the orchestrator unit tests.

The orchestrator now makes deterministic EHR MCP calls (``check_pending_escalation``
before routing, ``report_human_escalation`` as an escalation fallback). These tests
run with NO MCP server, so by default we stub the single MCP boundary
(``orch.call_ehr_tool``) to "no pending case" + a fake created escalation. Tests
that exercise the escalation/pending paths override ``orch.call_ehr_tool`` directly.
"""

from __future__ import annotations

import pytest

import src.orchestration.orchestrator as orch

NO_PENDING = {"has_pending": False, "pending_count": 0, "cases": []}
FAKE_ESCALATION = {
    "success": True,
    "escalation_id": "ESC-TEST",
    "status": "NEW",
    "view_url": "https://ehr.test/escalations/ESC-TEST",
}


@pytest.fixture(autouse=True)
def stub_ehr_calls(monkeypatch):
    async def _default_call(tool_name, args, patient_id=None):
        if tool_name == "check_pending_escalation":
            return dict(NO_PENDING)
        if tool_name == "report_human_escalation":
            return dict(FAKE_ESCALATION)
        return {}

    monkeypatch.setattr(orch, "call_ehr_tool", _default_call)
    return _default_call
