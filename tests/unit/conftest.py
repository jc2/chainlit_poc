"""Shared fixtures for the orchestrator unit tests.

The orchestrator makes deterministic MCP calls on two boundaries: the EHR
(``check_pending_escalation`` before routing) and CollaborationWorkflow
(``start_workflow_instance`` as the escalation fallback). These tests run with
NO MCP servers, so by default we stub both boundaries to "no pending case" + a
fake created escalation-workflow instance. Tests that exercise the
escalation/pending paths override the stubs directly.
"""

from __future__ import annotations

import pytest

import src.orchestration.orchestrator as orch
from src.orchestration.contracts import ESCALATION_WORKFLOW

NO_PENDING = {"has_pending": False, "pending_count": 0, "cases": []}
FAKE_INSTANCE = {
    "instance_id": 42,
    "template": ESCALATION_WORKFLOW,
    "version": 1,
    "status": "RUNNING",
}


@pytest.fixture(autouse=True)
def stub_mcp_calls(monkeypatch):
    async def _default_ehr_call(tool_name, args, patient_id=None):
        if tool_name == "check_pending_escalation":
            return dict(NO_PENDING)
        return {}

    async def _default_start_workflow(workflow_name, inputs, label=""):
        return dict(FAKE_INSTANCE)

    monkeypatch.setattr(orch, "call_ehr_tool", _default_ehr_call)
    monkeypatch.setattr(orch, "start_workflow_instance", _default_start_workflow)
    return _default_ehr_call
