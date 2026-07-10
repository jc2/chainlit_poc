"""Everything the LLM agents share, in one place.

New to the repo? Start with docs/walkthrough.md — it explains how these pieces
fit together and in which order to read them.

Reading order for the sections below:
1. LLM wiring          — the one model every agent runs on (LiteLLM proxy).
2. EHR MCP wiring      — how tools reach EHREngine (Zero-Trust X-Patient-Id).
2b. Collaboration MCP  — offline workflows (trusted username injection).
2c. Tool catalog cache — both MCPs' tools, fetched once at startup.
3. Retry policy        — which failures are transient and worth retrying.
4. Tool-result parsing — "did the tool really run and succeed?" helpers.
5. PatientProfile      — the typed deps injected into every agent.
6. TurnContext         — per-turn model/clock/transcript + milestone cards.
7. run_agent           — the single runner (timeout + retries) for all agents.
8. Prompt blocks       — shared clock + rolling-transcript prompt sections.
9. Policies            — cross-agent prompt policies and their validators.
"""

from __future__ import annotations

import ast
import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from enum import Enum
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional

import httpx
import logfire
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.litellm import LiteLLMProvider

from src.config import get_settings
from src.orchestration.contracts import (
    ESCALATION_WORKFLOW,
    MCP_TOOLS,
    MilestoneCard,
    NeedsHumanEscalation,
    WorkflowStarted,
)

# ---------------------------------------------------------------------------
# 1. LLM wiring — every agent runs through the Headroom LiteLLM proxy
#    (default http://localhost:8787), but not necessarily on the SAME model:
#    agents are mapped onto three capability/cost TIERS (see ModelTier and
#    AGENT_MODEL_TIERS below). With no extra env vars all three tiers resolve
#    to LLM_MODEL, so today's one-model setup keeps working unchanged.
# ---------------------------------------------------------------------------
_MAX_TOKENS = 8192

# Connect must fail fast; read is uncapped so long agent runs aren't cut short —
# the wall-clock timeout lives in run_agent (asyncio.wait_for).
_http_client = httpx.AsyncClient(
    timeout=httpx.Timeout(connect=15.0, read=None, write=30.0, pool=10.0)
)


class ModelTier(str, Enum):
    """The three capability/cost levels agents are mapped onto.

    Two independent knobs make this flexible without touching agent code:
    - WHICH MODEL ID backs each tier: ``.env`` (``LLM_MODEL_TIER1..3``, all
      defaulting to ``LLM_MODEL``).
    - WHICH AGENT uses which tier: the ``AGENT_MODEL_TIERS`` registry below.
    """

    TIER_1 = "tier1"  # fast/cheap: classification-style agents with no tools
    TIER_2 = "tier2"  # standard: tool-calling agents (the default workhorse)
    TIER_3 = "tier3"  # strongest: complex / safety-critical flows


# Agent role -> tier: THE single place to decide which model class runs each
# LLM agent. The orchestrator itself has no entry on purpose — it is
# deterministic Python (routing, gates, fallbacks) and never calls a model.
# Rationale per role:
# - triage is a pure classifier with no tools -> cheapest tier is enough.
# - tool-calling agents (identification + most specialists) need reliable
#   function-calling discipline -> standard tier.
# - clinical_triage does the red-flag safety screen AND books visits -> give
#   it the strongest tier (free today, since all tiers default to one model).
AGENT_MODEL_TIERS: Dict[str, ModelTier] = {
    "identification": ModelTier.TIER_2,
    "triage": ModelTier.TIER_1,
    "scheduling": ModelTier.TIER_2,
    "refill": ModelTier.TIER_2,
    "billing": ModelTier.TIER_2,
    "clinical_triage": ModelTier.TIER_3,
    "collaboration": ModelTier.TIER_2,
}


def _proxy_base_url() -> str:
    """Normalize the LiteLLM proxy URL for the OpenAI-compatible client."""
    url = get_settings().litellm_proxy_url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


@lru_cache(maxsize=len(ModelTier))
def get_model(tier: ModelTier = ModelTier.TIER_2) -> OpenAIChatModel:
    """The (cached) Pydantic AI model object backing a tier.

    One `OpenAIChatModel` per tier, built lazily and reused for the whole
    process (models are stateless; the per-turn state lives in message
    histories, never in the model object)."""
    settings = get_settings()
    model_id = {
        ModelTier.TIER_1: settings.llm_model_tier1,
        ModelTier.TIER_2: settings.llm_model_tier2,
        ModelTier.TIER_3: settings.llm_model_tier3,
    }[tier]
    provider = LiteLLMProvider(
        api_base=_proxy_base_url(),
        api_key=settings.litellm_api_key or "litellm-placeholder",
        http_client=_http_client,
    )
    return OpenAIChatModel(model_id, provider=provider)


def get_model_for_role(role: str) -> OpenAIChatModel:
    """Resolve an agent role ("triage", "refill", ...) to its tier's model via
    the AGENT_MODEL_TIERS registry. Unknown roles get the standard tier, so a
    new agent works before anyone remembers to register it."""
    return get_model(AGENT_MODEL_TIERS.get(role, ModelTier.TIER_2))


def build_model_settings() -> OpenAIChatModelSettings:
    """Shared generation settings (every tier uses the same caps for now)."""
    return OpenAIChatModelSettings(
        max_tokens=_MAX_TOKENS, temperature=get_settings().temperature
    )


# ---------------------------------------------------------------------------
# 2. EHR MCP wiring (Zero-Trust identity channel) — the patient identity is
#    injected on a TRUSTED channel, the X-Patient-Id HTTP header, not as an
#    LLM-supplied argument the model could hallucinate or be prompt-injected
#    into. The EHR server enforces that the patient_id a tool operates on
#    matches this header (defense in depth).
# ---------------------------------------------------------------------------
def build_ehr_toolset(patient_id: Optional[str] = None) -> MCPToolset:
    """Build a per-turn EHR toolset (opened/closed via ``async with`` by the
    caller, so each run is a clean, leak-free MCP session).

    When ``patient_id`` is given, the X-Patient-Id header scopes every call to
    that patient. When it is None (the identification step, before we know who
    the patient is), no header is sent -- only ``identify_patient`` is used
    there, which is not patient-scoped.
    """
    headers = {"X-Patient-Id": patient_id} if patient_id else None
    return MCPToolset(get_settings().ehr_mcp_url, headers=headers)


async def call_ehr_tool(
    tool_name: str, args: dict[str, Any], patient_id: Optional[str] = None
) -> Any:
    """Call a single EHR MCP tool deterministically (no LLM).

    Used by the orchestrator for control-flow tools (``check_pending_escalation``)
    and by the integration tests' seed discovery.
    """
    with logfire.span(
        "call_ehr_tool (deterministic)",
        tool_name=tool_name,
        patient_id=patient_id,
        args=args,
    ):
        server = build_ehr_toolset(patient_id)
        return await server.direct_call_tool(tool_name, args)


# ---------------------------------------------------------------------------
# 2b. CollaborationWorkflow MCP wiring — the OFFLINE side. Whatever EHREngine
#     cannot resolve in-session (human escalations, refill reviews, future
#     back-office tasks) is delegated as a workflow instance that staff/bots
#     resolve later. Every LLM call goes through ONE trusted gateway
#     (process_tool_call) that:
#     1. injects the registered WorkflowUser `username` DETERMINISTICALLY (like
#        X-Patient-Id, never an argument the model could hallucinate);
#     2. repairs the malformed start_workflow payload shapes weaker models
#        produce (JSON-string 'inputs', dot-notation, fields left top-level);
#     3. converts the server's structural failures ({"ok": false, ...}) into
#        ModelRetry, so the error comes back to the model as MANDATORY
#        corrective feedback instead of a normal result it can ignore. Real
#        failure this fixes: Gemini kept calling start_workflow with inputs={}
#        in a loop, never reading the ok=false payload.
# ---------------------------------------------------------------------------
# Args of start_workflow that belong at the TOP level; anything else the model
# put there is a misplaced workflow input and gets folded into 'inputs'.
_COLLAB_CONTROL_ARGS = {"username", "name", "version", "label", "inputs", "instance_id"}
# Tool-retry budget for the collab toolset: each ModelRetry raised by the
# gateway consumes one, so the model gets several corrective rounds instead of
# the framework default of 1.
_COLLAB_TOOL_RETRIES = 4


def _normalize_start_workflow_args(args: dict[str, Any]) -> dict[str, Any]:
    """Repair the payload shapes weaker models produce for ``start_workflow``:
    a JSON-string ``inputs``, dot-notated keys (``inputs.patient_code``) or
    workflow fields left at the top level are all folded into the single nested
    ``inputs`` dict the server requires."""
    fixed = dict(args)
    inputs = fixed.get("inputs")
    if isinstance(inputs, str):
        inputs = coerce_dict(inputs)
    inputs = dict(inputs) if isinstance(inputs, dict) else {}
    for key in list(fixed):
        if key.startswith("inputs."):
            inputs[key[len("inputs."):]] = fixed.pop(key)
    for key in list(fixed):
        if key not in _COLLAB_CONTROL_ARGS:
            inputs[key] = fixed.pop(key)
    fixed["inputs"] = inputs
    version = fixed.get("version")
    if isinstance(version, str) and version.strip().isdigit():
        fixed["version"] = int(version.strip())
    return fixed


def _collab_failure_feedback(name: str, args: dict[str, Any], data: dict[str, Any]) -> str:
    """Corrective retry message built from the server's own error payload, so
    the model fixes exactly what failed instead of resending the same call."""
    lines = [
        f"{name} FAILED ({data.get('error_type') or 'error'}): "
        f"{data.get('error') or 'unknown error'}."
    ]
    details = data.get("details")
    if details:
        lines.append(f"Details: {details}.")
    if name == "start_workflow":
        lines.append(
            "Fix the call and try again: EVERY workflow input field must be "
            "nested inside the single 'inputs' dict, with exactly the names and "
            "types list_workflows declares for this template. Complete example: "
            '{"username": "agent-health-tech", "name": "medication-refill-review", '
            '"version": 1, "inputs": {"patient_code": "PAT-001", '
            '"prescription_id": "RX-123", "medication": "Lisinopril 10mg"}}. '
            f"You sent inputs={args.get('inputs') or {}!r} — an empty 'inputs' is "
            "only valid for a template that declares no required inputs. Call "
            "list_workflows if you are unsure of the required fields. Do NOT "
            "resend the same payload."
        )
    else:
        lines.append(
            "Fix the arguments per the tool description and try again (call "
            "list_workflows to discover valid templates and ids). If the failure "
            "comes from information only the patient can provide (e.g. an "
            "unknown reference), ask the patient instead of retrying."
        )
    return "\n".join(lines)


def _missing_required_inputs(workflow_name: Any, inputs: dict[str, Any]) -> list[str]:
    """Required input fields of a cached workflow template that the model did
    not provide (empty when the template is unknown or nothing is cached)."""
    template = _workflow_catalog.get(str(workflow_name or ""))
    if not template:
        return []
    return [
        field
        for field, spec in (template.get("inputs") or {}).items()
        if isinstance(spec, dict)
        and spec.get("required")
        and (inputs.get(field) in (None, ""))
    ]


async def _process_collab_call(ctx: Any, call_tool: Any, name: str, args: dict) -> Any:
    """The trusted gateway every LLM CollaborationWorkflow call goes through
    (see the section comment above for the three jobs it does)."""
    fixed = {**(args or {}), "username": get_settings().collab_username}
    if name == "start_workflow":
        fixed = _normalize_start_workflow_args(fixed)
        # Pre-flight against the cached template schema: a call that is missing
        # required inputs is rejected HERE with a precise field list, before
        # burning a server roundtrip.
        missing = _missing_required_inputs(fixed.get("name"), fixed["inputs"])
        if missing:
            raise ModelRetry(
                f"start_workflow REJECTED: the '{fixed.get('name')}' template "
                f"requires these input fields you did not provide: {missing}. "
                "Call start_workflow again with EVERY required field nested "
                "inside the single 'inputs' dict, e.g. inputs={"
                + ", ".join(f'"{f}": "<value>"' for f in missing)
                + "}. Take the values from the conversation and previous tool "
                "results; if one is genuinely unknown, ask the patient instead."
            )
    result = await call_tool(name, fixed)
    data = coerce_dict(result)
    if isinstance(data, dict) and data.get("ok") is False:
        logfire.warn(
            "collab tool {tool} returned ok=false; feeding the error back as "
            "ModelRetry: {error}",
            tool=name,
            error=data.get("error"),
        )
        raise ModelRetry(_collab_failure_feedback(name, fixed, data))
    return result


# JSON-schema types for the workflow input specs list_workflows declares.
_WORKFLOW_TYPE_MAP = {
    "string": "string", "str": "string",
    "integer": "integer", "int": "integer",
    "number": "number", "float": "number",
    "boolean": "boolean", "bool": "boolean",
    "object": "object", "dict": "object",
    "array": "array", "list": "array",
}


def _workflow_inputs_property() -> Optional[Dict[str, Any]]:
    """A CONCRETE JSON schema for start_workflow's ``inputs`` parameter, built
    from the cached workflow catalog (the union of every template's fields).

    Why: the MCP server declares ``inputs`` as a free-form object
    (additionalProperties), which some providers (Gemini function calling via
    LiteLLM) strip during schema translation — the model then sees an object
    with NO properties and is structurally unable to emit any key inside it,
    so it keeps sending ``inputs={}`` no matter what the prompt or the retry
    feedback says (a real failure we hit). Declaring the real fields makes
    them generatable again. Returns None when nothing is cached (schema left
    untouched)."""
    if not _workflow_catalog:
        return None
    properties: Dict[str, Any] = {}
    for wf_name, template in sorted(_workflow_catalog.items()):
        for field, spec in (template.get("inputs") or {}).items():
            spec = spec if isinstance(spec, dict) else {}
            requirement = "REQUIRED" if spec.get("required") else "optional"
            usage = f"{requirement} by '{wf_name}'"
            existing = properties.get(field)
            if existing is not None:
                existing["description"] = f"{existing['description']}; {usage}"
                continue
            description = f"{usage}."
            if spec.get("description"):
                description += f" {spec['description']}"
            properties[field] = {
                "type": _WORKFLOW_TYPE_MAP.get(str(spec.get("type", "")).lower(), "string"),
                "description": description,
            }
    if not properties:
        return None
    return {
        "type": "object",
        "description": (
            "Initial inputs for the chosen template. Provide EVERY field the "
            "template marks as required (see each field's description; fields "
            "belonging to OTHER templates must be omitted)."
        ),
        "properties": properties,
    }


class _CollabToolset(MCPToolset):
    """MCPToolset that rewrites the start_workflow schema the LLM sees: the
    free-form ``inputs`` object is replaced with the concrete per-field schema
    from ``_workflow_inputs_property`` (see its docstring for why). The server
    still receives a plain dict, so nothing changes on the wire."""

    async def get_tools(self, ctx: Any) -> dict[str, Any]:
        tools = await super().get_tools(ctx)
        start = tools.get("start_workflow")
        if not _workflow_catalog:
            # Normally loaded once at startup (app.on_chat_start); load lazily
            # here so direct orchestration callers (tests, scripts) get the
            # same rewritten schema.
            await load_tool_catalog()
        inputs_property = _workflow_inputs_property()
        if start is None or inputs_property is None:
            return tools
        schema = deepcopy(start.tool_def.parameters_json_schema)
        if isinstance(schema.get("properties"), dict):
            schema["properties"]["inputs"] = inputs_property
            tools["start_workflow"] = self.tool_for_tool_def(
                replace(start.tool_def, parameters_json_schema=schema)
            )
        return tools


def build_collab_toolset() -> MCPToolset:
    """Build a per-turn CollaborationWorkflow toolset (opened/closed via
    ``async with`` by the caller). Every call is routed through the trusted
    gateway above; ``max_retries`` gives the model room to act on the
    corrective feedback."""
    return _CollabToolset(
        get_settings().collab_mcp_url,
        process_tool_call=_process_collab_call,
        max_retries=_COLLAB_TOOL_RETRIES,
    )


async def call_collab_tool(tool_name: str, args: dict[str, Any]) -> Any:
    """Call a single CollaborationWorkflow MCP tool deterministically (no LLM),
    always as the configured WorkflowUser."""
    with logfire.span(
        "call_collab_tool (deterministic)", tool_name=tool_name, args=args
    ):
        server = build_collab_toolset()
        fixed = {**(args or {}), "username": get_settings().collab_username}
        return await server.direct_call_tool(tool_name, fixed)


async def start_workflow_instance(
    workflow_name: str, inputs: dict[str, Any], label: str = ""
) -> dict[str, Any]:
    """Deterministically start a CollaborationWorkflow instance (no LLM).

    Resolves the template's current version via ``list_workflows`` (versions are
    dynamic, never hardcoded), then calls ``start_workflow`` nesting every field
    inside the single ``inputs`` dict as the server requires. Returns the created
    instance payload; raises ``RuntimeError`` when the template does not exist or
    the start is rejected.
    """
    listing = coerce_dict(await call_collab_tool("list_workflows", {})) or {}
    versions = [
        int(w["version"])
        for w in listing.get("workflows", [])
        if w.get("name") == workflow_name and w.get("version") is not None
    ]
    if not versions:
        raise RuntimeError(
            f"CollaborationWorkflow has no '{workflow_name}' template: {listing.get('error')}"
        )
    result = coerce_dict(
        await call_collab_tool(
            "start_workflow",
            {
                "name": workflow_name,
                "version": max(versions),
                "inputs": inputs,
                "label": label or workflow_name,
            },
        )
    ) or {}
    if not result.get("ok"):
        raise RuntimeError(f"start_workflow('{workflow_name}') failed: {result.get('error')}")
    instance = result.get("instance")
    return instance if isinstance(instance, dict) else {}


# ---------------------------------------------------------------------------
# 2c. Tool + workflow catalog cache — fetched ONCE at startup from both MCPs
#     and reused for the whole process: the prompts advertise only tools that
#     really exist server-side, the start_workflow schema the LLM sees is
#     rebuilt from the real workflow input specs, and any drift between the
#     static MCP_TOOLS registry and the live servers is surfaced in Logfire
#     instead of failing mid-conversation.
# ---------------------------------------------------------------------------
_tool_catalog: Dict[str, Dict[str, str]] = {}
# Workflow templates from list_workflows: {name: {"version": int, "inputs":
# {field: {"type", "required", "description"}}}}. Feeds the start_workflow
# schema rewrite and the gateway's required-inputs pre-flight.
_workflow_catalog: Dict[str, Dict[str, Any]] = {}
_catalog_lock = asyncio.Lock()


async def load_tool_catalog(force: bool = False) -> Dict[str, Dict[str, str]]:
    """Fetch and cache ``{source: {tool_name: description}}`` for both MCPs,
    plus the CollaborationWorkflow template catalog (``list_workflows``).

    Idempotent: after the first successful load every later call returns the
    cache. A source that cannot be reached is cached as absent (``{}`` stays
    empty for it) and retried on the next call.
    """
    async with _catalog_lock:
        for source, builder in (
            ("ehr", lambda: build_ehr_toolset(None)),
            ("collaboration", build_collab_toolset),
        ):
            if _tool_catalog.get(source) and not force:
                continue
            try:
                server = builder()
                async with server:
                    tools = await server.list_tools()
                _tool_catalog[source] = {t.name: (t.description or "") for t in tools}
                logfire.info(
                    "cached {count} tools from the {source} MCP: {names}",
                    count=len(_tool_catalog[source]),
                    source=source,
                    names=sorted(_tool_catalog[source]),
                )
            except Exception as exc:  # noqa: BLE001 - startup must not crash the UI
                logfire.warn(
                    "could not load the {source} MCP tool catalog: {error}",
                    source=source,
                    error=str(exc),
                )
        if not _workflow_catalog or force:
            try:
                listing = coerce_dict(await call_collab_tool("list_workflows", {})) or {}
                _workflow_catalog.clear()
                for wf in listing.get("workflows", []):
                    if wf.get("name"):
                        _workflow_catalog[str(wf["name"])] = {
                            "version": wf.get("version"),
                            "inputs": wf.get("inputs") or {},
                        }
                logfire.info(
                    "cached {count} workflow templates: {names}",
                    count=len(_workflow_catalog),
                    names=sorted(_workflow_catalog),
                )
            except Exception as exc:  # noqa: BLE001 - startup must not crash the UI
                logfire.warn(
                    "could not load the workflow template catalog: {error}",
                    error=str(exc),
                )
        _warn_on_registry_drift()
        return dict(_tool_catalog)


def _warn_on_registry_drift() -> None:
    """Warn (once per load) when MCP_TOOLS references a tool no live MCP has."""
    if not _tool_catalog:
        return
    live = {name for tools in _tool_catalog.values() for name in tools}
    wired = {tool for tools in MCP_TOOLS.values() for tool in tools}
    missing = sorted(wired - live)
    if missing:
        logfire.warn(
            "MCP_TOOLS references tools absent from the live MCPs: {missing}",
            missing=missing,
        )


def available_tool_names() -> set[str]:
    """Every tool name the cached catalog knows about (both MCPs). Empty when
    the catalog has not been loaded (e.g. unit tests): callers must then fall
    back to the static MCP_TOOLS registry."""
    return {name for tools in _tool_catalog.values() for name in tools}


# ---------------------------------------------------------------------------
# 3. Retry policy — which exceptions run_agent should retry.
# ---------------------------------------------------------------------------
# Substrings that mark a transient provider failure when the error arrives as a
# plain ``ModelAPIError`` (no HTTP status code). Some provider paths map
# 'overloaded_error' / 5xx to ``ModelAPIError`` instead of ``ModelHTTPError``, so a
# status-code-only check would miss them and (wrongly) escalate to a human.
_TRANSIENT_API_MARKERS = (
    "overloaded",
    "rate_limit",
    "rate limit",
    "service_unavailable",
    "service unavailable",
    "timeout",
    "timed out",
    "internal server error",
    "api_error",
    "502",
    "503",
    "504",
    "529",
)


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    # ModelHTTPError is a subclass of ModelAPIError, so check it first (status code).
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in {408, 429, 500, 502, 503, 504, 529}
    if isinstance(exc, ModelAPIError):
        msg = (getattr(exc, "message", "") or str(exc)).lower()
        return any(marker in msg for marker in _TRANSIENT_API_MARKERS)
    return False


def is_structured_output_error(exc: BaseException) -> bool:
    """True when the model returned a malformed union envelope (e.g. kind='Need More Info')."""
    return isinstance(exc, (KeyError, ValidationError))


def should_retry_agent_call(exc: BaseException) -> bool:
    return is_retryable(exc) or is_structured_output_error(exc)


# ---------------------------------------------------------------------------
# 4. Tool-result parsing — MCP transports hand a tool result back as a dict, a
#    JSON string, or a Python-repr string depending on the hop. This is the ONE
#    place that parses those payloads, so the output validators' "did the tool
#    really run and succeed?" checks don't re-implement fragile sniffing.
# ---------------------------------------------------------------------------
def coerce_dict(content: Any) -> Optional[Dict[str, Any]]:
    """Best-effort coerce a tool-return payload into a dict."""
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                value = parser(content)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(value, dict):
                return value
    return None


def iter_tool_returns(messages: List[Any], tool_name: str) -> Iterator[ToolReturnPart]:
    """Yield every ToolReturnPart for ``tool_name`` in a message history."""
    for m in messages:
        for part in getattr(m, "parts", []):
            if isinstance(part, ToolReturnPart) and part.tool_name == tool_name:
                yield part


def tool_was_called(messages: List[Any], tool_name: str) -> bool:
    """True iff ``tool_name`` returned at least once in this history."""
    return next(iter_tool_returns(messages, tool_name), None) is not None


def tool_returned_success(messages: List[Any], tool_name: str) -> bool:
    """True iff some ``tool_name`` return in this history reports ``success=true``.

    Parses the payload into a dict when possible; falls back to a substring
    check only for string payloads that are neither JSON nor a Python literal.
    """
    for part in iter_tool_returns(messages, tool_name):
        content = getattr(part, "content", None)
        data = coerce_dict(content)
        if data is not None:
            if data.get("success") is True:
                return True
            continue
        text = (content if isinstance(content, str) else str(content)).lower()
        if '"success": true' in text or "'success': true" in text:
            return True
    return False


def _started_workflow_names(messages: List[Any]) -> Iterator[str]:
    """Yield the template name of every SUCCESSFUL start_workflow call in a
    history. The name is read from the tool-CALL args (matched by tool_call_id),
    falling back to the instance payload in the return."""
    call_names: Dict[str, str] = {}
    for m in messages:
        for part in getattr(m, "parts", []):
            if (
                getattr(part, "part_kind", None) == "tool-call"
                and getattr(part, "tool_name", None) == "start_workflow"
            ):
                args = getattr(part, "args", None)
                if isinstance(args, str):
                    args = coerce_dict(args)
                if isinstance(args, dict) and args.get("name"):
                    call_names[getattr(part, "tool_call_id", "")] = str(args["name"])
    for part in iter_tool_returns(messages, "start_workflow"):
        data = coerce_dict(getattr(part, "content", None))
        if not isinstance(data, dict) or data.get("ok") is not True:
            continue
        instance = data.get("instance") if isinstance(data.get("instance"), dict) else {}
        name = (
            call_names.get(getattr(part, "tool_call_id", ""))
            or instance.get("template")
            or instance.get("name")
        )
        if name:
            yield str(name)


def workflow_started_ok(messages: List[Any], workflow_name: str) -> bool:
    """True iff ``start_workflow`` succeeded (``ok=true``) in this history for
    the given template — so a refill-review start can never be passed off as an
    escalation, and vice versa."""
    return any(name == workflow_name for name in _started_workflow_names(messages))


# ---------------------------------------------------------------------------
# 5. PatientProfile — trusted per-turn snapshot injected into every agent via
#    Pydantic AI deps.
# ---------------------------------------------------------------------------
class PatientProfile(BaseModel):
    """``patient_identifier`` comes from the backend (never the LLM) and flows to
    the MCP as the X-Patient-Id trusted header. The other fields are the turn's
    shared clock and rolling conversation memory, excluded from the LLM-visible
    schema (they are woven into the prompts instead)."""

    patient_identifier: str = Field(
        description="Unique system ID for the patient (e.g. 'PAT-001')."
    )
    recent_transcript: str = Field(default="", exclude=True)
    current_datetime: str = Field(default="", exclude=True)
    current_date: str = Field(default="", exclude=True)


# ---------------------------------------------------------------------------
# 6. TurnContext — everything one turn needs beyond the user message.
# ---------------------------------------------------------------------------
class TurnContext(BaseModel):
    """Everything one turn needs beyond the user message: model settings, the
    shared clock, the rolling transcript (cross-agent memory), the Chainlit
    ``session_id`` (for grouping Logfire spans per conversation) and the
    milestone cards the turn produces for the UI.

    Models are NOT resolved here: each agent asks ``model_for(role)`` so the
    tier registry decides. ``llm`` is only a global OVERRIDE hook — when set it
    wins over every tier (handy in tests, or to force a single model). It stays
    None in unit tests (the agents are monkeypatched, so no agent is ever
    built).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: Any = None
    llm_settings: Any = None
    recent_transcript: str = ""
    current_datetime: str = ""
    current_date: str = ""
    # Chainlit chat-session id, attached to the turn span and (via Logfire
    # baggage) to every child span, so one conversation groups in Logfire.
    session_id: str = ""
    cards: List[MilestoneCard] = Field(default_factory=list)

    @classmethod
    def for_turn(cls, recent_transcript: str = "", session_id: str = "") -> "TurnContext":
        """Build a live context: one instant for the whole turn, so every agent
        prompt derives the human-readable 'now' and the ISO date from the SAME
        clock (relative dates like 'tomorrow' can never disagree)."""
        now = datetime.now().astimezone()
        tz = now.strftime("%Z") or now.strftime("%z")
        stamp = now.strftime("%A, %Y-%m-%d %H:%M")
        return cls(
            llm_settings=build_model_settings(),
            recent_transcript=recent_transcript,
            current_datetime=f"{stamp} ({tz})" if tz else stamp,
            current_date=now.date().isoformat(),
            session_id=session_id,
        )

    def model_for(self, role: str) -> Any:
        """The model an agent role should run on this turn: the explicit
        ``llm`` override when set, otherwise the role's tier model from the
        AGENT_MODEL_TIERS registry."""
        if self.llm is not None:
            return self.llm
        return get_model_for_role(role)

    def profile(self, patient_id: str) -> PatientProfile:
        """The patient snapshot handed to the agents as deps this turn."""
        return PatientProfile(
            patient_identifier=patient_id,
            recent_transcript=self.recent_transcript,
            current_datetime=self.current_datetime,
            current_date=self.current_date,
        )

    def add_card(self, kind: str, **props: Any) -> None:
        self.cards.append(MilestoneCard(kind=kind, props=props))


# ---------------------------------------------------------------------------
# 7. run_agent — the single runner every agent goes through.
# ---------------------------------------------------------------------------
async def run_agent(
    agent: Agent,
    message: str,
    *,
    deps: Any,
    message_history: list,
    ctx: TurnContext,
) -> tuple[Any, list]:
    """Run one agent and return ``(typed_output, all_messages)``.

    Retries transient failures (timeouts, 429/5xx) and malformed structured-output
    envelopes (wrong union ``kind``) up to ``LLM_MAX_RETRIES``. Each attempt is
    capped by ``LLM_RUN_TIMEOUT_S`` wall-clock seconds. The run itself (model
    requests, tool calls, usage) is traced by the Logfire instrumentation.
    """
    settings = get_settings()
    last_exc: BaseException | None = None

    for attempt in range(1, settings.llm_max_retries + 1):
        try:
            result = await asyncio.wait_for(
                agent.run(
                    message,
                    deps=deps,
                    message_history=message_history,
                    # None in normal operation -> the agent runs on the model
                    # it was BUILT with (its role's tier). A non-None ctx.llm
                    # is the global override (tests / forcing one model).
                    model=ctx.llm,
                    model_settings=ctx.llm_settings,
                    retries=settings.llm_output_retries,
                ),
                timeout=settings.llm_run_timeout_s,
            )
            return result.output, result.all_messages()
        except BaseException as exc:
            if not should_retry_agent_call(exc) or attempt >= settings.llm_max_retries:
                raise
            last_exc = exc
            wait = settings.llm_retry_wait_s * attempt
            logfire.warn(
                "LLM retry {attempt}/{max_retries} after {error}; waiting {wait}s",
                attempt=attempt,
                max_retries=settings.llm_max_retries,
                error=type(exc).__name__,
                wait=wait,
            )
            await asyncio.sleep(wait)

    raise RuntimeError("LLM retries exhausted") from last_exc


# ---------------------------------------------------------------------------
# 8. Prompt blocks shared by every agent
# ---------------------------------------------------------------------------
def build_datetime_block(current_datetime: str) -> str:
    """Format the turn's 'now' as a prompt block so every agent shares the SAME
    clock and can resolve relative dates ('today', 'tomorrow', 'this afternoon')
    without ever asking the patient what day it is."""
    if not current_datetime:
        return ""
    return (
        f"\nCURRENT DATE & TIME (the patient's 'now'): {current_datetime}. "
        "Use it as the reference for any relative date/time the patient mentions "
        "(e.g. 'today', 'tomorrow', 'this afternoon', 'next week', 'next Monday'). "
        "Never ask the patient what today's date is.\n"
    )


def build_transcript_block(recent_transcript: str) -> str:
    """Format the rolling conversation as a prompt block with an explicit
    instruction to USE it as memory (resolve references, don't re-ask)."""
    if not recent_transcript:
        return ""
    return (
        "\n\nThe RECENT CONVERSATION below is your memory of this chat. USE it: "
        "resolve references like 'this appointment', 'that visit', 'the same-day "
        "appointment we just booked', 'the medication we discussed', and NEVER ask "
        "the patient for information that is already present here.\n"
        "--- RECENT CONVERSATION (oldest first) ---\n"
        f"{recent_transcript}\n--- END ---"
    )


# ---------------------------------------------------------------------------
# 9. Cross-agent policies + the validators that enforce them
# ---------------------------------------------------------------------------
# Shared delegation policy for the CollaborationWorkflow MCP, injected into every
# agent that carries its toolbox. This is the general fallback: EHREngine tools
# resolve things ONLINE; whatever they cannot do is delegated as an OFFLINE
# workflow instance. The trusted `username` is injected deterministically, but
# the model is still told the value because the tool schema requires the field.
WORKFLOW_DELEGATION_INSTRUCTION = (
    "OFFLINE WORKFLOWS (CollaborationWorkflow MCP): requests the EHR tools "
    "cannot complete in-session are delegated as OFFLINE workflows that staff "
    "and bots resolve later. Tools: list_workflows, start_workflow, "
    "get_workflow_status. Always pass username='agent-health-tech'.\n"
    "HOW TO DELEGATE:\n"
    "1. Call list_workflows and pick the template that matches the patient's "
    "request (read each 'description' and its 'inputs' schema; note the exact "
    "'name' and 'version').\n"
    "2. Collect every REQUIRED input, with exactly the declared types. Use data "
    "already in the conversation or from EHR tool results first; return "
    "NeedMoreInfo to ask the patient ONLY for what is genuinely missing.\n"
    "3. Call start_workflow(username, name, version, inputs={...}). CRITICAL: "
    "nest ALL workflow fields inside the single 'inputs' dictionary — NEVER as "
    "top-level parameters and NEVER with dot-notation like 'inputs.field'. "
    "NEVER send an empty inputs dict when the template declares required "
    "inputs. Complete example of a correct call: start_workflow(username="
    "'agent-health-tech', name='medication-refill-review', version=1, inputs="
    "{'patient_code': 'PAT-001', 'prescription_id': 'RX-123', 'medication': "
    "'Lisinopril 10mg'}).\n"
    "4. Only after start_workflow returns ok=true, return WorkflowStarted with "
    "workflow_name, instance_id (from the result's instance), label and a short "
    "summary. Tell the patient the request was received and will be handled "
    "offline, referencing the instance id.\n"
    "5. If a workflow tool fails (ok=false or a retry message), READ the error "
    "and its details and fix EXACTLY the fields it lists before calling again — "
    "NEVER resend the same payload.\n"
    "If NO template matches the request, do NOT invent one and do NOT claim the "
    "task was done: explain what you CAN do and ask how they'd like to proceed "
    "(NeedMoreInfo), or escalate per the ESCALATION POLICY if it is a true "
    "dead-end."
)

# Shared escalation policy injected into every agent that can escalate. Escalation
# is a LAST RESORT: agents must first try to resolve obstacles WITH the patient
# instead of handing off to a human at the first hurdle. When escalation IS
# warranted, the case is filed as a CollaborationWorkflow instance (the EHR no
# longer has an escalation tool) so a human gets a real, trackable case.
ESCALATION_INSTRUCTION = (
    "ESCALATION POLICY (LAST RESORT -- do NOT escalate eagerly):\n"
    "Escalating to a human is a LAST RESORT. Do NOT start an escalation workflow "
    "or return NeedsHumanEscalation just because you hit an obstacle (e.g. "
    "insurance not active, a missing referral, no matching slot, a policy "
    "requirement). Instead, STAY in the conversation: briefly explain the "
    "situation and ask the patient how they'd like to proceed (return "
    "NeedMoreInfo), offering concrete alternatives whenever possible.\n"
    "Escalate to a human ONLY when ONE of these is true:\n"
    "  (a) the patient EXPLICITLY asks to talk to / be contacted by a human or "
    "staff member; or\n"
    "  (b) it is a genuine dead-end that persists AFTER you already tried to "
    "resolve it with the patient (the same step failed repeatedly / redundantly), "
    "or a real emergency / clinical red flag.\n"
    "When (and ONLY when) escalation is truly warranted, file it through the "
    f"CollaborationWorkflow MCP ('{ESCALATION_WORKFLOW}' template):\n"
    "  1. Call list_workflows (username='agent-health-tech') and locate the "
    f"'{ESCALATION_WORKFLOW}' template (note its exact version).\n"
    "  2. Call start_workflow with that name and version and inputs="
    "{\"escalation_context\": \"...\"} — ONE free-text bundle nested inside the "
    "'inputs' dict (never top-level, never dot-notation) that includes: the "
    "patient's identity (name, phone, ID number, patient code if known), what "
    "they were trying to accomplish, the EXACT failure/error text with any "
    "error codes, every reference code involved (doctor_id, specialty, "
    "payer_code, prescription_id), and what you already attempted.\n"
    "  3. THEN return NeedsHumanEscalation, setting escalation_id to the "
    "instance_id from the start_workflow result (as text) and leaving view_url "
    "empty (offline cases have no public page).\n"
    "Never return NeedsHumanEscalation without a successful start_workflow of "
    f"'{ESCALATION_WORKFLOW}' first."
)

# Shared topic-change policy for the specialists (Sticky-Routing exit). Without
# it, a patient who changes their mind mid-flow stays trapped in the locked
# specialist; OutOfScope lets the orchestrator release the lock and re-triage.
TOPIC_CHANGE_INSTRUCTION = (
    "TOPIC CHANGE (OutOfScope): if the patient's message is clearly a DIFFERENT "
    "request that does NOT belong to your specialty (e.g. they ask about a "
    "medication refill or costs while you are scheduling, or about booking a "
    "visit while you handle refills), return OutOfScope with a short reason. Do "
    "NOT try to answer it yourself, do NOT call tools for it, and do NOT return "
    "NeedMoreInfo about your own flow. NOT topic changes: acknowledgements "
    "('gracias', 'ok'), answers to YOUR questions, or refinements of the current "
    "request (e.g. a different date for the same appointment)."
)


def require_real_escalation(ctx: RunContext[Any], output):
    """Output validator: a NeedsHumanEscalation is only valid after the
    escalation workflow was REALLY started, so the case exists for staff."""
    if isinstance(output, NeedsHumanEscalation) and not workflow_started_ok(
        ctx.messages, ESCALATION_WORKFLOW
    ):
        raise ModelRetry(
            "Do NOT return NeedsHumanEscalation yet: you have not started the "
            f"'{ESCALATION_WORKFLOW}' workflow. Call list_workflows to get its "
            "current version, then start_workflow with inputs={'escalation_context': "
            "<identity + intent + exact failure text + reference codes + what you "
            "attempted>} nested inside the single 'inputs' dict, and only then "
            "return NeedsHumanEscalation with escalation_id set to the returned "
            "instance_id."
        )
    return output


def require_real_workflow_start(ctx: RunContext[Any], output):
    """Output validator: a WorkflowStarted is only valid after start_workflow
    REALLY succeeded for that template — never a claimed delegation."""
    if isinstance(output, WorkflowStarted) and not workflow_started_ok(
        ctx.messages, output.workflow_name
    ):
        raise ModelRetry(
            "Do NOT return WorkflowStarted yet: no successful start_workflow call "
            f"for '{output.workflow_name}' exists in this conversation. Call "
            "list_workflows to confirm the template name and version, call "
            "start_workflow with ALL required fields nested inside the single "
            "'inputs' dict, and only return WorkflowStarted after it returns "
            "ok=true (copy instance_id from its result)."
        )
    return output
