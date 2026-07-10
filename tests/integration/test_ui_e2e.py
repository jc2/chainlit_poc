"""End-to-end UI tests driven by a real browser (Playwright/Chromium).

The clinic assistant has NO login: the app opens straight into the chat with a
health-center greeting, and the agent itself verifies the patient (name + phone +
ID number) against the EHR. These tests spend LiteLLM proxy tokens AND need the
EHREngine MCP running, so they are skipped unless the proxy, API key, and MCP
are all available.

One live test per core feature: scheduling, refill, billing. Each identifies a
patient first (the PatientCard), then asserts the feature's milestone card.

Watch them run:

    make test-view
    # or:  PYTHONPATH=. uv run pytest tests/integration/test_ui_e2e.py -v --headed --slowmo 1000

Requires the Chromium browser: `make test-install`.
"""

from __future__ import annotations

import asyncio
import os
import socket
from datetime import date, timedelta
from urllib.parse import urlparse

import pytest
from dotenv import load_dotenv
from playwright.sync_api import Page, expect

from src.config import get_settings

load_dotenv()

# A long timeout: a turn with several MCP tool calls is slow.
_TURN_TIMEOUT = 150_000
_PAUSE_SECONDS = float(os.getenv("E2E_PAUSE_SECONDS", "2"))


def _mcp_reachable() -> bool:
    for mcp_url in (get_settings().ehr_mcp_url, get_settings().collab_mcp_url):
        url = urlparse(mcp_url)
        try:
            with socket.create_connection(
                (url.hostname or "127.0.0.1", url.port or 80), timeout=1.0
            ):
                continue
        except OSError:
            return False
    return True


def _litellm_api_key() -> str:
    return os.getenv("LITELLM_API_KEY", "")


def _litellm_reachable() -> bool:
    url = urlparse(get_settings().litellm_proxy_url)
    try:
        with socket.create_connection(
            (url.hostname or "127.0.0.1", url.port or 8787), timeout=1.0
        ):
            return True
    except OSError:
        return False


requires_env = pytest.mark.skipif(
    not _litellm_api_key() or not _litellm_reachable() or not _mcp_reachable(),
    reason=(
        "needs LITELLM_API_KEY, reachable LiteLLM proxy, EHREngine MCP and "
        "CollaborationWorkflow MCP"
    ),
)


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args):
    """Pin the browser UI language to English. Chainlit localizes its built-in
    strings from the browser locale, so on a non-English machine the composer
    renders "Escribe tu mensaje aquí..." and the English placeholder selector in
    ``_open`` times out. Pinning en-US makes these selectors deterministic
    regardless of the OS/browser locale (the milestone cards are English already)."""
    return {**browser_context_args, "locale": "en-US"}


@pytest.fixture(autouse=True)
def _pause_when_headed(page: Page, request: pytest.FixtureRequest):
    yield
    if request.config.getoption("--headed", default=False) and _PAUSE_SECONDS > 0:
        # Best effort: if the test already failed the page may be closed, and the
        # pause must not turn that into a second (teardown) error.
        try:
            page.wait_for_timeout(_PAUSE_SECONDS * 1000)
        except Exception:  # noqa: BLE001 - cosmetic pause only
            pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _open(page: Page, base_url: str) -> None:
    page.goto(f"{base_url}/")
    expect(page.get_by_placeholder("Type your message here...")).to_be_visible(timeout=30_000)
    # Wait for the on_chat_start greeting before sending: otherwise the first
    # message can race the WebSocket connection and be silently dropped.
    expect(page.get_by_text("identification number").first).to_be_visible(timeout=30_000)


def _send(page: Page, text: str) -> None:
    box = page.get_by_placeholder("Type your message here...")
    box.click()
    box.fill(text)
    box.press("Enter")


def _see(page: Page, text: str) -> None:
    expect(page.get_by_text(text).first).to_be_visible(timeout=_TURN_TIMEOUT)


def _turn(page: Page, text: str) -> None:
    """Send a message and wait for the turn to FINISH. A turn renders exactly two
    new message steps (the user's and the assistant's reply), so we wait until the
    step count grows by two -- an idle signal that lets us safely send the next
    message."""
    steps = page.locator(".step")
    before = steps.count()
    _send(page, text)
    expect(steps).to_have_count(before + 2, timeout=_TURN_TIMEOUT)


def _expect_card(page: Page, message: str, card_title: str, push: str) -> None:
    """Drive one feature to completion. The model occasionally asks one extra
    clarifying question before acting; a single decisive push (Sticky Routing
    resumes the same specialist) completes it. Then assert the milestone card."""
    _turn(page, message)
    if not page.get_by_text(card_title).first.is_visible():
        _turn(page, push)
    _see(page, card_title)


def _identify(page: Page, name: str, phone: str, id_number: str) -> None:
    """Verify the patient via demographics (no login, no claimed code)."""
    _send(
        page,
        f"Hola, soy {name}, mi telefono es {phone} y mi numero de "
        f"identificacion es {id_number}.",
    )
    _see(page, "Patient verified")  # the PatientCard title


def _run_in_fresh_loop(coro) -> str | None:
    """Run a coroutine in its own thread + event loop, because pytest-asyncio
    (auto mode) may already hold a running loop in this thread."""
    import threading

    box: dict[str, str | None] = {}

    def _worker() -> None:
        loop = asyncio.new_event_loop()
        try:
            box["result"] = loop.run_until_complete(coro)
        finally:
            loop.close()

    th = threading.Thread(target=_worker)
    th.start()
    th.join()
    return box.get("result")


def _discover_payer(patient_id: str) -> str | None:
    """Find an active payer for a patient via the EHR MCP, so the scheduling test
    is deterministic regardless of the (randomly seeded) insurance. Synthetic
    seed data only."""
    from src.orchestration.agent_common import build_ehr_toolset

    async def _run() -> str | None:
        server = build_ehr_toolset(patient_id)
        async with server:
            payers = await server.direct_call_tool("list_insurance_payers", {})
            for p in (payers or {}).get("payers", []):
                res = await server.direct_call_tool(
                    "verify_insurance_eligibility",
                    {"patient_id": patient_id, "payer_id": p["code"]},
                )
                if isinstance(res, dict) and res.get("eligible"):
                    return res["payer"]["name"]
        return None

    return _run_in_fresh_loop(_run())


def _discover_refillable(patient_id: str) -> str | None:
    """Find a medication whose refill the MCP will auto-APPROVE (active, not
    controlled, refills remaining), so the test doesn't hardcode seed data that
    can drift between databases. Synthetic seed data only."""
    from src.orchestration.agent_common import build_ehr_toolset

    async def _run() -> str | None:
        server = build_ehr_toolset(patient_id)
        async with server:
            rx = await server.direct_call_tool(
                "list_patient_prescriptions", {"patient_id": patient_id}
            )
            for p in (rx or {}).get("prescriptions", []):
                if (
                    p.get("status") == "ACTIVE"
                    and not p.get("is_controlled_substance")
                    and (p.get("refills_remaining") or 0) > 0
                ):
                    return p.get("medication")
        return None

    return _run_in_fresh_loop(_run())


def _next_weekday(days_ahead: int = 2) -> str:
    d = date.today() + timedelta(days=days_ahead)
    while d.weekday() >= 5:  # skip Sat/Sun (clinic schedules are weekdays)
        d += timedelta(days=1)
    return d.isoformat()


# ---------------------------------------------------------------------------
# Free check (no LLM call): the app boots straight into the greeting.
# ---------------------------------------------------------------------------
def test_greeting_renders_without_login(chainlit_base_url: str, page: Page) -> None:
    _open(page, chainlit_base_url)
    _see(page, "identification number")  # the greeting asks for demographics


# ---------------------------------------------------------------------------
# One live test per feature (spend tokens + need the EHR MCP).
# ---------------------------------------------------------------------------
@pytest.mark.integration
@requires_env
def test_scheduling_flow(chainlit_base_url: str, page: Page) -> None:
    payer = _discover_payer("PAT-001")
    if not payer:
        pytest.skip("could not resolve an active payer for PAT-001 in the EHR")

    _open(page, chainlit_base_url)
    _identify(page, "John Smith", "555-0101", "ID-100001")
    _expect_card(
        page,
        f"Agenda una cita de medicina general para el {_next_weekday()}. "
        f"Reserva ya el primer horario disponible en la manana, NO me pidas "
        f"confirmacion. Mi seguro es {payer}.",
        "Appointment booked",  # the AppointmentCard title
        "Si, reserva ahora el primer horario disponible. No pidas confirmacion.",
    )


@pytest.mark.integration
@requires_env
def test_refill_flow(chainlit_base_url: str, page: Page) -> None:
    # Discover an active refillable medication instead of hardcoding seed data:
    # a previous hardcoded pick (metformin for PAT-003) stopped existing in the
    # seed, and the agent -- correctly -- escalated a "medication not in the
    # record" dead-end, failing the test. A NEW refill request is delegated to
    # the offline medication-refill-review workflow, so the milestone is the
    # WorkflowCard (not an in-session approval).
    medication = _discover_refillable("PAT-001")
    if not medication:
        pytest.skip("no active refillable prescription for PAT-001 in the EHR seed")

    _open(page, chainlit_base_url)
    _identify(page, "John Smith", "555-0101", "ID-100001")
    _expect_card(
        page,
        f"Necesito renovar mi medicamento {medication}.",
        "Request sent to our team",  # the WorkflowCard title
        f"Si, envia la solicitud de renovacion de {medication} ahora.",
    )


@pytest.mark.integration
@requires_env
def test_billing_flow(chainlit_base_url: str, page: Page) -> None:
    _open(page, chainlit_base_url)
    _identify(page, "John Smith", "555-0101", "ID-100001")
    _expect_card(
        page,
        "Cuanto me costaria una consulta de cardiologia?",
        "Estimated cost",  # the CostCard title
        "Solo dame el costo estimado de cardiologia; no necesitas mi seguro.",
    )
