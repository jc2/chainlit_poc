"""Root pytest fixtures: test LLM key swap + the Chainlit UI subprocess.

Boots the Chainlit app as a subprocess in headless mode on an ephemeral port.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterator

import logfire
import pytest
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_TARGET = "src/ui/app.py"

sys.path.insert(0, str(REPO_ROOT))

# Tests never export traces: keep Logfire local and silent in the pytest process
# (the e2e Chainlit subprocess configures its own Logfire via the app).
logfire.configure(send_to_logfire=False, console=False)

# Tests bill against LITELLM_TEST_API_KEY (when set) so their spend is tracked
# separately from app usage. Load .env and swap the key here, in the ROOT conftest:
# pytest imports it before any test module (and any `src` import), and
# `src.config.get_settings` caches LITELLM_API_KEY on first use. The e2e Chainlit
# subprocess inherits the swap via os.environ.copy().
load_dotenv()
_TEST_LLM_KEY = os.getenv("LITELLM_TEST_API_KEY", "").strip()
if _TEST_LLM_KEY:
    os.environ["LITELLM_API_KEY"] = _TEST_LLM_KEY


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_http(url: str, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - polling until the server is up
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Chainlit did not start at {url}: {last_err}")


@pytest.fixture(scope="session")
def chainlit_base_url() -> Iterator[str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "chainlit",
            "run",
            APP_TARGET,
            "--headless",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_http(f"{base_url}/", timeout=90.0)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
