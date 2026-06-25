"""Fictitious agent tools for the POC.

These are plain Pydantic AI tools (no ``RunContext`` needed). They are 100%
deterministic / local — NO external network calls — so the demo is reproducible
and safe. Pydantic AI builds each tool's JSON schema automatically from the
function signature (type hints) and the docstring, so clear docstrings double as
the tool description the model sees.

They are registered on the agent in ``src/agent/pydantic_agent.py`` via
``Agent(..., tools=[...])``. When the model calls one, the UI renders it as a
collapsible ``tool`` step.
"""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import operator
import zoneinfo

# ---------------------------------------------------------------------------
# 1) Safe arithmetic calculator
# ---------------------------------------------------------------------------
# We DON'T eval() model input. Instead we walk the AST and only allow numbers
# and a handful of operators. Safe, yet genuinely useful for the model.
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval(node: ast.AST) -> float:
    """Recursively evaluate a parsed arithmetic expression node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Compute the result of an arithmetic expression (e.g. '23 * 47 + 10').

    Supports + - * / // % ** and parentheses. Use it whenever you need to be
    sure about a numeric operation instead of computing it in your head.
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        # Render whole numbers without a trailing ".0" for readability.
        return str(int(result)) if float(result).is_integer() else str(result)
    except Exception as exc:  # noqa: BLE001 - tools return errors as text to the model
        return f"error: could not evaluate '{expression}' ({exc})"


# ---------------------------------------------------------------------------
# 2) Current time (system clock — local, not an external service)
# ---------------------------------------------------------------------------
def current_time(timezone: str = "America/Bogota") -> str:
    """Return the current date and time in the given IANA timezone.

    Example timezones: 'America/Bogota', 'Europe/Madrid', 'Asia/Tokyo', 'UTC'.
    """
    try:
        tz = zoneinfo.ZoneInfo(timezone)
    except Exception:
        tz = zoneinfo.ZoneInfo("UTC")
        timezone = "UTC"
    now = _dt.datetime.now(tz)
    return now.strftime(f"%A %Y-%m-%d %H:%M:%S ({timezone})")


# ---------------------------------------------------------------------------
# 3) Fictitious weather (deterministic fake — no API call)
# ---------------------------------------------------------------------------
# We hash the city name to pick stable, repeatable values. Same city -> same
# "weather" every time, which keeps the demo predictable while looking real.
_CONDITIONS = ["clear", "partly cloudy", "cloudy", "light rain", "thunderstorm"]


def fake_weather(city: str) -> str:
    """Return a FICTITIOUS weather report (made-up data) for a city.

    Does NOT call any real service; values are simulated deterministically from
    the city name. Useful to demonstrate tool use without external APIs.
    """
    digest = hashlib.sha256(city.strip().lower().encode()).digest()
    temperature = 5 + (digest[0] % 31)  # 5..35 °C
    humidity = 30 + (digest[1] % 61)  # 30..90 %
    condition = _CONDITIONS[digest[2] % len(_CONDITIONS)]
    return f"[FAKE] {city.title()}: {condition}, {temperature}°C, humidity {humidity}% (simulated, not real)"


# ---------------------------------------------------------------------------
# 4) Roll a die (the only non-deterministic tool — nice for demos)
# ---------------------------------------------------------------------------
def roll_dice(sides: int = 6) -> str:
    """Roll an N-sided die (default 6) and return the result."""
    import random  # local import keeps the module import side-effect free

    sides = max(2, min(int(sides), 1000))  # clamp to a sane range
    value = random.randint(1, sides)
    return f"🎲 Rolled a {value} (d{sides})."


# Convenience list consumed by src/agent/pydantic_agent.py
ALL_TOOLS = [calculator, current_time, fake_weather, roll_dice]
