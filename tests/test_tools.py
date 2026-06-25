"""Layer: agent tools (src/tools).

Pure and deterministic — no network. Verifies each tool's behavior and the
calculator's safety (no arbitrary code execution).
"""

from src.agent.tools import ALL_TOOLS, calculator, current_time, fake_weather, roll_dice


def test_calculator_basic_arithmetic():
    assert calculator("23 * 47") == "1081"
    assert calculator("2 ** 10") == "1024"
    assert calculator("(1 + 2) * 3") == "9"


def test_calculator_is_safe_against_code_injection():
    # Names/calls are not valid arithmetic nodes -> returned as an error string,
    # never executed.
    out = calculator("__import__('os').system('echo hacked')")
    assert out.startswith("error:")


def test_current_time_includes_timezone():
    out = current_time("Europe/Madrid")
    assert "Europe/Madrid" in out
    # bad timezone falls back to UTC instead of raising
    assert "UTC" in current_time("Not/AZone")


def test_fake_weather_is_deterministic():
    # same city -> same fabricated report every call
    assert fake_weather("Bogota") == fake_weather("Bogota")
    assert "FAKE" in fake_weather("Tokyo")


def test_roll_dice_in_range():
    for _ in range(50):
        out = roll_dice(20)
        value = int(out.split("Rolled a ")[1].split(" ")[0])
        assert 1 <= value <= 20


def test_all_tools_registered():
    assert {t.__name__ for t in ALL_TOOLS} == {
        "calculator",
        "current_time",
        "fake_weather",
        "roll_dice",
    }
