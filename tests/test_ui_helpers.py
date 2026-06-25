"""Layer: the consumer's pure helpers (src/ui/chainlit_renderer).

We don't drive the full Chainlit renderer here (it needs a live Chainlit
context). Instead we test the framework-agnostic helpers: argument formatting,
the model-picker builder, and the contract→widget props mapping (the bit that
guarantees the UI receives the right numbers).
"""

from chainlit.config import FILES_DIRECTORY

from src.core import CostBreakdown, ModelInfo, TokenUsage, TurnMetrics
from src.ui import build_chat_profiles, ensure_files_dir, usage_card_props
from src.ui.renderer import _fmt_args


def test_fmt_args_handles_dict_json_and_plain():
    assert '"expression"' in _fmt_args({"expression": "2+2"})
    # a JSON string is parsed then pretty-printed
    assert '"x"' in _fmt_args('{"x": 1}')
    # a non-JSON string is returned as-is
    assert _fmt_args("hello") == "hello"


def test_build_chat_profiles_maps_models():
    profiles = build_chat_profiles(
        [
            ModelInfo(id="vertex/gemini-3.1-pro-preview", label="Gemini 3.1 Pro", is_default=True),
            ModelInfo(id="openrouter/deepseek-v4-pro", label="DeepSeek V4 Pro"),
        ]
    )
    assert [p.name for p in profiles] == [
        "vertex/gemini-3.1-pro-preview",
        "openrouter/deepseek-v4-pro",
    ]
    assert profiles[0].default is True and profiles[1].default is False


def test_usage_card_props_maps_metrics_to_widget():
    m = TurnMetrics(
        model="vertex/gemini-3.1-pro-preview",
        usage=TokenUsage(input_tokens=100, output_tokens=40, reasoning_tokens=30, text_tokens=10),
        cost=CostBreakdown(input_usd=0.0002, output_usd=0.00048, total_usd=0.00068),
        latency_s=1.23,
        requests=2,
        tool_calls=1,
    )
    props = usage_card_props(m)
    assert props["total_tokens"] == 140
    assert props["reasoning_tokens"] == 30
    assert props["cost_total"] == 0.00068
    assert props["tool_calls"] == 1
    assert props["model"] == "vertex/gemini-3.1-pro-preview"


def test_ensure_files_dir_creates_directory():
    ensure_files_dir()
    assert FILES_DIRECTORY.exists()
