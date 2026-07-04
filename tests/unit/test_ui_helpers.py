"""Layer: the consumer's pure helpers (src/ui/renderer).

We don't drive the full Chainlit renderer here (it needs a live Chainlit
context). Instead we test the framework-agnostic helpers: argument formatting and
the metrics->Markdown summary (the token/cost step content, shown like the
reasoning/tool steps instead of a card).
"""

from chainlit.config import FILES_DIRECTORY

from src.core import CostBreakdown, TokenUsage, TurnMetrics
from src.ui import accumulate_usage, ensure_files_dir, metrics_summary, session_usage_markdown
from src.ui.renderer import _fmt_args, usage_card_props


def test_fmt_args_handles_dict_json_and_plain():
    assert '"expression"' in _fmt_args({"expression": "2+2"})
    assert '"x"' in _fmt_args('{"x": 1}')  # a JSON string is parsed + pretty-printed
    assert _fmt_args("hello") == "hello"  # a non-JSON string is returned as-is


def test_metrics_summary_includes_tokens_cost_and_tools():
    m = TurnMetrics(
        model="claude-haiku-4-5",
        usage=TokenUsage(input_tokens=100, output_tokens=40, reasoning_tokens=30, text_tokens=10),
        cost=CostBreakdown(input_usd=0.0001, output_usd=0.0002, total_usd=0.0003),
        latency_s=2.0,
        tool_calls=2,
    )
    summary = metrics_summary(m)
    assert "claude-haiku-4-5" in summary
    assert "140" in summary  # total tokens
    assert "reasoning 30" in summary
    assert "0.000300" in summary  # cost formatted
    assert "Tool calls**: 2" in summary
    assert "2000 ms" in summary  # latency
    assert "20.0 tok/s" in summary  # 40 output / 2s


def _metrics(inp, out, cost, reasoning=0):
    return TurnMetrics(
        model="claude-haiku-4-5",
        usage=TokenUsage(input_tokens=inp, output_tokens=out, reasoning_tokens=reasoning),
        cost=CostBreakdown(total_usd=cost),
    )


def test_accumulate_usage_folds_turns():
    totals = {}
    totals = accumulate_usage(totals, _metrics(100, 40, 0.01, reasoning=10))
    totals = accumulate_usage(totals, _metrics(200, 60, 0.02, reasoning=20))
    assert totals == {
        "turns": 2,
        "input_tokens": 300,
        "output_tokens": 100,
        "reasoning_tokens": 30,
        "cost_usd": 0.03,
    }
    md = session_usage_markdown(totals)
    assert "Turns**: 2" in md
    assert "400" in md  # total tokens
    assert "0.0300" in md  # total cost


def test_usage_card_props_splits_pie_slices():
    totals = {"turns": 2, "input_tokens": 300, "output_tokens": 100, "reasoning_tokens": 30, "cost_usd": 0.03}
    props = usage_card_props(totals)
    # Non-overlapping slices: input + reasoning + answer == total tokens.
    assert props["input_tokens"] == 300
    assert props["reasoning_tokens"] == 30
    assert props["answer_tokens"] == 70  # output(100) - reasoning(30)
    assert props["total_tokens"] == 400
    assert props["input_tokens"] + props["reasoning_tokens"] + props["answer_tokens"] == 400


def test_ensure_files_dir_creates_directory():
    ensure_files_dir()
    assert FILES_DIRECTORY.exists()
