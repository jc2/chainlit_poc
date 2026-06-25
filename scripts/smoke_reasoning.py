"""Smoke test: does Pydantic AI capture reasoning + tool events while STREAMING?

Not part of the app. A de-risking probe that walks `agent.iter()` once and logs,
without assuming exact import names, which events actually arrive from the
LiteLLM proxy. It tells us whether reasoning can be shown live (deltas) or must
be read from the final message.

Usage:  PYTHONPATH=. uv run python scripts/smoke_reasoning.py
"""

import asyncio
import os
from collections import Counter

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

load_dotenv()

# --- Model pointing at the LiteLLM proxy (same as src/agent/pydantic_agent.py) ---
provider = OpenAIProvider(
    base_url=os.getenv("LITELLM_BASE_URL", "http://localhost:4000"),
    api_key=os.getenv("POC_API_KEY"),
)
model = OpenAIChatModel(os.getenv("LLM_MODEL", "vertex/gemini-3.1-pro-preview"), provider=provider)

# Try to activate the model's "thinking". Use Pydantic AI's native setting and,
# if it's missing in this version, fall back to extra_body (LiteLLM).
try:
    from pydantic_ai.models.openai import OpenAIChatModelSettings

    settings = OpenAIChatModelSettings(openai_reasoning_effort="low")
    print("[settings] using OpenAIChatModelSettings(openai_reasoning_effort='low')")
except Exception as e:  # pragma: no cover - version dependent
    settings = {"extra_body": {"reasoning_effort": "low"}}
    print(f"[settings] extra_body fallback (reason: {e})")

agent = Agent(model, model_settings=settings)


# --- A fake tool to trigger FunctionToolCallEvent ---------------------------
@agent.tool_plain
def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression, e.g. '23 * 47'."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 (POC)
    except Exception as exc:
        return f"error: {exc}"


async def main() -> None:
    prompt = "What is 23 * 47? Use the calculator tool to be sure and briefly explain your reasoning."

    seen = Counter()  # event types -> count
    thinking_stream = []  # reasoning chunks received via streaming
    text_stream = []  # text chunks received via streaming

    print("\n=== STREAMING (agent.iter + node.stream) ===")
    async with agent.iter(prompt) as run:
        async for node in run:
            if hasattr(node, "stream") and (
                Agent.is_model_request_node(node) or Agent.is_call_tools_node(node)
            ):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        ename = type(event).__name__
                        seen[ename] += 1
                        # Defensive inspection: look at .part / .delta without assuming types.
                        for obj in (getattr(event, "part", None), getattr(event, "delta", None)):
                            cd = getattr(obj, "content_delta", None) or getattr(obj, "content", None)
                            oname = type(obj).__name__ if obj is not None else ""
                            if cd and "Thinking" in oname:
                                thinking_stream.append(cd)
                            elif cd and "Text" in oname:
                                text_stream.append(cd)
                        tname = getattr(getattr(event, "part", None), "tool_name", None)
                        if tname:
                            print(f"  · {ename} -> tool={tname}")
            else:
                print(f"[node] {type(node).__name__}")

    result = run.result
    print("\n=== SUMMARY ===")
    print("events seen:", dict(seen))
    print(f"reasoning via streaming: {sum(len(t) for t in thinking_stream)} chars in {len(thinking_stream)} deltas")
    print(f"text via streaming:      {sum(len(t) for t in text_stream)} chars in {len(text_stream)} deltas")
    if thinking_stream:
        print("  reasoning preview:", repr("".join(thinking_stream)[:160]))

    print("\n=== FALLBACK (parts of the final message) ===")
    parts_seen = Counter()
    for msg in result.all_messages():
        for p in getattr(msg, "parts", []):
            parts_seen[type(p).__name__] += 1
    print("parts in all_messages():", dict(parts_seen))

    usage = run.usage  # property in pydantic-ai 1.x
    print("\n=== USAGE ===")
    print("usage:", usage)

    print("\nfinal output:", repr(result.output[:200]))


if __name__ == "__main__":
    asyncio.run(main())
