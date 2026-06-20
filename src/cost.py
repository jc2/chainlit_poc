"""Cost & provider-metadata helpers for the POC.

Two responsibilities:

1. **Cost in USD.** The LiteLLM proxy returns the real cost in the
   ``x-litellm-response-cost`` response header — but ONLY for non-streaming
   calls. In streaming mode (which Pydantic AI uses) that header is ``0.0``
   because the proxy hasn't counted tokens yet, and the cost is not in the final
   SSE chunk either. So for streaming we COMPUTE the cost from the token
   ``usage`` using a per-model price table (``MODEL_PRICING``). Prices for the
   star model were calibrated against the real cost header (see comment below).

2. **Provider metadata for the debug panel.** An httpx response hook captures the
   ``x-litellm-*`` headers (which real model answered, the upstream API base, the
   model id, …) into a ``ContextVar``, scoped per turn. Great for "show me what
   actually happened under the hood".
"""

from __future__ import annotations

import contextvars

import httpx

# ---------------------------------------------------------------------------
# Per-model pricing — USD per 1,000,000 tokens (input, output).
# ---------------------------------------------------------------------------
# ``vertex/gemini-3.1-pro-preview`` was CALIBRATED from the proxy's real cost
# header (solving cost = ci*prompt + co*completion over two sample calls):
#   input ≈ $2.00 / 1M, output ≈ $12.00 / 1M.
# The rest are reasonable estimates — adjust freely; this is a POC.
MODEL_PRICING: dict[str, dict[str, float]] = {
    "vertex/gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},  # calibrated
    "vertex/gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "vertex/gemini-3.5-flash": {"input": 0.30, "output": 2.50},
    "vertex/gemini-3.1-flash-lite": {"input": 0.10, "output": 0.40},
    "openrouter/deepseek-v4-pro": {"input": 0.50, "output": 2.00},  # estimate
    "openrouter/deepseek-v4-flash": {"input": 0.10, "output": 0.30},
}
# Used when the active model isn't in the table above.
DEFAULT_PRICING = {"input": 1.00, "output": 3.00}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> dict[str, float]:
    """Compute the USD cost of a turn from token counts and the price table.

    Returns a breakdown so the UI can show where the money went. Note:
    ``output_tokens`` already includes reasoning tokens (the proxy bills
    reasoning as output), so the reasoning cost is captured here too.
    """
    pricing = MODEL_PRICING.get(model, DEFAULT_PRICING)
    cost_input = input_tokens / 1_000_000 * pricing["input"]
    cost_output = output_tokens / 1_000_000 * pricing["output"]
    return {
        "input_usd": cost_input,
        "output_usd": cost_output,
        "total_usd": cost_input + cost_output,
        "price_input_1m": pricing["input"],
        "price_output_1m": pricing["output"],
    }


# ---------------------------------------------------------------------------
# Provider metadata capture (for the debug panel)
# ---------------------------------------------------------------------------
# ContextVar holds, per async context (i.e. per chat turn), the list of LiteLLM
# header bundles — one per HTTP request the agent made during the turn.
_litellm_meta: contextvars.ContextVar[list[dict[str, str]]] = contextvars.ContextVar(
    "litellm_meta", default=[]
)


def reset_turn() -> None:
    """Start a fresh metadata bucket for a new chat turn. Call at on_message top."""
    _litellm_meta.set([])


def get_litellm_meta() -> list[dict[str, str]]:
    """Return the metadata captured for the current turn (for the debug step)."""
    return _litellm_meta.get()


async def _capture_litellm_headers(response: httpx.Response) -> None:
    """httpx 'response' event hook.

    Runs as soon as the response headers arrive (before the streamed body), so it
    is safe with streaming — we only read headers, never the body.
    """
    interesting = {k: v for k, v in response.headers.items() if k.lower().startswith("x-litellm")}
    if interesting:
        # .get() returns the live list for this context; append mutates it in place.
        _litellm_meta.get().append(interesting)


def create_http_client() -> httpx.AsyncClient:
    """Build the httpx client Pydantic AI's OpenAIProvider will use.

    We attach the response hook here so every call the agent makes flows through
    our metadata capture. Timeouts are generous because 'thinking' models can take
    a while before the first token.
    """
    return httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=10.0),
        event_hooks={"response": [_capture_litellm_headers]},
    )
