"""Typed helpers over Pydantic AI message histories for MCP tool results.

MCP transports hand a tool result back as a dict, a JSON string, or a
Python-repr string depending on the hop. This module is the ONE place that
parses those payloads, so the output validators' "did the tool really run and
succeed?" checks don't re-implement fragile substring sniffing per agent.
"""

from __future__ import annotations

import ast
import json
from typing import Any, Dict, Iterator, List, Optional

from pydantic_ai.messages import ToolReturnPart


def coerce_dict(content: Any) -> Optional[Dict[str, Any]]:
    """Best-effort coerce a tool-return payload into a dict. MCP results arrive as
    a dict, a JSON string, or a Python-repr string depending on the transport."""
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
