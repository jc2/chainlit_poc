"""The PRODUCER side: the agent that turns a user message into an AgentEvent stream.

This package is one half of the Ports & Adapters split (the other is `src/ui`).
It speaks Pydantic AI; it never imports Chainlit. Its only output is the contract
in `src/core`.

    from src.agent import PydanticAIRunner
"""

from src.agent.runner import AgentRunner
from src.agent.pydantic_runner import PydanticAIRunner

__all__ = ["AgentRunner", "PydanticAIRunner"]
