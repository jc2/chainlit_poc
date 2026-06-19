import pytest
from src.agent import agent


@pytest.mark.asyncio
async def test_agent_returns_non_empty_response():
    # Integration test: calls the real LLM through the LiteLLM proxy.
    # Requires LITELLM_BASE_URL, POC_API_KEY and a valid LLM_MODEL in the env.
    result = await agent.run("Reply with exactly: pong")

    assert result is not None
    assert isinstance(result.output, str)
    assert len(result.output) > 0
