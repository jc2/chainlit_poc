import os
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

# Load environment variables
load_dotenv()

# LiteLLM proxy: the app talks to a local LiteLLM gateway (default http://localhost:4000)
# using the OpenAI-compatible API. The model name must match a `model_name` defined
# in the proxy's config (provider-prefixed, e.g. "openrouter/deepseek-v4-flash").
provider = OpenAIProvider(
    base_url=os.getenv("LITELLM_BASE_URL", "http://localhost:4000"),
    api_key=os.getenv("POC_API_KEY", "sk-REPLACE_WITH_YOUR_VIRTUAL_KEY"),
)
llm_model_name = os.getenv("LLM_MODEL", "openrouter/deepseek-v4-flash")
model = OpenAIChatModel(llm_model_name, provider=provider)

# Single shared agent used by app.py, main.py and chat.py.
agent = Agent(
    model,
    system_prompt=(
        "You are an exceptionally helpful, friendly, and empathetic Artificial "
        "Intelligence assistant. Your purpose is to help the user in the clearest, "
        "most concise, and most useful way possible. Always respond in a structured "
        "manner, using lists when appropriate, and maintain an enthusiastic and "
        "collaborative tone."
    ),
)
