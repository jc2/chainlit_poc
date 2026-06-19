import asyncio
from src.agent import agent

async def async_main():
    print("Starting agentic scripts...")
    print("Calling Pydantic AI agent...")
    result = await agent.run("Hello, who are you and how can you help me today?")
    print("\n--- Agent Response ---")
    print(result.output)
    print("----------------------\n")

def main():
    asyncio.run(async_main())

if __name__ == "__main__":
    main()
