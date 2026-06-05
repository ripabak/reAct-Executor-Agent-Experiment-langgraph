"""Run the LLM-powered ReAct agent using OpenRouter. Requires OPENROUTER_API_KEY in .env."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_openrouter import ChatOpenRouter
from config.config import Config
from src.agents.react_llm import LLMReActAgent
from src.tools.llm_tools import LLMTool
from src.tools.mock_tools import MockSearchTool, MockWeatherTool


def main():
    if not Config.OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    print(f"Model : {Config.OPENROUTER_MODEL}")
    print(f"Max   : {Config.MAX_ITERATIONS} iterations")
    print("-" * 50)

    model = ChatOpenRouter(
        model=Config.OPENROUTER_MODEL,
        api_key=Config.OPENROUTER_API_KEY,
        base_url=Config.OPENROUTER_BASE_URL,
        app_title=Config.OPENROUTER_APP_NAME,
        temperature=0.1,
    )

    search_tool = MockSearchTool()
    weather_tool = MockWeatherTool()
    llm_tool = LLMTool(model=model)

    agent = LLMReActAgent(
        model=model,
        tools=[search_tool, weather_tool, llm_tool],
        max_iterations=Config.MAX_ITERATIONS,
        verbose=True,
    )

    print("\nUser  : Tell me about Tokyo and Japan")
    result = agent.invoke("Tell me about Tokyo and Japan")

    print("\n" + "=" * 50)
    final_msgs = [m for m in result["messages"] if m.startswith("Final Answer:")]
    if final_msgs:
        print(f"Answer: {final_msgs[-1].replace('Final Answer:', '').strip()}")
    print(f"Iter  : {result['iterations']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
