"""Run the hardcoded ReAct agent with mock tools for demonstration."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.react_hardcoded import HardcodedReActAgent
from src.tools.mock_tools import MockSearchTool, MockCalculatorTool


def main():
    search_tool = MockSearchTool()
    agent = HardcodedReActAgent(tools=[search_tool], max_iterations=5)
    agent.set_queries([
        "weather tokyo",
        "population japan",
        "japan language",
    ])

    result = agent.invoke("Tell me about Tokyo and Japan")

    print("\n=== Hardcoded ReAct Agent Output ===\n")
    for msg in result["messages"]:
        print(msg)
    print(f"\nTotal iterations: {result['iterations']}")


if __name__ == "__main__":
    main()
