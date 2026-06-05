"""Interactive ReAct agent for experimentation using OpenRouter."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_openrouter import ChatOpenRouter
from config.config import Config
from src.agents.react_llm import LLMReActAgent
from src.agents.react_hardcoded import HardcodedReActAgent
from src.tools.mock_tools import MockSearchTool, MockWeatherTool, MockCalculatorTool
from src.tools.llm_tools import LLMTool


def create_llm_agent():
    if not Config.OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    model = ChatOpenRouter(
        model=Config.OPENROUTER_MODEL,
        api_key=Config.OPENROUTER_API_KEY,
        base_url=Config.OPENROUTER_BASE_URL,
        app_title=Config.OPENROUTER_APP_NAME,
        temperature=0.3,
    )

    tools = [
        MockSearchTool(),
        MockWeatherTool(),
        MockCalculatorTool(),
        LLMTool(model=model),
    ]
    return LLMReActAgent(
        model=model,
        tools=tools,
        max_iterations=Config.MAX_ITERATIONS,
    )


def create_hardcoded_agent(queries=None):
    tools = [MockSearchTool(), MockWeatherTool(), MockCalculatorTool()]
    agent = HardcodedReActAgent(tools=tools, max_iterations=5)
    agent.set_queries(queries or ["weather tokyo", "population japan"])
    return agent


def print_banner():
    print("=" * 60)
    print("   ReAct Agent Executor — Interactive Experiment Mode")
    print(f"   Provider: OpenRouter | Model: {Config.OPENROUTER_MODEL}")
    print("=" * 60)


def print_menu():
    print("\nOptions:")
    print("  1. Run LLM-powered agent (single query)")
    print("  2. Run hardcoded agent (predefined queries)")
    print("  3. Run LLM-powered agent with custom query")
    print("  4. Run LLM-powered agent in chat mode")
    print("  q. Quit")
    print()


def main():
    print_banner()
    print_menu()

    llm_agent = None
    hardcoded_agent = None

    while True:
        choice = input("> ").strip().lower()

        if choice == "q":
            print("Goodbye!")
            break
        elif choice == "1":
            if llm_agent is None:
                print("Initializing LLM agent via OpenRouter...")
                llm_agent = create_llm_agent()
            result = llm_agent.invoke("Tell me about Tokyo and Japan")
            print("\n" + "-" * 40)
            for msg in result["messages"]:
                print(msg)
            print(f"\nIterations: {result['iterations']}")
            print("-" * 40)
        elif choice == "2":
            if hardcoded_agent is None:
                hardcoded_agent = create_hardcoded_agent()
            result = hardcoded_agent.invoke("Tell me about Tokyo")
            print("\n" + "-" * 40)
            for msg in result["messages"]:
                print(msg)
            print(f"\nIterations: {result['iterations']}")
            print("-" * 40)
        elif choice == "3":
            if llm_agent is None:
                print("Initializing LLM agent via OpenRouter...")
                llm_agent = create_llm_agent()
            query = input("Enter your question: ").strip()
            if not query:
                print("Empty query. Skipping.")
                continue
            result = llm_agent.invoke(query)
            print("\n" + "-" * 40)
            for msg in result["messages"]:
                print(msg)
            print(f"\nIterations: {result['iterations']}")
            print("-" * 40)
        elif choice == "4":
            if llm_agent is None:
                print("Initializing LLM agent via OpenRouter...")
                llm_agent = create_llm_agent()
            print("Chat mode. Type 'exit' to return to menu.")
            while True:
                query = input("\nYou: ").strip()
                if query.lower() == "exit":
                    break
                if not query:
                    continue
                result = llm_agent.invoke(query)
                print()
                for msg in result["messages"]:
                    if msg.startswith("Final Answer:"):
                        print(f"Agent: {msg.replace('Final Answer:', '').strip()}")
                    elif msg.startswith("Observation:"):
                        print(f"  [obs] {msg}")
                    elif msg.startswith("Thought:"):
                        print(f"  [think] {msg}")
                    elif msg.startswith("Action:"):
                        print(f"  [act] {msg}")
                print(f"\n  [iterations: {result['iterations']}]")
            print("Exited chat mode.")
        else:
            print("Invalid option. Choose 1-4 or q.")
            print_menu()


if __name__ == "__main__":
    main()
