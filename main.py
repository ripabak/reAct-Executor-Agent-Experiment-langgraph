"""ReAct Executor Agent — Main entry point."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    print("ReAct Executor Agent Experiment")
    print("-------------------------------")
    print("\nRun an example:")
    print("  python examples/run_hardcoded.py    — Hardcoded ReAct agent (no API key needed)")
    print("  python examples/run_llm.py          — LLM-powered ReAct agent (needs OPENROUTER_API_KEY)")
    print("  python examples/run_interactive.py  — Interactive experiment mode")
    print()
    print("Setup: Copy .env.example to .env and add your OPENROUTER_API_KEY")
    print("Free API key at: https://openrouter.ai/settings/keys")


if __name__ == "__main__":
    main()
