from src.agents.base import ReActAgent
from src.state.schemas import AgentState


class HardcodedReActAgent(ReActAgent):
    def __init__(self, tools=None, max_iterations=5):
        super().__init__(tools=tools, max_iterations=max_iterations, name="HardcodedReAct")
        self._queries: list[str] = []

    def set_queries(self, queries: list[str]) -> None:
        self._queries = queries

    def reason(self, state: AgentState) -> dict:
        iterations = state.get("iterations", 0)

        if iterations >= len(self._queries):
            return {
                "messages": ["Thought: I have enough information to answer"],
                "next_action": "end",
                "iterations": iterations + 1,
            }

        query = self._queries[iterations]
        return {
            "messages": [f"Thought: I need to search for: {query}"],
            "next_action": "action",
            "iterations": iterations + 1,
        }

    def act(self, state: AgentState) -> dict:
        iterations = state.get("iterations", 0)
        if iterations < 1 or iterations > len(self._queries):
            return {
                "messages": ["Thought: No more queries to run"],
                "next_action": "end",
                "iterations": iterations,
            }

        query = self._queries[iterations - 1]

        if self.tools:
            tool = self.tools[0]
            result = tool.execute(query)
        else:
            result = f"No tools available for query: {query}"

        return {
            "messages": [
                f"Action: search('{query}')",
                f"Observation: {result}",
            ],
            "next_action": "reasoning",
            "iterations": iterations,
        }
