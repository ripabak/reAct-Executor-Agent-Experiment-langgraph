from abc import ABC, abstractmethod
from src.state.schemas import AgentState
from src.tools.base import BaseTool


class ReActAgent(ABC):
    def __init__(
        self,
        tools: list[BaseTool] | None = None,
        max_iterations: int = 5,
        name: str = "ReActAgent",
    ):
        self.tools = tools or []
        self.max_iterations = max_iterations
        self.name = name
        self._tool_map = {t.name: t for t in self.tools}

    def get_tool(self, name: str) -> BaseTool | None:
        return self._tool_map.get(name)

    def register_tool(self, tool: BaseTool) -> None:
        self.tools.append(tool)
        self._tool_map[tool.name] = tool

    def format_messages(self, state: AgentState) -> str:
        return "\n".join(state["messages"])

    @abstractmethod
    def reason(self, state: AgentState) -> dict:
        ...

    @abstractmethod
    def act(self, state: AgentState) -> dict:
        ...

    def invoke(self, user_input: str) -> AgentState:
        from langgraph.graph import StateGraph
        from src.graphs.builders import build_graph, create_base_reasoning_node, create_base_action_node

        workflow = build_graph(
            reasoning_fn=create_base_reasoning_node(self),
            action_fn=create_base_action_node(self),
        )
        app = workflow.compile()
        initial_state: AgentState = {
            "messages": [f"User: {user_input}"],
            "iterations": 0,
            "next_action": "",
        }
        return app.invoke(initial_state)
