from langgraph.graph import StateGraph, END
from typing import Callable

from src.state.schemas import AgentState


def create_base_reasoning_node(agent) -> Callable:
    def reasoning_node(state: AgentState) -> dict:
        return agent.reason(state)
    return reasoning_node


def create_base_action_node(agent) -> Callable:
    def action_node(state: AgentState) -> dict:
        return agent.act(state)
    return action_node


def build_graph(
    reasoning_fn: Callable,
    action_fn: Callable,
    router_fn: Callable | None = None,
    state_schema: type = AgentState,
) -> StateGraph:
    if router_fn is None:
        def router_fn(state): return state["next_action"]

    workflow = StateGraph(state_schema)
    workflow.add_node("reasoning", reasoning_fn)
    workflow.add_node("action", action_fn)
    workflow.set_entry_point("reasoning")
    workflow.add_conditional_edges("reasoning", router_fn, {
        "action": "action",
        "end": END,
        "reasoning": "reasoning",
    })
    workflow.add_edge("action", "reasoning")
    return workflow


def build_hardcoded_graph(agent) -> StateGraph:
    return build_graph(
        reasoning_fn=create_base_reasoning_node(agent),
        action_fn=create_base_action_node(agent),
    )


def build_llm_graph(agent) -> StateGraph:
    return build_graph(
        reasoning_fn=create_base_reasoning_node(agent),
        action_fn=create_base_action_node(agent),
    )
