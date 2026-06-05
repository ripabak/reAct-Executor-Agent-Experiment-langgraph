from typing import TypedDict, Annotated, Any
import operator


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next_action: str
    iterations: int


class ExtendedAgentState(TypedDict, total=False):
    messages: Annotated[list, operator.add]
    next_action: str
    iterations: int
    metadata: dict[str, Any]
