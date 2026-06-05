from dataclasses import dataclass, field
from typing import Any, Callable
from abc import ABC, abstractmethod


@dataclass
class ToolResult:
    success: bool
    data: str
    error: str | None = None


class BaseTool(ABC):
    name: str = "base_tool"
    description: str = "Base tool"

    @abstractmethod
    def execute(self, query: str) -> str:
        ...


def tool(func: Callable[..., str], *, name: str | None = None, description: str = "") -> BaseTool:
    class _FunctionTool(BaseTool):
        pass

    _fn_tool = _FunctionTool()
    _fn_tool.name = name or func.__name__
    _fn_tool.description = description or func.__doc__ or ""
    _fn_tool.execute = func
    return _fn_tool
