from langchain_openrouter import ChatOpenRouter
from .base import BaseTool


class LLMTool(BaseTool):
    name = "llm_query"
    description = "Get general knowledge, summaries, or overviews. Use this for open-ended questions, explanations, or when search fails. Input: a natural language question."

    def __init__(self, model: ChatOpenRouter, max_tokens: int = 200):
        self._model = model
        self._max_tokens = max_tokens

    def execute(self, query: str) -> str:
        response = self._model.invoke(
            f"Answer this query concisely: {query}",
            temperature=0.3,
            max_tokens=self._max_tokens,
        )
        return response.content.strip()
