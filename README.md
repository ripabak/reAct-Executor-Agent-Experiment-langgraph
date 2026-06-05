# ReAct Executor Agent Experiment

A modular LangGraph-based ReAct (Reasoning + Acting) agent experiment project using **OpenRouter** for LLM access. Clean, pluggable architecture for easy experimentation.

## Project Structure

```
.
├── config/                     # Configuration management
│   ├── __init__.py
│   └── config.py               # Env-based config (OPENROUTER_API_KEY, model, etc.)
├── src/
│   ├── agents/                 # Agent implementations
│   │   ├── base.py             # Abstract base agent (ReActAgent)
│   │   ├── react_hardcoded.py  # Hardcoded step-by-step ReAct agent
│   │   └── react_llm.py        # LLM-powered dynamic ReAct agent
│   ├── graphs/                 # Graph construction utilities
│   │   └── builders.py         # StateGraph builders for ReAct workflow
│   ├── state/                  # State type definitions
│   │   └── schemas.py          # AgentState TypedDict schemas
│   └── tools/                  # Tool implementations (pluggable)
│       ├── base.py             # Base tool classes and decorator
│       ├── mock_tools.py       # Mock tools (search, weather, calculator)
│       └── llm_tools.py        # LLM-as-tool wrapper (via OpenRouter)
├── examples/                   # Runnable example scripts
│   ├── run_hardcoded.py        # Hardcoded agent demo (no API key needed)
│   ├── run_llm.py              # OpenRouter-powered agent demo
│   └── run_interactive.py      # Interactive experiment mode
├── main.py                     # Entry point
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
└── README.md
```

## Quick Start

### 1. Get an OpenRouter API Key

Sign up at [openrouter.ai](https://openrouter.ai) and get your API key from [Settings > Keys](https://openrouter.ai/settings/keys).

### 2. Clone & Set Up Environment

```bash
python3 -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .\.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
```

Edit `.env` and add your OpenRouter API key:

```
OPENROUTER_API_KEY=sk-or-v1-your-actual-key
OPENROUTER_MODEL=openai/gpt-4o          # Change to any model on OpenRouter
MAX_ITERATIONS=5
```

Available models include: `openai/gpt-4o`, `anthropic/claude-sonnet-4.5`, `google/gemini-2.5-flash`, `meta-llama/llama-4-maverick`, etc. Browse at [openrouter.ai/models](https://openrouter.ai/models).

### 4. Run

**Hardcoded agent (no API key needed):**

```bash
python examples/run_hardcoded.py
```

**OpenRouter-powered agent:**

```bash
python examples/run_llm.py
```

**Interactive experiment mode:**

```bash
python examples/run_interactive.py
```

## How It Works

The ReAct pattern cycles through three steps:

1. **Reason** — The agent decides what to do next
2. **Act** — The agent executes a tool (search, query, calculate)
3. **Observe** — The agent records the result

This cycle repeats until the agent has enough information to answer.

LangGraph models this as a directed graph with conditional edges:

```
  ┌──────────┐     "action"     ┌──────────┐
  │ Reasoning ├────────────────→│  Action   │
  │   Node    │                 │   Node    │
  └─────┬─────┘                 └─────┬─────┘
        │                             │
        │ "end"                  (always returns
        │                        to reasoning)
        ▼
     ┌─────┐
     │ END │
     └─────┘
```

## OpenRouter

This project uses [OpenRouter](https://openrouter.ai) via the official [`langchain-openrouter`](https://pypi.org/project/langchain-openrouter/) package, giving you access to 200+ models from a single API.

- **Unified API** — One key, any model. Switch by changing `OPENROUTER_MODEL` in `.env`
- **Provider routing** — Control which provider serves requests (sort by cost, latency, throughput)
- **Free tier** — Many free models available for experimentation

## Extending

### Add a New Tool

Create a class extending `BaseTool` in `src/tools/`:

```python
from src.tools.base import BaseTool

class MyTool(BaseTool):
    name = "my_tool"
    description = "Does something useful"

    def execute(self, query: str) -> str:
        return f"Result for: {query}"
```

Then register it with an agent:

```python
agent.register_tool(MyTool())
```

### Add a New Agent

Extend `ReActAgent` from `src/agents/base.py` and implement `reason()` and `act()` methods.

### Experiment Variables

- `OPENROUTER_MODEL` — Switch between 200+ models (openai/, anthropic/, google/, meta-llama/, etc.)
- `MAX_ITERATIONS` — Control how many thought-action cycles the agent can run
- Tool configurations — Add/remove tools, change knowledge bases
- `OPENROUTER_APP_NAME` — Set app attribution header

## Dependencies

- **langgraph** — Graph-based agent framework
- **langchain** — LLM abstraction layer
- **langchain-openrouter** — OpenRouter integration for LangChain
- **python-dotenv** — Environment variable management

## References

- [Building ReAct Agents with LangGraph](https://machinelearningmastery.com/building-react-agents-with-langgraph-a-beginners-guide/)
- [LangGraph Installation](https://docs.langchain.com/oss/python/langgraph/install)
- [OpenRouter + LangChain Docs](https://openrouter.ai/docs/guides/community/langchain)
- [ChatOpenRouter Reference](https://docs.langchain.com/oss/python/integrations/chat/openrouter)
- [ReAct Paper (Yao et al.)](https://arxiv.org/abs/2210.03629)
