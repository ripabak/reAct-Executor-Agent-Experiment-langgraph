import sys

from langchain_openrouter import ChatOpenRouter

from src.agents.base import ReActAgent
from src.state.schemas import AgentState


class LLMReActAgent(ReActAgent):
    def __init__(
        self,
        model: ChatOpenRouter,
        tools=None,
        max_iterations=5,
        verbose: bool = True,
        system_prompt: str | None = None,
    ):
        super().__init__(tools=tools, max_iterations=max_iterations, name="LLMReAct")
        self._model = model
        self._model_name = model.model_name
        self._verbose = verbose
        self._system_prompt = system_prompt or (
            "You are an AI agent. Gather info using tools, then answer."
            "Use search for specific facts, weather for weather, calculator for math."
            "Use llm_query for general knowledge questions and overviews."
            "ALWAYS output ONE line: ACTION: <tool>: <input> or FINAL: <answer>."
            "Be concise."
        )

    def _log(self, msg: str) -> None:
        if self._verbose:
            sys.stdout.write(msg)
            sys.stdout.flush()

    def _build_prompt(self, state: AgentState) -> str:
        last_msgs = state["messages"][-6:] if len(state["messages"]) > 6 else state["messages"]
        history = "\n".join(last_msgs)
        tool_descriptions = "\n".join(
            f"- {t.name}: {t.description}" for t in self.tools
        )
        iterations = state.get("iterations", 0)

        return f"""{self._system_prompt}

Tools:
{tool_descriptions}

History:
{history}

Iter: {iterations + 1}/{self.max_iterations}

ALWAYS ACTION or FINAL. ONE LINE. No THOUGHT prefix."""

    def _parse_response(self, response: str) -> tuple[str, str]:
        text = response.strip()
        upper = text.upper()

        final_idx = upper.find("FINAL:")
        action_idx = upper.find("ACTION:")
        xml_idx = upper.find("<LONGCAT_TOOL_CALL>")

        markers = [
            (final_idx, "FINAL:", "end"),
            (action_idx, "ACTION:", "action"),
            (xml_idx, "<LONGCAT_TOOL_CALL>", "action"),
        ]
        markers = [(idx, prefix, rtype) for idx, prefix, rtype in markers if idx >= 0]
        markers.sort(key=lambda x: x[0])

        for marker, prefix, rtype in markers:
                rest = text[marker + len(prefix):].strip()
                if rtype == "end":
                    return "end", rest
                if rtype == "action" and prefix == "<LONGCAT_TOOL_CALL>":
                    if ":" in rest:
                        tn, ti = rest.split(":", 1)
                        tn = tn.strip()
                        ti = ti.strip()
                        if tn in self._tool_map:
                            return "action", f"{tn}:{ti}"
                    segs = rest.split("\n")
                    tool_name = ""
                    tool_input = ""
                    for s in segs:
                        s = s.strip().lower()
                        if s.startswith("<longcat_arg_key>"):
                            name_candidate = s.replace("<longcat_arg_key>", "").replace("</longcat_arg_key>", "").strip()
                            if name_candidate not in ("input",):
                                tool_name = name_candidate
                            elif name_candidate == "input":
                                tool_name = tool_name or "search"
                        elif s.startswith("<longcat_arg_value>"):
                            tool_input = s.replace("<longcat_arg_value>", "").replace("</longcat_arg_value>", "").strip()
                    return "action", f"{tool_name or 'search'}:{tool_input or rest}"
                if rtype == "action":
                    if ":" in rest:
                        candidate_tool = rest.split(":", 1)[0].strip()
                        if candidate_tool in self._tool_map:
                            tool_input = rest.split(":", 1)[1].strip()
                            return "action", f"{candidate_tool}:{tool_input}"

        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            line_upper = line.upper()
            if line_upper.startswith("FINAL:"):
                return "end", line.split(":", 1)[1].strip()
            if line_upper.startswith("ACTION:"):
                rest = line.split(":", 1)[1].strip()
                if ":" in rest:
                    tn, ti = rest.split(":", 1)
                    return "action", f"{tn.strip()}:{ti.strip()}"
                return "action", rest

        fallback = text.split("\n")
        fallback = [l.strip() for l in fallback if l.strip()]
        last = fallback[-1] if fallback else text
        last = last.removeprefix("THOUGHT:").removeprefix("THOHT:").strip()
        return "reasoning", last

    def reason(self, state: AgentState) -> dict:
        iterations = state.get("iterations", 0)

        if iterations >= self.max_iterations:
            self._log("\n  [max iter] Stopping.\n")
            return {
                "messages": ["Thought: Reached maximum iterations."],
                "next_action": "end",
                "iterations": iterations,
            }

        prompt = self._build_prompt(state)
        self._log(f"  [think #{iterations + 1}] ")

        full_response = ""
        for chunk in self._model.stream(prompt, temperature=0.1, max_tokens=200):
            text = chunk.text if hasattr(chunk, "text") else ""
            if text:
                self._log(text)
                full_response += text

        self._log("\n")
        decision = full_response.strip()
        action_type, content = self._parse_response(decision)

        if action_type == "end":
            return {
                "messages": [f"Thought: {decision}", f"Final Answer: {content}"],
                "next_action": "end",
                "iterations": iterations,
            }
        elif action_type == "action":
            return {
                "messages": [f"Thought: {decision}"],
                "next_action": "action",
                "iterations": iterations,
            }
        else:
            return {
                "messages": [f"Thought: {content}"],
                "next_action": "reasoning",
                "iterations": iterations + 1,
            }

    def act(self, state: AgentState) -> dict:
        last_message = state["messages"][-1]
        iterations = state.get("iterations", 0)

        parsed = self._parse_response(last_message.replace("Thought: ", ""))
        _, tool_spec = parsed

        if ":" in tool_spec:
            tool_name, tool_input = tool_spec.split(":", 1)
            tool_name = tool_name.strip()
            tool_input = tool_input.strip()
        else:
            tool_name = tool_spec.strip()
            tool_input = ""

        self._log(f"  [act] {tool_name}('{tool_input}')\n")

        tool = self.get_tool(tool_name)
        if tool is None:
            result = f"Tool '{tool_name}' not found. Available: {list(self._tool_map.keys())}"
        else:
            result = tool.execute(tool_input)

        self._log(f"  [obs] {result[:200]}\n")

        return {
            "messages": [
                f"Action: {tool_name}('{tool_input}')",
                f"Observation: {result}",
            ],
            "next_action": "reasoning",
            "iterations": iterations + 1,
        }
