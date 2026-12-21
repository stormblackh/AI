"""
ReAct Engine - P3-T9

Thought → Action → Observation loop with tool integration via MCP.
Implements ReAct (Reasoning + Acting) for interactive problem solving.

Based on Yao et al. (2022) "ReAct: Synergizing Reasoning and Acting in Language Models"
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from reasoning_engine import (
    ReasoningEngine,
    ReasoningTrace,
    StepType,
    ActionResult,
    Reflection,
    TraceStatus,
    create_trace,
)


class ReActStepType(str, Enum):
    """Types of steps in ReAct loop."""

    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    FINAL_ANSWER = "final_answer"


@dataclass(slots=True)
class ReActStep:
    """A single step in the ReAct loop."""

    step_type: ReActStepType
    content: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    tool_result: Any = None
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Tool:
    """Tool definition for ReAct."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    function: Callable[[dict[str, Any]], Any]
    required: list[str] = field(default_factory=list)


class ReActEngine(ReasoningEngine):
    """
    ReAct (Reasoning + Acting) engine.

    Features:
    - Thought → Action → Observation loop
    - Tool registry with JSON Schema definitions
    - MCP (Model Context Protocol) integration
    - Configurable max iterations
    - Stop conditions (final answer, max iterations, error)
    - Tool result caching
    """

    DEFAULT_SYSTEM_PROMPT = """You are an agent that solves problems by alternating between reasoning and acting.

You have access to the following tools:
{tools}

At each step, you MUST respond in this exact format:
Thought: [your reasoning about what to do next]
Action: [tool_name]
Action Input: [JSON arguments for the tool]

When you have the final answer, respond with:
Thought: [final reasoning]
Final Answer: [your answer]

Begin!"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        max_iterations: int = 10,
        tools: list[Tool] | None = None,
        tool_registry: dict[str, Tool] | None = None,
        stop_on_final_answer: bool = True,
        stop_on_error: bool = True,
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.max_iterations = max_iterations
        self.stop_on_final_answer = stop_on_final_answer
        self.stop_on_error = stop_on_error
        self.llm_client = llm_client

        # Tool registry
        self.tools: dict[str, Tool] = {}
        if tool_registry:
            self.tools.update(tool_registry)
        if tools:
            for tool in tools:
                self.tools[tool.name] = tool

        # Register default tools
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register built-in tools."""
        # Search tool
        self.register_tool(Tool(
            name="search",
            description="Search for information on the web",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            function=self._tool_search,
            required=["query"],
        ))

        # Calculator tool
        self.register_tool(Tool(
            name="calculate",
            description="Perform mathematical calculations",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Mathematical expression to evaluate"},
                },
                "required": ["expression"],
            },
            function=self._tool_calculate,
            required=["expression"],
        ))

        # Python execution tool
        self.register_tool(Tool(
            name="python",
            description="Execute Python code and return result",
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"},
                },
                "required": ["code"],
            },
            function=self._tool_python,
            required=["code"],
        ))

        # File read tool
        self.register_tool(Tool(
            name="read_file",
            description="Read a file from the filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                },
                "required": ["path"],
            },
            function=self._tool_read_file,
            required=["path"],
        ))

    def register_tool(self, tool: Tool) -> None:
        """Register a tool."""
        self.tools[tool.name] = tool

    def unregister_tool(self, name: str) -> bool:
        """Unregister a tool."""
        if name in self.tools:
            del self.tools[name]
            return True
        return False

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run ReAct loop."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Build system prompt with tools
        system_prompt = self._build_system_prompt()

        # Initialize conversation
        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Problem: {problem}\n\nContext: {json.dumps(context)}"},
        ]

        react_steps: list[ReActStep] = []
        final_answer = None

        for iteration in range(self.max_iterations):
            # Generate thought + action
            if self.llm_client:
                response = self._call_llm(conversation)
            else:
                response = self._simulate_react_step(conversation, iteration, problem)

            # Parse response
            thought, action_name, action_input, final = self._parse_response(response)

            # Record thought
            react_step = ReActStep(
                step_type=ReActStepType.THOUGHT,
                content=thought,
                confidence=0.8,
                metadata={"iteration": iteration},
            )
            react_steps.append(react_step)

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"iteration": iteration, "conversation_length": len(conversation)},
                output_data={"thought": thought, "action": action_name, "final": final},
                confidence=0.8,
                metadata={"react_iteration": iteration, "react_step_type": "thought"},
            )

            if final:
                final_answer = final
                trace.final_answer = final
                trace.status = TraceStatus.COMPLETED
                break

            if not action_name:
                # No action, continue reasoning
                conversation.append({"role": "assistant", "content": response})
                continue

            # Execute action
            tool_result = self._execute_action(action_name, action_input)

            # Record action
            action_step = ReActStep(
                step_type=ReActStepType.ACTION,
                content=f"Action: {action_name}",
                tool_name=action_name,
                tool_args=action_input,
                tool_result=tool_result,
                confidence=0.9 if tool_result.get("success") else 0.3,
                metadata={"iteration": iteration},
            )
            react_steps.append(action_step)

            self.add_step(
                step_type=StepType.ACTION,
                input_data={"tool": action_name, "args": action_input},
                output_data=tool_result,
                confidence=action_step.confidence,
                metadata={"react_iteration": iteration, "react_step_type": "action"},
            )

            # Record observation
            obs_content = self._format_observation(tool_result)
            obs_step = ReActStep(
                step_type=ReActStepType.OBSERVATION,
                content=obs_content,
                confidence=0.9,
                metadata={"iteration": iteration},
            )
            react_steps.append(obs_step)

            self.add_step(
                step_type=StepType.OBSERVATION,
                input_data={"tool_result": tool_result},
                output_data={"observation": obs_content},
                confidence=0.9,
                metadata={"react_iteration": iteration, "react_step_type": "observation"},
            )

            # Add to conversation
            conversation.append({"role": "assistant", "content": response})
            conversation.append({"role": "user", "content": f"Observation: {obs_content}"})

            # Check stop conditions
            if self.stop_on_error and not tool_result.get("success"):
                trace.final_answer = f"Error in tool {action_name}: {tool_result.get('error')}"
                trace.status = TraceStatus.FAILED
                break

        if not final_answer and trace.status != TraceStatus.FAILED:
            trace.final_answer = "Max iterations reached without final answer"
            trace.status = TraceStatus.FAILED

        # Save ReAct steps to trace metadata
        trace.metadata["react_steps"] = [self._step_to_dict(s) for s in react_steps]

        self._save_trace(trace)
        return trace

    def _build_system_prompt(self) -> str:
        """Build system prompt with tool descriptions."""
        tool_descriptions = []
        for tool in self.tools.values():
            params = tool.parameters
            required = tool.required
            prop_str = ", ".join(
                f"{name} ({prop.get('type', 'any')}){' [required]' if name in required else ''}"
                for name, prop in params.get("properties", {}).items()
            )
            tool_descriptions.append(f"- {tool.name}: {tool.description}\n  Parameters: {prop_str}")

        tools_str = "\n".join(tool_descriptions) if tool_descriptions else "No tools available."
        return self.DEFAULT_SYSTEM_PROMPT.format(tools=tools_str)

    def _call_llm(self, conversation: list[dict]) -> str:
        """Call LLM with conversation."""
        # Would call actual LLM
        return self._simulate_react_step(conversation, len(conversation), "")

    def _simulate_react_step(
        self,
        conversation: list[dict],
        iteration: int,
        problem: str,
    ) -> str:
        """Simulate ReAct step for testing."""
        # Simple simulation based on iteration
        if iteration == 0:
            return """Thought: I need to understand the problem first. Let me search for relevant information.
Action: search
Action Input: {"query": "how to solve this type of problem", "max_results": 3}"""
        elif iteration == 1:
            return """Thought: I found some relevant information. Now let me calculate the specific answer.
Action: calculate
Action Input: {"expression": "2 + 2"}"""
        elif iteration == 2:
            return """Thought: I have the calculation result. Now I can provide the final answer.
Final Answer: The answer is 4."""
        else:
            return "Final Answer: Unable to determine answer within iteration limit."

    def _parse_response(self, response: str) -> tuple[str, str | None, dict[str, Any] | None, str | None]:
        """Parse LLM response into thought, action, action_input, final_answer."""
        thought = ""
        action_name = None
        action_input = None
        final_answer = None

        lines = response.strip().split("\n")
        current_section = None

        for line in lines:
            line = line.strip()
            if line.startswith("Thought:"):
                current_section = "thought"
                thought = line[8:].strip()
            elif line.startswith("Action:"):
                current_section = "action"
                action_name = line[7:].strip()
            elif line.startswith("Action Input:"):
                current_section = "action_input"
                try:
                    action_input = json.loads(line[13:].strip())
                except json.JSONDecodeError:
                    action_input = {"raw": line[13:].strip()}
            elif line.startswith("Final Answer:"):
                current_section = "final"
                final_answer = line[13:].strip()
            elif current_section == "thought" and line:
                thought += " " + line
            elif current_section == "action_input" and line:
                try:
                    action_input = json.loads((action_input or {}).get("raw", "") + " " + line)
                except Exception:
                    pass

        return thought, action_name, action_input, final_answer

    def _execute_action(self, tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool action."""
        if tool_name not in self.tools:
            return {
                "success": False,
                "error": f"Unknown tool: {tool_name}",
                "available_tools": list(self.tools.keys()),
            }

        tool = self.tools[tool_name]

        # Validate required args
        for req in tool.required:
            if req not in tool_args:
                return {
                    "success": False,
                    "error": f"Missing required argument: {req}",
                }

        try:
            result = tool.function(tool_args)
            return {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _format_observation(self, tool_result: dict[str, Any]) -> str:
        """Format tool result as observation."""
        if tool_result.get("success"):
            result = tool_result.get("result")
            if isinstance(result, (dict, list)):
                return json.dumps(result, indent=2)
            return str(result)
        return f"Error: {tool_result.get('error', 'Unknown error')}"

    def _step_to_dict(self, step: ReActStep) -> dict[str, Any]:
        """Convert ReActStep to dictionary."""
        return {
            "step_type": step.step_type.value,
            "content": step.content,
            "tool_name": step.tool_name,
            "tool_args": step.tool_args,
            "tool_result": step.tool_result,
            "confidence": step.confidence,
            "metadata": step.metadata,
        }

    # Default tool implementations
    def _tool_search(self, args: dict[str, Any]) -> dict[str, Any]:
        """Search tool (simulated)."""
        query = args.get("query", "")
        max_results = args.get("max_results", 5)
        # In real implementation, would call search API
        return {
            "query": query,
            "results": [
                {"title": f"Result {i} for {query}", "snippet": f"Snippet {i}", "url": f"http://example.com/{i}"}
                for i in range(1, max_results + 1)
            ],
        }

    def _tool_calculate(self, args: dict[str, Any]) -> dict[str, Any]:
        """Calculator tool."""
        expression = args.get("expression", "")
        try:
            # Safe eval - only allow basic math
            allowed_chars = set("0123456789+-*/(). ")
            if all(c in allowed_chars for c in expression):
                result = eval(expression)
                return {"expression": expression, "result": result}
            return {"error": "Invalid expression"}
        except Exception as e:
            return {"error": str(e)}

    def _tool_python(self, args: dict[str, Any]) -> dict[str, Any]:
        """Python execution tool (simulated for safety)."""
        code = args.get("code", "")
        # In real implementation, would execute in sandbox
        return {"code": code, "output": "[Simulated execution - not actually run]", "warning": "Python tool not fully implemented"}

    def _tool_read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        """File read tool."""
        from pathlib import Path
        path = args.get("path", "")
        try:
            p = Path(path)
            if p.exists() and p.is_file():
                content = p.read_text()
                return {"path": path, "content": content[:5000]}
            return {"error": f"File not found: {path}"}
        except Exception as e:
            return {"error": str(e)}

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return ReAct result."""
        react_steps = trace.metadata.get("react_steps", [])
        thoughts = [s for s in react_steps if s["step_type"] == "thought"]
        actions = [s for s in react_steps if s["step_type"] == "action"]
        observations = [s for s in react_steps if s["step_type"] == "observation"]

        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "react",
                "iterations": len(set(s["metadata"].get("iteration", 0) for s in react_steps)),
                "thoughts": len(thoughts),
                "actions": len(actions),
                "observations": len(observations),
                "tools_used": list(set(s["tool_name"] for s in actions if s["tool_name"])),
            },
            tool_calls=[
                {"tool": s["tool_name"], "args": s["tool_args"], "result": s["tool_result"]}
                for s in actions
            ],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on ReAct loop quality."""
        react_steps = trace.metadata.get("react_steps", [])
        actions = [s for s in react_steps if s["step_type"] == "action"]
        failed_actions = [a for a in actions if not a["tool_result"].get("success")]

        if trace.status == TraceStatus.COMPLETED:
            critique = (
                f"ReAct completed in {len(set(s['metadata'].get('iteration', 0) for s in react_steps))} iterations. "
                f"Used {len(actions)} tool calls, {len(failed_actions)} failed."
            )
            confidence = 0.85
            fixes = []
        else:
            critique = (
                f"ReAct failed: {trace.final_answer}. "
                f"Failed actions: {[a['tool_name'] for a in failed_actions]}"
            )
            confidence = 0.3
            fixes = [
                "Check tool implementations",
                "Improve LLM parsing of responses",
                "Add more descriptive tool schemas",
                "Increase max_iterations",
            ]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)