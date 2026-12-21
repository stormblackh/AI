"""
OpenAI Swarm / Responses API Protocol Implementation (P20-T4)

Provides a Swarm client for agent orchestration with handoffs, function calling,
streaming, and state management compatible with OpenAI's Swarm framework.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Optional, Union

try:
    from openai import AsyncOpenAI, OpenAI
    from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
    from openai.types.responses import Response, ResponseStreamEvent
except ImportError:
    AsyncOpenAI = None
    OpenAI = None
    ChatCompletionMessageParam = Any
    ChatCompletionToolParam = Any
    Response = Any
    ResponseStreamEvent = Any


class AgentRole(str, Enum):
    """Agent roles in the swarm."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"
    DEVELOPER = "developer"


@dataclass
class FunctionDefinition:
    """Definition of a callable function for an agent."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    strict: bool = True

    def to_openai_tool(self) -> ChatCompletionToolParam:
        """Convert to OpenAI tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "strict": self.strict,
            },
        }


@dataclass
class Agent:
    """Agent definition with instructions, functions, and handoffs."""

    name: str
    instructions: str
    functions: list[FunctionDefinition] = field(default_factory=list)
    handoffs: list[str] = field(default_factory=list)  # Target agent names
    model: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_tools(self) -> list[ChatCompletionToolParam]:
        """Get all tools in OpenAI format."""
        return [f.to_openai_tool() for f in self.functions]

    def get_handoff_tools(self, all_agents: dict[str, Agent]) -> list[ChatCompletionToolParam]:
        """Get handoff tools for agents this agent can transfer to."""
        tools = []
        for target_name in self.handoffs:
            if target_name in all_agents:
                target = all_agents[target_name]
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": f"transfer_to_{target_name}",
                            "description": f"Transfer to {target.name}: {target.instructions[:100]}",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "reason": {
                                        "type": "string",
                                        "description": "Reason for handoff",
                                    },
                                    "context": {
                                        "type": "object",
                                        "description": "Context to pass to the next agent",
                                    },
                                },
                                "required": ["reason"],
                                "additionalProperties": False,
                            },
                        },
                    }
                )
        return tools


@dataclass
class SwarmState:
    """Mutable state passed between agents during a run."""

    messages: list[ChatCompletionMessageParam] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    current_agent: Optional[str] = None
    handoff_history: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    max_turns: int = 10


@dataclass
class SwarmResult:
    """Result of a swarm run."""

    messages: list[ChatCompletionMessageParam]
    final_agent: str
    context: dict[str, Any]
    handoff_history: list[dict[str, Any]]
    usage: Optional[dict[str, int]] = None


class OpenAISwarmClient:
    """
    OpenAI Swarm client for agent orchestration.

    Supports:
    - Agent definitions with instructions, functions, and handoffs
    - Synchronous and streaming runs
    - Handoffs between agents with context preservation
    - State management across turns
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        organization: Optional[str] = None,
        default_model: str = "gpt-4o",
        max_turns: int = 10,
    ):
        if AsyncOpenAI is None:
            raise ImportError(
                "openai package required. Install with: pip install openai>=1.35"
            )

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
        )
        self.sync_client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
        )
        self.default_model = default_model
        self.max_turns = max_turns
        self.agents: dict[str, Agent] = {}
        self._function_handlers: dict[str, Callable] = {}

    def register_agent(self, agent: Agent) -> None:
        """Register an agent in the swarm."""
        self.agents[agent.name] = agent
        for func in agent.functions:
            self._function_handlers[func.name] = func.handler

    def register_agents(self, agents: list[Agent]) -> None:
        """Register multiple agents."""
        for agent in agents:
            self.register_agent(agent)

    def agent(self, name: str) -> Optional[Agent]:
        """Get agent by name."""
        return self.agents.get(name)

    async def run(
        self,
        agent: Union[str, Agent],
        messages: list[ChatCompletionMessageParam],
        context: Optional[dict[str, Any]] = None,
        max_turns: Optional[int] = None,
        stream: bool = False,
    ) -> Union[SwarmResult, AsyncIterator[ResponseStreamEvent]]:
        """
        Run the swarm starting from the given agent.

        Args:
            agent: Starting agent name or Agent instance
            messages: Initial messages
            context: Initial context
            max_turns: Maximum conversation turns
            stream: Whether to stream responses

        Returns:
            SwarmResult or async iterator of stream events
        """
        agent_name = agent.name if isinstance(agent, Agent) else agent
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' not registered")

        state = SwarmState(
            messages=messages,
            context=context or {},
            current_agent=agent_name,
            max_turns=max_turns or self.max_turns,
        )

        if stream:
            return self._stream_run(state)
        else:
            return await self._run_sync(state)

    def run_sync(
        self,
        agent: Union[str, Agent],
        messages: list[ChatCompletionMessageParam],
        context: Optional[dict[str, Any]] = None,
        max_turns: Optional[int] = None,
    ) -> SwarmResult:
        """Synchronous version of run()."""
        agent_name = agent.name if isinstance(agent, Agent) else agent
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' not registered")

        state = SwarmState(
            messages=messages,
            context=context or {},
            current_agent=agent_name,
            max_turns=max_turns or self.max_turns,
        )
        return asyncio.run(self._run_sync(state))

    async def _run_sync(self, state: SwarmState) -> SwarmResult:
        """Internal synchronous run loop."""
        while state.turn_count < state.max_turns:
            current_agent = self.agents[state.current_agent]
            state.turn_count += 1

            # Prepare tools: agent functions + handoffs
            tools = current_agent.get_tools()
            handoff_tools = current_agent.get_handoff_tools(self.agents)
            all_tools = tools + handoff_tools

            # Build messages with system prompt
            system_msg = {
                "role": "system",
                "content": current_agent.instructions,
            }
            call_messages = [system_msg] + state.messages

            # Call the model
            response = await self.client.chat.completions.create(
                model=current_agent.model,
                messages=call_messages,
                tools=all_tools if all_tools else None,
                tool_choice="auto" if all_tools else None,
                temperature=current_agent.temperature,
                max_tokens=current_agent.max_tokens,
            )

            message = response.choices[0].message
            state.messages.append(message.model_dump(exclude_none=True))

            # Handle tool calls
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    await self._handle_tool_call(tool_call, state)
            else:
                # No tool calls, check if we should continue or finish
                if state.current_agent != current_agent.name:
                    # Handoff occurred, continue with new agent
                    continue
                # No handoff, we're done
                break

        return SwarmResult(
            messages=state.messages,
            final_agent=state.current_agent,
            context=state.context,
            handoff_history=state.handoff_history,
            usage=(
                {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
                if response.usage
                else None
            ),
        )

    async def _stream_run(self, state: SwarmState) -> AsyncIterator[ResponseStreamEvent]:
        """Internal streaming run loop."""
        while state.turn_count < state.max_turns:
            current_agent = self.agents[state.current_agent]
            state.turn_count += 1

            tools = current_agent.get_tools()
            handoff_tools = current_agent.get_handoff_tools(self.agents)
            all_tools = tools + handoff_tools

            system_msg = {
                "role": "system",
                "content": current_agent.instructions,
            }
            call_messages = [system_msg] + state.messages

            stream = await self.client.chat.completions.create(
                model=current_agent.model,
                messages=call_messages,
                tools=all_tools if all_tools else None,
                tool_choice="auto" if all_tools else None,
                temperature=current_agent.temperature,
                max_tokens=current_agent.max_tokens,
                stream=True,
            )

            async for chunk in stream:
                yield chunk

                # Check for tool calls in delta
                if chunk.choices[0].delta.tool_calls:
                    # Collect full tool calls and handle after stream
                    pass

            # After stream, handle any tool calls
            # (In practice, would need to accumulate tool calls from stream)

    async def _handle_tool_call(
        self, tool_call: Any, state: SwarmState
    ) -> None:
        """Handle a single tool call, including handoffs."""
        func_name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)

        # Check if it's a handoff
        if func_name.startswith("transfer_to_"):
            target_agent = func_name[len("transfer_to_") :]
            await self._handle_handoff(target_agent, args, state, tool_call.id)
        else:
            # Regular function call
            handler = self._function_handlers.get(func_name)
            if handler:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        result = await handler(**args)
                    else:
                        result = handler(**args)
                    state.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": func_name,
                            "content": json.dumps(result),
                        }
                    )
                except Exception as e:
                    state.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": func_name,
                            "content": json.dumps({"error": str(e)}),
                        }
                    )
            else:
                state.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": json.dumps({"error": f"Function {func_name} not found"}),
                    }
                )

    async def _handle_handoff(
        self,
        target_agent: str,
        args: dict[str, Any],
        state: SwarmState,
        tool_call_id: str,
    ) -> None:
        """Handle agent handoff with context preservation."""
        if target_agent not in self.agents:
            state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": f"transfer_to_{target_agent}",
                    "content": json.dumps({"error": f"Agent {target_agent} not found"}),
                }
            )
            return

        # Record handoff
        handoff_record = {
            "from": state.current_agent,
            "to": target_agent,
            "reason": args.get("reason", ""),
            "context": args.get("context", {}),
            "turn": state.turn_count,
        }
        state.handoff_history.append(handoff_record)

        # Update context with handoff context
        if "context" in args:
            state.context.update(args["context"])

        # Switch agent
        state.current_agent = target_agent

        # Add handoff confirmation message
        state.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": f"transfer_to_{target_agent}",
                "content": json.dumps(
                    {
                        "success": True,
                        "message": f"Transferred to {target_agent}",
                        "context": state.context,
                    }
                ),
            }
        )

    def handoff(
        self,
        from_agent: Union[str, Agent],
        to_agent: Union[str, Agent],
        context: dict[str, Any],
        reason: str = "",
    ) -> dict[str, Any]:
        """
        Explicit handoff between agents.

        Args:
            from_agent: Source agent name or instance
            to_agent: Target agent name or instance
            context: Context to pass
            reason: Reason for handoff

        Returns:
            Handoff result
        """
        from_name = from_agent.name if isinstance(from_agent, Agent) else from_agent
        to_name = to_agent.name if isinstance(to_agent, Agent) else to_agent

        if from_name not in self.agents or to_name not in self.agents:
            raise ValueError("Both agents must be registered")

        return {
            "success": True,
            "from": from_name,
            "to": to_name,
            "reason": reason,
            "context": context,
        }

    async def stream(
        self,
        agent: Union[str, Agent],
        messages: list[ChatCompletionMessageParam],
        context: Optional[dict[str, Any]] = None,
        max_turns: Optional[int] = None,
    ) -> AsyncIterator[ResponseStreamEvent]:
        """Stream responses from the swarm."""
        result = await self.run(agent, messages, context, max_turns, stream=True)
        async for event in result:
            yield event


def create_agent(
    name: str,
    instructions: str,
    functions: Optional[list[FunctionDefinition]] = None,
    handoffs: Optional[list[str]] = None,
    model: str = "gpt-4o",
    **kwargs: Any,
) -> Agent:
    """Factory function to create an agent."""
    return Agent(
        name=name,
        instructions=instructions,
        functions=functions or [],
        handoffs=handoffs or [],
        model=model,
        **kwargs,
    )


def create_function(
    name: str,
    description: str,
    parameters: dict[str, Any],
    handler: Callable[..., Any],
    strict: bool = True,
) -> FunctionDefinition:
    """Factory function to create a function definition."""
    return FunctionDefinition(
        name=name,
        description=description,
        parameters=parameters,
        handler=handler,
        strict=strict,
    )


__all__ = [
    "OpenAISwarmClient",
    "Agent",
    "FunctionDefinition",
    "SwarmState",
    "SwarmResult",
    "AgentRole",
    "create_agent",
    "create_function",
]