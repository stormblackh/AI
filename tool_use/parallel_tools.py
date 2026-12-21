"""
P12-T1: Parallel/batch tool execution with asyncio.gather, semaphore, error aggregation.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, AsyncGenerator, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ToolStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass
class ToolCall:
    """Represents a single tool invocation."""
    name: str
    args: dict
    tool_id: Optional[str] = None
    timeout: float = 30.0
    retries: int = 0
    retry_delay: float = 1.0


@dataclass
class ToolResult:
    """Result of a tool execution."""
    tool_id: str
    name: str
    status: ToolStatus
    result: Any = None
    error: Optional[str] = None
    duration: float = 0.0
    retries_used: int = 0


@dataclass
class BatchResult:
    """Aggregated results from batch execution."""
    results: list[ToolResult]
    total_duration: float
    completed: int
    failed: int
    timed_out: int

    @property
    def success_rate(self) -> float:
        total = self.completed + self.failed + self.timed_out
        return self.completed / total if total > 0 else 0.0


class ParallelToolExecutor:
    """
    Executes multiple tool calls in parallel with concurrency control,
    timeout handling, retry logic, and error aggregation.
    """

    def __init__(
        self,
        max_concurrency: int = 10,
        default_timeout: float = 30.0,
        default_retries: int = 0,
        retry_delay: float = 1.0,
    ):
        self.max_concurrency = max_concurrency
        self.default_timeout = default_timeout
        self.default_retries = default_retries
        self.retry_delay = retry_delay
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._tool_registry: dict[str, Callable] = {}

    def register_tool(self, name: str, func: Callable) -> None:
        """Register a tool function by name."""
        self._tool_registry[name] = func

    def register_tools(self, tools: dict[str, Callable]) -> None:
        """Register multiple tools at once."""
        self._tool_registry.update(tools)

    async def execute_batch(
        self,
        tool_calls: list[ToolCall],
        return_exceptions: bool = False,
    ) -> BatchResult:
        """
        Execute multiple tool calls in parallel with semaphore limiting.

        Args:
            tool_calls: List of ToolCall objects to execute
            return_exceptions: If True, exceptions are returned as results instead of raising

        Returns:
            BatchResult with aggregated results
        """
        if not tool_calls:
            return BatchResult(
                results=[],
                total_duration=0.0,
                completed=0,
                failed=0,
                timed_out=0,
            )

        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        start_time = time.perf_counter()

        # Create tasks for all tool calls
        tasks = [
            self._execute_with_semaphore(call)
            for call in tool_calls
        ]

        # Execute all tasks
        if return_exceptions:
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            results = []
            for i, result in enumerate(raw_results):
                if isinstance(result, Exception):
                    results.append(ToolResult(
                        tool_id=tool_calls[i].tool_id or f"tool_{i}",
                        name=tool_calls[i].name,
                        status=ToolStatus.FAILED,
                        error=str(result),
                    ))
                else:
                    results.append(result)
        else:
            results = await asyncio.gather(*tasks)

        total_duration = time.perf_counter() - start_time

        completed = sum(1 for r in results if r.status == ToolStatus.COMPLETED)
        failed = sum(1 for r in results if r.status == ToolStatus.FAILED)
        timed_out = sum(1 for r in results if r.status == ToolStatus.TIMEOUT)

        return BatchResult(
            results=results,
            total_duration=total_duration,
            completed=completed,
            failed=failed,
            timed_out=timed_out,
        )

    async def execute_streaming(
        self,
        tool_calls: list[ToolCall],
    ) -> AsyncGenerator[ToolResult, None]:
        """
        Execute tool calls and yield results as they complete (streaming).

        Args:
            tool_calls: List of ToolCall objects to execute

        Yields:
            ToolResult as each tool completes
        """
        if not tool_calls:
            return

        self._semaphore = asyncio.Semaphore(self.max_concurrency)

        # Create tasks
        tasks = {
            asyncio.create_task(self._execute_with_semaphore(call)): call
            for call in tool_calls
        }

        # Yield results as they complete
        while tasks:
            done, pending = await asyncio.wait(
                tasks.keys(),
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in done:
                call = tasks.pop(task)
                try:
                    result = await task
                    yield result
                except Exception as e:
                    yield ToolResult(
                        tool_id=call.tool_id or f"tool_{id(call)}",
                        name=call.name,
                        status=ToolStatus.FAILED,
                        error=str(e),
                    )

    async def _execute_with_semaphore(self, call: ToolCall) -> ToolResult:
        """Execute a single tool call with semaphore and retry logic."""
        async with self._semaphore:
            return await self._execute_with_retry(call)

    async def _execute_with_retry(self, call: ToolCall) -> ToolResult:
        """Execute a tool call with retry logic."""
        tool_id = call.tool_id or f"{call.name}_{id(call)}"
        timeout = call.timeout or self.default_timeout
        max_retries = call.retries if call.retries > 0 else self.default_retries
        retry_delay = call.retry_delay or self.retry_delay

        last_error = None

        for attempt in range(max_retries + 1):
            start = time.perf_counter()
            try:
                # Get the tool function
                func = self._tool_registry.get(call.name)
                if func is None:
                    raise ValueError(f"Tool '{call.name}' not registered")

                # Execute with timeout
                if asyncio.iscoroutinefunction(func):
                    result = await asyncio.wait_for(
                        func(**call.args),
                        timeout=timeout,
                    )
                else:
                    # Run sync function in thread pool
                    loop = asyncio.get_event_loop()
                    result = await asyncio.wait_for(
                        loop.run_in_executor(None, lambda: func(**call.args)),
                        timeout=timeout,
                    )

                duration = time.perf_counter() - start
                return ToolResult(
                    tool_id=tool_id,
                    name=call.name,
                    status=ToolStatus.COMPLETED,
                    result=result,
                    duration=duration,
                    retries_used=attempt,
                )

            except asyncio.TimeoutError:
                last_error = f"Tool '{call.name}' timed out after {timeout}s"
                logger.warning(f"Attempt {attempt + 1}/{max_retries + 1}: {last_error}")

            except Exception as e:
                last_error = str(e)
                logger.warning(f"Attempt {attempt + 1}/{max_retries + 1} failed: {last_error}")

            # Wait before retry (except on last attempt)
            if attempt < max_retries:
                await asyncio.sleep(retry_delay * (attempt + 1))  # Exponential backoff

        # All retries exhausted
        duration = time.perf_counter() - start
        return ToolResult(
            tool_id=tool_id,
            name=call.name,
            status=ToolStatus.FAILED,
            error=last_error or "Unknown error",
            duration=duration,
            retries_used=max_retries,
        )

    async def execute_single(self, call: ToolCall) -> ToolResult:
        """Execute a single tool call (convenience method)."""
        self._semaphore = asyncio.Semaphore(1)
        return await self._execute_with_semaphore(call)


class ToolExecutor:
    """
    Simplified sync/async tool executor for single tool calls.
    """

    def __init__(self, tools: dict[str, Callable] | None = None):
        self._tools = tools or {}

    def register(self, name: str, func: Callable) -> None:
        self._tools[name] = func

    def execute(self, name: str, **kwargs) -> Any:
        """Execute a tool synchronously."""
        func = self._tools.get(name)
        if func is None:
            raise ValueError(f"Tool '{name}' not found")
        return func(**kwargs)

    async def execute_async(self, name: str, **kwargs) -> Any:
        """Execute a tool asynchronously."""
        func = self._tools.get(name)
        if func is None:
            raise ValueError(f"Tool '{name}' not found")
        if asyncio.iscoroutinefunction(func):
            return await func(**kwargs)
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: func(**kwargs))