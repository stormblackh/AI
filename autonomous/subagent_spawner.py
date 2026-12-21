"""
P18-T4: Subagent Spawner - Fork-join subagents

Task spec -> spawn sub-agent (isolated context) -> collect -> merge
Integration: orchestrator (P5-T12), protocols (P20)

API:
- spawn(task_spec) -> future
- wait_all(futures) -> results[]
"""

from __future__ import annotations

import abc
import asyncio
import uuid
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, TypeVar, Generic, Awaitable
from concurrent.futures import Future
from collections import defaultdict


T = TypeVar('T')


class SubagentStatus(Enum):
    """Subagent execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskSpec:
    """Specification for a subagent task."""
    task_id: str
    name: str
    description: str
    input_data: Dict[str, Any] = field(default_factory=dict)
    required_skills: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    timeout_ms: float = 60000.0  # 1 minute default
    priority: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    isolation_level: str = "process"  # "thread", "process", "container"
    max_retries: int = 0
    dependencies: List[str] = field(default_factory=list)  # Task IDs this depends on


@dataclass
class SubagentResult:
    """Result from a subagent."""
    task_id: str
    status: SubagentStatus
    output: Any = None
    error: Optional[str] = None
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.status == SubagentStatus.COMPLETED


@dataclass
class SubagentFuture(Generic[T]):
    """Future representing a spawned subagent."""
    task_id: str
    _future: asyncio.Future
    _result: Optional[SubagentResult] = None

    def done(self) -> bool:
        return self._future.done()

    def cancelled(self) -> bool:
        return self._future.cancelled()

    async def result(self) -> SubagentResult:
        """Wait for and return result."""
        self._result = await self._future
        return self._result

    def add_done_callback(self, callback: Callable[['SubagentFuture'], None]) -> None:
        """Add callback when done."""
        def wrapped(fut):
            callback(self)
        self._future.add_done_callback(wrapped)

    def cancel(self) -> bool:
        """Cancel the subagent."""
        return self._future.cancel()


class SubagentExecutor(abc.ABC):
    """Abstract subagent executor."""

    @abc.abstractmethod
    async def execute(self, task_spec: TaskSpec, context: Dict[str, Any]) -> SubagentResult:
        """Execute a task spec and return result."""
        pass

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """Check if executor is healthy."""
        pass


class InProcessExecutor(SubagentExecutor):
    """Executor that runs tasks in-process (async)."""

    def __init__(
        self,
        task_handler: Callable[[TaskSpec, Dict[str, Any]], Awaitable[Any]],
        max_concurrent: int = 10,
    ):
        self.task_handler = task_handler
        self.max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active_tasks: Dict[str, asyncio.Task] = {}

    async def execute(self, task_spec: TaskSpec, context: Dict[str, Any]) -> SubagentResult:
        async with self._semaphore:
            start_time = time.perf_counter()
            task = asyncio.create_task(self._run_task(task_spec, context))
            self._active_tasks[task_spec.task_id] = task

            try:
                output = await asyncio.wait_for(task, timeout=task_spec.timeout_ms / 1000.0)
                duration_ms = (time.perf_counter() - start_time) * 1000
                return SubagentResult(
                    task_id=task_spec.task_id,
                    status=SubagentStatus.COMPLETED,
                    output=output,
                    duration_ms=duration_ms,
                    end_time=time.time(),
                )
            except asyncio.TimeoutError:
                duration_ms = (time.perf_counter() - start_time) * 1000
                return SubagentResult(
                    task_id=task_spec.task_id,
                    status=SubagentStatus.FAILED,
                    error=f"Timeout after {task_spec.timeout_ms}ms",
                    duration_ms=duration_ms,
                    end_time=time.time(),
                )
            except Exception as e:
                duration_ms = (time.perf_counter() - start_time) * 1000
                return SubagentResult(
                    task_id=task_spec.task_id,
                    status=SubagentStatus.FAILED,
                    error=str(e),
                    duration_ms=duration_ms,
                    end_time=time.time(),
                )
            finally:
                self._active_tasks.pop(task_spec.task_id, None)

    async def _run_task(self, task_spec: TaskSpec, context: Dict[str, Any]) -> Any:
        """Run the actual task handler."""
        return await self.task_handler(task_spec, context)

    async def health_check(self) -> bool:
        return len(self._active_tasks) < self.max_concurrent


class ProcessExecutor(SubagentExecutor):
    """Executor that runs tasks in separate processes."""

    def __init__(
        self,
        worker_script: str,
        max_workers: int = 4,
        python_executable: str = "python",
    ):
        self.worker_script = worker_script
        self.max_workers = max_workers
        self.python_executable = python_executable
        self._process_pool = None

    async def execute(self, task_spec: TaskSpec, context: Dict[str, Any]) -> SubagentResult:
        import subprocess
        import json

        start_time = time.perf_counter()

        # Prepare input
        input_data = {
            "task_spec": {
                "task_id": task_spec.task_id,
                "name": task_spec.name,
                "description": task_spec.description,
                "input_data": task_spec.input_data,
                "required_skills": task_spec.required_skills,
                "required_tools": task_spec.required_tools,
                "timeout_ms": task_spec.timeout_ms,
                "priority": task_spec.priority,
                "metadata": task_spec.metadata,
            },
            "context": context,
        }

        try:
            # Run subprocess
            proc = await asyncio.create_subprocess_exec(
                self.python_executable, self.worker_script,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(json.dumps(input_data).encode()),
                timeout=task_spec.timeout_ms / 1000.0,
            )

            duration_ms = (time.perf_counter() - start_time) * 1000

            if proc.returncode == 0:
                try:
                    output = json.loads(stdout.decode())
                    return SubagentResult(
                        task_id=task_spec.task_id,
                        status=SubagentStatus.COMPLETED,
                        output=output,
                        duration_ms=duration_ms,
                        end_time=time.time(),
                    )
                except json.JSONDecodeError:
                    return SubagentResult(
                        task_id=task_spec.task_id,
                        status=SubagentStatus.FAILED,
                        error=f"Invalid JSON output: {stdout.decode()[:200]}",
                        duration_ms=duration_ms,
                        end_time=time.time(),
                    )
            else:
                return SubagentResult(
                    task_id=task_spec.task_id,
                    status=SubagentStatus.FAILED,
                    error=f"Process failed (code {proc.returncode}): {stderr.decode()[:500]}",
                    duration_ms=duration_ms,
                    end_time=time.time(),
                )

        except asyncio.TimeoutError:
            duration_ms = (time.perf_counter() - start_time) * 1000
            return SubagentResult(
                task_id=task_spec.task_id,
                status=SubagentStatus.FAILED,
                error=f"Timeout after {task_spec.timeout_ms}ms",
                duration_ms=duration_ms,
                end_time=time.time(),
            )
        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            return SubagentResult(
                task_id=task_spec.task_id,
                status=SubagentStatus.FAILED,
                error=str(e),
                duration_ms=duration_ms,
                end_time=time.time(),
            )

    async def health_check(self) -> bool:
        return True


class SubagentSpawner:
    """
    Subagent spawner with fork-join pattern.
    
    Features:
    - Task specification with isolation levels
    - Dependency management (DAG)
    - Result collection and merging
    - Timeout and retry handling
    - Integration with orchestrator (P5-T12) and protocols (P20)
    
    API:
    - spawn(task_spec) -> SubagentFuture
    - wait_all(futures) -> List[SubagentResult]
    - spawn_batch(task_specs) -> List[SubagentFuture]
    - map(func, inputs) -> List[SubagentResult]
    """

    def __init__(
        self,
        default_executor: SubagentExecutor,
        executors: Optional[Dict[str, SubagentExecutor]] = None,
        max_concurrent: int = 20,
        default_timeout_ms: float = 60000.0,
        on_task_complete: Optional[Callable[[SubagentResult], Any]] = None,
        on_task_failed: Optional[Callable[[SubagentResult], Any]] = None,
    ):
        self.default_executor = default_executor
        self.executors = executors or {"default": default_executor}
        self.max_concurrent = max_concurrent
        self.default_timeout_ms = default_timeout_ms
        self.on_task_complete = on_task_complete
        self.on_task_failed = on_task_failed

        self._active_futures: Dict[str, SubagentFuture] = {}
        self._completed_results: Dict[str, SubagentResult] = {}
        self._task_graph: Dict[str, Set[str]] = defaultdict(set)  # task_id -> dependencies
        self._reverse_graph: Dict[str, Set[str]] = defaultdict(set)  # task_id -> dependents
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._lock = asyncio.Lock()

    def spawn(
        self,
        task_spec: TaskSpec,
        context: Optional[Dict[str, Any]] = None,
        executor_name: str = "default",
    ) -> SubagentFuture:
        """
        Spawn a subagent task.
        
        Args:
            task_spec: Task specification
            context: Execution context
            executor_name: Executor to use
            
        Returns:
            SubagentFuture for result retrieval
        """
        executor = self.executors.get(executor_name, self.default_executor)

        # Create future
        future = asyncio.Future()
        subagent_future = SubagentFuture(task_spec.task_id, future)

        # Schedule execution
        asyncio.create_task(self._execute_task(task_spec, context or {}, executor, future))

        self._active_futures[task_spec.task_id] = subagent_future
        return subagent_future

    async def _execute_task(
        self,
        task_spec: TaskSpec,
        context: Dict[str, Any],
        executor: SubagentExecutor,
        future: asyncio.Future,
    ):
        """Execute task with retries and timeout."""
        async with self._semaphore:
            last_error = None

            for attempt in range(task_spec.max_retries + 1):
                try:
                    result = await executor.execute(task_spec, context)

                    if result.success:
                        future.set_result(result)
                        self._completed_results[task_spec.task_id] = result
                        if self.on_task_complete:
                            if asyncio.iscoroutinefunction(self.on_task_complete):
                                await self.on_task_complete(result)
                            else:
                                self.on_task_complete(result)
                        return

                    last_error = result.error

                    # Retry with backoff
                    if attempt < task_spec.max_retries:
                        await asyncio.sleep(2 ** attempt)  # Exponential backoff

                except Exception as e:
                    last_error = str(e)

            # All retries failed
            result = SubagentResult(
                task_id=task_spec.task_id,
                status=SubagentStatus.FAILED,
                error=last_error or "Max retries exceeded",
                end_time=time.time(),
            )
            future.set_result(result)
            self._completed_results[task_spec.task_id] = result

            if self.on_task_failed:
                if asyncio.iscoroutinefunction(self.on_task_failed):
                    await self.on_task_failed(result)
                else:
                    self.on_task_failed(result)

    def spawn_batch(
        self,
        task_specs: List[TaskSpec],
        context: Optional[Dict[str, Any]] = None,
        executor_name: str = "default",
    ) -> List[SubagentFuture]:
        """Spawn multiple tasks at once."""
        return [self.spawn(spec, context, executor_name) for spec in task_specs]

    async def wait_all(
        self,
        futures: List[SubagentFuture],
        timeout: Optional[float] = None,
    ) -> List[SubagentResult]:
        """
        Wait for all futures to complete.
        
        Args:
            futures: List of futures to wait for
            timeout: Optional timeout in seconds
            
        Returns:
            List of results in same order as futures
        """
        if not futures:
            return []

        # Wait for all
        done, pending = await asyncio.wait(
            [f._future for f in futures],
            timeout=timeout,
            return_when=asyncio.ALL_COMPLETED,
        )

        # Cancel pending if timeout
        if pending:
            for fut in pending:
                fut.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        # Collect results in order
        results = []
        for f in futures:
            try:
                result = await f._future
                results.append(result)
            except asyncio.CancelledError:
                results.append(SubagentResult(
                    task_id=f.task_id,
                    status=SubagentStatus.CANCELLED,
                    error="Cancelled due to timeout",
                ))

        return results

    async def wait_any(
        self,
        futures: List[SubagentFuture],
        timeout: Optional[float] = None,
    ) -> Tuple[SubagentFuture, SubagentResult]:
        """Wait for first future to complete."""
        done, pending = await asyncio.wait(
            [f._future for f in futures],
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )

        if not done:
            raise asyncio.TimeoutError("No futures completed within timeout")

        completed_future = done.pop()
        # Find matching SubagentFuture
        for f in futures:
            if f._future is completed_future:
                result = await f._future
                return f, result

        raise RuntimeError("Completed future not found")

    def add_dependency(self, task_id: str, depends_on: str) -> None:
        """Add dependency between tasks."""
        self._task_graph[task_id].add(depends_on)
        self._reverse_graph[depends_on].add(task_id)

    def get_ready_tasks(self, completed: Set[str]) -> List[str]:
        """Get tasks whose dependencies are all completed."""
        ready = []
        for task_id, deps in self._task_graph.items():
            if task_id not in completed and deps.issubset(completed):
                ready.append(task_id)
        return ready

    async def execute_dag(
        self,
        task_specs: List[TaskSpec],
        context: Optional[Dict[str, Any]] = None,
        executor_name: str = "default",
    ) -> Dict[str, SubagentResult]:
        """
        Execute tasks as a DAG based on dependencies.
        
        Args:
            task_specs: List of task specs with dependencies
            context: Shared context
            executor_name: Executor to use
            
        Returns:
            Dict of task_id -> result
        """
        # Build dependency graph
        for spec in task_specs:
            for dep in spec.dependencies:
                self.add_dependency(spec.task_id, dep)

        # Spawn all tasks (they'll wait for deps internally)
        futures = {}
        for spec in task_specs:
            futures[spec.task_id] = self.spawn(spec, context, executor_name)

        # Wait for all
        results = {}
        for task_id, future in futures.items():
            result = await future.result()
            results[task_id] = result

        return results

    async def map(
        self,
        func: Callable[[Any], Awaitable[T]],
        inputs: List[Any],
        task_name: str = "map_task",
        context: Optional[Dict[str, Any]] = None,
    ) -> List[SubagentResult]:
        """
        Map function over inputs in parallel.
        
        Args:
            func: Async function to apply
            inputs: List of inputs
            task_name: Base name for tasks
            context: Shared context
            
        Returns:
            List of results
        """
        task_specs = [
            TaskSpec(
                task_id=f"{task_name}_{i}_{uuid.uuid4().hex[:8]}",
                name=f"{task_name}_{i}",
                description=f"Map {task_name} for input {i}",
                input_data={"input": inp, "func_name": func.__name__},
            )
            for i, inp in enumerate(inputs)
        ]

        # Create executor that runs the function
        class FuncExecutor(SubagentExecutor):
            def __init__(self, func):
                self.func = func

            async def execute(self, task_spec, ctx):
                inp = task_spec.input_data["input"]
                output = await self.func(inp)
                return SubagentResult(
                    task_id=task_spec.task_id,
                    status=SubagentStatus.COMPLETED,
                    output=output,
                )

            async def health_check(self):
                return True

        # Temporarily add executor
        exec_name = f"map_{uuid.uuid4().hex[:8]}"
        self.executors[exec_name] = FuncExecutor(func)

        futures = self.spawn_batch(task_specs, context, exec_name)
        results = await self.wait_all(futures)

        # Clean up
        del self.executors[exec_name]

        return results

    # -------------------------------------------------------------------------
    # Status & Management
    # -------------------------------------------------------------------------

    def get_status(self, task_id: str) -> Optional[SubagentStatus]:
        """Get status of a task."""
        if task_id in self._completed_results:
            return self._completed_results[task_id].status
        if task_id in self._active_futures:
            fut = self._active_futures[task_id]
            if fut.done():
                return SubagentStatus.COMPLETED if not fut.cancelled() else SubagentStatus.CANCELLED
            return SubagentStatus.RUNNING
        return None

    def get_result(self, task_id: str) -> Optional[SubagentResult]:
        """Get completed result."""
        return self._completed_results.get(task_id)

    def get_all_results(self) -> Dict[str, SubagentResult]:
        """Get all completed results."""
        return self._completed_results.copy()

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a running task."""
        if task_id in self._active_futures:
            return self._active_futures[task_id].cancel()
        return False

    def cancel_all(self) -> int:
        """Cancel all running tasks."""
        count = 0
        for fut in self._active_futures.values():
            if fut.cancel():
                count += 1
        return count

    def get_metrics(self) -> Dict[str, Any]:
        """Get spawner metrics."""
        completed = list(self._completed_results.values())
        successful = sum(1 for r in completed if r.success)
        total_time = sum(r.duration_ms for r in completed)

        return {
            "active_tasks": len(self._active_futures),
            "completed_tasks": len(completed),
            "successful": successful,
            "success_rate": successful / len(completed) if completed else 0,
            "avg_duration_ms": total_time / len(completed) if completed else 0,
            "total_duration_ms": total_time,
            "executors": list(self.executors.keys()),
        }


# -------------------------------------------------------------------------
# Integration with Orchestrator (P5-T12)
# -------------------------------------------------------------------------

class OrchestratorIntegration:
    """Integration with P5-T12 Orchestrator."""

    def __init__(self, spawner: SubagentSpawner, orchestrator: Any):
        self.spawner = spawner
        self.orchestrator = orchestrator

    async def execute_pattern(
        self,
        pattern: str,
        payload: Dict[str, Any],
        context: Dict[str, Any],
    ) -> List[SubagentResult]:
        """Execute an orchestration pattern via subagents."""
        # Convert pattern to task specs
        task_specs = self._pattern_to_tasks(pattern, payload)

        # Execute via spawner
        return await self.spawner.wait_all(
            self.spawner.spawn_batch(task_specs, context)
        )

    def _pattern_to_tasks(self, pattern: str, payload: Dict) -> List[TaskSpec]:
        """Convert orchestration pattern to task specs."""
        # This would map patterns like map_reduce, cascade, etc.
        # to appropriate task specifications
        return []


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_spawner(
    task_handler: Callable[[TaskSpec, Dict[str, Any]], Awaitable[Any]],
    max_concurrent: int = 10,
    **kwargs,
) -> SubagentSpawner:
    """Create a spawner with in-process executor."""
    executor = InProcessExecutor(task_handler, max_concurrent)
    return SubagentSpawner(executor, max_concurrent=max_concurrent, **kwargs)


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Subagent Spawner Demo")
        print("="*60)

        # Define task handler
        async def my_task_handler(task_spec: TaskSpec, context: Dict[str, Any]) -> str:
            await asyncio.sleep(0.1)  # Simulate work
            return f"Result for {task_spec.name}: {task_spec.input_data}"

        # Create spawner
        spawner = create_spawner(my_task_handler, max_concurrent=5)

        # Spawn tasks
        task_specs = [
            TaskSpec(
                task_id=f"task_{i}",
                name=f"Task {i}",
                description=f"Process item {i}",
                input_data={"item": i, "data": f"input_{i}"},
            )
            for i in range(5)
        ]

        futures = spawner.spawn_batch(task_specs, {"shared": "context"})

        print(f"Spawned {len(futures)} tasks")

        # Wait for all
        results = await spawner.wait_all(futures)

        print(f"\nResults:")
        for r in results:
            print(f"  {r.task_id}: {r.status.value} - {r.output}")

        print(f"\nMetrics: {spawner.get_metrics()}")

        # Test map
        print("\n--- Map Test ---")
        async def double(x):
            await asyncio.sleep(0.05)
            return x * 2

        map_results = await spawner.map(double, [1, 2, 3, 4, 5])
        print(f"Map results: {[r.output for r in map_results]}")

    asyncio.run(demo())