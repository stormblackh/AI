"""
P5-T7: Hierarchical Supervisor - Supervisor-Worker Pattern (LangGraph-style)

Implements hierarchical task decomposition:
- Supervisor plans and delegates
- Workers execute subtasks
- Monitor progress and aggregate results
- State machine for worker lifecycle
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class WorkerState(Enum):
    """Worker lifecycle states"""
    IDLE = "idle"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    CANCELLED = "cancelled"


class SupervisorPhase(Enum):
    """Supervisor phases"""
    PLANNING = "planning"
    DELEGATING = "delegating"
    MONITORING = "monitoring"
    AGGREGATING = "aggregating"
    COMPLETE = "complete"


@dataclass
class SubTask:
    """A subtask assigned to a worker"""
    id: str
    description: str
    assigned_worker: Optional[str] = None
    state: WorkerState = WorkerState.IDLE
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 2
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    dependencies: List[str] = field(default_factory=list)  # SubTask IDs
    priority: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Worker:
    """Worker definition"""
    id: str
    name: str
    capabilities: Set[str]
    executor: Callable[[SubTask], Any]  # Async function
    max_concurrent: int = 1
    current_tasks: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SupervisorPlan:
    """Execution plan from supervisor"""
    task_id: str
    original_task: str
    subtasks: List[SubTask]
    worker_assignments: Dict[str, str]  # subtask_id -> worker_id
    estimated_duration_ms: float
    created_at: float = field(default_factory=time.time)


@dataclass
class ExecutionResult:
    """Result of hierarchical execution"""
    task_id: str
    success: bool
    final_output: Any
    subtask_results: Dict[str, Any]
    failed_subtasks: List[str]
    total_time_ms: float
    plan: SupervisorPlan
    metadata: Dict[str, Any] = field(default_factory=dict)


class SupervisorAgent:
    """Supervisor that plans and coordinates"""

    def __init__(
        self,
        name: str,
        planner: Callable[[str, List[Worker]], Any],  # (task, workers) -> plan
        aggregator: Callable[[str, Dict[str, Any]], Any],  # (task, results) -> final
        model_executor: Optional[Callable[[str, str], Any]] = None,
    ):
        self.name = name
        self.planner = planner
        self.aggregator = aggregator
        self.model_executor = model_executor
        self.phase = SupervisorPhase.PLANNING

    async def create_plan(self, task: str, workers: List[Worker]) -> SupervisorPlan:
        """Create execution plan"""
        self.phase = SupervisorPhase.PLANNING

        # Use planner to decompose task
        plan_data = await self.planner(task, workers)

        # Convert to SubTask objects
        subtasks = []
        for i, subtask_data in enumerate(plan_data.get("subtasks", [])):
            subtask = SubTask(
                id=subtask_data.get("id", str(uuid.uuid4())[:8]),
                description=subtask_data["description"],
                input_data=subtask_data.get("input_data", {}),
                dependencies=subtask_data.get("dependencies", []),
                priority=subtask_data.get("priority", 0),
                max_retries=subtask_data.get("max_retries", 2),
            )
            subtasks.append(subtask)

        # Assign workers
        worker_assignments = self._assign_workers(subtasks, workers, plan_data.get("assignments", {}))

        plan = SupervisorPlan(
            task_id=str(uuid.uuid4())[:8],
            original_task=task,
            subtasks=subtasks,
            worker_assignments=worker_assignments,
            estimated_duration_ms=plan_data.get("estimated_duration_ms", 0),
        )

        self.phase = SupervisorPhase.DELEGATING
        return plan

    def _assign_workers(
        self,
        subtasks: List[SubTask],
        workers: List[Worker],
        preferred: Dict[str, str],
    ) -> Dict[str, str]:
        """Assign workers to subtasks based on capabilities"""
        assignments = {}
        worker_loads = {w.id: 0 for w in workers}

        # First pass: preferred assignments
        for subtask in subtasks:
            if subtask.id in preferred:
                worker_id = preferred[subtask.id]
                worker = next((w for w in workers if w.id == worker_id), None)
                if worker and self._can_handle(worker, subtask):
                    assignments[subtask.id] = worker_id
                    worker_loads[worker_id] += 1
                    continue

        # Second pass: capability-based assignment
        for subtask in subtasks:
            if subtask.id in assignments:
                continue

            # Find best worker
            best_worker = None
            best_score = -1

            for worker in workers:
                if worker_loads[worker.id] >= worker.max_concurrent:
                    continue
                if not self._can_handle(worker, subtask):
                    continue

                # Score by capability match
                score = len(worker.capabilities & self._extract_required_capabilities(subtask))
                if score > best_score:
                    best_score = score
                    best_worker = worker

            if best_worker:
                assignments[subtask.id] = best_worker.id
                worker_loads[best_worker.id] += 1
            elif workers:
                # Fallback to least loaded
                worker = min(workers, key=lambda w: worker_loads[w.id])
                assignments[subtask.id] = worker.id
                worker_loads[worker.id] += 1

        return assignments

    def _can_handle(self, worker: Worker, subtask: SubTask) -> bool:
        """Check if worker can handle subtask"""
        required = self._extract_required_capabilities(subtask)
        return required.issubset(worker.capabilities) or not required

    def _extract_required_capabilities(self, subtask: SubTask) -> Set[str]:
        """Extract required capabilities from subtask description"""
        # Simple keyword extraction
        keywords = {
            "code", "implement", "write", "function", "class", "api", "database",
            "analyze", "research", "investigate", "design", "architect", "plan",
            "test", "debug", "optimize", "review", "document", "summarize",
        }
        desc_lower = subtask.description.lower()
        return {k for k in keywords if k in desc_lower}

    async def aggregate_results(self, task: str, results: Dict[str, Any]) -> Any:
        """Aggregate subtask results"""
        self.phase = SupervisorPhase.AGGREGATING
        return await self.aggregator(task, results)


class HierarchicalSupervisor:
    """
    Main orchestrator for hierarchical supervisor-worker pattern.
    """

    def __init__(
        self,
        supervisor: SupervisorAgent,
        workers: List[Worker],
        max_concurrent_workers: int = 5,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        timeout_per_subtask: float = 120.0,
        on_subtask_complete: Optional[Callable[[SubTask], Any]] = None,
        on_plan_created: Optional[Callable[[SupervisorPlan], Any]] = None,
    ):
        self.supervisor = supervisor
        self.workers = {w.id: w for w in workers}
        self.max_concurrent_workers = max_concurrent_workers
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout_per_subtask = timeout_per_subtask
        self.on_subtask_complete = on_subtask_complete
        self.on_plan_created = on_plan_created

        self.active_tasks: Dict[str, asyncio.Task] = {}
        self.subtask_semaphore = asyncio.Semaphore(max_concurrent_workers)

    async def execute(self, task: str) -> ExecutionResult:
        """Execute a task hierarchically"""
        start_time = time.time()

        # Create plan
        worker_list = list(self.workers.values())
        plan = await self.supervisor.create_plan(task, worker_list)

        if self.on_plan_created:
            await self.on_plan_created(plan) if asyncio.iscoroutinefunction(self.on_plan_created) else self.on_plan_created(plan)

        # Execute plan
        self.supervisor.phase = SupervisorPhase.MONITORING
        subtask_results = await self._execute_plan(plan)

        # Aggregate
        final_output = await self.supervisor.aggregate_results(task, subtask_results)

        # Check for failures
        failed = [st.id for st in plan.subtasks if st.state == WorkerState.FAILED]
        success = len(failed) == 0

        total_time = (time.time() - start_time) * 1000

        return ExecutionResult(
            task_id=plan.task_id,
            success=success,
            final_output=final_output,
            subtask_results=subtask_results,
            failed_subtasks=failed,
            total_time_ms=total_time,
            plan=plan,
            metadata={
                "supervisor": self.supervisor.name,
                "num_workers": len(self.workers),
                "num_subtasks": len(plan.subtasks),
            }
        )

    async def _execute_plan(self, plan: SupervisorPlan) -> Dict[str, Any]:
        """Execute all subtasks respecting dependencies"""
        results = {}
        completed = set()
        running = set()

        # Build dependency graph
        dep_graph = {st.id: set(st.dependencies) for st in plan.subtasks}
        subtask_map = {st.id: st for st in plan.subtasks}

        while len(completed) < len(plan.subtasks):
            # Find ready subtasks
            ready = []
            for subtask in plan.subtasks:
                if subtask.id in completed or subtask.id in running:
                    continue
                if dep_graph[subtask.id].issubset(completed):
                    ready.append(subtask)

            if not ready and running:
                # Wait for running tasks
                await asyncio.sleep(0.1)
                continue
            elif not ready:
                # Deadlock or all failed
                break

            # Launch ready tasks
            for subtask in ready:
                worker_id = plan.worker_assignments.get(subtask.id)
                if worker_id and worker_id in self.workers:
                    task = asyncio.create_task(self._execute_subtask(subtask, self.workers[worker_id], results))
                    self.active_tasks[subtask.id] = task
                    running.add(subtask.id)
                    subtask.state = WorkerState.RUNNING
                    subtask.started_at = time.time()

            # Wait for at least one to complete
            if self.active_tasks:
                done, pending = await asyncio.wait(
                    self.active_tasks.values(),
                    return_when=asyncio.FIRST_COMPLETED
                )

                for task in done:
                    # Find which subtask this was
                    for sid, t in list(self.active_tasks.items()):
                        if t == task:
                            del self.active_tasks[sid]
                            running.discard(sid)
                            completed.add(sid)
                            break

        # Collect results
        for subtask in plan.subtasks:
            if subtask.state == WorkerState.COMPLETED:
                results[subtask.id] = subtask.output_data

        return results

    async def _execute_subtask(self, subtask: SubTask, worker: Worker, results: Dict[str, Any]):
        """Execute a single subtask with retries"""
        async with self.subtask_semaphore:
            worker.current_tasks += 1

            # Prepare input with dependency results
            for dep_id in subtask.dependencies:
                if dep_id in results:
                    subtask.input_data[f"dep_{dep_id}"] = results[dep_id]

            for attempt in range(subtask.max_retries + 1):
                try:
                    subtask.retry_count = attempt
                    if attempt > 0:
                        subtask.state = WorkerState.RETRYING
                        await asyncio.sleep(self.retry_delay * attempt)

                    # Execute with timeout
                    output = await asyncio.wait_for(
                        worker.executor(subtask),
                        timeout=self.timeout_per_subtask
                    )

                    subtask.output_data = output if isinstance(output, dict) else {"result": output}
                    subtask.state = WorkerState.COMPLETED
                    subtask.completed_at = time.time()
                    results[subtask.id] = subtask.output_data

                    if self.on_subtask_complete:
                        await self.on_subtask_complete(subtask) if asyncio.iscoroutinefunction(self.on_subtask_complete) else self.on_subtask_complete(subtask)

                    break

                except asyncio.TimeoutError:
                    subtask.error = f"Timeout after {self.timeout_per_subtask}s"
                    logger.warning(f"Subtask {subtask.id} timed out (attempt {attempt + 1})")
                except Exception as e:
                    subtask.error = str(e)
                    logger.warning(f"Subtask {subtask.id} failed (attempt {attempt + 1}): {e}")

            if subtask.state != WorkerState.COMPLETED:
                subtask.state = WorkerState.FAILED
                subtask.completed_at = time.time()

            worker.current_tasks -= 1

    def execute_sync(self, task: str) -> ExecutionResult:
        """Synchronous wrapper"""
        return asyncio.run(self.execute(task))

    def get_worker_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all workers"""
        return {
            w.id: {
                "name": w.name,
                "capabilities": list(w.capabilities),
                "current_tasks": w.current_tasks,
                "max_concurrent": w.max_concurrent,
                "utilization": w.current_tasks / w.max_concurrent if w.max_concurrent > 0 else 0,
            }
            for w in self.workers.values()
        }

    def get_plan_status(self, plan: SupervisorPlan) -> Dict[str, Any]:
        """Get execution status of a plan"""
        states = defaultdict(int)
        for st in plan.subtasks:
            states[st.state.value] += 1

        return {
            "task_id": plan.task_id,
            "total_subtasks": len(plan.subtasks),
            "states": dict(states),
            "progress_pct": states[WorkerState.COMPLETED.value] / len(plan.subtasks) * 100 if plan.subtasks else 0,
            "worker_assignments": plan.worker_assignments,
        }


# Convenience: LLM-based planner
async def llm_planner(
    task: str,
    workers: List[Worker],
    model_executor: Callable[[str, str], Any],
) -> Dict[str, Any]:
    """LLM-based task planner"""
    worker_descriptions = "\n".join([
        f"- {w.id} ({w.name}): {', '.join(w.capabilities)}"
        for w in workers
    ])

    prompt = f"""Task: {task}

Available Workers:
{worker_descriptions}

Decompose this task into subtasks. Each subtask should be assignable to one worker.
Return JSON:
{{
  "subtasks": [
    {{
      "id": "st_1",
      "description": "Detailed subtask description",
      "input_data": {{}},
      "dependencies": [],
      "priority": 0,
      "max_retries": 2
    }}
  ],
  "assignments": {{"st_1": "worker_id"}},
  "estimated_duration_ms": 5000
}}"""

    system = "You are a task planner. Decompose complex tasks into parallelizable subtasks."
    response = await model_executor(system, prompt)

    import json
    try:
        return json.loads(response)
    except:
        # Fallback: single subtask
        return {
            "subtasks": [{
                "id": "st_1",
                "description": task,
                "input_data": {},
                "dependencies": [],
                "priority": 0,
            }],
            "assignments": {},
            "estimated_duration_ms": 10000,
        }


# Convenience: LLM-based aggregator
async def llm_aggregator(
    task: str,
    results: Dict[str, Any],
    model_executor: Callable[[str, str], Any],
) -> Any:
    """LLM-based result aggregator"""
    results_text = "\n\n".join([
        f"Subtask {k}:\n{v}"
        for k, v in results.items()
    ])

    prompt = f"""Original Task: {task}

Subtask Results:
{results_text}

Synthesize these results into a final answer for the original task."""

    system = "You are a result aggregator. Combine subtask results into a coherent final output."
    return await model_executor(system, prompt)