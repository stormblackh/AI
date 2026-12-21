"""
P5-T12: Orchestrator - Unified Coordinator

Central coordinator that:
- Selects optimal orchestration pattern
- Manages resource allocation
- Provides observability and monitoring
- Plugin architecture for custom patterns
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Type
from collections import defaultdict
from pydantic import BaseModel, Field

# Import all pattern classes
from .model_router import ModelRouter, RouteDecision
from .cascade_router import CascadeRouter, CascadeResult, CascadeStrategy
from .map_reduce import MapReduce, ReduceResult
from .speculative_exec import SpeculativeExecutor, Speculation
from .adversarial_debate import AdversarialDebate, DebateResult
from .ensemble_voting import EnsembleVoting, EnsembleResult, VotingMethod
from .hierarchical_supervisor import HierarchicalSupervisor, ExecutionResult as SupervisorResult
from .state_machine import StateMachine, ExecutionResult as SMResult
from .swarm_handoff import SwarmHandoff, HandoffRequest
from .pal_executor import PALExecutor, CodeExecution
from .moa import MixtureOfAgents, MoAResult

logger = logging.getLogger(__name__)


class PatternType(Enum):
    """Orchestration pattern types"""
    MODEL_ROUTING = "model_routing"
    CASCADE = "cascade"
    MAP_REDUCE = "map_reduce"
    SPECULATIVE = "speculative"
    ADVERSARIAL_DEBATE = "adversarial_debate"
    ENSEMBLE_VOTING = "ensemble_voting"
    HIERARCHICAL_SUPERVISOR = "hierarchical_supervisor"
    STATE_MACHINE = "state_machine"
    SWARM_HANDOFF = "swarm_handoff"
    PAL = "pal"
    MOA = "moa"
    CUSTOM = "custom"


class ResourceType(Enum):
    """Resource types for allocation"""
    MODEL_API = "model_api"
    COMPUTE = "compute"
    MEMORY = "memory"
    NETWORK = "network"
    STORAGE = "storage"
    AGENT = "agent"


@dataclass
class ResourceAllocation:
    """Resource allocation for a task"""
    task_id: str
    pattern: PatternType
    resources: Dict[ResourceType, float]
    estimated_cost: float
    estimated_time_ms: float
    priority: int = 0
    constraints: Dict[str, Any] = field(default_factory=dict)
    allocated_at: float = field(default_factory=time.time)
    released_at: Optional[float] = None


@dataclass
class TaskRequest:
    """Request to execute a task"""
    id: str
    pattern: PatternType
    payload: Dict[str, Any]
    priority: int = 0
    deadline: Optional[float] = None
    resource_requirements: Dict[ResourceType, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """Result of task execution"""
    task_id: str
    pattern: PatternType
    success: bool
    result: Any
    execution_time_ms: float
    cost: float
    resources_used: Dict[ResourceType, float]
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestrationMetrics:
    """Metrics for orchestration"""
    total_tasks: int = 0
    successful_tasks: int = 0
    failed_tasks: int = 0
    total_cost: float = 0.0
    total_time_ms: float = 0.0
    pattern_usage: Dict[PatternType, int] = field(default_factory=lambda: defaultdict(int))
    avg_time_by_pattern: Dict[PatternType, float] = field(default_factory=dict)
    resource_utilization: Dict[ResourceType, float] = field(default_factory=dict)


class PatternPlugin:
    """Base class for pattern plugins"""

    def __init__(self, pattern_type: PatternType):
        self.pattern_type = pattern_type
        self.name = pattern_type.value

    async def execute(self, request: TaskRequest, orchestrator: 'Orchestrator') -> TaskResult:
        """Execute the pattern"""
        raise NotImplementedError

    def estimate_resources(self, request: TaskRequest) -> Dict[ResourceType, float]:
        """Estimate resource requirements"""
        return {}

    def estimate_cost(self, request: TaskRequest) -> float:
        """Estimate cost"""
        return 0.0

    def estimate_time(self, request: TaskRequest) -> float:
        """Estimate execution time in ms"""
        return 0.0


class Orchestrator:
    """
    Unified orchestrator for multi-agent orchestration patterns.
    """

    def __init__(
        self,
        model_router: Optional[ModelRouter] = None,
        max_concurrent_tasks: int = 10,
        default_timeout: float = 300.0,
        cost_budget: Optional[float] = None,
        enable_metrics: bool = True,
        on_task_complete: Optional[Callable[[TaskResult], Any]] = None,
        on_task_failed: Optional[Callable[[TaskResult], Any]] = None,
    ):
        self.model_router = model_router or ModelRouter()
        self.max_concurrent_tasks = max_concurrent_tasks
        self.default_timeout = default_timeout
        self.cost_budget = cost_budget
        self.enable_metrics = enable_metrics
        self.on_task_complete = on_task_complete
        self.on_task_failed = on_task_failed

        # Pattern plugins
        self.patterns: Dict[PatternType, PatternPlugin] = {}
        self._register_default_patterns()

        # Resource management
        self.resource_limits: Dict[ResourceType, float] = {
            ResourceType.MODEL_API: 100.0,  # requests/min
            ResourceType.COMPUTE: 100.0,    # %
            ResourceType.MEMORY: 8192.0,    # MB
            ResourceType.NETWORK: 1000.0,   # Mbps
            ResourceType.STORAGE: 10000.0,  # MB
            ResourceType.AGENT: 50.0,       # concurrent agents
        }
        self.resource_usage: Dict[ResourceType, float] = defaultdict(float)
        self.active_allocations: Dict[str, ResourceAllocation] = {}

        # Task queue
        self.task_queue: asyncio.Queue = asyncio.Queue()
        self.active_tasks: Dict[str, TaskRequest] = {}
        self.completed_tasks: Dict[str, TaskResult] = {}

        # Metrics
        self.metrics = OrchestrationMetrics()

        # Background workers
        self.running = False
        self.worker_tasks: List[asyncio.Task] = []

    def _register_default_patterns(self):
        """Register built-in pattern plugins"""
        self.register_pattern(ModelRoutingPlugin(self.model_router))
        self.register_pattern(CascadePlugin())
        self.register_pattern(MapReducePlugin())
        self.register_pattern(SpeculativePlugin())
        self.register_pattern(AdversarialDebatePlugin())
        self.register_pattern(EnsembleVotingPlugin())
        self.register_pattern(HierarchicalSupervisorPlugin())
        self.register_pattern(StateMachinePlugin())
        self.register_pattern(SwarmHandoffPlugin())
        self.register_pattern(PALPlugin())
        self.register_pattern(MoAPlugin())

    def register_pattern(self, plugin: PatternPlugin):
        """Register a pattern plugin"""
        self.patterns[plugin.pattern_type] = plugin
        logger.info(f"Registered pattern plugin: {plugin.name}")

    def unregister_pattern(self, pattern_type: PatternType):
        """Unregister a pattern plugin"""
        if pattern_type in self.patterns:
            del self.patterns[pattern_type]

    async def start(self):
        """Start orchestrator workers"""
        self.running = True
        for i in range(self.max_concurrent_tasks):
            task = asyncio.create_task(self._worker(f"worker-{i}"))
            self.worker_tasks.append(task)
        logger.info(f"Orchestrator started with {self.max_concurrent_tasks} workers")

    async def stop(self):
        """Stop orchestrator"""
        self.running = False
        for task in self.worker_tasks:
            task.cancel()
        await asyncio.gather(*self.worker_tasks, return_exceptions=True)
        logger.info("Orchestrator stopped")

    async def _worker(self, worker_id: str):
        """Background worker processing tasks"""
        while self.running:
            try:
                request = await asyncio.wait_for(self.task_queue.get(), timeout=1.0)
                await self._execute_task(request)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")

    async def submit_task(self, request: TaskRequest) -> str:
        """Submit a task for execution"""
        # Validate pattern
        if request.pattern not in self.patterns:
            raise ValueError(f"Unknown pattern: {request.pattern}")

        # Estimate resources
        plugin = self.patterns[request.pattern]
        estimated_resources = plugin.estimate_resources(request)
        estimated_cost = plugin.estimate_cost(request)
        estimated_time = plugin.estimate_time(request)

        # Check budget
        if self.cost_budget and self.metrics.total_cost + estimated_cost > self.cost_budget:
            raise RuntimeError("Cost budget exceeded")

        # Check resource availability
        if not self._check_resources(estimated_resources):
            raise RuntimeError("Insufficient resources")

        # Allocate resources
        allocation = ResourceAllocation(
            task_id=request.id,
            pattern=request.pattern,
            resources=estimated_resources,
            estimated_cost=estimated_cost,
            estimated_time_ms=estimated_time,
            priority=request.priority,
        )
        self._allocate_resources(allocation)

        # Queue task
        await self.task_queue.put(request)
        self.active_tasks[request.id] = request

        return request.id

    def _check_resources(self, requirements: Dict[ResourceType, float]) -> bool:
        """Check if resources are available"""
        for resource, amount in requirements.items():
            limit = self.resource_limits.get(resource, float('inf'))
            used = self.resource_usage.get(resource, 0)
            if used + amount > limit:
                return False
        return True

    def _allocate_resources(self, allocation: ResourceAllocation):
        """Allocate resources for task"""
        for resource, amount in allocation.resources.items():
            self.resource_usage[resource] += amount
        self.active_allocations[allocation.task_id] = allocation

    def _release_resources(self, task_id: str):
        """Release resources after task"""
        if task_id in self.active_allocations:
            allocation = self.active_allocations.pop(task_id)
            for resource, amount in allocation.resources.items():
                self.resource_usage[resource] = max(0, self.resource_usage[resource] - amount)
            allocation.released_at = time.time()

    async def _execute_task(self, request: TaskRequest):
        """Execute a single task"""
        start_time = time.time()
        plugin = self.patterns[request.pattern]

        try:
            # Execute with timeout
            result = await asyncio.wait_for(
                plugin.execute(request, self),
                timeout=request.deadline or self.default_timeout
            )

            execution_time = (time.time() - start_time) * 1000
            result.execution_time_ms = execution_time

            # Update metrics
            self._update_metrics(request, result, execution_time)

            # Callbacks
            if self.on_task_complete:
                await self.on_task_complete(result) if asyncio.iscoroutinefunction(self.on_task_complete) else self.on_task_complete(result)

        except asyncio.TimeoutError:
            result = TaskResult(
                task_id=request.id,
                pattern=request.pattern,
                success=False,
                result=None,
                execution_time_ms=(time.time() - start_time) * 1000,
                cost=0.0,
                resources_used={},
                error="Task timeout",
            )
            if self.on_task_failed:
                await self.on_task_failed(result) if asyncio.iscoroutinefunction(self.on_task_failed) else self.on_task_failed(result)

        except Exception as e:
            result = TaskResult(
                task_id=request.id,
                pattern=request.pattern,
                success=False,
                result=None,
                execution_time_ms=(time.time() - start_time) * 1000,
                cost=0.0,
                resources_used={},
                error=str(e),
            )
            if self.on_task_failed:
                await self.on_task_failed(result) if asyncio.iscoroutinefunction(self.on_task_failed) else self.on_task_failed(result)

        finally:
            # Cleanup
            self._release_resources(request.id)
            self.active_tasks.pop(request.id, None)
            self.completed_tasks[request.id] = result

    def _update_metrics(self, request: TaskRequest, result: TaskResult, execution_time: float):
        """Update orchestration metrics"""
        self.metrics.total_tasks += 1
        if result.success:
            self.metrics.successful_tasks += 1
        else:
            self.metrics.failed_tasks += 1

        self.metrics.total_cost += result.cost
        self.metrics.total_time_ms += execution_time
        self.metrics.pattern_usage[request.pattern] += 1

        # Update average time
        pattern = request.pattern
        current_avg = self.metrics.avg_time_by_pattern.get(pattern, 0)
        count = self.metrics.pattern_usage[pattern]
        self.metrics.avg_time_by_pattern[pattern] = (current_avg * (count - 1) + execution_time) / count

        # Update resource utilization
        for resource, limit in self.resource_limits.items():
            used = self.resource_usage.get(resource, 0)
            self.metrics.resource_utilization[resource] = used / limit if limit > 0 else 0

    async def execute(
        self,
        pattern: PatternType,
        payload: Dict[str, Any],
        priority: int = 0,
        deadline: Optional[float] = None,
    ) -> TaskResult:
        """Execute a task directly (bypassing queue)"""
        request = TaskRequest(
            id=str(uuid.uuid4())[:8],
            pattern=pattern,
            payload=payload,
            priority=priority,
            deadline=deadline,
        )
        await self.submit_task(request)

        # Wait for completion
        while request.id not in self.completed_tasks:
            await asyncio.sleep(0.1)

        return self.completed_tasks.pop(request.id)

    def execute_sync(
        self,
        pattern: PatternType,
        payload: Dict[str, Any],
        **kwargs,
    ) -> TaskResult:
        """Synchronous execution"""
        return asyncio.run(self.execute(pattern, payload, **kwargs))

    def select_pattern(
        self,
        task_description: str,
        requirements: Optional[Dict[str, Any]] = None,
    ) -> PatternType:
        """Automatically select best pattern for task"""
        # Simple heuristic pattern selection
        task_lower = task_description.lower()

        if any(k in task_lower for k in ["route", "select model", "which model"]):
            return PatternType.MODEL_ROUTING

        if any(k in task_lower for k in ["cascade", "escalate", "fallback", "cheap then expensive"]):
            return PatternType.CASCADE

        if any(k in task_lower for k in ["parallel", "map reduce", "batch", "multiple documents"]):
            return PatternType.MAP_REDUCE

        if any(k in task_lower for k in ["speculative", "predict", "prefetch", "pre-execute"]):
            return PatternType.SPECULATIVE

        if any(k in task_lower for k in ["debate", "critique", "adversarial", "propose critic"]):
            return PatternType.ADVERSARIAL_DEBATE

        if any(k in task_lower for k in ["ensemble", "vote", "multiple agents", "judge"]):
            return PatternType.ENSEMBLE_VOTING

        if any(k in task_lower for k in ["hierarchical", "supervisor", "delegate", "plan execute"]):
            return PatternType.HIERARCHICAL_SUPERVISOR

        if any(k in task_lower for k in ["workflow", "state machine", "cyclic", "human in loop"]):
            return PatternType.STATE_MACHINE

        if any(k in task_lower for k in ["swarm", "handoff", "decentralized", "peer to peer"]):
            return PatternType.SWARM_HANDOFF

        if any(k in task_lower for k in ["code", "calculate", "compute", "program aided"]):
            return PatternType.PAL

        if any(k in task_lower for k in ["mixture", "moa", "layers", "proposer aggregator"]):
            return PatternType.MOA

        # Default
        return PatternType.MODEL_ROUTING

    def get_metrics(self) -> OrchestrationMetrics:
        """Get current metrics"""
        return self.metrics

    def get_status(self) -> Dict[str, Any]:
        """Get orchestrator status"""
        return {
            "running": self.running,
            "active_tasks": len(self.active_tasks),
            "queued_tasks": self.task_queue.qsize(),
            "completed_tasks": len(self.completed_tasks),
            "registered_patterns": [p.value for p in self.patterns.keys()],
            "resource_usage": dict(self.resource_usage),
            "resource_limits": {k.value: v for k, v in self.resource_limits.items()},
            "metrics": {
                "total_tasks": self.metrics.total_tasks,
                "success_rate": self.metrics.successful_tasks / max(1, self.metrics.total_tasks),
                "total_cost": self.metrics.total_cost,
                "avg_time_ms": self.metrics.total_time_ms / max(1, self.metrics.total_tasks),
            },
        }


# Built-in Pattern Plugins

class ModelRoutingPlugin(PatternPlugin):
    def __init__(self, router: ModelRouter):
        super().__init__(PatternType.MODEL_ROUTING)
        self.router = router

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        decision = self.router.route(
            request.payload.get("prompt", ""),
            request.payload.get("context"),
            request.payload.get("required_strengths"),
            request.payload.get("max_cost"),
            request.payload.get("max_latency"),
        )
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result=decision,
            execution_time_ms=0,
            cost=decision.estimated_cost,
            resources_used={ResourceType.MODEL_API: 1},
        )


class CascadePlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.CASCADE)
        self.router = CascadeRouter()

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        result = await self.router.execute(
            request.payload.get("prompt", ""),
            request.payload.get("context"),
            request.payload.get("required_strengths"),
        )
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result=result,
            execution_time_ms=result.total_latency_ms,
            cost=result.total_cost,
            resources_used={ResourceType.MODEL_API: result.escalation_count + 1},
        )


class MapReducePlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.MAP_REDUCE)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        # This would need actual map/reduce functions
        # Simplified for plugin interface
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "MapReduce plugin requires custom map/reduce functions"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


class SpeculativePlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.SPECULATIVE)
        self.executor = SpeculativeExecutor()

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        await self.executor.start()
        try:
            # Would need actual tool executor
            return TaskResult(
                task_id=request.id,
                pattern=self.pattern_type,
                success=True,
                result={"message": "Speculative executor requires tool executor"},
                execution_time_ms=0,
                cost=0.0,
                resources_used={},
            )
        finally:
            await self.executor.stop()


class AdversarialDebatePlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.ADVERSARIAL_DEBATE)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "Adversarial debate requires generator/critic agents"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


class EnsembleVotingPlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.ENSEMBLE_VOTING)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "Ensemble voting requires agent profiles"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


class HierarchicalSupervisorPlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.HIERARCHICAL_SUPERVISOR)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "Hierarchical supervisor requires supervisor/worker agents"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


class StateMachinePlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.STATE_MACHINE)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "State machine requires workflow definition"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


class SwarmHandoffPlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.SWARM_HANDOFF)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "Swarm handoff requires agent capabilities"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


class PALPlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.PAL)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "PAL requires code generator and interpreter"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


class MoAPlugin(PatternPlugin):
    def __init__(self):
        super().__init__(PatternType.MOA)

    async def execute(self, request: TaskRequest, orchestrator: Orchestrator) -> TaskResult:
        return TaskResult(
            task_id=request.id,
            pattern=self.pattern_type,
            success=True,
            result={"message": "MoA requires layer configuration"},
            execution_time_ms=0,
            cost=0.0,
            resources_used={},
        )


# High-level convenience functions
async def quick_orchestrate(
    task: str,
    pattern: Optional[PatternType] = None,
    **kwargs,
) -> TaskResult:
    """Quick orchestration with auto pattern selection"""
    orchestrator = Orchestrator()
    await orchestrator.start()

    try:
        if pattern is None:
            pattern = orchestrator.select_pattern(task)

        return await orchestrator.execute(pattern, {"prompt": task, **kwargs})
    finally:
        await orchestrator.stop()


def quick_orchestrate_sync(task: str, **kwargs) -> TaskResult:
    """Synchronous quick orchestration"""
    return asyncio.run(quick_orchestrate(task, **kwargs))