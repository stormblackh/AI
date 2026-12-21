"""
P18-T6: Proactive Heartbeat - Cron + condition (APScheduler)

Predicate eval: system state, external API
Auto-execute when condition met

API:
- schedule(cron, predicate, action)
- run_now(task_id)
"""

from __future__ import annotations

import abc
import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from collections import defaultdict


class TriggerType(Enum):
    """Trigger types."""
    CRON = "cron"
    INTERVAL = "interval"
    DATE = "date"
    CONDITION = "condition"
    EVENT = "event"


class TaskStatus(Enum):
    """Proactive task status."""
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    DISABLED = "disabled"


@dataclass
class Predicate:
    """Condition predicate for proactive execution."""
    name: str
    evaluator: Callable[[Dict[str, Any]], bool]  # Returns True if condition met
    description: str = ""
    check_interval_seconds: float = 60.0  # How often to evaluate

    def evaluate(self, context: Dict[str, Any]) -> bool:
        """Evaluate predicate against context."""
        try:
            return self.evaluator(context)
        except Exception:
            return False


@dataclass
class ProactiveTask:
    """A proactive scheduled task."""
    task_id: str
    name: str
    action: Callable[[Dict[str, Any]], Any]  # The action to execute
    trigger_type: TriggerType
    cron_expression: Optional[str] = None  # For CRON triggers
    interval_seconds: Optional[float] = None  # For INTERVAL triggers
    run_at: Optional[datetime] = None  # For DATE triggers
    predicate: Optional[Predicate] = None  # For CONDITION triggers
    event_name: Optional[str] = None  # For EVENT triggers
    context: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    status: TaskStatus = TaskStatus.SCHEDULED
    created_at: float = field(default_factory=time.time)
    last_run: Optional[float] = None
    next_run: Optional[float] = None
    run_count: int = 0
    max_runs: Optional[int] = None
    timeout_seconds: float = 300.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    """Result of proactive task execution."""
    task_id: str
    success: bool
    output: Any = None
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    duration_ms: float = 0.0
    triggered_by: str = "scheduled"  # "scheduled", "condition", "manual", "event"


class ConditionEvaluator(abc.ABC):
    """Abstract condition evaluator."""

    @abc.abstractmethod
    async def evaluate(self, predicate: Predicate, context: Dict[str, Any]) -> bool:
        pass


class SimpleConditionEvaluator(ConditionEvaluator):
    """Simple predicate evaluator."""

    async def evaluate(self, predicate: Predicate, context: Dict[str, Any]) -> bool:
        return predicate.evaluate(context)


class LLMConditionEvaluator(ConditionEvaluator):
    """LLM-based condition evaluation."""

    def __init__(self, llm_callable: Callable[[str], str]):
        self.llm_callable = llm_callable

    async def evaluate(self, predicate: Predicate, context: Dict[str, Any]) -> bool:
        prompt = f"""Evaluate if this condition is met:

Condition: {predicate.description}
Predicate: {predicate.name}

Context:
{context}

Return ONLY "true" or "false"."""

        response = await asyncio.to_thread(self.llm_callable, prompt)
        return response.strip().lower() == "true"


class ProactiveHeartbeat:
    """
    Proactive execution engine with cron + condition triggers.
    
    Features:
    - Cron scheduling (APScheduler-compatible)
    - Condition-based triggering (system state, external APIs)
    - Interval and one-time scheduling
    - Event-driven execution
    - Predicate evaluation with configurable intervals
    - Manual trigger support
    
    API:
    - schedule(cron, predicate, action) -> task_id
    - run_now(task_id) -> ExecutionResult
    - enable/disable(task_id)
    - get_status(task_id)
    """

    def __init__(
        self,
        condition_evaluator: Optional[ConditionEvaluator] = None,
        default_check_interval: float = 60.0,
        max_concurrent: int = 10,
        on_execution_complete: Optional[Callable[[ExecutionResult], Any]] = None,
        on_execution_failed: Optional[Callable[[ExecutionResult], Any]] = None,
    ):
        self.condition_evaluator = condition_evaluator or SimpleConditionEvaluator()
        self.default_check_interval = default_check_interval
        self.max_concurrent = max_concurrent
        self.on_execution_complete = on_execution_complete
        self.on_execution_failed = on_execution_failed

        self.tasks: Dict[str, ProactiveTask] = {}
        self._running = False
        self._scheduler_task: Optional[asyncio.Task] = None
        self._condition_checker_task: Optional[asyncio.Task] = None
        self._worker_semaphore = asyncio.Semaphore(max_concurrent)
        self._event_subscribers: Dict[str, List[str]] = defaultdict(list)  # event -> task_ids
        self._execution_history: List[ExecutionResult] = []
        self._lock = asyncio.Lock()

    # -------------------------------------------------------------------------
    # Scheduling API
    # -------------------------------------------------------------------------

    def schedule(
        self,
        name: str,
        action: Callable[[Dict[str, Any]], Any],
        cron: Optional[str] = None,
        interval_seconds: Optional[float] = None,
        run_at: Optional[datetime] = None,
        predicate: Optional[Predicate] = None,
        event: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        max_runs: Optional[int] = None,
        timeout_seconds: float = 300.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Schedule a proactive task.
        
        Args:
            name: Task name
            action: Async function to execute (context) -> result
            cron: Cron expression (e.g., "0 * * * *" for hourly)
            interval_seconds: Run every N seconds
            run_at: Run once at specific datetime
            predicate: Condition predicate for conditional execution
            event: Event name to trigger on
            context: Initial context
            max_runs: Maximum number of executions
            timeout_seconds: Execution timeout
            metadata: Additional metadata
            
        Returns:
            task_id
        """
        # Determine trigger type
        trigger_type = TriggerType.CONDITION if predicate else TriggerType.CRON
        if interval_seconds:
            trigger_type = TriggerType.INTERVAL
        elif run_at:
            trigger_type = TriggerType.DATE
        elif event:
            trigger_type = TriggerType.EVENT
        elif cron:
            trigger_type = TriggerType.CRON

        task_id = f"task_{uuid.uuid4().hex[:12]}"
        
        # Calculate next run
        next_run = self._calculate_next_run(trigger_type, cron, interval_seconds, run_at)

        task = ProactiveTask(
            task_id=task_id,
            name=name,
            action=action,
            trigger_type=trigger_type,
            cron_expression=cron,
            interval_seconds=interval_seconds,
            run_at=run_at,
            predicate=predicate,
            event_name=event,
            context=context or {},
            max_runs=max_runs,
            timeout_seconds=timeout_seconds,
            metadata=metadata or {},
            next_run=next_run,
        )

        self.tasks[task_id] = task

        # Register for events
        if event:
            self._event_subscribers[event].append(task_id)

        return task_id

    def _calculate_next_run(
        self,
        trigger_type: TriggerType,
        cron: Optional[str],
        interval_seconds: Optional[float],
        run_at: Optional[datetime],
    ) -> Optional[float]:
        """Calculate next run timestamp."""
        now = time.time()

        if trigger_type == TriggerType.DATE and run_at:
            return run_at.timestamp()
        elif trigger_type == TriggerType.INTERVAL and interval_seconds:
            return now + interval_seconds
        elif trigger_type == TriggerType.CRON and cron:
            return self._cron_next_run(cron, now)
        elif trigger_type == TriggerType.CONDITION:
            return now + self.default_check_interval
        return None

    def _cron_next_run(self, cron_expr: str, from_time: float) -> float:
        """Calculate next run from cron expression (simplified)."""
        # Simple cron parsing for common patterns
        # For production, use apscheduler or croniter
        parts = cron_expr.split()
        if len(parts) != 5:
            return from_time + 3600  # Default 1 hour

        minute, hour, day, month, dow = parts
        now = datetime.fromtimestamp(from_time)

        # Very simplified - just handle common cases
        if cron_expr == "* * * * *":  # Every minute
            return from_time + 60
        elif cron_expr.startswith("0 * * * *"):  # Hourly
            next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            return next_hour.timestamp()
        elif cron_expr.startswith("0 0 * * *"):  # Daily midnight
            next_day = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
            return next_day.timestamp()
        elif cron_expr.startswith("0 0 * * 0"):  # Weekly Sunday
            days_ahead = (6 - now.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7
            next_sunday = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=days_ahead)
            return next_sunday.timestamp()

        # Default: 1 hour
        return from_time + 3600

    # -------------------------------------------------------------------------
    # Execution Control
    # -------------------------------------------------------------------------

    async def run_now(self, task_id: str) -> ExecutionResult:
        """Manually trigger a task immediately."""
        task = self.tasks.get(task_id)
        if not task:
            return ExecutionResult(
                task_id=task_id,
                success=False,
                error="Task not found",
                triggered_by="manual",
            )

        if not task.enabled:
            return ExecutionResult(
                task_id=task_id,
                success=False,
                error="Task is disabled",
                triggered_by="manual",
            )

        return await self._execute_task(task, "manual")

    async def _execute_task(self, task: ProactiveTask, triggered_by: str) -> ExecutionResult:
        """Execute a task with timeout and error handling."""
        task.status = TaskStatus.RUNNING
        start_time = time.perf_counter()

        try:
            # Execute with timeout
            if asyncio.iscoroutinefunction(task.action):
                result = await asyncio.wait_for(
                    task.action(task.context),
                    timeout=task.timeout_seconds,
                )
            else:
                result = await asyncio.to_thread(task.action, task.context)

            duration_ms = (time.perf_counter() - start_time) * 1000

            execution_result = ExecutionResult(
                task_id=task.task_id,
                success=True,
                output=result,
                started_at=start_time,
                completed_at=time.time(),
                duration_ms=duration_ms,
                triggered_by=triggered_by,
            )

            # Update task
            task.last_run = time.time()
            task.run_count += 1
            task.status = TaskStatus.COMPLETED

            # Calculate next run
            if task.max_runs is None or task.run_count < task.max_runs:
                task.next_run = self._calculate_next_run(
                    task.trigger_type,
                    task.cron_expression,
                    task.interval_seconds,
                    task.run_at,
                )
            else:
                task.enabled = False
                task.status = TaskStatus.DISABLED

            # Callback
            if self.on_execution_complete:
                if asyncio.iscoroutinefunction(self.on_execution_complete):
                    await self.on_execution_complete(execution_result)
                else:
                    self.on_execution_complete(execution_result)

        except asyncio.TimeoutError:
            duration_ms = (time.perf_counter() - start_time) * 1000
            execution_result = ExecutionResult(
                task_id=task.task_id,
                success=False,
                error=f"Timeout after {task.timeout_seconds}s",
                started_at=start_time,
                completed_at=time.time(),
                duration_ms=duration_ms,
                triggered_by=triggered_by,
            )
            task.status = TaskStatus.FAILED

            if self.on_execution_failed:
                if asyncio.iscoroutinefunction(self.on_execution_failed):
                    await self.on_execution_failed(execution_result)
                else:
                    self.on_execution_failed(execution_result)

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            execution_result = ExecutionResult(
                task_id=task.task_id,
                success=False,
                error=str(e),
                started_at=start_time,
                completed_at=time.time(),
                duration_ms=duration_ms,
                triggered_by=triggered_by,
            )
            task.status = TaskStatus.FAILED

            if self.on_execution_failed:
                if asyncio.iscoroutinefunction(self.on_execution_failed):
                    await self.on_execution_failed(execution_result)
                else:
                    self.on_execution_failed(execution_result)

        self._execution_history.append(execution_result)
        return execution_result

    # -------------------------------------------------------------------------
    # Scheduler Loop
    # -------------------------------------------------------------------------

    async def start(self) -> None:
        """Start the proactive scheduler."""
        self._running = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        self._condition_checker_task = asyncio.create_task(self._condition_check_loop())

    async def stop(self) -> None:
        """Stop the scheduler."""
        self._running = False
        for task in [self._scheduler_task, self._condition_checker_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def _scheduler_loop(self) -> None:
        """Main scheduler loop for time-based triggers."""
        while self._running:
            try:
                now = time.time()
                tasks_to_run = []

                async with self._lock:
                    for task in self.tasks.values():
                        if not task.enabled:
                            continue
                        if task.trigger_type in (TriggerType.CRON, TriggerType.INTERVAL, TriggerType.DATE):
                            if task.next_run and task.next_run <= now:
                                tasks_to_run.append(task)

                # Execute due tasks
                for task in tasks_to_run:
                    asyncio.create_task(self._execute_task(task, "scheduled"))

                await asyncio.sleep(1.0)  # Check every second

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[ProactiveHeartbeat] Scheduler error: {e}")
                await asyncio.sleep(5.0)

    async def _condition_check_loop(self) -> None:
        """Loop for condition-based triggers."""
        while self._running:
            try:
                tasks_to_check = []

                async with self._lock:
                    for task in self.tasks.values():
                        if not task.enabled:
                            continue
                        if task.trigger_type == TriggerType.CONDITION and task.predicate:
                            # Check if it's time to evaluate
                            if task.next_run and task.next_run <= time.time():
                                tasks_to_check.append(task)

                # Evaluate predicates
                for task in tasks_to_check:
                    try:
                        should_run = await self.condition_evaluator.evaluate(
                            task.predicate, task.context
                        )
                        if should_run:
                            asyncio.create_task(self._execute_task(task, "condition"))
                        else:
                            # Schedule next check
                            check_interval = task.predicate.check_interval_seconds
                            task.next_run = time.time() + check_interval
                    except Exception as e:
                        print(f"[ProactiveHeartbeat] Condition eval error for {task.task_id}: {e}")
                        task.next_run = time.time() + self.default_check_interval

                await asyncio.sleep(1.0)

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[ProactiveHeartbeat] Condition checker error: {e}")
                await asyncio.sleep(5.0)

    # -------------------------------------------------------------------------
    # Event Triggering
    # -------------------------------------------------------------------------

    async def trigger_event(self, event_name: str, event_data: Dict[str, Any] = None) -> List[ExecutionResult]:
        """Trigger all tasks subscribed to an event."""
        task_ids = self._event_subscribers.get(event_name, [])
        results = []

        for task_id in task_ids:
            task = self.tasks.get(task_id)
            if task and task.enabled:
                # Update context with event data
                if event_data:
                    task.context.update(event_data)
                result = await self._execute_task(task, f"event:{event_name}")
                results.append(result)

        return results

    def subscribe_to_event(self, task_id: str, event_name: str) -> bool:
        """Subscribe a task to an event."""
        task = self.tasks.get(task_id)
        if task:
            task.event_name = event_name
            self._event_subscribers[event_name].append(task_id)
            return True
        return False

    # -------------------------------------------------------------------------
    # Task Management
    # -------------------------------------------------------------------------

    def enable(self, task_id: str) -> bool:
        """Enable a task."""
        task = self.tasks.get(task_id)
        if task:
            task.enabled = True
            task.status = TaskStatus.SCHEDULED
            task.next_run = self._calculate_next_run(
                task.trigger_type,
                task.cron_expression,
                task.interval_seconds,
                task.run_at,
            )
            return True
        return False

    def disable(self, task_id: str) -> bool:
        """Disable a task."""
        task = self.tasks.get(task_id)
        if task:
            task.enabled = False
            task.status = TaskStatus.DISABLED
            return True
        return False

    def remove(self, task_id: str) -> bool:
        """Remove a task."""
        task = self.tasks.pop(task_id, None)
        if task and task.event_name:
            self._event_subscribers[task.event_name] = [
                tid for tid in self._event_subscribers[task.event_name]
                if tid != task_id
            ]
        return task is not None

    def get_status(self, task_id: str) -> Optional[TaskStatus]:
        """Get task status."""
        task = self.tasks.get(task_id)
        return task.status if task else None

    def get_task(self, task_id: str) -> Optional[ProactiveTask]:
        """Get task details."""
        return self.tasks.get(task_id)

    def list_tasks(
        self,
        enabled_only: bool = False,
        trigger_type: Optional[TriggerType] = None,
    ) -> List[ProactiveTask]:
        """List tasks with optional filters."""
        tasks = list(self.tasks.values())
        if enabled_only:
            tasks = [t for t in tasks if t.enabled]
        if trigger_type:
            tasks = [t for t in tasks if t.trigger_type == trigger_type]
        return tasks

    def get_history(self, last_n: Optional[int] = None) -> List[ExecutionResult]:
        """Get execution history."""
        if last_n:
            return self._execution_history[-last_n:]
        return self._execution_history

    def get_metrics(self) -> Dict[str, Any]:
        """Get scheduler metrics."""
        total_runs = sum(t.run_count for t in self.tasks.values())
        successful = sum(1 for r in self._execution_history if r.success)
        total_time = sum(r.duration_ms for r in self._execution_history)

        return {
            "total_tasks": len(self.tasks),
            "enabled_tasks": sum(1 for t in self.tasks.values() if t.enabled),
            "total_executions": total_runs,
            "successful_executions": successful,
            "success_rate": successful / len(self._execution_history) if self._execution_history else 0,
            "avg_duration_ms": total_time / len(self._execution_history) if self._execution_history else 0,
            "by_trigger_type": {
                t.value: sum(1 for task in self.tasks.values() if task.trigger_type == t)
                for t in TriggerType
            },
        }


# -------------------------------------------------------------------------
# Built-in Predicates
# -------------------------------------------------------------------------

class SystemPredicates:
    """Common system predicates."""

    @staticmethod
    def cpu_usage_above(threshold: float) -> Predicate:
        return Predicate(
            name="cpu_usage_above",
            evaluator=lambda ctx: ctx.get("cpu_percent", 0) > threshold,
            description=f"CPU usage above {threshold}%",
        )

    @staticmethod
    def memory_usage_above(threshold: float) -> Predicate:
        return Predicate(
            name="memory_usage_above",
            evaluator=lambda ctx: ctx.get("memory_percent", 0) > threshold,
            description=f"Memory usage above {threshold}%",
        )

    @staticmethod
    def disk_usage_above(threshold: float) -> Predicate:
        return Predicate(
            name="disk_usage_above",
            evaluator=lambda ctx: ctx.get("disk_percent", 0) > threshold,
            description=f"Disk usage above {threshold}%",
        )

    @staticmethod
    def queue_depth_above(queue_name: str, threshold: int) -> Predicate:
        return Predicate(
            name=f"queue_depth_{queue_name}",
            evaluator=lambda ctx: ctx.get(f"queue_{queue_name}_depth", 0) > threshold,
            description=f"Queue {queue_name} depth above {threshold}",
        )

    @staticmethod
    def file_exists(path: str) -> Predicate:
        return Predicate(
            name=f"file_exists_{path}",
            evaluator=lambda ctx: __import__("os").path.exists(path),
            description=f"File exists: {path}",
        )

    @staticmethod
    def time_between(start_hour: int, end_hour: int) -> Predicate:
        return Predicate(
            name=f"time_between_{start_hour}_{end_hour}",
            evaluator=lambda ctx: start_hour <= datetime.now().hour < end_hour,
            description=f"Time between {start_hour}:00 and {end_hour}:00",
        )


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_heartbeat(
    condition_evaluator: Optional[ConditionEvaluator] = None,
    **kwargs,
) -> ProactiveHeartbeat:
    """Create a proactive heartbeat instance."""
    return ProactiveHeartbeat(condition_evaluator, **kwargs)


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Proactive Heartbeat Demo")
        print("="*60)

        heartbeat = create_heartbeat()

        # Schedule cron task (every 5 seconds for demo)
        cron_id = heartbeat.schedule(
            name="cron_task",
            action=lambda ctx: print(f"[CRON] Running at {datetime.now()}"),
            cron="*/5 * * * * *",  # Every 5 seconds (simplified)
        )
        print(f"Scheduled cron task: {cron_id}")

        # Schedule interval task
        interval_id = heartbeat.schedule(
            name="interval_task",
            action=lambda ctx: print(f"[INTERVAL] Running, count={ctx.get('count', 0)}"),
            interval_seconds=3,
            context={"count": 0},
        )
        print(f"Scheduled interval task: {interval_id}")

        # Schedule conditional task
        cond_id = heartbeat.schedule(
            name="conditional_task",
            action=lambda ctx: print(f"[CONDITION] Triggered! Value: {ctx.get('value')}"),
            predicate=Predicate(
                name="value_high",
                evaluator=lambda ctx: ctx.get("value", 0) > 100,
                description="Value exceeds 100",
                check_interval_seconds=2.0,
            ),
            context={"value": 50},
        )
        print(f"Scheduled conditional task: {cond_id}")

        # Start
        await heartbeat.start()

        # Simulate context updates
        async def update_context():
            for i in range(10):
                await asyncio.sleep(1)
                # Update conditional task context
                task = heartbeat.get_task(cond_id)
                if task:
                    task.context["value"] = i * 20
                    print(f"Updated value to {task.context['value']}")

        await asyncio.gather(
            update_context(),
            asyncio.sleep(15),  # Run for 15 seconds
        )

        # Check metrics
        print(f"\nMetrics: {heartbeat.get_metrics()}")
        print(f"History: {len(heartbeat.get_history())} executions")

        await heartbeat.stop()

    asyncio.run(demo())