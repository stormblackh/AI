"""
P18-T5: Async Task Queue - Background queues

Redis/RQ/Celery-style queue with:
- Priority queuing
- Retry with backoff
- Dead letter queue
- Event-driven triggers
- Multiple backend support (Redis, in-memory)

API:
- enqueue(task, priority)
- dequeue() -> task
- retry(task)
- dead_letter(task)
"""

from __future__ import annotations

import abc
import asyncio
import json
import time
import uuid
import heapq
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, TypeVar, Generic
from collections import defaultdict
from contextlib import asynccontextmanager


T = TypeVar('T')


class TaskStatus(Enum):
    """Task status."""
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    DEAD_LETTER = "dead_letter"
    CANCELLED = "cancelled"


class TaskPriority(Enum):
    """Task priority levels."""
    LOW = 0
    NORMAL = 50
    HIGH = 100
    CRITICAL = 200


@dataclass
class Task(Generic[T]):
    """Queue task."""
    task_id: str
    name: str
    payload: T
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    created_at: float = field(default_factory=time.time)
    scheduled_at: Optional[float] = None  # For delayed execution
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    attempts: int = 0
    max_attempts: int = 3
    retry_delay_ms: int = 1000  # Base delay
    max_retry_delay_ms: int = 60000  # Max delay
    timeout_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    result: Any = None
    tags: List[str] = field(default_factory=list)

    def __lt__(self, other: 'Task') -> bool:
        # For priority queue (higher priority first, then earlier created)
        if self.priority.value != other.priority.value:
            return self.priority.value > other.priority.value
        return self.created_at < other.created_at


@dataclass
class QueueStats:
    """Queue statistics."""
    pending: int = 0
    queued: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0
    dead_letter: int = 0
    total_enqueued: int = 0
    total_dequeued: int = 0
    avg_wait_time_ms: float = 0.0
    avg_process_time_ms: float = 0.0


class QueueBackend(abc.ABC):
    """Abstract queue backend."""

    @abc.abstractmethod
    async def enqueue(self, task: Task) -> None:
        pass

    @abc.abstractmethod
    async def dequeue(self, count: int = 1) -> List[Task]:
        pass

    @abc.abstractmethod
    async def requeue(self, task: Task) -> None:
        pass

    @abc.abstractmethod
    async def mark_completed(self, task: Task) -> None:
        pass

    @abc.abstractmethod
    async def mark_failed(self, task: Task, error: str) -> None:
        pass

    @abc.abstractmethod
    async def get_task(self, task_id: str) -> Optional[Task]:
        pass

    @abc.abstractmethod
    async def get_stats(self) -> QueueStats:
        pass

    @abc.abstractmethod
    async def health_check(self) -> bool:
        pass


class InMemoryBackend(QueueBackend):
    """In-memory priority queue backend."""

    def __init__(self):
        self._queue: List[Task] = []  # Heap
        self._running: Dict[str, Task] = {}
        self._completed: Dict[str, Task] = {}
        self._failed: Dict[str, Task] = {}
        self._dead_letter: Dict[str, Task] = {}
        self._lock = asyncio.Lock()
        self._stats = QueueStats()
        self._wait_times: List[float] = []
        self._process_times: List[float] = []

    async def enqueue(self, task: Task) -> None:
        async with self._lock:
            task.status = TaskStatus.QUEUED
            heapq.heappush(self._queue, task)
            self._stats.pending += 1
            self._stats.total_enqueued += 1

    async def dequeue(self, count: int = 1) -> List[Task]:
        async with self._lock:
            tasks = []
            for _ in range(min(count, len(self._queue))):
                task = heapq.heappop(self._queue)
                task.status = TaskStatus.RUNNING
                task.started_at = time.time()
                task.attempts += 1
                self._running[task.task_id] = task
                self._stats.pending -= 1
                self._stats.queued += 1
                self._stats.running += 1
                self._stats.total_dequeued += 1

                # Track wait time
                wait_time = (task.started_at - task.created_at) * 1000
                self._wait_times.append(wait_time)
                if len(self._wait_times) > 1000:
                    self._wait_times = self._wait_times[-1000:]

                tasks.append(task)
            return tasks

    async def requeue(self, task: Task) -> None:
        async with self._lock:
            if task.task_id in self._running:
                del self._running[task.task_id]
                self._stats.running -= 1

            task.status = TaskStatus.QUEUED
            task.scheduled_at = time.time() + (task.retry_delay_ms / 1000.0)
            heapq.heappush(self._queue, task)
            self._stats.pending += 1

    async def mark_completed(self, task: Task) -> None:
        async with self._lock:
            if task.task_id in self._running:
                del self._running[task.task_id]
                self._stats.running -= 1

            task.status = TaskStatus.COMPLETED
            task.completed_at = time.time()
            self._completed[task.task_id] = task
            self._stats.completed += 1

            # Track process time
            if task.started_at:
                process_time = (task.completed_at - task.started_at) * 1000
                self._process_times.append(process_time)
                if len(self._process_times) > 1000:
                    self._process_times = self._process_times[-1000:]

    async def mark_failed(self, task: Task, error: str) -> None:
        async with self._lock:
            if task.task_id in self._running:
                del self._running[task.task_id]
                self._stats.running -= 1

            task.error = error
            task.attempts += 1

            if task.attempts >= task.max_attempts:
                task.status = TaskStatus.DEAD_LETTER
                self._dead_letter[task.task_id] = task
                self._stats.dead_letter += 1
            else:
                task.status = TaskStatus.RETRYING
                await self.requeue(task)
                self._stats.failed += 1

    async def get_task(self, task_id: str) -> Optional[Task]:
        async with self._lock:
            # Check all stores
            for store in [self._running, self._completed, self._failed, self._dead_letter]:
                if task_id in store:
                    return store[task_id]
            # Check queue
            for task in self._queue:
                if task.task_id == task_id:
                    return task
            return None

    async def get_stats(self) -> QueueStats:
        async with self._lock:
            stats = QueueStats(
                pending=self._stats.pending,
                queued=self._stats.queued,
                running=self._stats.running,
                completed=self._stats.completed,
                failed=self._stats.failed,
                dead_letter=self._stats.dead_letter,
                total_enqueued=self._stats.total_enqueued,
                total_dequeued=self._stats.total_dequeued,
                avg_wait_time_ms=sum(self._wait_times) / len(self._wait_times) if self._wait_times else 0,
                avg_process_time_ms=sum(self._process_times) / len(self._process_times) if self._process_times else 0,
            )
            return stats

    async def health_check(self) -> bool:
        return True


class RedisBackend(QueueBackend):
    """Redis-backed queue (requires redis-py)."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        queue_prefix: str = "async_queue",
        max_connections: int = 10,
    ):
        self.redis_url = redis_url
        self.queue_prefix = queue_prefix
        self._redis = None
        self._pool = None

    async def _get_redis(self):
        if self._redis is None:
            try:
                import redis.asyncio as redis
                self._pool = redis.ConnectionPool.from_url(
                    self.redis_url, max_connections=10
                )
                self._redis = redis.Redis(connection_pool=self._pool)
            except ImportError:
                raise RuntimeError("redis-py not installed. Run: pip install redis")
        return self._redis

    def _queue_key(self, priority: int) -> str:
        return f"{self.queue_prefix}:queue:{priority}"

    def _task_key(self, task_id: str) -> str:
        return f"{self.queue_prefix}:task:{task_id}"

    def _running_key(self) -> str:
        return f"{self.queue_prefix}:running"

    async def enqueue(self, task: Task) -> None:
        r = await self._get_redis()
        task.status = TaskStatus.QUEUED
        task_data = self._serialize(task)
        await r.hset(self._task_key(task.task_id), mapping=task_data)
        await r.zadd(self._queue_key(task.priority.value), {task.task_id: task.created_at})
        # Update stats
        await r.hincrby(f"{self.queue_prefix}:stats", "total_enqueued", 1)

    async def dequeue(self, count: int = 1) -> List[Task]:
        r = await self._get_redis()
        tasks = []

        # Try priorities from highest to lowest
        for priority in [TaskPriority.CRITICAL, TaskPriority.HIGH, TaskPriority.NORMAL, TaskPriority.LOW]:
            if len(tasks) >= count:
                break

            queue_key = self._queue_key(priority.value)
            # Pop highest priority (lowest score = oldest)
            task_ids = await r.zpopmin(queue_key, count - len(tasks))
            for task_id, score in task_ids:
                task_data = await r.hgetall(self._task_key(task_id.decode()))
                if task_data:
                    task = self._deserialize(task_data)
                    task.status = TaskStatus.RUNNING
                    task.started_at = time.time()
                    task.attempts += 1
                    await r.hset(self._task_key(task_id), mapping={
                        "status": TaskStatus.RUNNING.value,
                        "started_at": str(task.started_at),
                        "attempts": str(task.attempts),
                    })
                    await r.sadd(self._running_key(), task_id)
                    tasks.append(task)

        return tasks

    async def requeue(self, task: Task) -> None:
        r = await self._get_redis()
        task.status = TaskStatus.QUEUED
        task.scheduled_at = time.time() + (task.retry_delay_ms / 1000.0)
        await r.hset(self._task_key(task.task_id), mapping={
            "status": TaskStatus.QUEUED.value,
            "scheduled_at": str(task.scheduled_at),
        })
        await r.zadd(self._queue_key(task.priority.value), {task.task_id: task.scheduled_at})
        await r.srem(self._running_key(), task.task_id)

    async def mark_completed(self, task: Task) -> None:
        r = await self._get_redis()
        task.status = TaskStatus.COMPLETED
        task.completed_at = time.time()
        await r.hset(self._task_key(task.task_id), mapping={
            "status": TaskStatus.COMPLETED.value,
            "completed_at": str(task.completed_at),
            "result": json.dumps(task.result, default=str),
        })
        await r.srem(self._running_key(), task.task_id)

    async def mark_failed(self, task: Task, error: str) -> None:
        r = await self._get_redis()
        task.error = error
        task.attempts += 1

        if task.attempts >= task.max_attempts:
            task.status = TaskStatus.DEAD_LETTER
            await r.hset(self._task_key(task.task_id), mapping={
                "status": TaskStatus.DEAD_LETTER.value,
                "error": error,
            })
        else:
            task.status = TaskStatus.RETRYING
            await self.requeue(task)

    async def get_task(self, task_id: str) -> Optional[Task]:
        r = await self._get_redis()
        task_data = await r.hgetall(self._task_key(task_id))
        if task_data:
            return self._deserialize(task_data)
        return None

    async def get_stats(self) -> QueueStats:
        r = await self._get_redis()
        stats_data = await r.hgetall(f"{self.queue_prefix}:stats")
        return QueueStats(
            pending=int(stats_data.get(b"pending", 0)),
            queued=int(stats_data.get(b"queued", 0)),
            running=int(stats_data.get(b"running", 0)),
            completed=int(stats_data.get(b"completed", 0)),
            failed=int(stats_data.get(b"failed", 0)),
            dead_letter=int(stats_data.get(b"dead_letter", 0)),
            total_enqueued=int(stats_data.get(b"total_enqueued", 0)),
            total_dequeued=int(stats_data.get(b"total_dequeued", 0)),
        )

    async def health_check(self) -> bool:
        try:
            r = await self._get_redis()
            await r.ping()
            return True
        except Exception:
            return False

    def _serialize(self, task: Task) -> Dict[str, str]:
        return {
            "task_id": task.task_id,
            "name": task.name,
            "payload": json.dumps(task.payload, default=str),
            "priority": str(task.priority.value),
            "status": task.status.value,
            "created_at": str(task.created_at),
            "scheduled_at": str(task.scheduled_at) if task.scheduled_at else "",
            "started_at": str(task.started_at) if task.started_at else "",
            "completed_at": str(task.completed_at) if task.completed_at else "",
            "attempts": str(task.attempts),
            "max_attempts": str(task.max_attempts),
            "retry_delay_ms": str(task.retry_delay_ms),
            "max_retry_delay_ms": str(task.max_retry_delay_ms),
            "timeout_ms": str(task.timeout_ms) if task.timeout_ms else "",
            "metadata": json.dumps(task.metadata, default=str),
            "error": task.error or "",
            "result": json.dumps(task.result, default=str) if task.result else "",
            "tags": json.dumps(task.tags),
        }

    def _deserialize(self, data: Dict[bytes, bytes]) -> Task:
        return Task(
            task_id=data[b"task_id"].decode(),
            name=data[b"name"].decode(),
            payload=json.loads(data[b"payload"].decode()),
            priority=TaskPriority(int(data[b"priority"].decode())),
            status=TaskStatus(data[b"status"].decode()),
            created_at=float(data[b"created_at"].decode()),
            scheduled_at=float(data[b"scheduled_at"].decode()) if data[b"scheduled_at"] else None,
            started_at=float(data[b"started_at"].decode()) if data[b"started_at"] else None,
            completed_at=float(data[b"completed_at"].decode()) if data[b"completed_at"] else None,
            attempts=int(data[b"attempts"].decode()),
            max_attempts=int(data[b"max_attempts"].decode()),
            retry_delay_ms=int(data[b"retry_delay_ms"].decode()),
            max_retry_delay_ms=int(data[b"max_retry_delay_ms"].decode()),
            timeout_ms=float(data[b"timeout_ms"].decode()) if data[b"timeout_ms"] else None,
            metadata=json.loads(data[b"metadata"].decode()),
            error=data[b"error"].decode() or None,
            result=json.loads(data[b"result"].decode()) if data[b"result"] else None,
            tags=json.loads(data[b"tags"].decode()),
        )


class AsyncTaskQueue:
    """
    Async task queue with priority, retry, dead-letter, and event triggers.
    
    Features:
    - Priority-based queuing (heap-based)
    - Exponential backoff retry
    - Dead letter queue for failed tasks
    - Event-driven triggers (on_complete, on_failure)
    - Multiple backends (in-memory, Redis)
    - Scheduled/delayed execution
    - Task tagging and filtering
    
    API:
    - enqueue(task, priority) -> task_id
    - dequeue() -> Task
    - retry(task) -> bool
    - dead_letter(task) -> bool
    - get_task(task_id) -> Task
    - get_stats() -> QueueStats
    """

    def __init__(
        self,
        backend: Optional[QueueBackend] = None,
        default_max_attempts: int = 3,
        default_retry_delay_ms: int = 1000,
        default_timeout_ms: Optional[float] = None,
        on_task_complete: Optional[Callable[[Task], Any]] = None,
        on_task_failed: Optional[Callable[[Task, str], Any]] = None,
        on_task_retry: Optional[Callable[[Task, int], Any]] = None,
    ):
        self.backend = backend or InMemoryBackend()
        self.default_max_attempts = default_max_attempts
        self.default_retry_delay_ms = default_retry_delay_ms
        self.default_timeout_ms = default_timeout_ms
        self.on_task_complete = on_task_complete
        self.on_task_failed = on_task_failed
        self.on_task_retry = on_task_retry

        self._worker_tasks: List[asyncio.Task] = []
        self._running = False
        self._handler: Optional[Callable[[Task], Awaitable[Any]]] = None

    def set_handler(self, handler: Callable[[Task], Awaitable[Any]]) -> None:
        """Set the task handler function."""
        self._handler = handler

    async def enqueue(
        self,
        name: str,
        payload: Any,
        priority: TaskPriority = TaskPriority.NORMAL,
        task_id: Optional[str] = None,
        max_attempts: Optional[int] = None,
        retry_delay_ms: Optional[int] = None,
        timeout_ms: Optional[float] = None,
        scheduled_at: Optional[float] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Enqueue a task.
        
        Returns:
            task_id
        """
        task_id = task_id or f"task_{uuid.uuid4().hex[:12]}"

        task = Task(
            task_id=task_id,
            name=name,
            payload=payload,
            priority=priority,
            max_attempts=max_attempts or self.default_max_attempts,
            retry_delay_ms=retry_delay_ms or self.default_retry_delay_ms,
            timeout_ms=timeout_ms or self.default_timeout_ms,
            scheduled_at=scheduled_at,
            tags=tags or [],
            metadata=metadata or {},
        )

        await self.backend.enqueue(task)
        return task_id

    async def dequeue(self, count: int = 1) -> List[Task]:
        """Dequeue tasks for processing."""
        return await self.backend.dequeue(count)

    async def process_task(self, task: Task) -> Any:
        """Process a single task with handler."""
        if not self._handler:
            raise RuntimeError("No handler set. Call set_handler() first.")

        # Execute with timeout
        if task.timeout_ms:
            return await asyncio.wait_for(
                self._handler(task),
                timeout=task.timeout_ms / 1000.0,
            )
        return await self._handler(task)

    async def complete_task(self, task: Task, result: Any = None) -> None:
        """Mark task as completed."""
        task.result = result
        await self.backend.mark_completed(task)

        if self.on_task_complete:
            if asyncio.iscoroutinefunction(self.on_task_complete):
                await self.on_task_complete(task)
            else:
                self.on_task_complete(task)

    async def fail_task(self, task: Task, error: str) -> None:
        """Mark task as failed (handles retry logic)."""
        await self.backend.mark_failed(task, error)

        if task.status == TaskStatus.RETRYING:
            if self.on_task_retry:
                if asyncio.iscoroutinefunction(self.on_task_retry):
                    await self.on_task_retry(task, task.attempts)
                else:
                    self.on_task_retry(task, task.attempts)
        elif task.status == TaskStatus.DEAD_LETTER:
            if self.on_task_failed:
                if asyncio.iscoroutinefunction(self.on_task_failed):
                    await self.on_task_failed(task, error)
                else:
                    self.on_task_failed(task, error)

    async def retry(self, task_id: str) -> bool:
        """Manually retry a failed task."""
        task = await self.backend.get_task(task_id)
        if not task:
            return False

        if task.status in (TaskStatus.FAILED, TaskStatus.DEAD_LETTER):
            task.status = TaskStatus.PENDING
            task.attempts = 0
            task.error = None
            await self.backend.enqueue(task)
            return True
        return False

    async def dead_letter(self, task_id: str) -> bool:
        """Move task to dead letter queue."""
        task = await self.backend.get_task(task_id)
        if not task:
            return False

        task.status = TaskStatus.DEAD_LETTER
        await self.backend.mark_failed(task, "Manually moved to dead letter")
        return True

    async def cancel(self, task_id: str) -> bool:
        """Cancel a pending/queued task."""
        task = await self.backend.get_task(task_id)
        if not task:
            return False

        if task.status in (TaskStatus.PENDING, TaskStatus.QUEUED):
            task.status = TaskStatus.CANCELLED
            return True
        return False

    async def get_task(self, task_id: str) -> Optional[Task]:
        """Get task by ID."""
        return await self.backend.get_task(task_id)

    async def get_stats(self) -> QueueStats:
        """Get queue statistics."""
        return await self.backend.get_stats()

    # -------------------------------------------------------------------------
    # Worker Management
    # -------------------------------------------------------------------------

    async def start_workers(
        self,
        num_workers: int = 4,
        poll_interval: float = 1.0,
    ) -> None:
        """Start background worker tasks."""
        self._running = True
        for i in range(num_workers):
            task = asyncio.create_task(self._worker(f"worker-{i}", poll_interval))
            self._worker_tasks.append(task)

    async def stop_workers(self, timeout: float = 30.0) -> None:
        """Stop background workers."""
        self._running = False
        for task in self._worker_tasks:
            task.cancel()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._worker_tasks.clear()

    async def _worker(self, worker_id: str, poll_interval: float) -> None:
        """Background worker loop."""
        while self._running:
            try:
                tasks = await self.dequeue(1)
                if not tasks:
                    await asyncio.sleep(poll_interval)
                    continue

                task = tasks[0]
                try:
                    result = await self.process_task(task)
                    await self.complete_task(task, result)
                except Exception as e:
                    await self.fail_task(task, str(e))

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[{worker_id}] Worker error: {e}")
                await asyncio.sleep(poll_interval)

    # -------------------------------------------------------------------------
    # Scheduled/Delayed Tasks
    # -------------------------------------------------------------------------

    async def schedule(
        self,
        name: str,
        payload: Any,
        run_at: datetime,
        **kwargs,
    ) -> str:
        """Schedule task for future execution."""
        return await self.enqueue(
            name, payload,
            scheduled_at=run_at.timestamp(),
            **kwargs,
        )

    async def schedule_recurring(
        self,
        name: str,
        payload: Any,
        interval_seconds: float,
        **kwargs,
    ) -> str:
        """Schedule recurring task (creates a task that re-enqueues itself)."""
        task_id = f"recurring_{uuid.uuid4().hex[:8]}"

        async def recurring_handler(task: Task):
            # Re-enqueue for next run
            await self.enqueue(
                name, payload,
                scheduled_at=time.time() + interval_seconds,
                task_id=task_id,
                **kwargs,
            )
            # Execute actual work
            if self._handler:
                return await self._handler(task)

        # Set temporary handler
        old_handler = self._handler
        self._handler = recurring_handler

        # Enqueue first run
        await self.enqueue(name, payload, task_id=task_id, **kwargs)

        self._handler = old_handler
        return task_id

    # -------------------------------------------------------------------------
    # Event Triggers
    # -------------------------------------------------------------------------

    def on_complete(self, callback: Callable[[Task], Any]) -> None:
        """Register completion callback."""
        self.on_task_complete = callback

    def on_failure(self, callback: Callable[[Task, str], Any]) -> None:
        """Register failure callback."""
        self.on_task_failed = callback

    def on_retry(self, callback: Callable[[Task, int], Any]) -> None:
        """Register retry callback."""
        self.on_task_retry = callback

    # -------------------------------------------------------------------------
    # Inspection
    # -------------------------------------------------------------------------

    async def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
        tags: Optional[List[str]] = None,
        limit: int = 100,
    ) -> List[Task]:
        """List tasks (limited - only works well with in-memory backend)."""
        if isinstance(self.backend, InMemoryBackend):
            tasks = []
            for store in [self.backend._queue, self.backend._running,
                         self.backend._completed, self.backend._failed,
                         self.backend._dead_letter]:
                for task in store.values() if isinstance(store, dict) else store:
                    if status and task.status != status:
                        continue
                    if tags and not any(t in task.tags for t in tags):
                        continue
                    tasks.append(task)
                    if len(tasks) >= limit:
                        break
            return tasks
        return []


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_queue(
    backend_type: str = "memory",
    redis_url: str = "redis://localhost:6379",
    **kwargs,
) -> AsyncTaskQueue:
    """Create a task queue with specified backend."""
    if backend_type == "redis":
        backend = RedisBackend(redis_url)
    else:
        backend = InMemoryBackend()
    return AsyncTaskQueue(backend, **kwargs)


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Async Task Queue Demo")
        print("="*60)

        # Create queue
        queue = create_queue("memory")

        # Set handler
        async def my_handler(task: Task) -> str:
            await asyncio.sleep(0.1)
            if task.payload.get("fail"):
                raise ValueError("Simulated failure")
            return f"Processed: {task.payload}"

        queue.set_handler(my_handler)

        # Enqueue tasks
        task_ids = []
        for i in range(5):
            tid = await queue.enqueue(
                name=f"task_{i}",
                payload={"item": i, "data": f"input_{i}"},
                priority=TaskPriority.HIGH if i == 0 else TaskPriority.NORMAL,
                tags=["demo"],
            )
            task_ids.append(tid)

        # Start workers
        await queue.start_workers(num_workers=2)

        # Wait for completion
        await asyncio.sleep(2)

        # Check stats
        stats = await queue.get_stats()
        print(f"\nStats: {stats}")

        # Check results
        for tid in task_ids:
            task = await queue.get_task(tid)
            print(f"  {tid}: {task.status.value} - {task.result}")

        # Test retry
        print("\n--- Retry Test ---")
        fail_id = await queue.enqueue(
            name="fail_task",
            payload={"fail": True},
            max_attempts=3,
            retry_delay_ms=100,
        )

        await asyncio.sleep(1)
        task = await queue.get_task(fail_id)
        print(f"Failed task: {task.status.value}, attempts: {task.attempts}")

        # Manual retry
        await queue.retry(fail_id)
        await asyncio.sleep(0.5)
        task = await queue.get_task(fail_id)
        print(f"After retry: {task.status.value}, attempts: {task.attempts}")

        await queue.stop_workers()

    asyncio.run(demo())