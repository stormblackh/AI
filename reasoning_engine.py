"""
Reasoning Engine Base Class

Abstract base class for reasoning engines with pluggable strategies,
trace logging, and context management.
"""

from __future__ import annotations

import abc
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

from reasoning_trace import (
    ActionResult,
    Reflection,
    ReasoningStep,
    ReasoningTrace,
    StepType,
    TraceStatus,
    TraceQuery,
    append_step_to_jsonl,
    create_trace,
    save_trace,
)


@dataclass(slots=True)
class ContextEntry:
    """
    A single context entry with priority for retention management.

    Attributes:
        key: Context key
        value: Context value
        priority: Retention priority (higher = more important)
        created_at: Creation timestamp
        access_count: Number of times accessed
        last_accessed: Last access timestamp
        metadata: Additional metadata
    """

    key: str
    value: Any
    priority: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
    access_count: int = 0
    last_accessed: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)

    def access(self) -> None:
        """Record an access."""
        self.access_count += 1
        self.last_accessed = datetime.utcnow()


class ContextManager:
    """
    Priority-based context management with automatic retention.

    Maintains a context store with LRU+priority eviction when capacity is reached.
    """

    def __init__(
        self,
        max_entries: int = 1000,
        max_total_size: int = 10 * 1024 * 1024,  # 10MB
    ) -> None:
        self.max_entries = max_entries
        self.max_total_size = max_total_size
        self._store: dict[str, ContextEntry] = {}
        self._current_size = 0

    def set(self, key: str, value: Any, priority: int = 0, metadata: dict[str, Any] | None = None) -> None:
        """Set a context value."""
        # Estimate size
        value_size = len(json.dumps(value, default=str).encode())

        # Evict if needed
        while (
            len(self._store) >= self.max_entries
            or self._current_size + value_size > self.max_total_size
        ):
            self._evict_one()

        entry = ContextEntry(
            key=key,
            value=value,
            priority=priority,
            metadata=metadata or {},
        )
        self._store[key] = entry
        self._current_size += value_size

    def get(self, key: str, default: Any = None) -> Any:
        """Get a context value."""
        entry = self._store.get(key)
        if entry:
            entry.access()
            return entry.value
        return default

    def delete(self, key: str) -> bool:
        """Delete a context entry."""
        entry = self._store.pop(key, None)
        if entry:
            self._current_size -= len(json.dumps(entry.value, default=str).encode())
            return True
        return False

    def has(self, key: str) -> bool:
        """Check if key exists."""
        return key in self._store

    def clear(self) -> None:
        """Clear all context."""
        self._store.clear()
        self._current_size = 0

    def get_all(self) -> dict[str, Any]:
        """Get all context as dict."""
        return {k: v.value for k, v in self._store.items()}

    def get_prioritized(self, limit: int | None = None) -> list[ContextEntry]:
        """Get entries sorted by priority (highest first), then by last access."""
        entries = sorted(
            self._store.values(),
            key=lambda e: (e.priority, e.last_accessed),
            reverse=True,
        )
        return entries[:limit] if limit else entries

    def _evict_one(self) -> bool:
        """Evict lowest priority entry."""
        if not self._store:
            return False

        # Find lowest priority, then oldest access
        victim = min(
            self._store.values(),
            key=lambda e: (e.priority, e.last_accessed),
        )
        self.delete(victim.key)
        return True

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: str) -> bool:
        return key in self._store


class EngineRegistry:
    """
    Registry for pluggable reasoning engine strategies.

    Allows dynamic registration and retrieval of engine implementations.
    """

    _engines: ClassVar[dict[str, type[ReasoningEngine]]] = {}
    _default_engine: ClassVar[str | None] = None

    @classmethod
    def register(cls, name: str, engine_class: type[ReasoningEngine], default: bool = False) -> None:
        """
        Register an engine implementation.

        Args:
            name: Engine name/identifier
            engine_class: Engine class (must inherit from ReasoningEngine)
            default: Set as default engine
        """
        if not issubclass(engine_class, ReasoningEngine):
            raise TypeError(f"{engine_class} must inherit from ReasoningEngine")
        cls._engines[name] = engine_class
        if default or cls._default_engine is None:
            cls._default_engine = name

    @classmethod
    def get(cls, name: str | None = None) -> type[ReasoningEngine]:
        """
        Get engine class by name.

        Args:
            name: Engine name, or None for default

        Returns:
            Engine class

        Raises:
            KeyError: If engine not found
        """
        if name is None:
            name = cls._default_engine
        if name is None:
            raise KeyError("No default engine registered")
        if name not in cls._engines:
            raise KeyError(f"Engine '{name}' not registered. Available: {list(cls._engines.keys())}")
        return cls._engines[name]

    @classmethod
    def create(cls, name: str | None = None, **kwargs: Any) -> ReasoningEngine:
        """
        Create an engine instance.

        Args:
            name: Engine name, or None for default
            **kwargs: Arguments passed to engine constructor

        Returns:
            Engine instance
        """
        engine_class = cls.get(name)
        return engine_class(**kwargs)

    @classmethod
    def list_engines(cls) -> dict[str, type[ReasoningEngine]]:
        """List all registered engines."""
        return cls._engines.copy()

    @classmethod
    def unregister(cls, name: str) -> bool:
        """Unregister an engine."""
        if name in cls._engines:
            del cls._engines[name]
            if cls._default_engine == name:
                cls._default_engine = next(iter(cls._engines)) if cls._engines else None
            return True
        return False


class ReasoningEngine(abc.ABC):
    """
    Abstract base class for reasoning engines.

    Provides:
    - Abstract methods for reason/act/reflect cycle
    - Trace logging to JSONL files
    - Context management with priority retention
    - Pluggable strategy pattern via EngineRegistry

    Subclasses must implement:
    - reason(): Generate reasoning steps for a problem
    - act(): Execute actions based on reasoning trace
    - reflect(): Reflect on trace and results
    """

    def __init__(
        self,
        trace_dir: str | Path = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
    ) -> None:
        """
        Initialize reasoning engine.

        Args:
            trace_dir: Directory for trace logs
            max_context_entries: Maximum context entries
            max_context_size: Maximum context size in bytes
            auto_save: Automatically save trace on completion
            stream_steps: Stream steps to JSONL as they're generated
        """
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        self.context = ContextManager(
            max_entries=max_context_entries,
            max_total_size=max_context_size,
        )
        self.auto_save = auto_save
        self.stream_steps = stream_steps

        self._current_trace: ReasoningTrace | None = None
        _step_counter: int = 0

    @property
    def current_trace(self) -> ReasoningTrace | None:
        """Get current active trace."""
        return self._current_trace

    @abc.abstractmethod
    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """
        Generate reasoning steps for a problem.

        Args:
            problem: Problem statement
            context: Context dictionary

        Returns:
            ReasoningTrace with generated steps
        """
        pass

    @abc.abstractmethod
    def act(self, trace: ReasoningTrace) -> ActionResult:
        """
        Execute actions based on reasoning trace.

        Args:
            trace: Reasoning trace with steps

        Returns:
            ActionResult with execution outcome
        """
        pass

    @abc.abstractmethod
    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """
        Reflect on trace and action result.

        Args:
            trace: Reasoning trace
            result: Action execution result

        Returns:
            Reflection with critique and fixes
        """
        pass

    def solve(
        self,
        problem: str,
        context: dict[str, Any] | None = None,
        max_iterations: int = 10,
    ) -> tuple[ReasoningTrace, ActionResult, Reflection]:
        """
        Run full reason-act-reflect cycle.

        Args:
            problem: Problem to solve
            context: Initial context
            max_iterations: Maximum reflection iterations

        Returns:
            Tuple of (trace, action_result, reflection)
        """
        # Initialize trace
        self._current_trace = create_trace(problem, metadata=context or {})
        trace = self._current_trace

        # Merge context
        if context:
            for k, v in context.items():
                self.context.set(k, v)

        # Reasoning phase
        trace = self.reason(problem, self.context.get_all())
        self._save_trace(trace)

        # Action phase
        result = self.act(trace)
        trace.final_answer = str(result.output) if result.success else result.error
        trace.status = TraceStatus.COMPLETED if result.success else TraceStatus.FAILED
        self._save_trace(trace)

        # Reflection phase (with optional iterations)
        reflection = self.reflect(trace, result)
        trace.steps.append(
            ReasoningStep(
                type=StepType.REFLECTION,
                input={"reflection": reflection.to_dict()},
                output={"critique": reflection.critique},
                confidence=reflection.confidence,
            )
        )
        self._save_trace(trace)

        # Iterative reflection if fixes suggested
        iteration = 0
        while reflection.fixes and iteration < max_iterations:
            iteration += 1
            # Apply fixes to context
            for fix in reflection.fixes:
                self.context.set(f"fix_{iteration}", fix, priority=10)

            # Re-reason with fixes
            trace = self.reason(problem, self.context.get_all())
            result = self.act(trace)
            reflection = self.reflect(trace, result)

            trace.steps.append(
                ReasoningStep(
                    type=StepType.REFLECTION,
                    input={"iteration": iteration, "reflection": reflection.to_dict()},
                    output={"critique": reflection.critique},
                    confidence=reflection.confidence,
                )
            )
            self._save_trace(trace)

        return trace, result, reflection

    def add_step(
        self,
        step_type: StepType,
        input_data: dict[str, Any],
        output_data: dict[str, Any],
        confidence: float = 1.0,
        duration_ms: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> ReasoningStep:
        """
        Add a reasoning step to current trace.

        Args:
            step_type: Type of step
            input_data: Step input
            output_data: Step output
            confidence: Confidence score
            duration_ms: Duration in milliseconds
            metadata: Additional metadata

        Returns:
            Created step
        """
        if not self._current_trace:
            raise RuntimeError("No active trace. Call reason() first or create trace manually.")

        step = ReasoningStep(
            type=step_type,
            input=input_data,
            output=output_data,
            confidence=confidence,
            duration_ms=duration_ms,
            metadata=metadata or {},
        )

        self._current_trace.add_step(step)

        if self.stream_steps:
            append_step_to_jsonl(self._current_trace.trace_id, step, self.trace_dir)

        return step

    @contextmanager
    def step_timer(self, step_type: StepType, input_data: dict[str, Any], metadata: dict[str, Any] | None = None):
        """
        Context manager for timed step execution.

        Usage:
            with engine.step_timer(StepType.ACTION, {"tool": "search"}) as step:
                output = do_action()
                step.output = output
        """
        start = time.perf_counter()
        step_holder = {"step": None}

        class StepContext:
            def __init__(self):
                self.output: dict[str, Any] = {}
                self.confidence = 1.0

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                duration_ms = int((time.perf_counter() - start) * 1000)
                step = self._current_trace.steps[-1] if self._current_trace and self._current_trace.steps else None
                if step:
                    step.output = self.output
                    step.confidence = self.confidence
                    step.duration_ms = duration_ms

        ctx = StepContext()
        try:
            yield ctx
        finally:
            duration_ms = int((time.perf_counter() - start) * 1000)
            step = ReasoningStep(
                type=step_type,
                input=input_data,
                output=ctx.output,
                confidence=ctx.confidence,
                duration_ms=duration_ms,
                metadata=metadata or {},
            )
            if self._current_trace:
                self._current_trace.add_step(step)
                if self.stream_steps:
                    append_step_to_jsonl(self._current_trace.trace_id, step, self.trace_dir)

    def _save_trace(self, trace: ReasoningTrace) -> tuple[Path, Path]:
        """Save trace to disk."""
        return save_trace(trace, self.trace_dir)

    def get_trace_query(self) -> TraceQuery:
        """Get query interface for traces."""
        return TraceQuery(self.trace_dir)

    def load_trace(self, trace_id: str) -> ReasoningTrace | None:
        """Load a trace by ID."""
        return TraceQuery(self.trace_dir).get_trace(trace_id)

    def reset_context(self) -> None:
        """Clear context."""
        self.context.clear()

    def set_context(self, key: str, value: Any, priority: int = 0) -> None:
        """Set context value."""
        self.context.set(key, value, priority)

    def get_context(self, key: str, default: Any = None) -> Any:
        """Get context value."""
        return self.context.get(key, default)


# Example concrete implementation for testing
class DummyReasoningEngine(ReasoningEngine):
    """Dummy engine for testing."""

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        trace = self._current_trace or create_trace(problem, context)
        self._current_trace = trace

        # Add a thought step
        self.add_step(
            StepType.THOUGHT,
            {"problem": problem},
            {"analysis": f"Analyzing: {problem}"},
            confidence=0.9,
        )

        # Add an action step
        self.add_step(
            StepType.ACTION,
            {"action": "search", "query": problem},
            {"results": ["result1", "result2"]},
            confidence=0.8,
        )

        trace.final_answer = "Dummy answer"
        trace.status = TraceStatus.COMPLETED
        return trace

    def act(self, trace: ReasoningTrace) -> ActionResult:
        return ActionResult(
            success=True,
            output={"answer": trace.final_answer},
            tool_calls=[{"tool": "dummy", "args": {}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        return Reflection(
            critique="Dummy reflection",
            fixes=[],
            confidence=0.9,
        )


# Register dummy engine
EngineRegistry.register("dummy", DummyReasoningEngine, default=True)


# Convenience function
def create_engine(
    engine_name: str | None = None,
    trace_dir: str | Path = "logs/reasoning",
    **kwargs: Any,
) -> ReasoningEngine:
    """
    Create a reasoning engine instance.

    Args:
        engine_name: Engine name (None for default)
        trace_dir: Trace log directory
        **kwargs: Additional engine arguments

    Returns:
        Engine instance
    """
    return EngineRegistry.create(engine_name, trace_dir=trace_dir, **kwargs)