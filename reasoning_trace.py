"""
Reasoning Trace Data Models

Structured trace format for reasoning engine with serialization and query capabilities.
"""

from __future__ import annotations

import json
import uuid
from abc import ABC
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class StepType(str, Enum):
    """Types of reasoning steps."""

    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    REFLECTION = "reflection"


class TraceStatus(str, Enum):
    """Status of a reasoning trace."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class ReasoningStep:
    """
    A single step in the reasoning trace.

    Attributes:
        step_id: Unique identifier for this step
        type: Type of reasoning step (thought/action/observation/reflection)
        input: Input data for this step
        output: Output/result of this step
        confidence: Confidence score 0.0-1.0
        duration_ms: Execution duration in milliseconds
        metadata: Additional metadata (model, tokens, etc.)
    """

    step_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    type: StepType = StepType.THOUGHT
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    duration_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.duration_ms < 0:
            raise ValueError(f"duration_ms must be non-negative, got {self.duration_ms}")

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "step_id": self.step_id,
            "type": self.type.value,
            "input": self.input,
            "output": self.output,
            "confidence": self.confidence,
            "duration_ms": self.duration_ms,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReasoningStep:
        """Create from dictionary."""
        data = data.copy()
        data["type"] = StepType(data["type"])
        return cls(**data)


@dataclass(slots=True)
class ActionResult:
    """
    Result of an action execution.

    Attributes:
        success: Whether the action succeeded
        output: Action output data
        error: Error message if failed
        tool_calls: List of tool calls made
    """

    success: bool
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "tool_calls": self.tool_calls,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionResult:
        return cls(**data)


@dataclass(slots=True)
class Reflection:
    """
    Reflection on reasoning trace.

    Attributes:
        critique: Self-critique of the reasoning
        fixes: Suggested fixes/improvements
        confidence: Confidence in the reflection
    """

    critique: str
    fixes: list[str] = field(default_factory=list)
    confidence: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "critique": self.critique,
            "fixes": self.fixes,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Reflection:
        return cls(**data)


class ReasoningTrace(BaseModel):
    """
    Complete reasoning trace with all steps.

    Attributes:
        trace_id: Unique trace identifier
        problem: Original problem statement
        steps: List of reasoning steps
        final_answer: Final answer/result
        total_tokens: Total tokens used
        status: Current trace status
        created_at: Creation timestamp
        updated_at: Last update timestamp
        metadata: Additional trace metadata
    """

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    problem: str
    steps: list[ReasoningStep] = Field(default_factory=list)
    final_answer: str | None = None
    total_tokens: int = 0
    status: TraceStatus = TraceStatus.IN_PROGRESS
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("total_tokens")
    @classmethod
    def validate_tokens(cls, v: int) -> int:
        if v < 0:
            raise ValueError("total_tokens must be non-negative")
        return v

    def add_step(self, step: ReasoningStep) -> None:
        """Add a reasoning step and update timestamp."""
        self.steps.append(step)
        self.updated_at = datetime.utcnow()

    def get_steps_by_type(self, step_type: StepType) -> list[ReasoningStep]:
        """Filter steps by type."""
        return [s for s in self.steps if s.type == step_type]

    def get_steps_above_confidence(self, threshold: float) -> list[ReasoningStep]:
        """Filter steps by confidence threshold."""
        return [s for s in self.steps if s.confidence >= threshold]

    def to_jsonl(self) -> str:
        """Serialize to JSONL format (one line per step + header)."""
        lines = []
        # Header line with trace metadata
        header = {
            "trace_id": self.trace_id,
            "problem": self.problem,
            "final_answer": self.final_answer,
            "total_tokens": self.total_tokens,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "metadata": self.metadata,
            "_type": "trace_header",
        }
        lines.append(json.dumps(header, ensure_ascii=False))
        # Step lines
        for step in self.steps:
            step_data = step.to_dict()
            step_data["_type"] = "step"
            step_data["trace_id"] = self.trace_id
            lines.append(json.dumps(step_data, ensure_ascii=False))
        return "\n".join(lines)

    def to_json(self) -> str:
        """Serialize complete trace to JSON."""
        return self.model_dump_json(indent=2)

    @classmethod
    def from_jsonl(cls, jsonl: str) -> ReasoningTrace:
        """Deserialize from JSONL format."""
        lines = jsonl.strip().split("\n")
        if not lines:
            raise ValueError("Empty JSONL")

        header = json.loads(lines[0])
        if header.get("_type") != "trace_header":
            raise ValueError("Invalid JSONL: missing trace header")

        trace = cls(
            trace_id=header["trace_id"],
            problem=header["problem"],
            final_answer=header.get("final_answer"),
            total_tokens=header.get("total_tokens", 0),
            status=TraceStatus(header.get("status", "in_progress")),
            created_at=datetime.fromisoformat(header["created_at"]),
            updated_at=datetime.fromisoformat(header["updated_at"]),
            metadata=header.get("metadata", {}),
        )

        for line in lines[1:]:
            step_data = json.loads(line)
            if step_data.get("_type") == "step":
                # Remove metadata fields before creating step
                step_data = {k: v for k, v in step_data.items() if k not in ("_type", "trace_id")}
                step = ReasoningStep.from_dict(step_data)
                trace.steps.append(step)

        return trace

    @classmethod
    def from_json(cls, json_str: str) -> ReasoningTrace:
        """Deserialize from JSON."""
        data = json.loads(json_str)
        # Convert steps
        steps = [ReasoningStep.from_dict(s) for s in data.get("steps", [])]
        data["steps"] = steps
        data["status"] = TraceStatus(data.get("status", "in_progress"))
        if "created_at" in data and isinstance(data["created_at"], str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        if "updated_at" in data and isinstance(data["updated_at"], str):
            data["updated_at"] = datetime.fromisoformat(data["updated_at"])
        return cls(**data)


class TraceQuery:
    """
    Query API for filtering and searching traces.

    Usage:
        query = TraceQuery(trace_dir)
        traces = query.filter(step_type=StepType.ACTION, min_confidence=0.8)
    """

    def __init__(self, trace_dir: str | Path = "logs/reasoning") -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def _load_trace(self, trace_id: str) -> ReasoningTrace | None:
        """Load a single trace by ID."""
        # Try JSON first (complete trace)
        json_path = self.trace_dir / f"{trace_id}.json"
        if json_path.exists():
            return ReasoningTrace.from_json(json_path.read_text())

        # Try JSONL
        jsonl_path = self.trace_dir / f"{trace_id}.jsonl"
        if jsonl_path.exists():
            return ReasoningTrace.from_jsonl(jsonl_path.read_text())

        return None

    def get_trace(self, trace_id: str) -> ReasoningTrace | None:
        """Get a trace by ID."""
        return self._load_trace(trace_id)

    def list_traces(self, limit: int = 100, offset: int = 0) -> list[ReasoningTrace]:
        """List all traces with pagination."""
        traces = []
        json_files = sorted(self.trace_dir.glob("*.json"), reverse=True)
        for json_file in json_files[offset : offset + limit]:
            try:
                trace = ReasoningTrace.from_json(json_file.read_text())
                traces.append(trace)
            except Exception:
                continue
        return traces

    def filter(
        self,
        trace_id: str | None = None,
        step_type: StepType | None = None,
        min_confidence: float | None = None,
        status: TraceStatus | None = None,
        limit: int = 100,
    ) -> list[ReasoningTrace]:
        """
        Filter traces by criteria.

        Args:
            trace_id: Specific trace ID (exact match)
            step_type: Filter traces containing this step type
            min_confidence: Minimum confidence threshold for steps
            status: Filter by trace status
            limit: Maximum results

        Returns:
            List of matching traces
        """
        results = []

        if trace_id:
            trace = self._load_trace(trace_id)
            if trace:
                results.append(trace)
            return results

        json_files = sorted(self.trace_dir.glob("*.json"), reverse=True)
        for json_file in json_files:
            if len(results) >= limit:
                break
            try:
                trace = ReasoningTrace.from_json(json_file.read_text())
            except Exception:
                continue

            if status and trace.status != status:
                continue

            if step_type:
                if not any(s.type == step_type for s in trace.steps):
                    continue

            if min_confidence is not None:
                if not any(s.confidence >= min_confidence for s in trace.steps):
                    continue

            results.append(trace)

        return results

    def get_steps(
        self,
        trace_id: str,
        step_type: StepType | None = None,
        min_confidence: float | None = None,
    ) -> list[ReasoningStep]:
        """Get steps from a specific trace with filtering."""
        trace = self._load_trace(trace_id)
        if not trace:
            return []

        steps = trace.steps
        if step_type:
            steps = [s for s in steps if s.type == step_type]
        if min_confidence is not None:
            steps = [s for s in steps if s.confidence >= min_confidence]
        return steps


# Convenience functions for common operations
def create_trace(problem: str, metadata: dict[str, Any] | None = None) -> ReasoningTrace:
    """Create a new reasoning trace."""
    return ReasoningTrace(problem=problem, metadata=metadata or {})


def save_trace(trace: ReasoningTrace, trace_dir: str | Path = "logs/reasoning") -> tuple[Path, Path]:
    """
    Save trace to both JSON and JSONL formats.

    Returns:
        Tuple of (json_path, jsonl_path)
    """
    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)

    json_path = trace_dir / f"{trace.trace_id}.json"
    jsonl_path = trace_dir / f"{trace.trace_id}.jsonl"

    json_path.write_text(trace.to_json())
    jsonl_path.write_text(trace.to_jsonl())

    return json_path, jsonl_path


def append_step_to_jsonl(
    trace_id: str,
    step: ReasoningStep,
    trace_dir: str | Path = "logs/reasoning",
) -> Path:
    """Append a step to existing JSONL file (for streaming)."""
    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = trace_dir / f"{trace_id}.jsonl"
    step_data = step.to_dict()
    step_data["_type"] = "step"
    step_data["trace_id"] = trace_id

    with jsonl_path.open("a") as f:
        f.write(json.dumps(step_data, ensure_ascii=False) + "\n")

    return jsonl_path