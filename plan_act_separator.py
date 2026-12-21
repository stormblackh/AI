"""
Plan-Act Separator: Architect ↔ Executor Separation

Provides:
- Planner (Architect): Receives goal → produces structured plan
- Executor: Receives plan → executes steps sequentially
- ValidationGate: Pre-execution checks (scope, deps, permissions, resource estimates)
- Plan Schema: JSON Schema for plan format validation
"""

from __future__ import annotations

import abc
import json
import uuid
import subprocess
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import jsonschema
except ImportError:
    jsonschema = None


# ============================================================================
# Enums & Constants
# ============================================================================

class RiskLevel(str, Enum):
    """Risk level for plan steps."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class StepStatus(str, Enum):
    """Execution status of a plan step."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ValidationResult(str, Enum):
    """Result of validation gate."""
    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"


# ============================================================================
# Plan Schema (P2-T5)
# ============================================================================

PLAN_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["goal", "steps"],
    "properties": {
        "goal": {"type": "string", "minLength": 1, "maxLength": 5000},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "description", "tool", "args", "depends_on", "risk", "estimated_tokens"],
                "properties": {
                    "id": {"type": "string", "pattern": "^[a-zA-Z0-9_-]+$"},
                    "description": {"type": "string", "minLength": 1, "maxLength": 2000},
                    "tool": {"type": "string", "minLength": 1},
                    "args": {"type": "object"},
                    "depends_on": {
                        "type": "array",
                        "items": {"type": "string", "pattern": "^[a-zA-Z0-9_-]+$"}
                    },
                    "risk": {"type": "string", "enum": ["low", "medium", "high"]},
                    "estimated_tokens": {"type": "integer", "minimum": 0}
                }
            }
        },
        "risks": {
            "type": "array",
            "items": {"type": "string"}
        },
        "rollback_plan": {
            "type": "array",
            "items": {"type": "string"}
        },
        "metadata": {"type": "object"}
    },
    "additionalProperties": True
}


# ============================================================================
# Data Classes
# ============================================================================

@dataclass(slots=True)
class PlanStep:
    """A single step in an execution plan."""
    id: str
    description: str
    tool: str
    args: dict[str, Any]
    depends_on: list[str] = field(default_factory=list)
    risk: RiskLevel = RiskLevel.LOW
    estimated_tokens: int = 0
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "tool": self.tool,
            "args": self.args,
            "depends_on": self.depends_on,
            "risk": self.risk.value,
            "estimated_tokens": self.estimated_tokens,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanStep:
        data = data.copy()
        data["risk"] = RiskLevel(data.get("risk", "low"))
        data["status"] = StepStatus(data.get("status", "pending"))
        if data.get("started_at"):
            data["started_at"] = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            data["completed_at"] = datetime.fromisoformat(data["completed_at"])
        return cls(**data)


@dataclass(slots=True)
class Plan:
    """Structured execution plan."""
    goal: str
    steps: list[PlanStep]
    risks: list[str] = field(default_factory=list)
    rollback_plan: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    plan_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "risks": self.risks,
            "rollback_plan": self.rollback_plan,
            "metadata": self.metadata,
            "plan_id": self.plan_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Plan:
        data = data.copy()
        data["steps"] = [PlanStep.from_dict(s) for s in data.get("steps", [])]
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["updated_at"] = datetime.fromisoformat(data["updated_at"])
        return cls(**data)

    @classmethod
    def from_json(cls, json_str: str) -> Plan:
        return cls.from_dict(json.loads(json_str))

    def get_step(self, step_id: str) -> PlanStep | None:
        """Get step by ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def get_ready_steps(self, completed_ids: set[str]) -> list[PlanStep]:
        """Get steps whose dependencies are all completed."""
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            if all(dep in completed_ids for dep in step.depends_on):
                ready.append(step)
        return ready

    def total_estimated_tokens(self) -> int:
        """Sum of estimated tokens for all steps."""
        return sum(s.estimated_tokens for s in self.steps)

    def validate_schema(self) -> tuple[bool, list[str]]:
        """Validate plan against JSON schema."""
        if jsonschema is None:
            return True, ["jsonschema not installed, skipping validation"]
        try:
            jsonschema.validate(self.to_dict(), PLAN_SCHEMA)
            return True, []
        except jsonschema.ValidationError as e:
            return False, [f"Schema validation failed: {e.message}"]


# ============================================================================
# Validation Gate (P2-T6)
# ============================================================================

@dataclass(slots=True)
class ValidationCheck:
    """Result of a single validation check."""
    name: str
    result: ValidationResult
    message: str
    details: dict[str, Any] = field(default_factory=dict)


class ValidationGate:
    """
    Pre-execution validation gate.

    Checks:
    - Scope: Allowed paths, forbidden paths
    - Dependencies: Required tools available
    - Permissions: File read/write/execute permissions
    - Resource estimates: Token estimates within budget
    """

    def __init__(
        self,
        allowed_paths: list[str] | None = None,
        forbidden_paths: list[str] | None = None,
        allowed_tools: list[str] | None = None,
        max_tokens_per_step: int = 50000,
        max_total_tokens: int = 200000,
        require_approval_for: list[RiskLevel] | None = None,
    ) -> None:
        self.allowed_paths = [Path(p).resolve() for p in (allowed_paths or [])]
        self.forbidden_paths = [Path(p).resolve() for p in (forbidden_paths or [])]
        self.allowed_tools = set(allowed_tools or [])
        self.max_tokens_per_step = max_tokens_per_step
        self.max_total_tokens = max_total_tokens
        self.require_approval_for = require_approval_for or [RiskLevel.HIGH]

    def check_scope(self, plan: Plan) -> list[ValidationCheck]:
        """Check if plan accesses only allowed paths."""
        checks = []
        for step in plan.steps:
            # Check args for path-like values
            for key, value in step.args.items():
                if isinstance(value, str) and (value.startswith("/") or value.startswith("./") or value.startswith("../")):
                    path = Path(value).resolve()
                    # Check forbidden
                    for forbidden in self.forbidden_paths:
                        try:
                            path.relative_to(forbidden)
                            checks.append(ValidationCheck(
                                name=f"scope_forbidden_{step.id}",
                                result=ValidationResult.FAIL,
                                message=f"Step {step.id} accesses forbidden path: {forbidden}",
                                details={"step_id": step.id, "path": str(path), "forbidden": str(forbidden)}
                            ))
                        except ValueError:
                            pass
                    # Check allowed (if allowlist is set)
                    if self.allowed_paths:
                        allowed = False
                        for allowed_path in self.allowed_paths:
                            try:
                                path.relative_to(allowed_path)
                                allowed = True
                                break
                            except ValueError:
                                pass
                        if not allowed:
                            checks.append(ValidationCheck(
                                name=f"scope_not_allowed_{step.id}",
                                result=ValidationResult.FAIL,
                                message=f"Step {step.id} accesses path not in allowlist: {path}",
                                details={"step_id": step.id, "path": str(path)}
                            ))
        if not checks:
            checks.append(ValidationCheck(
                name="scope",
                result=ValidationResult.PASS,
                message="No path access detected in plan args"
            ))
        return checks

    def check_dependencies(self, plan: Plan, tool_checker: Callable[[str], bool] | None = None) -> list[ValidationCheck]:
        """Check if required tools are available."""
        checks = []
        for step in plan.steps:
            tool = step.tool
            available = True
            if tool_checker:
                available = tool_checker(tool)
            elif self.allowed_tools:
                available = tool in self.allowed_tools
            else:
                # Check if command exists in PATH
                available = shutil.which(tool) is not None

            if not available:
                checks.append(ValidationCheck(
                    name=f"dep_{step.id}",
                    result=ValidationResult.FAIL,
                    message=f"Required tool not available: {tool}",
                    details={"step_id": step.id, "tool": tool}
                ))
            else:
                checks.append(ValidationCheck(
                    name=f"dep_{step.id}",
                    result=ValidationResult.PASS,
                    message=f"Tool available: {tool}",
                    details={"step_id": step.id, "tool": tool}
                ))
        return checks

    def check_permissions(self, plan: Plan) -> list[ValidationCheck]:
        """Check file permissions for paths in plan."""
        checks = []
        for step in plan.steps:
            for key, value in step.args.items():
                if isinstance(value, str) and (value.startswith("/") or value.startswith("./") or value.startswith("../")):
                    path = Path(value)
                    if path.exists():
                        readable = path.is_file() and path.stat().st_mode & 0o444
                        writable = path.is_file() and path.stat().st_mode & 0o222
                        if not readable:
                            checks.append(ValidationCheck(
                                name=f"perm_read_{step.id}",
                                result=ValidationResult.WARNING,
                                message=f"Path not readable: {path}",
                                details={"step_id": step.id, "path": str(path), "permission": "read"}
                            ))
                        if not writable and "write" in step.tool.lower():
                            checks.append(ValidationCheck(
                                name=f"perm_write_{step.id}",
                                result=ValidationResult.FAIL,
                                message=f"Path not writable but write operation requested: {path}",
                                details={"step_id": step.id, "path": str(path), "permission": "write"}
                            ))
        if not checks:
            checks.append(ValidationCheck(
                name="permissions",
                result=ValidationResult.PASS,
                message="No file permission issues detected"
            ))
        return checks

    def check_resource_estimates(self, plan: Plan) -> list[ValidationCheck]:
        """Check token estimates against budgets."""
        checks = []
        # Per-step check
        for step in plan.steps:
            if step.estimated_tokens > self.max_tokens_per_step:
                checks.append(ValidationCheck(
                    name=f"tokens_step_{step.id}",
                    result=ValidationResult.FAIL,
                    message=f"Step {step.id} exceeds per-step token budget: {step.estimated_tokens} > {self.max_tokens_per_step}",
                    details={"step_id": step.id, "estimated": step.estimated_tokens, "limit": self.max_tokens_per_step}
                ))
            else:
                checks.append(ValidationCheck(
                    name=f"tokens_step_{step.id}",
                    result=ValidationResult.PASS,
                    message=f"Step {step.id} within token budget",
                    details={"step_id": step.id, "estimated": step.estimated_tokens, "limit": self.max_tokens_per_step}
                ))

        # Total check
        total = plan.total_estimated_tokens()
        if total > self.max_total_tokens:
            checks.append(ValidationCheck(
                name="tokens_total",
                result=ValidationResult.FAIL,
                message=f"Plan exceeds total token budget: {total} > {self.max_total_tokens}",
                details={"total": total, "limit": self.max_total_tokens}
            ))
        else:
            checks.append(ValidationCheck(
                name="tokens_total",
                result=ValidationResult.PASS,
                message=f"Plan within total token budget: {total} / {self.max_total_tokens}",
                details={"total": total, "limit": self.max_total_tokens}
            ))
        return checks

    def check_risk_approval(self, plan: Plan) -> list[ValidationCheck]:
        """Check if high-risk steps require approval."""
        checks = []
        for step in plan.steps:
            if step.risk in self.require_approval_for:
                checks.append(ValidationCheck(
                    name=f"risk_approval_{step.id}",
                    result=ValidationResult.WARNING,
                    message=f"Step {step.id} has {step.risk.value} risk - requires approval",
                    details={"step_id": step.id, "risk": step.risk.value}
                ))
        return checks

    def validate(self, plan: Plan, tool_checker: Callable[[str], bool] | None = None) -> tuple[bool, list[ValidationCheck]]:
        """Run all validation checks."""
        all_checks = []
        all_checks.extend(self.check_scope(plan))
        all_checks.extend(self.check_dependencies(plan, tool_checker))
        all_checks.extend(self.check_permissions(plan))
        all_checks.extend(self.check_resource_estimates(plan))
        all_checks.extend(self.check_risk_approval(plan))

        # Check for any FAIL results
        has_fail = any(c.result == ValidationResult.FAIL for c in all_checks)
        return not has_fail, all_checks


# ============================================================================
# Planner (Architect)
# ============================================================================

class Planner(abc.ABC):
    """
    Abstract planner (Architect) that produces structured plans from goals.

    Subclasses implement the planning strategy (LLM-based, rule-based, etc.)
    """

    @abc.abstractmethod
    def plan(self, goal: str, context: dict[str, Any] | None = None) -> Plan:
        """
        Generate a plan for the given goal.

        Args:
            goal: High-level goal description
            context: Additional context (files, constraints, etc.)

        Returns:
            Structured Plan
        """
        pass


class LLMPlanner(Planner):
    """
    LLM-based planner that generates plans using a language model.

    Uses a structured prompt to generate JSON plans conforming to the schema.
    """

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        system_prompt: str | None = None,
        temperature: float = 0.3,
    ) -> None:
        self.llm_callable = llm_callable
        self.temperature = temperature
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        return """You are an expert software architect. Given a goal, produce a detailed execution plan as JSON.

The plan must conform to this schema:
{
  "goal": "string",
  "steps": [
    {
      "id": "unique_step_id",
      "description": "What this step does",
      "tool": "tool_name",
      "args": {"arg1": "value1"},
      "depends_on": ["step_id1", "step_id2"],
      "risk": "low|medium|high",
      "estimated_tokens": 1000
    }
  ],
  "risks": ["risk1", "risk2"],
  "rollback_plan": ["rollback_step1", "rollback_step2"]
}

Guidelines:
- Break complex goals into small, atomic steps
- Each step should use a single tool
- Set realistic token estimates
- Mark risky operations (file deletion, network calls, etc.) as high risk
- Include rollback steps for irreversible operations
- Steps must have unique IDs (alphanumeric + underscore + hyphen)
- Dependencies must reference valid step IDs
"""

    def plan(self, goal: str, context: dict[str, Any] | None = None) -> Plan:
        prompt = f"""Goal: {goal}

Context: {json.dumps(context or {}, indent=2)}

Generate the execution plan as JSON:"""

        response = self.llm_callable(prompt)

        # Extract JSON from response
        json_str = self._extract_json(response)
        plan_data = json.loads(json_str)

        # Convert to Plan object
        steps = [PlanStep.from_dict(s) for s in plan_data.get("steps", [])]
        plan = Plan(
            goal=plan_data["goal"],
            steps=steps,
            risks=plan_data.get("risks", []),
            rollback_plan=plan_data.get("rollback_plan", []),
            metadata=plan_data.get("metadata", {}),
        )

        # Validate
        valid, errors = plan.validate_schema()
        if not valid:
            raise ValueError(f"Generated plan invalid: {errors}")

        return plan

    def _extract_json(self, text: str) -> str:
        """Extract JSON from LLM response."""
        text = text.strip()
        # Try to find JSON block
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        # Try to find first { and last }
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start:end+1]
        return text


# ============================================================================
# Executor
# ============================================================================

class ToolExecutor(abc.ABC):
    """Abstract tool executor."""

    @abc.abstractmethod
    def execute(self, tool: str, args: dict[str, Any]) -> Any:
        """Execute a tool with given arguments."""
        pass

    @abc.abstractmethod
    def is_available(self, tool: str) -> bool:
        """Check if a tool is available."""
        pass


class DefaultToolExecutor(ToolExecutor):
    """Default tool executor using subprocess for shell commands and Python for built-ins."""

    def __init__(self, custom_tools: dict[str, Callable] | None = None) -> None:
        self.custom_tools = custom_tools or {}

    def execute(self, tool: str, args: dict[str, Any]) -> Any:
        # Check custom tools first
        if tool in self.custom_tools:
            return self.custom_tools[tool](**args)

        # Built-in tool mappings
        if tool == "read_file":
            path = Path(args["path"])
            return path.read_text(encoding=args.get("encoding", "utf-8"))
        elif tool == "write_file":
            path = Path(args["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args["content"], encoding=args.get("encoding", "utf-8"))
            return {"success": True, "path": str(path)}
        elif tool == "edit_file":
            path = Path(args["path"])
            content = path.read_text(encoding="utf-8")
            old = args["old_str"]
            new = args["new_str"]
            if old not in content:
                raise ValueError(f"old_str not found in {path}")
            content = content.replace(old, new, 1 if not args.get("replace_all", False) else -1)
            path.write_text(content, encoding="utf-8")
            return {"success": True, "path": str(path)}
        elif tool == "run_shell":
            cmd = args["command"]
            cwd = args.get("cwd")
            timeout = args.get("timeout", 60)
            result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        elif tool == "list_files":
            path = Path(args.get("path", "."))
            pattern = args.get("pattern", "**/*")
            return [str(p) for p in path.glob(pattern)]
        elif tool == "glob":
            path = Path(args.get("path", "."))
            pattern = args["pattern"]
            return [str(p) for p in path.glob(pattern)]

        # Default: try as shell command
        return self.execute("run_shell", {"command": tool, **args})

    def is_available(self, tool: str) -> bool:
        if tool in self.custom_tools:
            return True
        if tool in {"read_file", "write_file", "edit_file", "run_shell", "list_files", "glob"}:
            return True
        return shutil.which(tool) is not None


@dataclass(slots=True)
class ExecutionResult:
    """Result of plan execution."""
    plan_id: str
    success: bool
    completed_steps: list[str]
    failed_step: str | None
    error: str | None
    step_results: dict[str, Any]
    started_at: datetime
    completed_at: datetime | None
    total_tokens_used: int = 0


class Executor:
    """
    Executes a plan step by step.

    Features:
    - Sequential execution respecting dependencies
    - Progress tracking
    - Error handling with rollback support
    - Token usage tracking
    """

    def __init__(
        self,
        tool_executor: ToolExecutor | None = None,
        validation_gate: ValidationGate | None = None,
        on_step_start: Callable[[PlanStep], None] | None = None,
        on_step_complete: Callable[[PlanStep, Any], None] | None = None,
        on_step_error: Callable[[PlanStep, Exception], None] | None = None,
        max_retries: int = 0,
        retry_delay: float = 1.0,
    ) -> None:
        self.tool_executor = tool_executor or DefaultToolExecutor()
        self.validation_gate = validation_gate
        self.on_step_start = on_step_start
        self.on_step_complete = on_step_complete
        self.on_step_error = on_step_error
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def execute(self, plan: Plan) -> ExecutionResult:
        """Execute a plan."""
        started_at = datetime.utcnow()
        completed_ids: set[str] = set()
        step_results: dict[str, Any] = {}
        total_tokens = 0

        # Validate before execution
        if self.validation_gate:
            valid, checks = self.validation_gate.validate(plan, self.tool_executor.is_available)
            if not valid:
                fail_msgs = [c.message for c in checks if c.result == ValidationResult.FAIL]
                return ExecutionResult(
                    plan_id=plan.plan_id,
                    success=False,
                    completed_steps=[],
                    failed_step=None,
                    error=f"Validation failed: {'; '.join(fail_msgs)}",
                    step_results={},
                    started_at=started_at,
                    completed_at=datetime.utcnow(),
                )

        # Execute steps in dependency order
        while True:
            ready = plan.get_ready_steps(completed_ids)
            if not ready:
                # Check if all done or stuck
                pending = [s for s in plan.steps if s.status == StepStatus.PENDING]
                if not pending:
                    break  # All done
                # Stuck - circular dependency or missing deps
                stuck_ids = [s.id for s in pending]
                return ExecutionResult(
                    plan_id=plan.plan_id,
                    success=False,
                    completed_steps=list(completed_ids),
                    failed_step=stuck_ids[0] if stuck_ids else None,
                    error=f"Stuck: cannot resolve dependencies for {stuck_ids}",
                    step_results=step_results,
                    started_at=started_at,
                    completed_at=datetime.utcnow(),
                    total_tokens_used=total_tokens,
                )

            # Execute ready steps (for now, sequentially)
            for step in ready:
                result = self._execute_step(step, plan)
                step_results[step.id] = result
                total_tokens += step.estimated_tokens

                if step.status == StepStatus.COMPLETED:
                    completed_ids.add(step.id)
                elif step.status == StepStatus.FAILED:
                    # Execute rollback if defined
                    self._execute_rollback(plan, completed_ids)
                    return ExecutionResult(
                        plan_id=plan.plan_id,
                        success=False,
                        completed_steps=list(completed_ids),
                        failed_step=step.id,
                        error=step.error,
                        step_results=step_results,
                        started_at=started_at,
                        completed_at=datetime.utcnow(),
                        total_tokens_used=total_tokens,
                    )

        return ExecutionResult(
            plan_id=plan.plan_id,
            success=True,
            completed_steps=list(completed_ids),
            failed_step=None,
            error=None,
            step_results=step_results,
            started_at=started_at,
            completed_at=datetime.utcnow(),
            total_tokens_used=total_tokens,
        )

    def _execute_step(self, step: PlanStep, plan: Plan) -> Any:
        """Execute a single step with retries."""
        step.status = StepStatus.RUNNING
        step.started_at = datetime.utcnow()

        if self.on_step_start:
            self.on_step_start(step)

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                result = self.tool_executor.execute(step.tool, step.args)
                step.result = result
                step.status = StepStatus.COMPLETED
                step.completed_at = datetime.utcnow()

                if self.on_step_complete:
                    self.on_step_complete(step, result)
                return result
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    import time
                    time.sleep(self.retry_delay)
                    continue

        # All retries failed
        step.status = StepStatus.FAILED
        step.error = str(last_error)
        step.completed_at = datetime.utcnow()

        if self.on_step_error:
            self.on_step_error(step, last_error)

        raise last_error

    def _execute_rollback(self, plan: Plan, completed_ids: set[str]) -> None:
        """Execute rollback steps in reverse order."""
        # For now, just log rollback plan
        for rollback_step in reversed(plan.rollback_plan):
            print(f"[ROLLBACK] Would execute: {rollback_step}")


# ============================================================================
# PlanActSeparator - Main Entry Point
# ============================================================================

class PlanActSeparator:
    """
    Main class combining Planner and Executor with ValidationGate.

    Usage:
        separator = PlanActSeparator(
            planner=my_planner,
            executor=my_executor,
            validation_gate=my_gate
        )
        result = separator.run(goal="Build a REST API", context={...})
    """

    def __init__(
        self,
        planner: Planner,
        executor: Executor | None = None,
        validation_gate: ValidationGate | None = None,
    ) -> None:
        self.planner = planner
        self.executor = executor or Executor(validation_gate=validation_gate)
        self.validation_gate = validation_gate

    def run(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
        auto_execute: bool = True,
    ) -> tuple[Plan, ExecutionResult | None]:
        """
        Run full plan-act cycle.

        Args:
            goal: High-level goal
            context: Additional context
            auto_execute: If False, only generate plan without executing

        Returns:
            Tuple of (Plan, ExecutionResult or None)
        """
        # Plan phase
        plan = self.planner.plan(goal, context)

        # Validate
        if self.validation_gate:
            valid, checks = self.validation_gate.validate(plan, self.executor.tool_executor.is_available)
            if not valid:
                fail_msgs = [c.message for c in checks if c.result == ValidationResult.FAIL]
                raise ValueError(f"Plan validation failed: {'; '.join(fail_msgs)}")

        # Execute phase
        if auto_execute:
            result = self.executor.execute(plan)
            return plan, result

        return plan, None

    def plan_only(self, goal: str, context: dict[str, Any] | None = None) -> Plan:
        """Generate plan without executing."""
        return self.planner.plan(goal, context)

    def execute_plan(self, plan: Plan) -> ExecutionResult:
        """Execute an existing plan."""
        return self.executor.execute(plan)


# ============================================================================
# Convenience Functions
# ============================================================================

def create_default_separator(
    llm_callable: Callable[[str], str],
    allowed_paths: list[str] | None = None,
    forbidden_paths: list[str] | None = None,
    max_tokens_per_step: int = 50000,
    max_total_tokens: int = 200000,
) -> PlanActSeparator:
    """Create a PlanActSeparator with default components."""
    planner = LLMPlanner(llm_callable)
    validation_gate = ValidationGate(
        allowed_paths=allowed_paths,
        forbidden_paths=forbidden_paths,
        max_tokens_per_step=max_tokens_per_step,
        max_total_tokens=max_total_tokens,
    )
    executor = Executor(validation_gate=validation_gate)
    return PlanActSeparator(planner=planner, executor=executor, validation_gate=validation_gate)


def validate_plan_json(json_str: str) -> tuple[bool, list[str]]:
    """Validate a plan JSON string against the schema."""
    if jsonschema is None:
        return True, ["jsonschema not installed"]
    try:
        data = json.loads(json_str)
        jsonschema.validate(data, PLAN_SCHEMA)
        return True, []
    except json.JSONDecodeError as e:
        return False, [f"Invalid JSON: {e}"]
    except jsonschema.ValidationError as e:
        return False, [f"Schema validation failed: {e.message}"]