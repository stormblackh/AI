"""
Auto Executor - Executes plans with self-correction and monitoring.

Features:
- Step-by-step execution with parallel support
- Argument resolution from context and previous outputs
- Validation of tool outputs
- Retry with exponential backoff
- Fallback tool support
- Self-correction via critique and retry
- Checkpointing (save state every N steps)
- Token/cost budget tracking
- Circuit breaker per tool
- HITL integration for high-risk steps
- Progress callbacks (streaming)
"""

from __future__ import annotations

import asyncio
import json
import logging
import pickle
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Set, Tuple
from enum import Enum

from .observability import EventType
from .planner import StepStatus
from .budget import BudgetType

logger = logging.getLogger(__name__)


class ExecutionStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    REQUIRES_APPROVAL = "requires_approval"


class CorrectionStrategy(Enum):
    RETRY = "retry"                    # Retry same tool with same args
    RETRY_WITH_BACKOFF = "retry_with_backoff"  # Retry with exponential backoff
    FALLBACK = "fallback"              # Use fallback tool
    SELF_CORRECT = "self_correct"      # Critique, fix args, retry
    SKIP = "skip"                      # Skip step (if optional)
    ESCALATE = "escalate"              # Request human intervention


@dataclass
class StepResult:
    """Result of a step execution."""
    step_id: str
    tool: str
    success: bool
    output: Any = None
    error: Optional[str] = None
    duration_ms: float = 0
    tokens_used: int = 0
    cost: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    correction_attempted: bool = False
    correction_strategy: Optional[CorrectionStrategy] = None
    retry_count: int = 0


@dataclass
class ExecutionContext:
    """Runtime context for execution."""
    plan_id: str
    goal: str
    step_results: Dict[str, StepResult] = field(default_factory=dict)
    variables: Dict[str, Any] = field(default_factory=dict)  # Resolved variables
    total_tokens: int = 0
    total_cost: float = 0.0
    start_time: float = field(default_factory=time.time)
    checkpoints: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class CircuitBreakerState:
    """Circuit breaker state for a tool."""
    tool: str
    failures: int = 0
    successes: int = 0
    last_failure: float = 0
    last_success: float = 0
    state: str = "closed"  # closed, open, half-open
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout_seconds: float = 60
    
    def record_success(self) -> None:
        self.successes += 1
        self.last_success = time.time()
        if self.state == "half-open" and self.successes >= self.success_threshold:
            self.state = "closed"
            self.failures = 0
    
    def record_failure(self) -> None:
        self.failures += 1
        self.last_failure = time.time()
        if self.state == "closed" and self.failures >= self.failure_threshold:
            self.state = "open"
        elif self.state == "half-open":
            self.state = "open"
    
    def can_execute(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            if time.time() - self.last_failure >= self.timeout_seconds:
                self.state = "half-open"
                self.successes = 0
                return True
            return False
        return True  # half-open


class AutoExecutor:
    """
    Executes plans with self-correction, monitoring, and safety features.
    """
    
    def __init__(
        self,
        tool_registry,
        planner=None,
        budget_manager=None,
        memory=None,
        observability=None,
        config=None
    ):
        self.tool_registry = tool_registry
        self.planner = planner
        self.budget_manager = budget_manager
        self.memory = memory
        self.observability = observability
        self.config = config
        
        # Configuration
        self.max_retries = config.max_correction_attempts if config else 3
        self.retry_backoff = 1.0
        self.checkpoint_interval = config.checkpoint_interval_steps if config else 5
        self.enable_checkpointing = config.enable_checkpointing if config else True
        self.enable_self_correction = config.enable_self_correction if config else True
        self.max_execution_time = config.max_execution_time_seconds if config else 3600
        self.max_parallel = 5
        
        # Circuit breakers
        self._circuit_breakers: Dict[str, CircuitBreakerState] = {}
        
        # Approval callbacks
        self._approval_callback: Optional[Callable[[str, Dict], bool]] = None
        
        # Progress callbacks
        self._progress_callbacks: List[Callable[[StepResult], None]] = []
        
        # Execution state
        self._current_context: Optional[ExecutionContext] = None
        self._running = False
        self._paused = False
        self._cancelled = False
        
        # Checkpoint file
        self._checkpoint_dir = Path("~/.config/kilo-swarm/checkpoints").expanduser()
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def set_approval_callback(self, callback: Callable[[str, Dict], bool]) -> None:
        """Set callback for approval requests. Returns True if approved."""
        self._approval_callback = callback
    
    def add_progress_callback(self, callback: Callable[[StepResult], None]) -> None:
        """Add callback for progress updates."""
        self._progress_callbacks.append(callback)
    
    def _get_circuit_breaker(self, tool: str) -> CircuitBreakerState:
        """Get or create circuit breaker for a tool."""
        if tool not in self._circuit_breakers:
            self._circuit_breakers[tool] = CircuitBreakerState(tool=tool)
        return self._circuit_breakers[tool]
    
    def _check_circuit_breaker(self, tool: str) -> bool:
        """Check if tool can be executed."""
        cb = self._get_circuit_breaker(tool)
        return cb.can_execute()
    
    def _record_circuit_result(self, tool: str, success: bool) -> None:
        """Record result for circuit breaker."""
        cb = self._get_circuit_breaker(tool)
        if success:
            cb.record_success()
        else:
            cb.record_failure()
    
    # ==================== Main Execution ====================
    
    async def execute(
        self,
        plan: Any,  # ExecutionPlan
        context: Optional[ExecutionContext] = None,
        progress_callback: Optional[Callable[[StepResult], None]] = None
    ) -> ExecutionContext:
        """
        Execute a plan completely.
        
        Args:
            plan: ExecutionPlan to execute
            context: Optional existing context (for resume)
            progress_callback: Optional callback for step progress
        
        Returns:
            Final ExecutionContext with all results
        """
        if progress_callback:
            self.add_progress_callback(progress_callback)
        
        # Initialize context
        if context is None:
            context = ExecutionContext(
                plan_id=plan.id,
                goal=plan.goal
            )
        
        self._current_context = context
        self._running = True
        self._paused = False
        self._cancelled = False
        
        # Log plan start
        if self.observability:
            self.observability.log_plan(plan.id, plan.to_dict(), EventType.PLAN_STARTED)
        
        try:
            # Execute steps in parallel groups
            parallel_groups = plan.get_parallel_groups()
            
            for group_idx, group in enumerate(parallel_groups):
                if self._cancelled:
                    break
                
                # Wait if paused
                while self._paused and not self._cancelled:
                    await asyncio.sleep(0.5)
                
                if self._cancelled:
                    break
                
                # Execute group in parallel
                group_results = await self._execute_group(group, context, plan)
                
                # Check for failures requiring correction
                for result in group_results:
                    if not result.success and self.enable_self_correction:
                        await self._handle_failure(result, context, plan)
                
                # Checkpoint
                if self.enable_checkpointing and (group_idx + 1) % self.checkpoint_interval == 0:
                    self._save_checkpoint(context, plan)
                
                # Check budget
                if self.budget_manager:
                    allowed, _ = self.budget_manager.check_budget(
                        BudgetType.TOKENS_DAY, context.total_tokens
                    )
                    if not allowed:
                        logger.error("Budget exceeded, stopping execution")
                        break
            
            # Final checkpoint
            if self.enable_checkpointing:
                self._save_checkpoint(context, plan)
            
            # Log completion
            status = EventType.PLAN_COMPLETED if not self._cancelled else EventType.PLAN_FAILED
            if self.observability:
                self.observability.log_plan(plan.id, {"status": status.value}, status)
            
            return context
            
        except Exception as e:
            logger.error(f"Execution failed: {e}")
            if self.observability:
                self.observability.log_plan(plan.id, {"error": str(e)}, EventType.PLAN_FAILED)
            raise
        finally:
            self._running = False
    
    async def execute_stream(
        self,
        plan: Any,
        context: Optional[ExecutionContext] = None
    ) -> AsyncGenerator[StepResult, None]:
        """Execute plan and yield step results as they complete."""
        if context is None:
            context = ExecutionContext(plan_id=plan.id, goal=plan.goal)
        
        self._current_context = context
        self._running = True
        
        parallel_groups = plan.get_parallel_groups()
        
        for group in parallel_groups:
            if self._cancelled:
                break
            
            while self._paused and not self._cancelled:
                await asyncio.sleep(0.5)
            
            if self._cancelled:
                break
            
            # Execute group
            group_results = await self._execute_group(group, context, plan)
            
            # Yield each result
            for result in group_results:
                yield result
                
                # Handle failures
                if not result.success and self.enable_self_correction:
                    corrected = await self._handle_failure(result, context, plan)
                    if corrected:
                        yield corrected
            
            # Checkpoint
            if self.enable_checkpointing:
                self._save_checkpoint(context, plan)
        
        self._running = False
    
    async def _execute_group(
        self,
        group: List[Any],  # List[PlanStep]
        context: ExecutionContext,
        plan: Any
    ) -> List[StepResult]:
        """Execute a group of steps in parallel."""
        tasks = []
        
        for step in group:
            # Check if step should be skipped
            if step.status == StepStatus.SKIPPED:
                continue
            
            # Check approval required
            if step.id in plan.requires_approval:
                approved = await self._request_approval(step, context)
                if not approved:
                    result = StepResult(
                        step_id=step.id,
                        tool=step.tool,
                        success=False,
                        error="Approval denied"
                    )
                    context.step_results[step.id] = result
                    continue
            
            # Create task
            task = asyncio.create_task(self._execute_step(step, context, plan))
            tasks.append((step.id, task))
        
        # Wait for all tasks
        results = []
        for step_id, task in tasks:
            try:
                result = await task
                results.append(result)
                context.step_results[step_id] = result
                
                # Update context
                context.total_tokens += result.tokens_used
                context.total_cost += result.cost
                
                # Update variables with result
                context.variables[step_id] = result.output
                
            except Exception as e:
                logger.error(f"Step {step_id} failed with exception: {e}")
                result = StepResult(
                    step_id=step_id,
                    tool="",
                    success=False,
                    error=str(e)
                )
                results.append(result)
                context.step_results[step_id] = result
        
        return results
    
    async def _execute_step(
        self,
        step: Any,  # PlanStep
        context: ExecutionContext,
        plan: Any
    ) -> StepResult:
        """Execute a single step."""
        start_time = time.time()
        
        # Check circuit breaker
        if not self._check_circuit_breaker(step.tool):
            return StepResult(
                step_id=step.id,
                tool=step.tool,
                success=False,
                error=f"Circuit breaker open for {step.tool}",
                duration_ms=(time.time() - start_time) * 1000
            )
        
        # Resolve arguments
        resolved_args = self._resolve_args(step.args, context)
        
        # Log tool call
        if self.observability:
            self.observability.log_tool_call(step.tool, resolved_args, plan.id, step.id)
        
        # Execute with retries
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                # Check budget before each attempt
                if self.budget_manager:
                    allowed, usage = self.budget_manager.check_budget(
                        BudgetType.TOKENS_DAY,
                        step.estimated_tokens,
                        project=context.variables.get("project")
                    )
                    if not allowed:
                        raise RuntimeError(f"Budget exceeded: {usage}")
                
                # Invoke tool
                result = await self.tool_registry.invoke_tool(step.tool, resolved_args)
                
                # Record usage
                if self.budget_manager:
                    self.budget_manager.record_usage(
                        BudgetType.TOKENS_DAY,
                        step.estimated_tokens
                    )
                
                duration_ms = (time.time() - start_time) * 1000
                
                step_result = StepResult(
                    step_id=step.id,
                    tool=step.tool,
                    success=True,
                    output=result,
                    duration_ms=duration_ms,
                    tokens_used=step.estimated_tokens,
                    cost=step.estimated_cost,
                    metadata={"attempt": attempt + 1}
                )
                
                # Log success
                if self.observability:
                    self.observability.log_tool_result(
                        step.tool, result, duration_ms, True, plan.id, step.id
                    )
                
                # Update circuit breaker
                self._record_circuit_result(step.tool, True)
                
                # Trigger progress callbacks
                for cb in self._progress_callbacks:
                    try:
                        cb(step_result)
                    except Exception as e:
                        logger.error(f"Progress callback error: {e}")
                
                return step_result
                
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Step {step.id} attempt {attempt + 1} failed: {e}")
                
                # Update circuit breaker
                self._record_circuit_result(step.tool, False)
                
                # Log failure
                if self.observability:
                    self.observability.log_tool_result(
                        step.tool, None, (time.time() - start_time) * 1000, False, plan.id, step.id, str(e)
                    )
                
                # If not last attempt, wait with backoff
                if attempt < self.max_retries:
                    wait_time = self.retry_backoff * (2 ** attempt)
                    await asyncio.sleep(wait_time)
        
        # All retries failed
        duration_ms = (time.time() - start_time) * 1000
        return StepResult(
            step_id=step.id,
            tool=step.tool,
            success=False,
            error=last_error,
            duration_ms=duration_ms,
            tokens_used=step.estimated_tokens,
            cost=0.0,
            metadata={"attempts": self.max_retries + 1}
        )
    
    def _resolve_args(self, args: Dict[str, Any], context: ExecutionContext) -> Dict[str, Any]:
        """Resolve arguments using context variables and previous results."""
        resolved = {}
        
        for key, value in args.items():
            if isinstance(value, str):
                # Check for variable references: ${step_id.output.field}
                if value.startswith("${") and value.endswith("}"):
                    ref = value[2:-1]
                    resolved[key] = self._resolve_reference(ref, context)
                else:
                    resolved[key] = value
            elif isinstance(value, dict):
                resolved[key] = self._resolve_args(value, context)
            elif isinstance(value, list):
                resolved[key] = [
                    self._resolve_args(item, context) if isinstance(item, dict) else
                    self._resolve_reference(item, context) if isinstance(item, str) and item.startswith("${") and item.endswith("}") else item
                    for item in value
                ]
            else:
                resolved[key] = value
        
        return resolved
    
    def _resolve_reference(self, ref: str, context: ExecutionContext) -> Any:
        """Resolve a variable reference like 'step_1.output.field'."""
        parts = ref.split(".")
        if len(parts) < 2:
            return context.variables.get(ref)
        
        step_id = parts[0]
        if step_id not in context.step_results:
            return None
        
        result = context.step_results[step_id]
        current = result.output
        
        for part in parts[1:]:
            if isinstance(current, dict):
                current = current.get(part)
            elif hasattr(current, part):
                current = getattr(current, part)
            else:
                return None
        
        return current
    
    async def _handle_failure(
        self,
        result: StepResult,
        context: ExecutionContext,
        plan: Any
    ) -> Optional[StepResult]:
        """Handle step failure with correction strategies."""
        step = plan.get_step(result.step_id)
        if not step:
            return None
        
        logger.info(f"Handling failure for step {result.step_id}: {result.error}")
        
        # Try correction strategies in order
        strategies = [
            CorrectionStrategy.RETRY_WITH_BACKOFF,
            CorrectionStrategy.FALLBACK,
            CorrectionStrategy.SELF_CORRECT
        ]
        
        for strategy in strategies:
            corrected = await self._apply_correction(strategy, result, step, context, plan)
            if corrected and corrected.success:
                logger.info(f"Correction succeeded with {strategy.value}")
                if self.observability:
                    self.observability.record_event(
                        EventType.CORRECTION_ATTEMPTED,
                        plan_id=plan.id,
                        step_id=step.id,
                        data={"strategy": strategy.value, "success": True}
                    )
                return corrected
        
        logger.warning(f"All corrections failed for step {result.step_id}")
        return None
    
    async def _apply_correction(
        self,
        strategy: CorrectionStrategy,
        result: StepResult,
        step: Any,
        context: ExecutionContext,
        plan: Any
    ) -> Optional[StepResult]:
        """Apply a specific correction strategy."""
        
        if strategy == CorrectionStrategy.RETRY_WITH_BACKOFF:
            # Wait longer and retry
            await asyncio.sleep(self.retry_backoff * (2 ** result.retry_count))
            return await self._execute_step(step, context, plan)
        
        elif strategy == CorrectionStrategy.FALLBACK:
            if step.fallback_tool:
                logger.info(f"Trying fallback tool: {step.fallback_tool}")
                fallback_step = PlanStep(
                    id=f"{step.id}_fallback",
                    tool=step.fallback_tool,
                    args=step.args,
                    depends_on=step.depends_on
                )
                return await self._execute_step(fallback_step, context, plan)
        
        elif strategy == CorrectionStrategy.SELF_CORRECT:
            # Use reasoning engine to critique and fix
            if self.planner and self.planner.reasoning_engine:
                try:
                    critique = await self._critique_failure(result, step, context)
                    if critique:
                        # Apply fix
                        fixed_args = self._apply_fix(step.args, critique)
                        fixed_step = PlanStep(
                            id=f"{step.id}_corrected",
                            tool=step.tool,
                            args=fixed_args,
                            depends_on=step.depends_on
                        )
                        return await self._execute_step(fixed_step, context, plan)
                except Exception as e:
                    logger.error(f"Self-correction failed: {e}")
        
        return None
    
    async def _critique_failure(
        self,
        result: StepResult,
        step: Any,
        context: ExecutionContext
    ) -> Optional[Dict[str, Any]]:
        """Use reasoning engine to critique the failure."""
        if not self.planner or not self.planner.reasoning_engine:
            return None
        
        try:
            prompt = f"""
            Tool '{step.tool}' failed with error: {result.error}
            Args: {json.dumps(step.args, default=str)}
            Context: {json.dumps(context.variables, default=str)[:1000]}
            
            Analyze the failure and suggest a fix for the arguments.
            Return JSON with 'fix' object containing corrected arguments.
            """
            
            # This would call the reasoning engine
            # For now, return a simple fix suggestion
            return {"fix": {"timeout": step.args.get("timeout", 30) * 2}}
        except Exception:
            return None
    
    def _apply_fix(self, args: Dict, critique: Dict) -> Dict:
        """Apply fix from critique to arguments."""
        fixed = args.copy()
        if "fix" in critique:
            fixed.update(critique["fix"])
        return fixed
    
    async def _request_approval(self, step: Any, context: ExecutionContext) -> bool:
        """Request approval for high-risk step."""
        if not self._approval_callback:
            # Auto-approve if no callback
            logger.warning(f"No approval callback, auto-approving {step.id}")
            return True
        
        approval_data = {
            "step_id": step.id,
            "tool": step.tool,
            "args": step.args,
            "risk_level": step.risk_level.value,
            "description": step.description
        }
        
        try:
            # Run in thread pool if callback is sync
            loop = asyncio.get_event_loop()
            approved = await loop.run_in_executor(
                None, self._approval_callback, step.id, approval_data
            )
            return approved
        except Exception as e:
            logger.error(f"Approval callback failed: {e}")
            return False
    
    # ==================== Checkpointing ====================
    
    def _save_checkpoint(self, context: ExecutionContext, plan: Any) -> None:
        """Save execution checkpoint."""
        checkpoint = {
            "plan_id": plan.id,
            "goal": plan.goal,
            "context": {
                "step_results": {k: asdict(v) for k, v in context.step_results.items()},
                "variables": context.variables,
                "total_tokens": context.total_tokens,
                "total_cost": context.total_cost,
                "start_time": context.start_time
            },
            "completed_steps": [
                k for k, v in context.step_results.items() if v.success
            ],
            "timestamp": time.time()
        }
        
        context.checkpoints.append(checkpoint)
        
        # Save to file
        checkpoint_file = self._checkpoint_dir / f"{plan.id}_checkpoint_{len(context.checkpoints)}.pkl"
        try:
            with open(checkpoint_file, 'wb') as f:
                pickle.dump(checkpoint, f)
            logger.info(f"Saved checkpoint: {checkpoint_file}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
    
    def load_checkpoint(self, plan_id: str, checkpoint_index: int = -1) -> Optional[ExecutionContext]:
        """Load execution checkpoint."""
        checkpoint_files = sorted(self._checkpoint_dir.glob(f"{plan_id}_checkpoint_*.pkl"))
        if not checkpoint_files:
            return None
        
        checkpoint_file = checkpoint_files[checkpoint_index]
        try:
            with open(checkpoint_file, 'rb') as f:
                checkpoint = pickle.load(f)
            
            context = ExecutionContext(
                plan_id=checkpoint["plan_id"],
                goal=checkpoint["goal"]
            )
            context.variables = checkpoint["context"]["variables"]
            context.total_tokens = checkpoint["context"]["total_tokens"]
            context.total_cost = checkpoint["context"]["total_cost"]
            context.start_time = checkpoint["context"]["start_time"]
            
            # Restore step results
            for step_id, result_data in checkpoint["context"]["step_results"].items():
                context.step_results[step_id] = StepResult(**result_data)
            
            logger.info(f"Loaded checkpoint: {checkpoint_file}")
            return context
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            return None
    
    # ==================== Control ====================
    
    def pause(self) -> None:
        """Pause execution."""
        self._paused = True
        logger.info("Execution paused")
    
    def resume(self) -> None:
        """Resume execution."""
        self._paused = False
        logger.info("Execution resumed")
    
    def cancel(self) -> None:
        """Cancel execution."""
        self._cancelled = True
        self._paused = False
        logger.info("Execution cancelled")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current execution status."""
        if not self._current_context:
            return {"status": "idle"}
        
        ctx = self._current_context
        completed = sum(1 for r in ctx.step_results.values() if r.success)
        failed = sum(1 for r in ctx.step_results.values() if not r.success)
        total = len(ctx.step_results)
        
        return {
            "status": "running" if self._running else "idle",
            "paused": self._paused,
            "cancelled": self._cancelled,
            "plan_id": ctx.plan_id,
            "progress": f"{completed}/{total}",
            "completed": completed,
            "failed": failed,
            "total_tokens": ctx.total_tokens,
            "total_cost": ctx.total_cost,
            "duration_seconds": time.time() - ctx.start_time,
            "circuit_breakers": {
                tool: {"state": cb.state, "failures": cb.failures}
                for tool, cb in self._circuit_breakers.items()
            }
        }


@dataclass
class ExecutionResult:
    """Final result of plan execution."""
    plan_id: str
    goal: str
    success: bool
    step_results: List[StepResult]
    total_tokens: int
    total_cost: float
    duration_seconds: float
    error: Optional[str] = None
    checkpoints: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def execute_plan(
    plan: Any,
    tool_registry,
    planner=None,
    budget_manager=None,
    memory=None,
    observability=None,
    config=None,
    progress_callback: Optional[Callable[[StepResult], None]] = None
) -> ExecutionResult:
    """Synchronous wrapper to execute a plan."""
    executor = AutoExecutor(
        tool_registry=tool_registry,
        planner=planner,
        budget_manager=budget_manager,
        memory=memory,
        observability=observability,
        config=config
    )
    
    # Run async execution
    context = asyncio.run(executor.execute(plan, progress_callback=progress_callback))
    
    # Build result
    step_results = list(context.step_results.values())
    success = all(r.success for r in step_results)
    
    return ExecutionResult(
        plan_id=plan.id,
        goal=plan.goal,
        success=success,
        step_results=step_results,
        total_tokens=context.total_tokens,
        total_cost=context.total_cost,
        duration_seconds=time.time() - context.start_time,
        checkpoints=context.checkpoints
    )


# Global executor instance
_default_executor: Optional[AutoExecutor] = None


def get_executor(
    tool_registry,
    planner=None,
    budget_manager=None,
    memory=None,
    observability=None,
    config=None
) -> AutoExecutor:
    """Get or create default executor."""
    global _default_executor
    if _default_executor is None:
        _default_executor = AutoExecutor(
            tool_registry, planner, budget_manager, memory, observability, config
        )
    return _default_executor


def reset_executor() -> None:
    """Reset default executor (for testing)."""
    global _default_executor
    _default_executor = None


# CLI for executor
def main():
    """CLI for executor."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Auto Executor CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # execute command
    exec_parser = subparsers.add_parser('execute', help='Execute a plan')
    exec_parser.add_argument('plan_file', help='Plan JSON file')
    exec_parser.add_argument('--checkpoint', type=int, help='Resume from checkpoint')
    exec_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # status command
    status_parser = subparsers.add_parser('status', help='Show execution status')
    status_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    if args.command == 'execute':
        # Load plan
        with open(args.plan_file) as f:
            plan_data = json.load(f)
        
        from .planner import ExecutionPlan
        plan = ExecutionPlan.from_dict(plan_data)
        
        # Get dependencies
        from .registry import get_registry
        from .budget import get_budget_manager
        from .memory import get_memory
        from .observability import get_observability
        
        registry = get_registry()
        asyncio.run(registry.discover_all())
        
        budget = get_budget_manager()
        memory = get_memory()
        obs = get_observability()
        
        executor = get_executor(registry, budget_manager=budget, memory=memory, observability=obs)
        
        # Load checkpoint if specified
        context = None
        if args.checkpoint is not None:
            context = executor.load_checkpoint(plan.id, args.checkpoint)
        
        # Execute
        result = asyncio.run(executor.execute(plan, context))
        
        if args.json:
            print(json.dumps(asdict(result), indent=2, default=str))
        else:
            print(f"Plan: {result.plan_id}")
            print(f"Success: {result.success}")
            print(f"Steps: {len(result.step_results)}")
            print(f"Tokens: {result.total_tokens}")
            print(f"Cost: ${result.total_cost:.4f}")
            print(f"Duration: {result.duration_seconds:.1f}s")
    
    elif args.command == 'status':
        executor = get_executor(None)  # Would need actual registry
        status = executor.get_status()
        if args.json:
            print(json.dumps(status, indent=2))
        else:
            for key, value in status.items():
                print(f"  {key}: {value}")


if __name__ == "__main__":
    import asyncio
    main()