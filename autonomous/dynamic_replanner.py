"""
P18-T3: Dynamic Replanner - Self-healing replanner

Failure detection -> Root cause analysis -> Alternative plan -> Resume
Integration: ReAct (P3-T9) + Reflection (P2-T10)

API:
- replan(failed_step, error, context) -> new_plan
"""

from __future__ import annotations

import abc
import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from collections import defaultdict


class FailureType(Enum):
    """Types of failures."""
    PRECONDITION_FAILED = "precondition_failed"
    EXECUTION_ERROR = "execution_error"
    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    EXTERNAL_DEPENDENCY = "external_dependency"
    VALIDATION_FAILED = "validation_failed"
    UNKNOWN = "unknown"


class RecoveryStrategy(Enum):
    """Recovery strategies."""
    RETRY = "retry"                    # Retry same step
    RETRY_WITH_BACKOFF = "retry_with_backoff"  # Retry with delay
    SKIP = "skip"                      # Skip failed step
    ALTERNATIVE_METHOD = "alternative_method"  # Use alternative method
    REPLAN_FROM_POINT = "replan_from_point"    # Replan from failure point
    REPLAN_FULL = "replan_full"        # Full replan
    ESCALATE = "escalate"              # Escalate to human
    ABORT = "abort"                    # Abort entire plan


@dataclass
class Failure:
    """Failure information."""
    failure_id: str
    step: Dict[str, Any]  # Failed step
    error: str
    failure_type: FailureType
    timestamp: float = field(default_factory=time.time)
    context: Dict[str, Any] = field(default_factory=dict)
    attempt_count: int = 0
    root_cause: Optional[str] = None


@dataclass
class RecoveryAction:
    """Recovery action to take."""
    strategy: RecoveryStrategy
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5
    estimated_cost: float = 0.0
    estimated_time_ms: float = 0.0


@dataclass
class ReplanResult:
    """Result of replanning."""
    success: bool
    new_plan: Optional[List[Dict[str, Any]]] = None
    recovery_action: Optional[RecoveryAction] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class RootCauseAnalyzer(abc.ABC):
    """Abstract root cause analyzer."""

    @abc.abstractmethod
    async def analyze(self, failure: Failure, history: List[Failure]) -> str:
        """Analyze failure and return root cause."""
        pass


class LLMRootCauseAnalyzer(RootCauseAnalyzer):
    """LLM-based root cause analysis."""

    def __init__(self, llm_callable: Callable[[str], str]):
        self.llm_callable = llm_callable

    async def analyze(self, failure: Failure, history: List[Failure]) -> str:
        prompt = f"""Analyze the root cause of this failure:

Failed Step: {failure.step}
Error: {failure.error}
Failure Type: {failure.failure_type.value}
Context: {failure.context}
Attempt Count: {failure.attempt_count}

Recent Failure History:
{self._format_history(history)}

Provide a concise root cause analysis:"""

        response = await asyncio.to_thread(self.llm_callable, prompt)
        return response.strip()

    def _format_history(self, history: List[Failure]) -> str:
        if not history:
            return "None"
        lines = []
        for f in history[-5:]:  # Last 5
            lines.append(f"  - {f.failure_type.value}: {f.error[:100]}")
        return "\n".join(lines)


class SimpleRootCauseAnalyzer(RootCauseAnalyzer):
    """Simple rule-based root cause analysis."""

    async def analyze(self, failure: Failure, history: List[Failure]) -> str:
        error_lower = failure.error.lower()

        # Pattern matching
        if "timeout" in error_lower or "timed out" in error_lower:
            return "Operation timed out - likely resource contention or external service slow"
        elif "connection" in error_lower or "network" in error_lower:
            return "Network/connection issue - external dependency unavailable"
        elif "permission" in error_lower or "unauthorized" in error_lower or "forbidden" in error_lower:
            return "Permission/authorization failure - credentials or access rights issue"
        elif "not found" in error_lower or "404" in error_lower:
            return "Resource not found - invalid reference or missing dependency"
        elif "memory" in error_lower or "oom" in error_lower:
            return "Memory exhaustion - resource limits exceeded"
        elif "precondition" in error_lower:
            return "Precondition not met - state invalid for operation"
        elif failure.attempt_count > 2:
            return f"Repeated failure after {failure.attempt_count} attempts - systemic issue"
        else:
            return f"Execution error: {failure.error[:200]}"


class RecoveryPlanner(abc.ABC):
    """Abstract recovery planner."""

    @abc.abstractmethod
    async def plan_recovery(
        self,
        failure: Failure,
        root_cause: str,
        current_plan: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> RecoveryAction:
        """Plan recovery action."""
        pass


class LLMRRecoveryPlanner(RecoveryPlanner):
    """LLM-based recovery planning."""

    def __init__(self, llm_callable: Callable[[str], str]):
        self.llm_callable = llm_callable

    async def plan_recovery(
        self,
        failure: Failure,
        root_cause: str,
        current_plan: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> RecoveryAction:
        prompt = f"""Plan recovery for this failure:

Failed Step: {failure.step}
Error: {failure.error}
Root Cause: {root_cause}
Failure Type: {failure.failure_type.value}
Attempt: {failure.attempt_count}

Current Plan ({len(current_plan)} steps):
{self._format_plan(current_plan)}

Context: {context}

Available Strategies:
- retry: Retry same step
- retry_with_backoff: Retry with delay
- skip: Skip failed step
- alternative_method: Use alternative approach
- replan_from_point: Replan from failure point
- replan_full: Full replan
- escalate: Escalate to human
- abort: Abort entire plan

Provide recovery as JSON:
{{
  "strategy": "strategy_name",
  "description": "Human readable description",
  "parameters": {{...}},
  "confidence": 0.8,
  "estimated_cost": 10.0,
  "estimated_time_ms": 5000
}}"""

        response = await asyncio.to_thread(self.llm_callable, prompt)
        import json
        try:
            data = json.loads(response)
            return RecoveryAction(
                strategy=RecoveryStrategy(data["strategy"]),
                description=data["description"],
                parameters=data.get("parameters", {}),
                confidence=data.get("confidence", 0.5),
                estimated_cost=data.get("estimated_cost", 0.0),
                estimated_time_ms=data.get("estimated_time_ms", 0.0),
            )
        except Exception:
            return RecoveryAction(
                strategy=RecoveryStrategy.REPLAN_FROM_POINT,
                description="Default: replan from failure point",
                confidence=0.3,
            )

    def _format_plan(self, plan: List[Dict[str, Any]]) -> str:
        lines = []
        for i, step in enumerate(plan):
            lines.append(f"  {i+1}. {step.get('type', 'unknown')}: {step.get('description', '')[:80]}")
        return "\n".join(lines)


class HeuristicRecoveryPlanner(RecoveryPlanner):
    """Heuristic-based recovery planning."""

    # Strategy preferences by failure type
    STRATEGY_MAP = {
        FailureType.TIMEOUT: [
            RecoveryStrategy.RETRY_WITH_BACKOFF,
            RecoveryStrategy.ALTERNATIVE_METHOD,
            RecoveryStrategy.REPLAN_FROM_POINT,
        ],
        FailureType.RESOURCE_EXHAUSTED: [
            RecoveryStrategy.RETRY_WITH_BACKOFF,
            RecoveryStrategy.REPLAN_FROM_POINT,
            RecoveryStrategy.ESCALATE,
        ],
        FailureType.EXTERNAL_DEPENDENCY: [
            RecoveryStrategy.RETRY_WITH_BACKOFF,
            RecoveryStrategy.ALTERNATIVE_METHOD,
            RecoveryStrategy.SKIP,
            RecoveryStrategy.ESCALATE,
        ],
        FailureType.PRECONDITION_FAILED: [
            RecoveryStrategy.REPLAN_FROM_POINT,
            RecoveryStrategy.REPLAN_FULL,
        ],
        FailureType.VALIDATION_FAILED: [
            RecoveryStrategy.RETRY,
            RecoveryStrategy.REPLAN_FROM_POINT,
        ],
        FailureType.EXECUTION_ERROR: [
            RecoveryStrategy.RETRY,
            RecoveryStrategy.ALTERNATIVE_METHOD,
            RecoveryStrategy.REPLAN_FROM_POINT,
        ],
    }

    async def plan_recovery(
        self,
        failure: Failure,
        root_cause: str,
        current_plan: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> RecoveryAction:
        strategies = self.STRATEGY_MAP.get(failure.failure_type, [
            RecoveryStrategy.RETRY,
            RecoveryStrategy.REPLAN_FROM_POINT,
        ])

        # Adjust based on attempt count
        if failure.attempt_count >= 3:
            # Escalate after multiple failures
            strategies = [RecoveryStrategy.ESCALATE, RecoveryStrategy.REPLAN_FULL]
        elif failure.attempt_count >= 2:
            strategies = [RecoveryStrategy.ALTERNATIVE_METHOD, RecoveryStrategy.REPLAN_FROM_POINT]

        strategy = strategies[0]

        descriptions = {
            RecoveryStrategy.RETRY: "Retry the failed step",
            RecoveryStrategy.RETRY_WITH_BACKOFF: "Retry with exponential backoff",
            RecoveryStrategy.SKIP: "Skip the failed step",
            RecoveryStrategy.ALTERNATIVE_METHOD: "Use alternative method for step",
            RecoveryStrategy.REPLAN_FROM_POINT: "Replan from failure point",
            RecoveryStrategy.REPLAN_FULL: "Full replan from start",
            RecoveryStrategy.ESCALATE: "Escalate to human operator",
            RecoveryStrategy.ABORT: "Abort plan execution",
        }

        return RecoveryAction(
            strategy=strategy,
            description=descriptions.get(strategy, "Recovery action"),
            parameters={"attempt": failure.attempt_count + 1},
            confidence=0.7 if failure.attempt_count == 0 else 0.5,
            estimated_cost=10.0 * (failure.attempt_count + 1),
            estimated_time_ms=5000.0 * (failure.attempt_count + 1),
        )


class DynamicReplanner:
    """
    Dynamic replanner with self-healing capabilities.
    
    Flow:
    1. Detect failure
    2. Analyze root cause (ReAct-style reasoning)
    3. Plan recovery (Reflection-style critique)
    4. Generate alternative plan
    5. Resume execution
    
    Integration:
    - ReAct (P3-T9): Reasoning + Acting loop for root cause
    - Reflection (P2-T10): Critique -> Fix -> Verify cycle
    
    API:
    - replan(failed_step, error, context) -> ReplanResult
    """

    def __init__(
        self,
        root_cause_analyzer: Optional[RootCauseAnalyzer] = None,
        recovery_planner: Optional[RecoveryPlanner] = None,
        plan_generator: Optional[Callable[[Dict[str, Any]], List[Dict[str, Any]]]] = None,
        max_retries: int = 3,
        max_replan_depth: int = 5,
        on_recovery: Optional[Callable[[Failure, RecoveryAction], Any]] = None,
    ):
        self.root_cause_analyzer = root_cause_analyzer or SimpleRootCauseAnalyzer()
        self.recovery_planner = recovery_planner or HeuristicRecoveryPlanner()
        self.plan_generator = plan_generator
        self.max_retries = max_retries
        self.max_replan_depth = max_replan_depth
        self.on_recovery = on_recovery

        self.failure_history: List[Failure] = []
        self.replan_count = 0
        self._replan_depth = 0

    async def replan(
        self,
        failed_step: Dict[str, Any],
        error: str,
        context: Dict[str, Any],
        current_plan: Optional[List[Dict[str, Any]]] = None,
        failure_type: Optional[FailureType] = None,
    ) -> ReplanResult:
        """
        Main replanning entry point.
        
        Args:
            failed_step: The step that failed
            error: Error message
            context: Current execution context
            current_plan: Remaining plan steps (including failed)
            failure_type: Type of failure (auto-detected if None)
            
        Returns:
            ReplanResult with new plan or recovery action
        """
        # Auto-detect failure type
        if failure_type is None:
            failure_type = self._classify_failure(error)

        # Create failure record
        failure = Failure(
            failure_id=f"fail_{uuid.uuid4().hex[:8]}",
            step=failed_step,
            error=error,
            failure_type=failure_type,
            context=context.copy(),
            attempt_count=self._get_attempt_count(failed_step),
        )

        # Track failure
        self.failure_history.append(failure)

        # Check retry limit
        if failure.attempt_count >= self.max_retries:
            return ReplanResult(
                success=False,
                error=f"Max retries ({self.max_retries}) exceeded for step: {failed_step.get('type', 'unknown')}",
                metadata={"failure": failure, "recovery_action": RecoveryAction(
                    strategy=RecoveryStrategy.ESCALATE,
                    description="Max retries exceeded, escalate to human",
                )}
            )

        # Check replan depth
        if self._replan_depth >= self.max_replan_depth:
            return ReplanResult(
                success=False,
                error=f"Max replan depth ({self.max_replan_depth}) exceeded",
                metadata={"failure": failure}
            )

        self._replan_depth += 1

        try:
            # Step 1: Root cause analysis (ReAct-style)
            root_cause = await self.root_cause_analyzer.analyze(failure, self.failure_history)
            failure.root_cause = root_cause

            # Step 2: Plan recovery (Reflection-style)
            recovery_action = await self.recovery_planner.plan_recovery(
                failure, root_cause, current_plan or [], context
            )

            # Step 3: Execute recovery strategy
            result = await self._execute_recovery(
                recovery_action, failure, current_plan or [], context
            )

            # Callback
            if self.on_recovery:
                if asyncio.iscoroutinefunction(self.on_recovery):
                    await self.on_recovery(failure, recovery_action)
                else:
                    self.on_recovery(failure, recovery_action)

            return result

        finally:
            self._replan_depth -= 1

    async def _execute_recovery(
        self,
        action: RecoveryAction,
        failure: Failure,
        current_plan: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> ReplanResult:
        """Execute the recovery action."""

        if action.strategy == RecoveryStrategy.RETRY:
            # Simple retry - return same plan
            return ReplanResult(
                success=True,
                new_plan=current_plan,
                recovery_action=action,
                metadata={"retry": True, "attempt": failure.attempt_count + 1}
            )

        elif action.strategy == RecoveryStrategy.RETRY_WITH_BACKOFF:
            # Retry with delay
            delay = action.parameters.get("delay_ms", 1000 * (2 ** failure.attempt_count))
            await asyncio.sleep(delay / 1000.0)
            return ReplanResult(
                success=True,
                new_plan=current_plan,
                recovery_action=action,
                metadata={"retry": True, "backoff_ms": delay}
            )

        elif action.strategy == RecoveryStrategy.SKIP:
            # Skip failed step
            new_plan = current_plan[1:] if current_plan else []
            return ReplanResult(
                success=True,
                new_plan=new_plan,
                recovery_action=action,
                metadata={"skipped_step": failure.step}
            )

        elif action.strategy == RecoveryStrategy.ALTERNATIVE_METHOD:
            # Replace failed step with alternative
            new_plan = await self._generate_alternative_plan(failure, current_plan, context)
            return ReplanResult(
                success=new_plan is not None,
                new_plan=new_plan or current_plan,
                recovery_action=action,
                error=None if new_plan else "No alternative found",
            )

        elif action.strategy == RecoveryStrategy.REPLAN_FROM_POINT:
            # Replan from failure point
            new_plan = await self._replan_from_point(failure, current_plan, context)
            return ReplanResult(
                success=new_plan is not None,
                new_plan=new_plan,
                recovery_action=action,
                error=None if new_plan else "Replan failed",
            )

        elif action.strategy == RecoveryStrategy.REPLAN_FULL:
            # Full replan from start
            new_plan = await self._replan_full(context)
            return ReplanResult(
                success=new_plan is not None,
                new_plan=new_plan,
                recovery_action=action,
                error=None if new_plan else "Full replan failed",
            )

        elif action.strategy == RecoveryStrategy.ESCALATE:
            # Escalate to human
            return ReplanResult(
                success=False,
                recovery_action=action,
                error="Escalated to human operator",
                metadata={"requires_human": True}
            )

        elif action.strategy == RecoveryStrategy.ABORT:
            # Abort
            return ReplanResult(
                success=False,
                recovery_action=action,
                error="Plan aborted",
                metadata={"aborted": True}
            )

        return ReplanResult(
            success=False,
            error=f"Unknown recovery strategy: {action.strategy}",
        )

    async def _generate_alternative_plan(
        self,
        failure: Failure,
        current_plan: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        """Generate alternative for failed step."""
        if not self.plan_generator:
            return None

        # Try to generate alternative for just the failed step
        alt_context = context.copy()
        alt_context["failed_step"] = failure.step
        alt_context["root_cause"] = failure.root_cause

        alternatives = self.plan_generator(alt_context)
        if alternatives:
            # Replace failed step with first alternative
            new_plan = current_plan.copy()
            if new_plan:
                new_plan[0] = alternatives[0]
            return new_plan

        return None

    async def _replan_from_point(
        self,
        failure: Failure,
        current_plan: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        """Replan from failure point onward."""
        if not self.plan_generator:
            return None

        replan_context = context.copy()
        replan_context["replan_from"] = failure.step
        replan_context["remaining_steps"] = current_plan[1:] if len(current_plan) > 1 else []
        replan_context["root_cause"] = failure.root_cause

        return self.plan_generator(replan_context)

    async def _replan_full(self, context: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Full replan from scratch."""
        if not self.plan_generator:
            return None

        full_context = context.copy()
        full_context["full_replan"] = True
        self.replan_count += 1

        return self.plan_generator(full_context)

    def _classify_failure(self, error: str) -> FailureType:
        """Classify failure type from error message."""
        error_lower = error.lower()

        if "timeout" in error_lower or "timed out" in error_lower:
            return FailureType.TIMEOUT
        elif "memory" in error_lower or "oom" in error_lower or "resource" in error_lower:
            return FailureType.RESOURCE_EXHAUSTED
        elif "connection" in error_lower or "network" in error_lower or "unreachable" in error_lower:
            return FailureType.EXTERNAL_DEPENDENCY
        elif "precondition" in error_lower or "pre condition" in error_lower:
            return FailureType.PRECONDITION_FAILED
        elif "validation" in error_lower or "invalid" in error_lower or "schema" in error_lower:
            return FailureType.VALIDATION_FAILED
        elif "permission" in error_lower or "unauthorized" in error_lower or "forbidden" in error_lower:
            return FailureType.EXTERNAL_DEPENDENCY
        else:
            return FailureType.EXECUTION_ERROR

    def _get_attempt_count(self, step: Dict[str, Any]) -> int:
        """Get attempt count for a step."""
        step_id = step.get("id", step.get("type", "unknown"))
        count = sum(1 for f in self.failure_history
                    if f.step.get("id", f.step.get("type", "unknown")) == step_id)
        return count

    # -------------------------------------------------------------------------
    # Inspection
    # -------------------------------------------------------------------------

    def get_failure_history(self, last_n: Optional[int] = None) -> List[Failure]:
        """Get failure history."""
        if last_n:
            return self.failure_history[-last_n:]
        return self.failure_history

    def get_replan_stats(self) -> Dict[str, Any]:
        """Get replanning statistics."""
        by_type = defaultdict(int)
        for f in self.failure_history:
            by_type[f.failure_type.value] += 1

        return {
            "total_failures": len(self.failure_history),
            "by_type": dict(by_type),
            "replan_count": self.replan_count,
            "max_retries": self.max_retries,
            "max_replan_depth": self.max_replan_depth,
        }

    def clear_history(self) -> None:
        """Clear failure history."""
        self.failure_history.clear()
        self.replan_count = 0


# -------------------------------------------------------------------------
# Integration with ReAct (P3-T9) and Reflection (P2-T10)
# -------------------------------------------------------------------------

class ReActReplanner(DynamicReplanner):
    """
    Replanner with ReAct-style reasoning for root cause analysis.
    
    Integrates:
    - ReAct: Thought -> Action -> Observation loop
    - Reflection: Critique -> Fix -> Verify cycle
    """

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        plan_generator: Optional[Callable[[Dict[str, Any]], List[Dict[str, Any]]]] = None,
        **kwargs,
    ):
        # Use LLM-based analyzers
        root_cause = LLMRootCauseAnalyzer(llm_callable)
        recovery = LLMRRecoveryPlanner(llm_callable)

        super().__init__(
            root_cause_analyzer=root_cause,
            recovery_planner=recovery,
            plan_generator=plan_generator,
            **kwargs,
        )
        self.llm_callable = llm_callable

    async def react_analyze(self, failure: Failure, context: Dict[str, Any]) -> str:
        """ReAct-style root cause analysis with thought/action/observation."""
        prompt = f"""You are a failure analysis agent using ReAct (Reasoning + Acting).

Failure: {failure.error}
Step: {failure.step}
Context: {context}

Use this format:
Thought: [your reasoning]
Action: [action to take - e.g., check_logs, inspect_state, query_external]
Observation: [result of action]
... (repeat until root cause found)
Final Answer: [root cause]

Begin:"""

        response = await asyncio.to_thread(self.llm_callable, prompt)
        return response.strip()

    async def reflect_and_fix(
        self,
        failed_plan: List[Dict[str, Any]],
        failure: Failure,
        context: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        """Reflection-style critique and fix cycle (P2-T10)."""
        prompt = f"""You are a plan reflection agent. Critique the failed plan and propose fixes.

Failed Plan:
{self._format_plan(failed_plan)}

Failure: {failure.error}
Root Cause: {failure.root_cause}
Context: {context}

Provide fixes in this format:
CRITIQUE: [what went wrong]
FIXES:
1. [specific fix]
2. [specific fix]
...

NEW_PLAN: [complete corrected plan as JSON array]"""

        response = await asyncio.to_thread(self.llm_callable, prompt)

        # Parse new plan from response
        import json
        try:
            # Extract JSON array
            start = response.find("[")
            end = response.rfind("]") + 1
            if start >= 0 and end > start:
                plan_json = response[start:end]
                return json.loads(plan_json)
        except Exception:
            pass

        return None

    def _format_plan(self, plan: List[Dict[str, Any]]) -> str:
        lines = []
        for i, step in enumerate(plan):
            lines.append(f"  {i+1}. {step.get('type', 'unknown')}: {step.get('description', '')[:100]}")
        return "\n".join(lines)


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_default_replanner(
    llm_callable: Optional[Callable[[str], str]] = None,
    plan_generator: Optional[Callable[[Dict[str, Any]], List[Dict[str, Any]]]] = None,
    **kwargs,
) -> DynamicReplanner:
    """Create a replanner with default components."""
    if llm_callable:
        return ReActReplanner(llm_callable, plan_generator, **kwargs)
    return DynamicReplanner(plan_generator=plan_generator, **kwargs)


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Dynamic Replanner Demo")
        print("="*60)

        # Mock plan generator
        def mock_plan_generator(ctx):
            return [
                {"type": "fetch_data", "params": {"source": "api"}},
                {"type": "process", "params": {}},
                {"type": "save", "params": {"dest": "db"}},
            ]

        replanner = create_default_replanner(plan_generator=mock_plan_generator)

        # Simulate failure
        failed_step = {"type": "fetch_data", "params": {"source": "api"}, "id": "step_1"}
        error = "Connection timeout to API"
        context = {"task": "data_pipeline", "retry_count": 0}

        print(f"Failed step: {failed_step}")
        print(f"Error: {error}")

        result = await replanner.replan(failed_step, error, context)
        print(f"\nReplan result:")
        print(f"  Success: {result.success}")
        print(f"  Recovery: {result.recovery_action.strategy.value if result.recovery_action else 'None'}")
        print(f"  Description: {result.recovery_action.description if result.recovery_action else 'N/A'}")
        print(f"  New plan: {len(result.new_plan) if result.new_plan else 0} steps")

        # Stats
        print(f"\nStats: {replanner.get_replan_stats()}")

    asyncio.run(demo())