"""
P18-T1: OODA Loop - Observe → Orient → Decide → Act

Autonomous agent loop with sensor fusion, situation assessment,
plan selection, and execution monitoring.
"""

from __future__ import annotations

import abc
import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from collections import defaultdict


class LoopPhase(Enum):
    """OODA loop phases."""
    OBSERVE = "observe"
    ORIENT = "orient"
    DECIDE = "decide"
    ACT = "act"


@dataclass
class SensorReading:
    """Single sensor reading."""
    sensor_id: str
    timestamp: float
    data: Any
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Situation:
    """Assessed situation after orientation."""
    assessment: str
    confidence: float
    key_factors: List[str]
    threats: List[str] = field(default_factory=list)
    opportunities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    """Action plan."""
    plan_id: str
    name: str
    steps: List[Dict[str, Any]]
    estimated_cost: float
    estimated_time_ms: float
    priority: int = 0
    preconditions: List[Callable[[Dict[str, Any]], bool]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    """Result of plan execution."""
    plan_id: str
    success: bool
    output: Any
    error: Optional[str] = None
    duration_ms: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class OODACycleResult:
    """Result of a complete OODA cycle."""
    cycle_id: str
    phase: LoopPhase
    situation: Optional[Situation] = None
    selected_plan: Optional[Plan] = None
    execution_result: Optional[ExecutionResult] = None
    timestamp: float = field(default_factory=time.time)
    duration_ms: float = 0.0


class Sensor(abc.ABC):
    """Abstract sensor interface."""

    @property
    @abc.abstractmethod
    def sensor_id(self) -> str:
        """Unique sensor identifier."""
        pass

    @abc.abstractmethod
    async def read(self, context: Dict[str, Any]) -> SensorReading:
        """Read sensor data."""
        pass


class Orienter(abc.ABC):
    """Abstract orienter interface."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Orienter name."""
        pass

    @abc.abstractmethod
    async def orient(self, readings: List[SensorReading], context: Dict[str, Any]) -> Situation:
        """Assess situation from sensor readings."""
        pass


class Planner(abc.ABC):
    """Abstract planner interface."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Planner name."""
        pass

    @abc.abstractmethod
    async def generate_plans(self, situation: Situation, context: Dict[str, Any]) -> List[Plan]:
        """Generate candidate plans."""
        pass

    @abc.abstractmethod
    async def select_plan(self, plans: List[Plan], situation: Situation, context: Dict[str, Any]) -> Optional[Plan]:
        """Select best plan."""
        pass


class Executor(abc.ABC):
    """Abstract executor interface."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Executor name."""
        pass

    @abc.abstractmethod
    async def execute(self, plan: Plan, context: Dict[str, Any]) -> ExecutionResult:
        """Execute a plan."""
        pass

    @abc.abstractmethod
    async def monitor(self, plan: Plan, context: Dict[str, Any]) -> ExecutionResult:
        """Monitor plan execution (for long-running plans)."""
        pass


class OODALoop:
    """
    OODA Loop implementation for autonomous agents.
    
    Observe → Orient → Decide → Act cycle with:
    - Sensor fusion from multiple sources
    - Situation assessment with multiple orienters
    - Plan generation and selection
    - Execution with monitoring
    
    API:
    - run_cycle(context) -> action
    - add_sensor(sensor)
    - add_orienter(orienter)
    - add_planner(planner)
    - set_executor(executor)
    """

    def __init__(
        self,
        max_cycle_time_ms: float = 5000.0,
        min_confidence: float = 0.3,
        enable_parallel_orient: bool = True,
        on_cycle_complete: Optional[Callable[[OODACycleResult], Any]] = None,
    ):
        self.max_cycle_time_ms = max_cycle_time_ms
        self.min_confidence = min_confidence
        self.enable_parallel_orient = enable_parallel_orient
        self.on_cycle_complete = on_cycle_complete

        self.sensors: Dict[str, Sensor] = {}
        self.orienters: Dict[str, Orienter] = {}
        self.planners: Dict[str, Planner] = {}
        self.executor: Optional[Executor] = None

        self.cycle_count = 0
        self.history: List[OODACycleResult] = []
        self._lock = asyncio.Lock()

    # -------------------------------------------------------------------------
    # Registration API
    # -------------------------------------------------------------------------

    def add_sensor(self, sensor: Sensor) -> None:
        """Register a sensor."""
        self.sensors[sensor.sensor_id] = sensor

    def remove_sensor(self, sensor_id: str) -> bool:
        """Remove a sensor."""
        if sensor_id in self.sensors:
            del self.sensors[sensor_id]
            return True
        return False

    def add_orienter(self, orienter: Orienter) -> None:
        """Register an orienter."""
        self.orienters[orienter.name] = orienter

    def remove_orienter(self, name: str) -> bool:
        """Remove an orienter."""
        if name in self.orienters:
            del self.orienters[name]
            return True
        return False

    def add_planner(self, planner: Planner) -> None:
        """Register a planner."""
        self.planners[planner.name] = planner

    def remove_planner(self, name: str) -> bool:
        """Remove a planner."""
        if name in self.planners:
            del self.planners[name]
            return True
        return False

    def set_executor(self, executor: Executor) -> None:
        """Set the executor."""
        self.executor = executor

    # -------------------------------------------------------------------------
    # Core Loop
    # -------------------------------------------------------------------------

    async def run_cycle(self, context: Dict[str, Any]) -> OODACycleResult:
        """
        Run a complete OODA cycle.
        
        Args:
            context: Current context/state
            
        Returns:
            OODACycleResult with situation, selected plan, and execution result
        """
        async with self._lock:
            cycle_id = f"cycle_{self.cycle_count}_{uuid.uuid4().hex[:8]}"
            self.cycle_count += 1
            cycle_start = time.perf_counter()

            result = OODACycleResult(cycle_id=cycle_id, phase=LoopPhase.OBSERVE)

            try:
                # Phase 1: OBSERVE - Collect sensor readings
                readings = await self._observe(context)
                
                # Phase 2: ORIENT - Assess situation
                result.phase = LoopPhase.ORIENT
                situation = await self._orient(readings, context)
                result.situation = situation

                # Phase 3: DECIDE - Generate and select plan
                result.phase = LoopPhase.DECIDE
                selected_plan = await self._decide(situation, context)
                result.selected_plan = selected_plan

                # Phase 4: ACT - Execute plan
                result.phase = LoopPhase.ACT
                if selected_plan and self.executor:
                    execution_result = await self._act(selected_plan, context)
                    result.execution_result = execution_result
                else:
                    result.execution_result = ExecutionResult(
                        plan_id=selected_plan.plan_id if selected_plan else "none",
                        success=False,
                        output=None,
                        error="No executor set or no plan selected"
                    )

            except Exception as e:
                result.execution_result = ExecutionResult(
                    plan_id="error",
                    success=False,
                    output=None,
                    error=str(e)
                )

            result.duration_ms = (time.perf_counter() - cycle_start) * 1000
            self.history.append(result)

            # Callback
            if self.on_cycle_complete:
                if asyncio.iscoroutinefunction(self.on_cycle_complete):
                    await self.on_cycle_complete(result)
                else:
                    self.on_cycle_complete(result)

            return result

    async def _observe(self, context: Dict[str, Any]) -> List[SensorReading]:
        """Phase 1: Observe - read all sensors."""
        if not self.sensors:
            return [SensorReading(
                sensor_id="default",
                timestamp=time.time(),
                data=context,
                confidence=1.0
            )]

        if self.enable_parallel_orient:
            tasks = [sensor.read(context) for sensor in self.sensors.values()]
            readings = await asyncio.gather(*tasks, return_exceptions=True)
            # Filter out exceptions
            valid_readings = []
            for i, r in enumerate(readings):
                if isinstance(r, Exception):
                    # Log error but continue
                    continue
                valid_readings.append(r)
            return valid_readings
        else:
            readings = []
            for sensor in self.sensors.values():
                try:
                    reading = await sensor.read(context)
                    readings.append(reading)
                except Exception:
                    continue
            return readings

    async def _orient(self, readings: List[SensorReading], context: Dict[str, Any]) -> Situation:
        """Phase 2: Orient - assess situation using orienters."""
        if not self.orienters:
            # Default orientation
            return Situation(
                assessment="No orienters configured, using raw context",
                confidence=0.5,
                key_factors=list(context.keys()),
                metadata={"readings_count": len(readings)}
            )

        if self.enable_parallel_orient:
            tasks = [orienter.orient(readings, context) for orienter in self.orienters.values()]
            situations = await asyncio.gather(*tasks, return_exceptions=True)
            valid_situations = [s for s in situations if not isinstance(s, Exception)]
        else:
            valid_situations = []
            for orienter in self.orienters.values():
                try:
                    situation = await orienter.orient(readings, context)
                    valid_situations.append(situation)
                except Exception:
                    continue

        if not valid_situations:
            return Situation(
                assessment="All orienters failed",
                confidence=0.1,
                key_factors=[]
            )

        # Fuse situations (weighted by confidence)
        return self._fuse_situations(valid_situations)

    def _fuse_situations(self, situations: List[Situation]) -> Situation:
        """Fuse multiple situation assessments."""
        if len(situations) == 1:
            return situations[0]

        # Weight by confidence
        total_confidence = sum(s.confidence for s in situations)
        if total_confidence == 0:
            return situations[0]

        # Combine assessments
        fused_assessment = "; ".join(
            f"[{s.confidence:.2f}] {s.assessment}" for s in situations
        )

        # Combine factors
        all_factors = []
        all_threats = []
        all_opportunities = []
        for s in situations:
            all_factors.extend(s.key_factors)
            all_threats.extend(s.threats)
            all_opportunities.extend(s.opportunities)

        # Deduplicate
        key_factors = list(dict.fromkeys(all_factors))
        threats = list(dict.fromkeys(all_threats))
        opportunities = list(dict.fromkeys(all_opportunities))

        # Weighted confidence
        weighted_confidence = sum(
            s.confidence * s.confidence for s in situations
        ) / total_confidence

        return Situation(
            assessment=fused_assessment,
            confidence=weighted_confidence,
            key_factors=key_factors,
            threats=threats,
            opportunities=opportunities,
            metadata={
                "source_count": len(situations),
                "sources": [f"{s.confidence:.2f}:{s.assessment[:50]}" for s in situations]
            }
        )

    async def _decide(self, situation: Situation, context: Dict[str, Any]) -> Optional[Plan]:
        """Phase 3: Decide - generate and select plan."""
        if not self.planners:
            return None

        # Generate plans from all planners
        all_plans = []
        for planner in self.planners.values():
            try:
                plans = await planner.generate_plans(situation, context)
                all_plans.extend(plans)
            except Exception:
                continue

        if not all_plans:
            return None

        # Select best plan using first planner's selection logic
        # (In practice, could have a meta-selector)
        selector = next(iter(self.planners.values()))
        return await selector.select_plan(all_plans, situation, context)

    async def _act(self, plan: Plan, context: Dict[str, Any]) -> ExecutionResult:
        """Phase 4: Act - execute plan."""
        if not self.executor:
            return ExecutionResult(
                plan_id=plan.plan_id,
                success=False,
                output=None,
                error="No executor configured"
            )

        # Check preconditions
        for precondition in plan.preconditions:
            if not precondition(context):
                return ExecutionResult(
                    plan_id=plan.plan_id,
                    success=False,
                    output=None,
                    error=f"Precondition failed: {precondition}"
                )

        return await self.executor.execute(plan, context)

    # -------------------------------------------------------------------------
    # Monitoring & History
    # -------------------------------------------------------------------------

    async def run_continuous(
        self,
        context: Dict[str, Any],
        interval_ms: float = 1000.0,
        max_cycles: Optional[int] = None,
        stop_condition: Optional[Callable[[OODACycleResult], bool]] = None,
    ) -> List[OODACycleResult]:
        """Run OODA loop continuously."""
        results = []
        cycle = 0

        while max_cycles is None or cycle < max_cycles:
            result = await self.run_cycle(context)
            results.append(result)

            if stop_condition and stop_condition(result):
                break

            # Update context with execution result
            if result.execution_result and result.execution_result.success:
                context.update(result.execution_result.output or {})

            await asyncio.sleep(interval_ms / 1000.0)
            cycle += 1

        return results

    def get_history(self, last_n: Optional[int] = None) -> List[OODACycleResult]:
        """Get cycle history."""
        if last_n:
            return self.history[-last_n:]
        return self.history

    def get_metrics(self) -> Dict[str, Any]:
        """Get loop metrics."""
        if not self.history:
            return {"cycles": 0}

        successful = sum(1 for r in self.history if r.execution_result and r.execution_result.success)
        total_time = sum(r.duration_ms for r in self.history)

        return {
            "cycles": len(self.history),
            "successful": successful,
            "success_rate": successful / len(self.history),
            "avg_cycle_time_ms": total_time / len(self.history),
            "total_time_ms": total_time,
            "sensors": len(self.sensors),
            "orienters": len(self.orienters),
            "planners": len(self.planners),
            "has_executor": self.executor is not None,
        }

    def clear_history(self) -> None:
        """Clear cycle history."""
        self.history.clear()


# -------------------------------------------------------------------------
# Built-in Implementations
# -------------------------------------------------------------------------

class SimpleSensor(Sensor):
    """Simple sensor that reads from context."""

    def __init__(self, sensor_id: str, keys: List[str]):
        self._sensor_id = sensor_id
        self.keys = keys

    @property
    def sensor_id(self) -> str:
        return self._sensor_id

    async def read(self, context: Dict[str, Any]) -> SensorReading:
        data = {k: context.get(k) for k in self.keys if k in context}
        return SensorReading(
            sensor_id=self._sensor_id,
            timestamp=time.time(),
            data=data,
            confidence=1.0 if data else 0.0
        )


class LLMOrienter(Orienter):
    """LLM-based situation assessment."""

    def __init__(
        self,
        name: str,
        llm_callable: Callable[[str], str],
        system_prompt: Optional[str] = None,
    ):
        self._name = name
        self.llm_callable = llm_callable
        self.system_prompt = system_prompt or (
            "You are a situation assessment engine. "
            "Analyze sensor readings and context to produce a structured situation assessment. "
            "Output JSON with: assessment, confidence (0-1), key_factors[], threats[], opportunities[]"
        )

    @property
    def name(self) -> str:
        return self._name

    async def orient(self, readings: List[SensorReading], context: Dict[str, Any]) -> Situation:
        prompt = f"""{self.system_prompt}

Sensor Readings:
{readings}

Context:
{context}

Provide assessment as JSON."""

        response = await asyncio.to_thread(self.llm_callable, prompt)
        import json
        try:
            data = json.loads(response)
            return Situation(
                assessment=data.get("assessment", "Unknown"),
                confidence=data.get("confidence", 0.5),
                key_factors=data.get("key_factors", []),
                threats=data.get("threats", []),
                opportunities=data.get("opportunities", []),
                metadata={"raw_response": response}
            )
        except Exception:
            return Situation(
                assessment="Failed to parse LLM response",
                confidence=0.1,
                key_factors=[],
                metadata={"raw_response": response}
            )


class SimplePlanner(Planner):
    """Simple rule-based planner."""

    def __init__(
        self,
        name: str,
        plan_templates: Dict[str, Plan],
        selection_strategy: str = "highest_priority",
    ):
        self._name = name
        self.plan_templates = plan_templates
        self.selection_strategy = selection_strategy

    @property
    def name(self) -> str:
        return self._name

    async def generate_plans(self, situation: Situation, context: Dict[str, Any]) -> List[Plan]:
        plans = []
        for template in self.plan_templates.values():
            # Check if plan is applicable
            applicable = True
            for precondition in template.preconditions:
                if not precondition(context):
                    applicable = False
                    break
            if applicable:
                # Create instance with new ID
                plan = Plan(
                    plan_id=f"{template.name}_{uuid.uuid4().hex[:8]}",
                    name=template.name,
                    steps=template.steps.copy(),
                    estimated_cost=template.estimated_cost,
                    estimated_time_ms=template.estimated_time_ms,
                    priority=template.priority,
                    preconditions=template.preconditions.copy(),
                    metadata=template.metadata.copy(),
                )
                plans.append(plan)
        return plans

    async def select_plan(self, plans: List[Plan], situation: Situation, context: Dict[str, Any]) -> Optional[Plan]:
        if not plans:
            return None

        if self.selection_strategy == "highest_priority":
            return max(plans, key=lambda p: p.priority)
        elif self.selection_strategy == "lowest_cost":
            return min(plans, key=lambda p: p.estimated_cost)
        elif self.selection_strategy == "fastest":
            return min(plans, key=lambda p: p.estimated_time_ms)
        elif self.selection_strategy == "confidence_weighted":
            # Weight by situation confidence
            return max(plans, key=lambda p: p.priority * situation.confidence)
        return plans[0]


class SimpleExecutor(Executor):
    """Simple plan executor."""

    def __init__(
        self,
        name: str,
        step_executors: Dict[str, Callable[[Dict[str, Any], Dict[str, Any]], Any]],
    ):
        self._name = name
        self.step_executors = step_executors

    @property
    def name(self) -> str:
        return self._name

    async def execute(self, plan: Plan, context: Dict[str, Any]) -> ExecutionResult:
        start_time = time.perf_counter()
        outputs = []

        for i, step in enumerate(plan.steps):
            step_type = step.get("type")
            step_params = step.get("params", {})

            if step_type not in self.step_executors:
                return ExecutionResult(
                    plan_id=plan.plan_id,
                    success=False,
                    output={"completed_steps": outputs},
                    error=f"Unknown step type: {step_type}",
                    duration_ms=(time.perf_counter() - start_time) * 1000,
                )

            try:
                executor = self.step_executors[step_type]
                if asyncio.iscoroutinefunction(executor):
                    result = await executor(step_params, context)
                else:
                    result = await asyncio.to_thread(executor, step_params, context)
                outputs.append({"step": i, "type": step_type, "result": result})
                context.update(result if isinstance(result, dict) else {"result": result})
            except Exception as e:
                return ExecutionResult(
                    plan_id=plan.plan_id,
                    success=False,
                    output={"completed_steps": outputs},
                    error=f"Step {i} ({step_type}) failed: {e}",
                    duration_ms=(time.perf_counter() - start_time) * 1000,
                )

        return ExecutionResult(
            plan_id=plan.plan_id,
            success=True,
            output={"steps": outputs, "final_context": context},
            duration_ms=(time.perf_counter() - start_time) * 1000,
        )

    async def monitor(self, plan: Plan, context: Dict[str, Any]) -> ExecutionResult:
        """Monitor long-running plan (same as execute for now)."""
        return await self.execute(plan, context)


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_default_ooda_loop(
    llm_callable: Optional[Callable[[str], str]] = None,
    **kwargs,
) -> OODALoop:
    """Create an OODA loop with default components."""
    loop = OODALoop(**kwargs)

    # Add default sensor
    loop.add_sensor(SimpleSensor("context_sensor", ["task", "goal", "state", "environment"]))

    if llm_callable:
        loop.add_orienter(LLMOrienter("llm_orienter", llm_callable))

    return loop


if __name__ == "__main__":
    # Demo
    import asyncio

    async def demo():
        print("OODA Loop Demo")
        print("="*60)

        # Create loop
        loop = OODALoop()

        # Add sensor
        loop.add_sensor(SimpleSensor("env_sensor", ["temperature", "pressure", "task"]))

        # Add orienter (mock)
        class MockOrienter(Orienter):
            @property
            def name(self):
                return "mock"

            async def orient(self, readings, context):
                return Situation(
                    assessment=f"Environment: temp={context.get('temperature')}, task={context.get('task')}",
                    confidence=0.9,
                    key_factors=["temperature", "task"],
                    opportunities=["optimize"] if context.get("temperature", 0) > 50 else []
                )

        loop.add_orienter(MockOrienter())

        # Add planner
        plan_template = Plan(
            plan_id="",
            name="cool_down",
            steps=[{"type": "reduce_power", "params": {"factor": 0.5}}],
            estimated_cost=10.0,
            estimated_time_ms=1000,
            priority=5,
            preconditions=[lambda ctx: ctx.get("temperature", 0) > 50]
        )
        loop.add_planner(SimplePlanner("thermal_planner", {"cool_down": plan_template}))

        # Add executor
        def reduce_power(params, ctx):
            ctx["temperature"] = ctx.get("temperature", 100) * params["factor"]
            return {"new_temp": ctx["temperature"]}

        loop.set_executor(SimpleExecutor("thermal_exec", {"reduce_power": reduce_power}))

        # Run cycle
        context = {"temperature": 75, "pressure": 1013, "task": "compute"}
        result = await loop.run_cycle(context)
        print(f"Cycle: {result.cycle_id}")
        print(f"Situation: {result.situation.assessment}")
        print(f"Plan: {result.selected_plan.name if result.selected_plan else 'None'}")
        print(f"Execution: {result.execution_result.success}")
        print(f"Output: {result.execution_result.output}")
        print(f"Duration: {result.duration_ms:.1f}ms")

        print("\nMetrics:", loop.get_metrics())

    asyncio.run(demo())