"""
P18-T2: HTN Planner - Hierarchical Task Network (SHOP2-style)

Hierarchical Task Network planner with:
- Methods (decomposition rules)
- Operators (primitive actions)
- State variables
- Goal decomposition
- Plan generation and execution

API:
- plan(goal, state) -> plan
- execute(plan, state) -> new_state
"""

from __future__ import annotations

import abc
import copy
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from collections import defaultdict
from enum import Enum


class TaskType(Enum):
    """Task types in HTN."""
    PRIMITIVE = "primitive"      # Operator (executable action)
    COMPOUND = "compound"        # Method (decomposable)
    GOAL = "goal"                # Goal task


@dataclass
class State:
    """World state with variables."""
    variables: Dict[str, Any] = field(default_factory=dict)
    facts: Set[Tuple] = field(default_factory=set)  # Ground atoms

    def get(self, key: str, default: Any = None) -> Any:
        return self.variables.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.variables[key] = value

    def update(self, other: Dict[str, Any]) -> None:
        self.variables.update(other)

    def has_fact(self, predicate: str, *args) -> bool:
        return (predicate, args) in self.facts

    def add_fact(self, predicate: str, *args) -> None:
        self.facts.add((predicate, args))

    def remove_fact(self, predicate: str, *args) -> None:
        self.facts.discard((predicate, args))

    def clone(self) -> 'State':
        new_state = State()
        new_state.variables = self.variables.copy()
        new_state.facts = self.facts.copy()
        return new_state

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, State):
            return False
        return self.variables == other.variables and self.facts == other.facts

    def __hash__(self) -> int:
        return hash((frozenset(self.variables.items()), frozenset(self.facts)))


@dataclass
class Task:
    """A task in the HTN."""
    name: str
    task_type: TaskType
    parameters: List[Any] = field(default_factory=list)
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def __str__(self) -> str:
        params = ", ".join(str(p) for p in self.parameters)
        return f"{self.name}({params})"

    def __repr__(self) -> str:
        return f"Task({self.name}, {self.task_type.value}, {self.parameters})"


@dataclass
class Operator:
    """Primitive operator (executable action)."""
    name: str
    parameters: List[str]  # Parameter names
    preconditions: List[Callable[[State], bool]] = field(default_factory=list)
    effects: List[Callable[[State], None]] = field(default_factory=list)
    cost: float = 1.0
    duration_ms: float = 0.0

    def is_applicable(self, state: State, args: List[Any]) -> bool:
        """Check if operator can be applied."""
        for precond in self.preconditions:
            if not precond(state):
                return False
        return True

    def apply(self, state: State, args: List[Any]) -> State:
        """Apply operator effects to state."""
        new_state = state.clone()
        for effect in self.effects:
            effect(new_state)
        return new_state


@dataclass
class Method:
    """Decomposition method for compound tasks."""
    name: str
    task_name: str  # The compound task this method decomposes
    parameters: List[str]  # Parameter names
    preconditions: List[Callable[[State], bool]] = field(default_factory=list)
    subtasks: List[Task] = field(default_factory=list)  # Ordered subtasks
    cost: float = 0.0

    def is_applicable(self, state: State, args: List[Any]) -> bool:
        """Check if method can be applied."""
        for precond in self.preconditions:
            if not precond(state):
                return False
        return True


@dataclass
class Plan:
    """Generated plan (sequence of primitive tasks)."""
    plan_id: str
    tasks: List[Task]  # Primitive tasks in execution order
    total_cost: float
    total_duration_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.tasks)

    def __str__(self) -> str:
        return f"Plan({self.plan_id}: {len(self.tasks)} tasks, cost={self.total_cost:.1f})"


@dataclass
class ExecutionResult:
    """Result of plan execution."""
    success: bool
    final_state: State
    executed_tasks: List[Task]
    failed_task: Optional[Task] = None
    error: Optional[str] = None
    total_time_ms: float = 0.0


class HTNPlanner:
    """
    Hierarchical Task Network Planner (SHOP2-style).
    
    Features:
    - Methods for task decomposition
    - Operators for primitive actions
    - State variables and facts
    - Goal decomposition with backtracking
    - Cost-based plan selection
    
    API:
    - plan(goal, state) -> Plan
    - execute(plan, state) -> ExecutionResult
    """

    def __init__(
        self,
        max_depth: int = 50,
        max_plans: int = 100,
        timeout_ms: float = 30000.0,
        heuristic: Optional[Callable[[State, Task], float]] = None,
    ):
        self.max_depth = max_depth
        self.max_plans = max_plans
        self.timeout_ms = timeout_ms
        self.heuristic = heuristic

        self.operators: Dict[str, Operator] = {}
        self.methods: Dict[str, List[Method]] = defaultdict(list)
        self._task_counter = 0

    # -------------------------------------------------------------------------
    # Registration API
    # -------------------------------------------------------------------------

    def add_operator(self, operator: Operator) -> None:
        """Register a primitive operator."""
        self.operators[operator.name] = operator

    def add_method(self, method: Method) -> None:
        """Register a decomposition method."""
        self.methods[method.task_name].append(method)
        # Sort by cost (prefer cheaper methods)
        self.methods[method.task_name].sort(key=lambda m: m.cost)

    def remove_operator(self, name: str) -> bool:
        if name in self.operators:
            del self.operators[name]
            return True
        return False

    def remove_method(self, task_name: str, method_name: str) -> bool:
        if task_name in self.methods:
            self.methods[task_name] = [
                m for m in self.methods[task_name] if m.name != method_name
            ]
            return True
        return False

    # -------------------------------------------------------------------------
    # Planning
    # -------------------------------------------------------------------------

    def plan(
        self,
        goal: Union[Task, List[Task], str],
        initial_state: State,
    ) -> Optional[Plan]:
        """
        Generate a plan to achieve goal from initial state.
        
        Args:
            goal: Goal task(s) - Task, list of Tasks, or task name string
            initial_state: Starting world state
            
        Returns:
            Plan if found, None otherwise
        """
        start_time = time.perf_counter()

        # Convert goal to task list
        if isinstance(goal, str):
            goal_tasks = [Task(name=goal, task_type=TaskType.GOAL)]
        elif isinstance(goal, Task):
            goal_tasks = [goal]
        else:
            goal_tasks = list(goal)

        # Convert goal tasks to compound tasks for planning
        planning_tasks = []
        for g in goal_tasks:
            if g.task_type == TaskType.GOAL:
                planning_tasks.append(Task(
                    name=g.name,
                    task_type=TaskType.COMPOUND,
                    parameters=g.parameters,
                ))
            else:
                planning_tasks.append(g)

        # Search for plan
        self._task_counter = 0
        plans_found: List[Plan] = []

        def search(tasks: List[Task], state: State, depth: int, partial_plan: List[Task]) -> bool:
            """Recursive depth-first search with backtracking."""
            nonlocal plans_found

            # Check timeout
            if (time.perf_counter() - start_time) * 1000 > self.timeout_ms:
                return False

            # Check depth limit
            if depth > self.max_depth:
                return False

            # Check plan limit
            if len(plans_found) >= self.max_plans:
                return False

            if not tasks:
                # Found complete plan
                plan = Plan(
                    plan_id=f"plan_{uuid.uuid4().hex[:8]}",
                    tasks=partial_plan.copy(),
                    total_cost=sum(
                        self.operators[t.name].cost
                        for t in partial_plan
                        if t.name in self.operators
                    ),
                    total_duration_ms=sum(
                        self.operators[t.name].duration_ms
                        for t in partial_plan
                        if t.name in self.operators
                    ),
                )
                plans_found.append(plan)
                return True

            # Get first task
            current_task = tasks[0]
            remaining_tasks = tasks[1:]

            if current_task.task_type == TaskType.PRIMITIVE:
                # Try to apply operator
                operator = self.operators.get(current_task.name)
                if operator and operator.is_applicable(state, current_task.parameters):
                    new_state = operator.apply(state, current_task.parameters)
                    partial_plan.append(current_task)
                    if search(remaining_tasks, new_state, depth + 1, partial_plan):
                        return True
                    partial_plan.pop()
                return False

            elif current_task.task_type == TaskType.COMPOUND:
                # Try each method
                methods = self.methods.get(current_task.name, [])
                for method in methods:
                    if method.is_applicable(state, current_task.parameters):
                        # Create subtasks with substituted parameters
                        subtasks = self._instantiate_subtasks(method, current_task.parameters)
                        # Prepend subtasks to remaining tasks
                        new_tasks = subtasks + remaining_tasks
                        if search(new_tasks, state, depth + 1, partial_plan):
                            return True
                return False

            return False

        search(planning_tasks, initial_state, 0, [])

        if not plans_found:
            return None

        # Select best plan (lowest cost)
        best_plan = min(plans_found, key=lambda p: p.total_cost)
        return best_plan

    def _instantiate_subtasks(self, method: Method, args: List[Any]) -> List[Task]:
        """Instantiate method subtasks with actual parameters."""
        # Create parameter mapping
        param_map = dict(zip(method.parameters, args))

        subtasks = []
        for subtask in method.subtasks:
            # Substitute parameters in subtask
            new_params = []
            for param in subtask.parameters:
                if isinstance(param, str) and param in param_map:
                    new_params.append(param_map[param])
                else:
                    new_params.append(param)

            new_task = Task(
                name=subtask.name,
                task_type=subtask.task_type,
                parameters=new_params,
            )
            subtasks.append(new_task)

        return subtasks

    # -------------------------------------------------------------------------
    # Execution
    # -------------------------------------------------------------------------

    def execute(
        self,
        plan: Plan,
        initial_state: State,
        step_callback: Optional[Callable[[Task, State], Any]] = None,
    ) -> ExecutionResult:
        """
        Execute a plan from initial state.
        
        Args:
            plan: Plan to execute
            initial_state: Starting state
            step_callback: Optional callback after each step (task, new_state)
            
        Returns:
            ExecutionResult with final state and execution info
        """
        start_time = time.perf_counter()
        current_state = initial_state.clone()
        executed = []

        for task in plan.tasks:
            operator = self.operators.get(task.name)
            if not operator:
                return ExecutionResult(
                    success=False,
                    final_state=current_state,
                    executed_tasks=executed,
                    failed_task=task,
                    error=f"No operator for task: {task.name}",
                    total_time_ms=(time.perf_counter() - start_time) * 1000,
                )

            if not operator.is_applicable(current_state, task.parameters):
                return ExecutionResult(
                    success=False,
                    final_state=current_state,
                    executed_tasks=executed,
                    failed_task=task,
                    error=f"Preconditions not met for: {task.name}",
                    total_time_ms=(time.perf_counter() - start_time) * 1000,
                )

            # Execute operator
            current_state = operator.apply(current_state, task.parameters)
            executed.append(task)

            if step_callback:
                step_callback(task, current_state)

        return ExecutionResult(
            success=True,
            final_state=current_state,
            executed_tasks=executed,
            total_time_ms=(time.perf_counter() - start_time) * 1000,
        )

    async def execute_async(
        self,
        plan: Plan,
        initial_state: State,
        step_callback: Optional[Callable[[Task, State], Any]] = None,
        executor_map: Optional[Dict[str, Callable]] = None,
    ) -> ExecutionResult:
        """Async execution with custom executors."""
        start_time = time.perf_counter()
        current_state = initial_state.clone()
        executed = []

        for task in plan.tasks:
            # Use custom executor if provided
            if executor_map and task.name in executor_map:
                executor = executor_map[task.name]
                try:
                    if asyncio.iscoroutinefunction(executor):
                        result = await executor(task.parameters, current_state)
                    else:
                        result = await asyncio.to_thread(executor, task.parameters, current_state)
                    if isinstance(result, State):
                        current_state = result
                    elif isinstance(result, dict):
                        current_state.update(result)
                except Exception as e:
                    return ExecutionResult(
                        success=False,
                        final_state=current_state,
                        executed_tasks=executed,
                        failed_task=task,
                        error=f"Executor failed: {e}",
                        total_time_ms=(time.perf_counter() - start_time) * 1000,
                    )
            else:
                # Use built-in operator
                operator = self.operators.get(task.name)
                if not operator or not operator.is_applicable(current_state, task.parameters):
                    return ExecutionResult(
                        success=False,
                        final_state=current_state,
                        executed_tasks=executed,
                        failed_task=task,
                        error=f"Cannot execute: {task.name}",
                        total_time_ms=(time.perf_counter() - start_time) * 1000,
                    )
                current_state = operator.apply(current_state, task.parameters)

            executed.append(task)
            if step_callback:
                if asyncio.iscoroutinefunction(step_callback):
                    await step_callback(task, current_state)
                else:
                    step_callback(task, current_state)

        return ExecutionResult(
            success=True,
            final_state=current_state,
            executed_tasks=executed,
            total_time_ms=(time.perf_counter() - start_time) * 1000,
        )

    # -------------------------------------------------------------------------
    # Inspection
    # -------------------------------------------------------------------------

    def get_methods_for_task(self, task_name: str) -> List[Method]:
        """Get all methods for a compound task."""
        return self.methods.get(task_name, [])

    def get_operator(self, name: str) -> Optional[Operator]:
        """Get an operator by name."""
        return self.operators.get(name)

    def list_tasks(self) -> Dict[str, List[str]]:
        """List all known tasks and their types."""
        result = {"primitive": [], "compound": []}
        for name in self.operators:
            result["primitive"].append(name)
        for name in self.methods:
            result["compound"].append(name)
        return result

    def validate(self) -> List[str]:
        """Validate planner consistency."""
        issues = []

        # Check methods reference valid subtasks
        for task_name, methods in self.methods.items():
            for method in methods:
                for subtask in method.subtasks:
                    if subtask.task_type == TaskType.PRIMITIVE:
                        if subtask.name not in self.operators:
                            issues.append(
                                f"Method {method.name} references unknown operator: {subtask.name}"
                            )
                    elif subtask.task_type == TaskType.COMPOUND:
                        if subtask.name not in self.methods:
                            issues.append(
                                f"Method {method.name} references unknown compound task: {subtask.name}"
                            )

        # Check for cycles in method decomposition
        visited = set()
        rec_stack = set()

        def check_cycles(task_name: str) -> bool:
            if task_name in rec_stack:
                return True
            if task_name in visited:
                return False

            visited.add(task_name)
            rec_stack.add(task_name)

            for method in self.methods.get(task_name, []):
                for subtask in method.subtasks:
                    if subtask.task_type == TaskType.COMPOUND:
                        if check_cycles(subtask.name):
                            return True

            rec_stack.remove(task_name)
            return False

        for task_name in self.methods:
            if check_cycles(task_name):
                issues.append(f"Cycle detected in methods for: {task_name}")

        return issues


# -------------------------------------------------------------------------
# Convenience Builders
# -------------------------------------------------------------------------

class HTNBuilder:
    """Fluent builder for HTN domains."""

    def __init__(self, planner: Optional[HTNPlanner] = None):
        self.planner = planner or HTNPlanner()

    def operator(
        self,
        name: str,
        params: List[str],
        preconditions: List[Callable[[State], bool]] = None,
        effects: List[Callable[[State], None]] = None,
        cost: float = 1.0,
        duration_ms: float = 0.0,
    ) -> 'HTNBuilder':
        """Add an operator."""
        op = Operator(
            name=name,
            parameters=params,
            preconditions=preconditions or [],
            effects=effects or [],
            cost=cost,
            duration_ms=duration_ms,
        )
        self.planner.add_operator(op)
        return self

    def method(
        self,
        name: str,
        task_name: str,
        params: List[str],
        subtasks: List[Task],
        preconditions: List[Callable[[State], bool]] = None,
        cost: float = 0.0,
    ) -> 'HTNBuilder':
        """Add a method."""
        m = Method(
            name=name,
            task_name=task_name,
            parameters=params,
            preconditions=preconditions or [],
            subtasks=subtasks,
            cost=cost,
        )
        self.planner.add_method(m)
        return self

    def build(self) -> HTNPlanner:
        """Return the built planner."""
        return self.planner


# -------------------------------------------------------------------------
# Example Domain: Block World
# -------------------------------------------------------------------------

def create_block_world_planner() -> HTNPlanner:
    """Create a classic block world HTN planner."""
    builder = HTNBuilder()

    # State predicates: on(X,Y), clear(X), holding(X), handempty()

    # Operators
    builder.operator(
        "pickup",
        ["x", "y"],
        preconditions=[
            lambda s: s.has_fact("on", "x", "y"),
            lambda s: s.has_fact("clear", "x"),
            lambda s: s.has_fact("handempty"),
        ],
        effects=[
            lambda s: s.remove_fact("on", "x", "y"),
            lambda s: s.remove_fact("clear", "x"),
            lambda s: s.remove_fact("handempty"),
            lambda s: s.add_fact("holding", "x"),
            lambda s: s.add_fact("clear", "y"),
        ],
        cost=1.0,
    )

    builder.operator(
        "putdown",
        ["x", "y"],
        preconditions=[
            lambda s: s.has_fact("holding", "x"),
            lambda s: s.has_fact("clear", "y"),
        ],
        effects=[
            lambda s: s.remove_fact("holding", "x"),
            lambda s: s.remove_fact("clear", "y"),
            lambda s: s.add_fact("on", "x", "y"),
            lambda s: s.add_fact("clear", "x"),
            lambda s: s.add_fact("handempty"),
        ],
        cost=1.0,
    )

    builder.operator(
        "unstack",
        ["x", "y"],
        preconditions=[
            lambda s: s.has_fact("on", "x", "y"),
            lambda s: s.has_fact("clear", "x"),
            lambda s: s.has_fact("handempty"),
        ],
        effects=[
            lambda s: s.remove_fact("on", "x", "y"),
            lambda s: s.remove_fact("clear", "x"),
            lambda s: s.remove_fact("handempty"),
            lambda s: s.add_fact("holding", "x"),
            lambda s: s.add_fact("clear", "y"),
        ],
        cost=1.0,
    )

    builder.operator(
        "stack",
        ["x", "y"],
        preconditions=[
            lambda s: s.has_fact("holding", "x"),
            lambda s: s.has_fact("clear", "y"),
        ],
        effects=[
            lambda s: s.remove_fact("holding", "x"),
            lambda s: s.remove_fact("clear", "y"),
            lambda s: s.add_fact("on", "x", "y"),
            lambda s: s.add_fact("clear", "x"),
            lambda s: s.add_fact("handempty"),
        ],
        cost=1.0,
    )

    # Methods for "move" compound task
    builder.method(
        "move_direct",
        "move",
        ["x", "y", "z"],
        subtasks=[
            Task("unstack", TaskType.PRIMITIVE, ["x", "y"]),
            Task("stack", TaskType.PRIMITIVE, ["x", "z"]),
        ],
        preconditions=[
            lambda s: s.has_fact("on", "x", "y"),
            lambda s: s.has_fact("clear", "x"),
            lambda s: s.has_fact("clear", "z"),
            lambda s: s.has_fact("handempty"),
        ],
    )

    builder.method(
        "move_via_table",
        "move",
        ["x", "y", "z"],
        subtasks=[
            Task("unstack", TaskType.PRIMITIVE, ["x", "y"]),
            Task("putdown", TaskType.PRIMITIVE, ["x", "table"]),
            Task("pickup", TaskType.PRIMITIVE, ["x", "table"]),
            Task("stack", TaskType.PRIMITIVE, ["x", "z"]),
        ],
        preconditions=[
            lambda s: s.has_fact("on", "x", "y"),
            lambda s: s.has_fact("clear", "x"),
            lambda s: s.has_fact("clear", "z"),
            lambda s: s.has_fact("handempty"),
            lambda s: s.has_fact("clear", "table"),
        ],
        cost=2.0,  # More expensive
    )

    return builder.build()


# -------------------------------------------------------------------------
# Demo
# -------------------------------------------------------------------------

if __name__ == "__main__":
    print("HTN Planner Demo - Block World")
    print("="*60)

    planner = create_block_world_planner()

    # Validate
    issues = planner.validate()
    if issues:
        print("Validation issues:", issues)

    # Initial state: A on B, B on table, C on table, all clear, hand empty
    state = State()
    state.add_fact("on", "A", "B")
    state.add_fact("on", "B", "table")
    state.add_fact("on", "C", "table")
    state.add_fact("clear", "A")
    state.add_fact("clear", "C")
    state.add_fact("clear", "table")
    state.add_fact("handempty")

    # Goal: move A onto C
    goal = Task("move", TaskType.GOAL, ["A", "B", "C"])

    print(f"Initial state facts: {state.facts}")
    print(f"Goal: {goal}")

    plan = planner.plan(goal, state)
    if plan:
        print(f"\nFound plan: {plan}")
        for i, task in enumerate(plan.tasks):
            print(f"  {i+1}. {task}")

        # Execute
        result = planner.execute(plan, state)
        print(f"\nExecution: {'Success' if result.success else 'Failed'}")
        print(f"Final facts: {result.final_state.facts}")
        print(f"Time: {result.total_time_ms:.1f}ms")
    else:
        print("\nNo plan found!")

    print("\nKnown tasks:", planner.list_tasks())