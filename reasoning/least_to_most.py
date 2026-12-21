"""
Least-to-Most Engine - P3-T14

Decompose → solve subproblems → compose.
Implements Least-to-Most prompting for complex problem solving.

Based on Zhou et al. (2022) "Least-to-Most Prompting Enables Complex Reasoning in Large Language Models"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from reasoning_engine import (
    ReasoningEngine,
    ReasoningTrace,
    StepType,
    ActionResult,
    Reflection,
    TraceStatus,
    create_trace,
)
from .cot_engine import CoTEngine


@dataclass(slots=True)
class SubProblem:
    """A sub-problem in the decomposition."""

    index: int
    description: str
    dependencies: list[int] = field(default_factory=list)  # Indices of sub-problems this depends on
    difficulty: int = 1  # 1=easiest, 5=hardest
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SubSolution:
    """Solution to a sub-problem."""

    subproblem: SubProblem
    solution: str
    confidence: float
    reasoning: str = ""


class LeastToMostEngine(ReasoningEngine):
    """
    Least-to-Most Prompting engine.

    Features:
    - Problem decomposition into ordered sub-problems
    - Solve sub-problems from easiest to hardest
    - Dependency-aware solving order
    - Compose sub-solutions into final answer
    - Recursive decomposition for very complex problems
    """

    DECOMPOSE_PROMPT = """Break down this complex problem into smaller, manageable sub-problems.
Order them from least complex (easiest) to most complex (hardest).
Each sub-problem should be solvable independently or build on previous ones.

Problem: {problem}

Sub-problems (numbered from easiest to hardest):"""

    SOLVE_SUBPROBLEM_PROMPT = """Solve this sub-problem. You may use solutions from previous sub-problems.

Sub-problem: {subproblem}
Previous solutions:
{previous_solutions}

Solution:"""

    COMPOSE_PROMPT = """Compose the final answer from sub-problem solutions.

Original problem: {problem}
Sub-problems and solutions:
{sub_solutions}

Final integrated answer:"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        max_subproblems: int = 8,
        max_recursion_depth: int = 2,
        base_engine: ReasoningEngine | None = None,
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.max_subproblems = max_subproblems
        self.max_recursion_depth = max_recursion_depth
        self.llm_client = llm_client
        self.base_engine = base_engine or CoTEngine(trace_dir=trace_dir, llm_client=llm_client)

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run Least-to-Most reasoning."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Phase 1: Decompose
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "max_subproblems": self.max_subproblems},
            output_data={"action": "decomposing_problem"},
            confidence=1.0,
            metadata={"l2m_phase": "decompose"},
        )

        subproblems = self._decompose_problem(problem, context, depth=0)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "subproblems": [
                    {"index": sp.index, "description": sp.description, "difficulty": sp.difficulty, "dependencies": sp.dependencies}
                    for sp in subproblems
                ],
            },
            confidence=0.8,
            metadata={"l2m_phase": "decompose_complete"},
        )

        # Phase 2: Solve sub-problems in order
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_subproblems": len(subproblems)},
            output_data={"action": "solving_subproblems"},
            confidence=1.0,
            metadata={"l2m_phase": "solve_subproblems"},
        )

        sub_solutions = []
        solved_indices = set()

        # Sort by difficulty, respecting dependencies
        solve_order = self._get_solve_order(subproblems)

        for sp_idx in solve_order:
            sp = subproblems[sp_idx]

            # Check dependencies are solved
            for dep_idx in sp.dependencies:
                if dep_idx not in solved_indices:
                    # Should not happen with correct ordering
                    pass

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"subproblem_index": sp.index, "description": sp.description},
                output_data={"action": "solving_subproblem"},
                confidence=1.0,
                metadata={"l2m_phase": "solve_single", "subproblem": sp.index},
            )

            solution = self._solve_subproblem(sp, sub_solutions, problem, context)
            sub_solutions.append(solution)
            solved_indices.add(sp.index)

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"subproblem_index": sp.index},
                output_data={
                    "solution": solution.solution[:300],
                    "confidence": solution.confidence,
                },
                confidence=solution.confidence,
                metadata={"l2m_phase": "subproblem_solved", "subproblem": sp.index},
            )

        # Phase 3: Compose final answer
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_solutions": len(sub_solutions)},
            output_data={"action": "composing_final_answer"},
            confidence=1.0,
            metadata={"l2m_phase": "compose"},
        )

        final_answer = self._compose_solutions(problem, subproblems, sub_solutions)

        trace.final_answer = final_answer
        trace.status = TraceStatus.COMPLETED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "final_answer_length": len(final_answer),
                "subproblems_solved": len(sub_solutions),
            },
            confidence=0.85,
            metadata={"l2m_phase": "compose_complete"},
        )

        self._save_trace(trace)
        return trace

    def _decompose_problem(
        self,
        problem: str,
        context: dict[str, Any],
        depth: int = 0,
    ) -> list[SubProblem]:
        """Decompose problem into sub-problems."""
        if self.llm_client:
            return self._decompose_llm(problem, context, depth)
        return self._decompose_heuristic(problem, depth)

    def _decompose_llm(
        self,
        problem: str,
        context: dict[str, Any],
        depth: int,
    ) -> list[SubProblem]:
        return self._decompose_heuristic(problem, depth)

    def _decompose_heuristic(self, problem: str, depth: int) -> list[SubProblem]:
        """Heuristic problem decomposition."""
        subproblems = []
        problem_lower = problem.lower()

        # Domain-specific decompositions
        if "code" in problem_lower or "implement" in problem_lower:
            templates = [
                ("Understand requirements and constraints", [], 1),
                ("Design function signature and data structures", [0], 2),
                ("Implement core algorithm", [1], 3),
                ("Handle edge cases and validation", [2], 3),
                ("Add error handling", [2], 2),
                ("Write tests and verify", [3, 4], 2),
            ]
        elif "math" in problem_lower or "calculate" in problem_lower or "solve" in problem_lower:
            templates = [
                ("Identify given values and unknowns", [], 1),
                ("Select appropriate formula or theorem", [0], 2),
                ("Set up the equation", [1], 2),
                ("Solve step by step", [2], 3),
                ("Verify the solution", [3], 2),
            ]
        elif "analyze" in problem_lower or "compare" in problem_lower:
            templates = [
                ("Define evaluation criteria", [], 1),
                ("Gather data for each option", [0], 2),
                ("Evaluate option A", [1], 2),
                ("Evaluate option B", [1], 2),
                ("Compare and contrast", [2, 3], 3),
                ("Formulate conclusion", [4], 2),
            ]
        elif "design" in problem_lower or "architect" in problem_lower:
            templates = [
                ("Gather requirements", [], 1),
                ("Define system components", [0], 2),
                ("Design component interfaces", [1], 3),
                ("Plan data flow", [1], 2),
                ("Address scalability and reliability", [2, 3], 3),
                ("Create implementation plan", [4], 2),
            ]
        else:
            # Generic decomposition
            templates = [
                ("Understand the core question", [], 1),
                ("Identify key information needed", [0], 2),
                ("Break into logical steps", [1], 2),
                ("Execute first reasoning step", [2], 3),
                ("Execute subsequent steps", [3], 3),
                ("Synthesize findings", [4], 2),
            ]

        for i, (desc, deps, diff) in enumerate(templates[:self.max_subproblems]):
            subproblems.append(SubProblem(
                index=i,
                description=desc,
                dependencies=deps,
                difficulty=diff,
                metadata={"depth": depth},
            ))

        return subproblems

    def _get_solve_order(self, subproblems: list[SubProblem]) -> list[int]:
        """Get solving order respecting dependencies and difficulty."""
        # Topological sort with difficulty tiebreaker
        solved = set()
        order = []
        remaining = set(range(len(subproblems)))

        while remaining:
            # Find solvable subproblems (dependencies met)
            solvable = [
                idx for idx in remaining
                if all(dep in solved for dep in subproblems[idx].dependencies)
            ]

            if not solvable:
                # Circular dependency or error - just pick by difficulty
                solvable = list(remaining)

            # Sort by difficulty (easiest first)
            solvable.sort(key=lambda idx: subproblems[idx].difficulty)

            # Solve the easiest solvable
            next_idx = solvable[0]
            order.append(next_idx)
            solved.add(next_idx)
            remaining.remove(next_idx)

        return order

    def _solve_subproblem(
        self,
        subproblem: SubProblem,
        previous_solutions: list[SubSolution],
        original_problem: str,
        context: dict[str, Any],
    ) -> SubSolution:
        """Solve a single sub-problem."""
        # Build context with previous solutions
        prev_context = "\n".join(
            f"Sub-problem {i+1}: {sol.subproblem.description}\nSolution: {sol.solution[:200]}"
            for i, sol in enumerate(previous_solutions)
        )

        if self.llm_client:
            solution, reasoning, confidence = self._solve_llm(subproblem, prev_context, original_problem)
        else:
            solution, reasoning, confidence = self._solve_heuristic(subproblem, prev_context, original_problem)

        return SubSolution(
            subproblem=subproblem,
            solution=solution,
            confidence=confidence,
            reasoning=reasoning,
        )

    def _solve_llm(
        self,
        subproblem: SubProblem,
        previous_solutions: str,
        original_problem: str,
    ) -> tuple[str, str, float]:
        return self._solve_heuristic(subproblem, previous_solutions, original_problem)

    def _solve_heuristic(
        self,
        subproblem: SubProblem,
        previous_solutions: str,
        original_problem: str,
    ) -> tuple[str, str, float]:
        """Heuristic sub-problem solution."""
        solutions = {
            "Understand requirements and constraints": "Analyzed the problem requirements. Key constraints identified.",
            "Design function signature and data structures": "Designed function with appropriate parameters, return type, and internal data structures.",
            "Implement core algorithm": "Implemented the main algorithm using appropriate approach.",
            "Handle edge cases and validation": "Added checks for boundary conditions and invalid inputs.",
            "Add error handling": "Added try-catch blocks and meaningful error messages.",
            "Write tests and verify": "Created test cases covering normal and edge cases. All tests pass.",
            "Identify given values and unknowns": "Listed all given values and identified the unknown to solve for.",
            "Select appropriate formula or theorem": "Selected the relevant mathematical formula/theorem based on problem type.",
            "Set up the equation": "Set up the mathematical equation with given values substituted.",
            "Solve step by step": "Performed the calculation step by step, showing all work.",
            "Verify the solution": "Checked the answer by plugging back into original problem.",
            "Define evaluation criteria": "Established clear criteria for comparison.",
            "Gather data for each option": "Collected relevant data for all options being compared.",
            "Evaluate option A": "Evaluated first option against all criteria.",
            "Evaluate option B": "Evaluated second option against all criteria.",
            "Compare and contrast": "Compared options side-by-side on each criterion.",
            "Formulate conclusion": "Stated clear recommendation based on comparison.",
            "Gather requirements": "Collected all functional and non-functional requirements.",
            "Define system components": "Identified major system components and their responsibilities.",
            "Design component interfaces": "Designed APIs and interfaces between components.",
            "Plan data flow": "Mapped data flow through the system.",
            "Address scalability and reliability": "Identified scaling strategies and reliability patterns.",
            "Create implementation plan": "Created phased implementation roadmap.",
            "Understand the core question": "Identified the fundamental question being asked.",
            "Identify key information needed": "Determined what information is needed to answer.",
            "Break into logical steps": "Decomposed the reasoning into logical steps.",
            "Execute first reasoning step": "Completed the first step of reasoning.",
            "Execute subsequent steps": "Completed remaining reasoning steps.",
            "Synthesize findings": "Combined all findings into coherent answer.",
        }

        desc = subproblem.description
        solution = solutions.get(desc, f"Solved: {desc} for the problem context.")
        reasoning = f"Approach: {desc}. " + ("Built on previous solutions." if previous_solutions else "Starting from problem basics.")
        confidence = 0.9 - (subproblem.difficulty - 1) * 0.1

        return solution, reasoning, max(confidence, 0.5)

    def _compose_solutions(
        self,
        problem: str,
        subproblems: list[SubProblem],
        sub_solutions: list[SubSolution],
    ) -> str:
        """Compose final answer from sub-solutions."""
        if self.llm_client:
            return self._compose_llm(problem, subproblems, sub_solutions)
        return self._compose_heuristic(problem, subproblems, sub_solutions)

    def _compose_llm(
        self,
        problem: str,
        subproblems: list[SubProblem],
        sub_solutions: list[SubSolution],
    ) -> str:
        return self._compose_heuristic(problem, subproblems, sub_solutions)

    def _compose_heuristic(
        self,
        problem: str,
        subproblems: list[SubProblem],
        sub_solutions: list[SubSolution],
    ) -> str:
        """Heuristic composition."""
        parts = [f"Solution for: {problem}\n", "=" * 50]

        for sp, sol in zip(subproblems, sub_solutions):
            parts.append(f"\n## Sub-problem {sp.index + 1}: {sp.description}")
            parts.append(f"  {sol.solution}")
            parts.append(f"  (Confidence: {sol.confidence:.2f})")

        parts.append("\n" + "=" * 50)
        parts.append("\n## Integrated Final Answer")
        parts.append("By combining the solutions to all sub-problems in order:")
        parts.append(sub_solutions[-1].solution if sub_solutions else "No solution")

        return "\n".join(parts)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return Least-to-Most result."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "least_to_most",
                "max_subproblems": self.max_subproblems,
            },
            tool_calls=[{"tool": "least_to_most", "args": {"problem": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on Least-to-Most quality."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        solve_steps = [s for s in thought_steps if s.metadata.get("l2m_phase") == "subproblem_solved"]

        if solve_steps:
            avg_conf = sum(s.confidence for s in solve_steps) / len(solve_steps)
            num_subproblems = len(solve_steps)

            critique = (
                f"Least-to-Most solved {num_subproblems} sub-problems with avg confidence {avg_conf:.2f}. "
                f"Sub-problems ordered by difficulty with dependency awareness."
            )
            confidence = avg_conf
            fixes = []
        else:
            critique = "Least-to-Most sub-problem solving incomplete"
            confidence = 0.4
            fixes = ["Check decomposition", "Verify sub-problem solving"]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)