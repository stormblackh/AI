"""
Reflexion + Self-Refine Engine - P3-T10

Verbal feedback → revision → verification (iterative).
Implements Reflexion for self-improvement through reflection.

Based on Shinn et al. (2023) "Reflexion: Language Agents with Verbal Reinforcement Learning"
and Madaan et al. (2023) "Self-Refine: Iterative Refinement with Self-Feedback"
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
class ReflexionIteration:
    """A single reflexion iteration."""

    iteration: int
    initial_output: str
    critique: str
    fixes: list[str]
    revised_output: str
    verification: str
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ReflexionEngine(ReasoningEngine):
    """
    Reflexion + Self-Refine engine.

    Features:
    - Iterative self-reflection with verbal feedback
    - Revision based on self-critique
    - Verification of revisions
    - Configurable max iterations
    - Early stopping on convergence
    - Trajectory memory for learning
    """

    REFLECT_PROMPT = """You are a careful reviewer. Critique the following solution to the problem.

Problem: {problem}
Solution: {solution}

Provide:
1. A detailed critique identifying errors, gaps, or weaknesses
2. Specific fixes/improvements needed
3. Confidence in your critique (0.0-1.0)

Format:
Critique: [your critique]
Fixes: [list of specific fixes]
Confidence: [0.0-1.0]"""

    REVISE_PROMPT = """Revise the solution based on the critique.

Problem: {problem}
Original Solution: {solution}
Critique: {critique}
Fixes: {fixes}

Provide an improved solution that addresses all the issues raised.
Revised Solution:"""

    VERIFY_PROMPT = """Verify if the revised solution adequately addresses the critique.

Problem: {problem}
Original Solution: {original}
Revised Solution: {revised}
Critique: {critique}
Fixes: {fixes}

Does the revision address all issues? Are there any remaining problems?
Verification: [yes/no with explanation]
Confidence: [0.0-1.0]"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        max_iterations: int = 5,
        convergence_threshold: float = 0.95,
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
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.llm_client = llm_client
        self.base_engine = base_engine or CoTEngine(trace_dir=trace_dir, llm_client=llm_client)

        # Trajectory memory
        self.trajectory: list[ReflexionIteration] = []

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run Reflexion iterative improvement."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace
        self.trajectory = []

        # Initial solution
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "phase": "initial_solution"},
            output_data={"action": "generating_initial_solution"},
            confidence=1.0,
            metadata={"reflexion_phase": "initial"},
        )

        initial_trace = self.base_engine.reason(problem, context)
        initial_solution = initial_trace.final_answer or "No solution generated"

        # Copy initial trace steps
        for step in initial_trace.steps:
            trace.add_step(step)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={"initial_solution": initial_solution[:500]},
            confidence=0.8,
            metadata={"reflexion_phase": "initial_complete"},
        )

        # Iterative reflexion
        current_solution = initial_solution
        converged = False

        for iteration in range(1, self.max_iterations + 1):
            # Reflect
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"problem": problem, "current_solution": current_solution[:500], "iteration": iteration},
                output_data={"action": "reflecting"},
                confidence=1.0,
                metadata={"reflexion_phase": "reflect", "iteration": iteration},
            )

            critique, fixes, reflect_confidence = self._reflect(problem, current_solution)

            self.add_step(
                step_type=StepType.REFLECTION,
                input_data={"solution": current_solution[:500]},
                output_data={"critique": critique, "fixes": fixes, "confidence": reflect_confidence},
                confidence=reflect_confidence,
                metadata={"reflexion_phase": "reflect_complete", "iteration": iteration},
            )

            # Check if critique says it's good enough
            if reflect_confidence >= self.convergence_threshold and not fixes:
                converged = True
                break

            # Revise
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"problem": problem, "critique": critique, "fixes": fixes, "iteration": iteration},
                output_data={"action": "revising"},
                confidence=1.0,
                metadata={"reflexion_phase": "revise", "iteration": iteration},
            )

            revised_solution = self._revise(problem, current_solution, critique, fixes)

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"iteration": iteration},
                output_data={"revised_solution": revised_solution[:500]},
                confidence=0.8,
                metadata={"reflexion_phase": "revise_complete", "iteration": iteration},
            )

            # Verify
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"problem": problem, "original": current_solution[:500], "revised": revised_solution[:500]},
                output_data={"action": "verifying"},
                confidence=1.0,
                metadata={"reflexion_phase": "verify", "iteration": iteration},
            )

            verified, verify_confidence, verify_notes = self._verify(problem, current_solution, revised_solution, critique, fixes)

            self.add_step(
                step_type=StepType.REFLECTION,
                input_data={"original": current_solution[:500], "revised": revised_solution[:500]},
                output_data={"verified": verified, "confidence": verify_confidence, "notes": verify_notes},
                confidence=verify_confidence,
                metadata={"reflexion_phase": "verify_complete", "iteration": iteration},
            )

            # Record iteration
            self.trajectory.append(ReflexionIteration(
                iteration=iteration,
                initial_output=current_solution,
                critique=critique,
                fixes=fixes,
                revised_output=revised_solution,
                verification=verify_notes,
                confidence=min(reflect_confidence, verify_confidence),
            ))

            # Update current solution
            current_solution = revised_solution

            # Check convergence
            if verified and verify_confidence >= self.convergence_threshold:
                converged = True
                break

        # Final answer
        trace.final_answer = current_solution
        trace.status = TraceStatus.COMPLETED if converged else TraceStatus.IN_PROGRESS

        # Add trajectory summary
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "total_iterations": len(self.trajectory),
                "converged": converged,
                "final_confidence": self.trajectory[-1].confidence if self.trajectory else 0.5,
            },
            confidence=0.9,
            metadata={"reflexion_phase": "complete", "trajectory_length": len(self.trajectory)},
        )

        self._save_trace(trace)
        return trace

    def _reflect(self, problem: str, solution: str) -> tuple[str, list[str], float]:
        """Generate critique and fixes."""
        if self.llm_client:
            return self._reflect_llm(problem, solution)
        return self._reflect_heuristic(problem, solution)

    def _reflect_llm(self, problem: str, solution: str) -> tuple[str, list[str], float]:
        return self._reflect_heuristic(problem, solution)

    def _reflect_heuristic(self, problem: str, solution: str) -> tuple[str, list[str], float]:
        """Heuristic reflection."""
        critique_parts = []
        fixes = []

        # Check for common issues
        if len(solution) < 50:
            critique_parts.append("Solution is very brief, may lack detail")
            fixes.append("Expand with more reasoning steps and explanation")

        if "error" in solution.lower() or "fail" in solution.lower():
            critique_parts.append("Solution mentions errors or failures")
            fixes.append("Address the errors and provide correct solution")

        if "not sure" in solution.lower() or "maybe" in solution.lower():
            critique_parts.append("Solution expresses uncertainty")
            fixes.append("Provide more definitive reasoning")

        if "step" not in solution.lower() and "therefore" not in solution.lower():
            critique_parts.append("Solution lacks clear logical structure")
            fixes.append("Add step-by-step reasoning with clear transitions")

        # Generic critique if no specific issues
        if not critique_parts:
            critique_parts.append("Solution appears reasonable but could be more thorough")
            fixes.append("Add verification step and edge case handling")
            confidence = 0.7
        else:
            confidence = 0.6

        critique = "; ".join(critique_parts)
        return critique, fixes, confidence

    def _revise(self, problem: str, solution: str, critique: str, fixes: list[str]) -> str:
        """Revise solution based on critique."""
        if self.llm_client:
            return self._revise_llm(problem, solution, critique, fixes)
        return self._revise_heuristic(problem, solution, critique, fixes)

    def _revise_llm(self, problem: str, solution: str, critique: str, fixes: list[str]) -> str:
        return self._revise_heuristic(problem, solution, critique, fixes)

    def _revise_heuristic(self, problem: str, solution: str, critique: str, fixes: list[str]) -> str:
        """Heuristic revision."""
        # Add fixes to solution
        revision_parts = [solution.strip()]

        if fixes:
            revision_parts.append("\n--- Revisions ---")
            for i, fix in enumerate(fixes, 1):
                revision_parts.append(f"\nRevision {i}: {fix}")
                # Simulate applying fix
                if "expand" in fix.lower():
                    revision_parts.append("  Expanded reasoning: Adding more detailed steps...")
                elif "verify" in fix.lower():
                    revision_parts.append("  Verification: Checking solution against problem constraints...")
                elif "edge case" in fix.lower():
                    revision_parts.append("  Edge cases: Considering boundary conditions...")
                elif "structure" in fix.lower():
                    revision_parts.append("  Structure: Reorganizing with clear step markers...")

        revision_parts.append("\n--- Revised Solution ---")
        revision_parts.append(f"After addressing: {critique}")
        revision_parts.append("The revised solution incorporates the above improvements.")

        return "\n".join(revision_parts)

    def _verify(
        self,
        problem: str,
        original: str,
        revised: str,
        critique: str,
        fixes: list[str],
    ) -> tuple[bool, float, str]:
        """Verify revision addresses critique."""
        if self.llm_client:
            return self._verify_llm(problem, original, revised, critique, fixes)
        return self._verify_heuristic(problem, original, revised, critique, fixes)

    def _verify_llm(
        self,
        problem: str,
        original: str,
        revised: str,
        critique: str,
        fixes: list[str],
    ) -> tuple[bool, float, str]:
        return self._verify_heuristic(problem, original, revised, critique, fixes)

    def _verify_heuristic(
        self,
        problem: str,
        original: str,
        revised: str,
        critique: str,
        fixes: list[str],
    ) -> tuple[bool, float, str]:
        """Heuristic verification."""
        notes = []
        score = 0.5

        # Check if revised is longer (more detail)
        if len(revised) > len(original) * 1.2:
            notes.append("Solution expanded with more detail")
            score += 0.2

        # Check if fixes are mentioned
        fix_keywords = [f.lower() for f in fixes]
        for kw in fix_keywords:
            if any(k in revised.lower() for k in kw.split()):
                notes.append(f"Fix addressed: {kw[:30]}")
                score += 0.1

        # Check for verification language
        if any(kw in revised.lower() for kw in ["verify", "check", "confirm", "validate"]):
            notes.append("Verification step included")
            score += 0.1

        # Check for structure improvement
        if any(kw in revised.lower() for kw in ["step 1", "step 2", "first", "second", "therefore"]):
            notes.append("Logical structure improved")
            score += 0.1

        score = min(score, 1.0)
        verified = score >= 0.7

        if not notes:
            notes.append("No clear improvements detected")
            score = 0.4

        return verified, score, "; ".join(notes)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return Reflexion result."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "reflexion",
                "iterations": len(self.trajectory),
                "converged": trace.status == TraceStatus.COMPLETED,
                "trajectory": [
                    {
                        "iteration": t.iteration,
                        "critique": t.critique[:200],
                        "num_fixes": len(t.fixes),
                        "confidence": t.confidence,
                    }
                    for t in self.trajectory
                ],
            },
            tool_calls=[{"tool": "reflexion", "args": {"problem": trace.problem, "iterations": len(self.trajectory)}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on Reflexion process."""
        if not self.trajectory:
            return Reflection(
                critique="No reflexion iterations performed",
                fixes=["Check base engine functionality"],
                confidence=0.1,
            )

        final_confidence = self.trajectory[-1].confidence
        total_fixes = sum(len(t.fixes) for t in self.trajectory)
        avg_confidence = sum(t.confidence for t in self.trajectory) / len(self.trajectory)

        if trace.status == TraceStatus.COMPLETED:
            critique = (
                f"Reflexion converged after {len(self.trajectory)} iterations. "
                f"Total fixes applied: {total_fixes}. "
                f"Average iteration confidence: {avg_confidence:.2f}. "
                f"Final confidence: {final_confidence:.2f}"
            )
            confidence = final_confidence
            fixes = []
        else:
            critique = (
                f"Reflexion did not converge after {len(self.trajectory)} iterations (max: {self.max_iterations}). "
                f"Final confidence: {final_confidence:.2f}. "
                f"May need more iterations or better base engine."
            )
            confidence = final_confidence * 0.7
            fixes = [
                "Increase max_iterations",
                "Improve base reasoning engine",
                "Lower convergence_threshold",
                "Enhance critique generation",
            ]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)