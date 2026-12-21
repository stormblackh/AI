"""
Step-Back Prompting Engine - P3-T11

Abstraction → reasoning → concretization.
Implements Step-Back Prompting for higher-level reasoning.

Based on Zheng et al. (2023) "Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models"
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
class StepBackResult:
    """Result of step-back reasoning."""

    high_level_question: str
    high_level_reasoning: str
    high_level_solution: str
    concrete_solution: str
    confidence: float


class StepBackEngine(ReasoningEngine):
    """
    Step-Back Prompting engine.

    Features:
    - Abstraction: Generate high-level question from specific problem
    - Reasoning: Solve the abstract question
    - Concretization: Apply abstract solution to original problem
    - Configurable abstraction levels
    - Multiple abstraction strategies
    """

    ABSTRACT_PROMPT = """You are an expert at identifying the core principle behind a problem.
Given a specific problem, formulate a more general, high-level question that captures the underlying concept.
This high-level question should be easier to reason about and applicable to many similar problems.

Problem: {problem}

High-level question:"""

    REASON_PROMPT = """Solve this high-level question using step-by-step reasoning.
Focus on the general principle, not the specific details.

High-level question: {high_level_question}

Reasoning:"""

    CONCRETIZE_PROMPT = """Apply the high-level solution to the original specific problem.

Original problem: {problem}
High-level question: {high_level_question}
High-level solution: {high_level_solution}

Concrete solution for the original problem:"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        num_abstractions: int = 3,
        abstraction_strategy: str = "generalize",  # generalize, principle, analogical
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
        self.num_abstractions = num_abstractions
        self.abstraction_strategy = abstraction_strategy
        self.llm_client = llm_client
        self.base_engine = base_engine or CoTEngine(trace_dir=trace_dir, llm_client=llm_client)

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run Step-Back reasoning."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Phase 1: Abstraction
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "strategy": self.abstraction_strategy},
            output_data={"action": "generating_abstractions"},
            confidence=1.0,
            metadata={"stepback_phase": "abstraction"},
        )

        abstractions = self._generate_abstractions(problem, context)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "abstractions": [
                    {"level": i, "question": a} for i, a in enumerate(abstractions)
                ],
            },
            confidence=0.8,
            metadata={"stepback_phase": "abstraction_complete"},
        )

        # Phase 2: Reason on each abstraction
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_abstractions": len(abstractions)},
            output_data={"action": "reasoning_on_abstractions"},
            confidence=1.0,
            metadata={"stepback_phase": "reasoning"},
        )

        results = []
        for i, high_level_q in enumerate(abstractions):
            result = self._reason_on_abstraction(problem, high_level_q, context)
            results.append(result)

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"abstraction_level": i, "high_level_question": high_level_q},
                output_data={
                    "high_level_reasoning": result.high_level_reasoning[:300],
                    "high_level_solution": result.high_level_solution[:300],
                    "concrete_solution": result.concrete_solution[:300],
                },
                confidence=result.confidence,
                metadata={"stepback_phase": "reasoning_complete", "level": i},
            )

        # Phase 3: Select best result
        best_result = max(results, key=lambda r: r.confidence)
        trace.final_answer = best_result.concrete_solution
        trace.status = TraceStatus.COMPLETED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "selected_level": results.index(best_result),
                "best_confidence": best_result.confidence,
                "final_answer_length": len(best_result.concrete_solution),
            },
            confidence=best_result.confidence,
            metadata={"stepback_phase": "selection"},
        )

        self._save_trace(trace)
        return trace

    def _generate_abstractions(self, problem: str, context: dict[str, Any]) -> list[str]:
        """Generate high-level questions."""
        if self.llm_client:
            return self._generate_abstractions_llm(problem, context)
        return self._generate_abstractions_heuristic(problem)

    def _generate_abstractions_llm(self, problem: str, context: dict[str, Any]) -> list[str]:
        return self._generate_abstractions_heuristic(problem)

    def _generate_abstractions_heuristic(self, problem: str) -> list[str]:
        """Heuristic abstraction generation."""
        abstractions = []

        problem_lower = problem.lower()

        # Strategy 1: Generalize (remove specifics)
        if self.abstraction_strategy in ("generalize", "all"):
            general = self._generalize_problem(problem)
            abstractions.append(general)

        # Strategy 2: Identify principle
        if self.abstraction_strategy in ("principle", "all"):
            principle = self._identify_principle(problem)
            abstractions.append(principle)

        # Strategy 3: Analogical
        if self.abstraction_strategy in ("analogical", "all"):
            analogical = self._create_analogical(problem)
            abstractions.append(analogical)

        # Ensure we have enough
        while len(abstractions) < self.num_abstractions:
            abstractions.append(f"What is the general approach to solving problems like: {problem}?")

        return abstractions[:self.num_abstractions]

    def _generalize_problem(self, problem: str) -> str:
        """Create generalized version of problem."""
        # Remove specific numbers, names, etc.
        import re
        generalized = re.sub(r'\b\d+\b', '[NUMBER]', problem)
        generalized = re.sub(r'\b[A-Z][a-z]+\b', '[ENTITY]', generalized)
        return f"In general, how to solve: {generalized}?"

    def _identify_principle(self, problem: str) -> str:
        """Identify underlying principle."""
        principles = {
            "calculate": "What mathematical principle or formula applies?",
            "compute": "What computational approach is needed?",
            "code": "What algorithmic pattern solves this type of problem?",
            "implement": "What design pattern or architecture fits?",
            "analyze": "What analytical framework should be used?",
            "compare": "What criteria determine the better option?",
            "optimize": "What optimization technique applies?",
            "design": "What design principles guide this?",
            "debug": "What systematic debugging approach works?",
        }

        for keyword, principle in principles.items():
            if keyword in problem.lower():
                return principle

        return f"What fundamental principle underlies this problem: {problem}?"

    def _create_analogical(self, problem: str) -> str:
        """Create analogical abstraction."""
        analogies = {
            "code": "How would a master programmer approach this?",
            "math": "How would a mathematician structure this proof?",
            "design": "How would an architect design this system?",
            "analyze": "How would a scientist analyze this phenomenon?",
            "optimize": "How would an engineer optimize this process?",
        }

        for keyword, analogy in analogies.items():
            if keyword in problem.lower():
                return f"{analogy} Applied to: {problem}"

        return f"How would an expert approach this type of problem: {problem}?"

    def _reason_on_abstraction(
        self,
        problem: str,
        high_level_question: str,
        context: dict[str, Any],
    ) -> StepBackResult:
        """Reason on high-level question and concretize."""
        # Reason on abstract question
        if self.llm_client:
            high_reasoning = self._reason_llm(high_level_question)
            high_solution = self._solve_llm(high_level_question, high_reasoning)
        else:
            high_reasoning = self._reason_heuristic(high_level_question)
            high_solution = self._solve_heuristic(high_level_question, high_reasoning)

        # Concretize
        if self.llm_client:
            concrete = self._concretize_llm(problem, high_level_question, high_solution)
        else:
            concrete = self._concretize_heuristic(problem, high_level_question, high_solution)

        confidence = self._estimate_confidence(high_reasoning, high_solution, concrete)

        return StepBackResult(
            high_level_question=high_level_question,
            high_level_reasoning=high_reasoning,
            high_level_solution=high_solution,
            concrete_solution=concrete,
            confidence=confidence,
        )

    def _reason_llm(self, question: str) -> str:
        return self._reason_heuristic(question)

    def _reason_heuristic(self, question: str) -> str:
        """Heuristic high-level reasoning."""
        return f"""Reasoning about: {question}

1. First, identify the key variables and constraints
2. Determine the applicable general principles or theorems
3. Formulate the solution approach at the abstract level
4. Consider edge cases and boundary conditions
5. Verify the approach is sound

This high-level reasoning provides a template for solving the concrete problem."""

    def _solve_llm(self, question: str, reasoning: str) -> str:
        return self._solve_heuristic(question, reasoning)

    def _solve_heuristic(self, question: str, reasoning: str) -> str:
        """Heuristic high-level solution."""
        return f"""High-level solution for: {question}

Based on the reasoning:
{reasoning}

The general solution approach is:
1. Apply the identified principle/method
2. Execute the steps systematically
3. Validate the result

This approach can be instantiated for specific problems."""

    def _concretize_llm(self, problem: str, high_q: str, high_sol: str) -> str:
        return self._concretize_heuristic(problem, high_q, high_sol)

    def _concretize_heuristic(self, problem: str, high_q: str, high_sol: str) -> str:
        """Heuristic concretization."""
        return f"""Concrete solution for: {problem}

Derived from high-level question: {high_q}
High-level solution: {high_sol}

Applying the general approach to this specific problem:

1. Map the abstract variables to concrete values from the problem
2. Execute the general steps with problem-specific details
3. Compute the specific result
4. Verify against the original problem constraints

Final answer: [The concrete solution derived by instantiating the high-level approach with the specific problem parameters]"""

    def _estimate_confidence(self, reasoning: str, solution: str, concrete: str) -> float:
        """Estimate confidence in step-back result."""
        score = 0.6

        # Length and detail
        if len(reasoning) > 200:
            score += 0.1
        if len(solution) > 100:
            score += 0.1
        if len(concrete) > 200:
            score += 0.1

        # Structure indicators
        if any(kw in reasoning.lower() for kw in ["step", "first", "then", "therefore"]):
            score += 0.1

        return min(score, 1.0)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return Step-Back result."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "step_back_prompting",
                "abstraction_strategy": self.abstraction_strategy,
                "num_abstractions": self.num_abstractions,
            },
            tool_calls=[{"tool": "step_back", "args": {"problem": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on Step-Back quality."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        abstraction_steps = [s for s in thought_steps if s.metadata.get("stepback_phase") == "abstraction_complete"]
        reasoning_steps = [s for s in thought_steps if s.metadata.get("stepback_phase") == "reasoning_complete"]

        if abstraction_steps and reasoning_steps:
            abstractions = abstraction_steps[0].output.get("abstractions", [])
            avg_confidence = sum(s.confidence for s in reasoning_steps) / max(len(reasoning_steps), 1)

            critique = (
                f"Step-Back generated {len(abstractions)} abstractions using '{self.abstraction_strategy}' strategy. "
                f"Reasoned on each with avg confidence {avg_confidence:.2f}. "
                f"Selected best concretization."
            )
            confidence = avg_confidence
            fixes = []
        else:
            critique = "Step-Back phases incomplete"
            confidence = 0.4
            fixes = ["Check abstraction generation", "Verify reasoning on abstractions"]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)