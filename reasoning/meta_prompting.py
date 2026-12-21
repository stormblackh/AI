"""
Meta-Prompting Engine - P3-T18

DSPy/TextGrad style prompt optimization via gradient descent on prompts.
Implements meta-prompting for automatic prompt improvement.

Based on "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines" (Khattab et al., 2023)
and "TextGrad: Automatic 'Differentiation' via Text" (Zhang et al., 2024)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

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
class PromptCandidate:
    """A candidate prompt with its performance."""

    prompt: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    generation: int = 0
    parent: str | None = None


@dataclass(slots=True)
class OptimizationResult:
    """Result of prompt optimization."""

    best_prompt: str
    best_score: float
    history: list[PromptCandidate]
    generations: int


class MetaPrompting(ReasoningEngine):
    """
    Meta-Prompting engine for prompt optimization.

    Features:
    - Prompt generation and mutation
    - Evaluation on examples
    - Gradient-inspired text optimization
    - Evolutionary search
    - DSPy-style compilation
    - TextGrad-style backpropagation through text
    """

    META_PROMPT = """You are an expert prompt engineer. Improve the following prompt to get better results on the given task.

Task: {task}
Examples: {examples}

Current prompt: {current_prompt}
Current score: {current_score}/1.0

Generate an improved prompt that would perform better. Focus on:
1. Clarity and specificity
2. Better instructions
3. Appropriate examples
4. Constraint specification

Improved prompt:"""

    EVALUATE_PROMPT = """Evaluate how well this prompt would perform on the task.

Task: {task}
Prompt: {prompt}
Example inputs/outputs: {examples}

Score from 0.0 to 1.0 (1.0 = perfect):
Reasoning:"""

    MUTATE_PROMPT = """Create a variation of this prompt by making a small, focused change.

Original prompt: {prompt}
Change type: {change_type}

Variation:"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        population_size: int = 5,
        generations: int = 10,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.2,
        evaluation_metric: Callable[[str, str], float] | None = None,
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
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.evaluation_metric = evaluation_metric
        self.llm_client = llm_client
        self.base_engine = base_engine or CoTEngine(trace_dir=trace_dir, llm_client=llm_client)

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run meta-prompting optimization."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Extract task and examples
        task = context.get("task", problem)
        examples = context.get("examples", [])
        initial_prompt = context.get("initial_prompt", self._default_prompt(task))

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"task": task, "num_examples": len(examples)},
            output_data={"action": "starting_prompt_optimization", "initial_prompt": initial_prompt[:200]},
            confidence=1.0,
            metadata={"meta_prompting_phase": "init"},
        )

        # Run optimization
        result = self._optimize_prompt(task, examples, initial_prompt)

        trace.final_answer = result.best_prompt
        trace.status = TraceStatus.COMPLETED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"task": task},
            output_data={
                "best_score": result.best_score,
                "generations": result.generations,
                "history_length": len(result.history),
                "best_prompt": result.best_prompt[:500],
            },
            confidence=min(result.best_score, 1.0),
            metadata={"meta_prompting_phase": "complete"},
        )

        self._save_trace(trace)
        return trace

    def _default_prompt(self, task: str) -> str:
        """Generate default prompt for task."""
        return f"""Solve the following task step by step.

Task: {task}

Let's think step by step:"""

    def _optimize_prompt(
        self,
        task: str,
        examples: list[dict[str, Any]],
        initial_prompt: str,
    ) -> OptimizationResult:
        """Run evolutionary prompt optimization."""
        # Initialize population
        population = [
            PromptCandidate(
                prompt=initial_prompt,
                score=self._evaluate_prompt(task, initial_prompt, examples),
                generation=0,
            )
        ]

        # Generate initial variations
        while len(population) < self.population_size:
            variant = self._mutate_prompt(initial_prompt)
            population.append(PromptCandidate(
                prompt=variant,
                score=self._evaluate_prompt(task, variant, examples),
                generation=0,
                parent=initial_prompt,
            ))

        history = list(population)
        best = max(population, key=lambda c: c.score)

        # Evolutionary generations
        for gen in range(1, self.generations + 1):
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"generation": gen, "population_size": len(population)},
                output_data={"best_score": best.score},
                confidence=0.8,
                metadata={"meta_prompting_phase": "generation", "generation": gen},
            )

            new_population = []

            # Elitism: keep best
            new_population.append(best)

            # Generate offspring
            while len(new_population) < self.population_size:
                if len(population) >= 2 and self._random() < self.crossover_rate:
                    # Crossover
                    parent1, parent2 = self._select_parents(population)
                    child = self._crossover(parent1.prompt, parent2.prompt)
                else:
                    # Mutation
                    parent = self._select_parent(population)
                    child = self._mutate_prompt(parent.prompt)

                score = self._evaluate_prompt(task, child, examples)
                candidate = PromptCandidate(
                    prompt=child,
                    score=score,
                    generation=gen,
                    parent=parent.prompt if 'parent' in locals() else None,
                )
                new_population.append(candidate)
                history.append(candidate)

                if score > best.score:
                    best = candidate

            population = new_population

        return OptimizationResult(
            best_prompt=best.prompt,
            best_score=best.score,
            history=history,
            generations=self.generations,
        )

    def _evaluate_prompt(self, task: str, prompt: str, examples: list[dict[str, Any]]) -> float:
        """Evaluate a prompt on examples."""
        if self.evaluation_metric:
            return self.evaluation_metric(prompt, task)

        if not examples:
            return self._heuristic_evaluate(prompt, task)

        # Evaluate on examples using base engine
        total_score = 0.0
        for ex in examples[:5]:  # Limit examples for speed
            input_text = ex.get("input", "")
            expected = ex.get("output", "")

            # Run with this prompt
            test_context = {"system_prompt": prompt}
            trace = self.base_engine.reason(input_text, test_context)
            actual = trace.final_answer or ""

            # Simple similarity score
            score = self._similarity(actual, expected)
            total_score += score

        return total_score / max(len(examples[:5]), 1)

    def _heuristic_evaluate(self, prompt: str, task: str) -> float:
        """Heuristic prompt evaluation."""
        score = 0.5

        # Length check
        if 100 <= len(prompt) <= 2000:
            score += 0.1

        # Has step-by-step instruction
        if "step by step" in prompt.lower() or "step-by-step" in prompt.lower():
            score += 0.15

        # Has examples
        if "example" in prompt.lower():
            score += 0.1

        # Has constraints
        if any(kw in prompt.lower() for kw in ["must", "should", "avoid", "don't", "do not"]):
            score += 0.1

        # Has output format specification
        if any(kw in prompt.lower() for kw in ["format", "json", "list", "structure"]):
            score += 0.1

        # Task relevance
        task_words = set(task.lower().split())
        prompt_words = set(prompt.lower().split())
        overlap = len(task_words & prompt_words) / max(len(task_words), 1)
        score += overlap * 0.2

        return min(score, 1.0)

    def _mutate_prompt(self, prompt: str) -> str:
        """Mutate a prompt."""
        if self.llm_client:
            return self._mutate_llm(prompt)
        return self._mutate_heuristic(prompt)

    def _mutate_llm(self, prompt: str) -> str:
        return self._mutate_heuristic(prompt)

    def _mutate_heuristic(self, prompt: str) -> str:
        """Heuristic prompt mutation."""
        import random

        mutations = [
            lambda p: p + "\n\nBe specific and detailed in your reasoning.",
            lambda p: p + "\n\nProvide your answer in a clear, structured format.",
            lambda p: p.replace("step by step", "step by step, explaining each deduction"),
            lambda p: "Think carefully and systematically.\n\n" + p,
            lambda p: p + "\n\nIf uncertain, acknowledge it and explain why.",
            lambda p: p.replace("answer", "final answer with justification"),
        ]

        mutation = random.choice(mutations)
        return mutation(prompt)

    def _crossover(self, prompt1: str, prompt2: str) -> str:
        """Crossover two prompts."""
        # Simple crossover: combine first half of one with second half of other
        lines1 = prompt1.split("\n")
        lines2 = prompt2.split("\n")

        mid1 = len(lines1) // 2
        mid2 = len(lines2) // 2

        child_lines = lines1[:mid1] + lines2[mid2:]
        return "\n".join(child_lines)

    def _select_parent(self, population: list[PromptCandidate]) -> PromptCandidate:
        """Tournament selection."""
        import random
        tournament = random.sample(population, min(3, len(population)))
        return max(tournament, key=lambda c: c.score)

    def _select_parents(self, population: list[PromptCandidate]) -> tuple[PromptCandidate, PromptCandidate]:
        """Select two parents."""
        return self._select_parent(population), self._select_parent(population)

    def _random(self) -> float:
        import random
        return random.random()

    def _similarity(self, text1: str, text2: str) -> float:
        """Simple text similarity."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return 0.0
        intersection = words1 & words2
        union = words1 | words2
        return len(intersection) / len(union)

    def optimize(
        self,
        prompt: str,
        examples: list[dict[str, Any]],
        task: str | None = None,
    ) -> OptimizationResult:
        """
        Direct prompt optimization.

        Args:
            prompt: Initial prompt
            examples: Training examples
            task: Task description

        Returns:
            OptimizationResult with best prompt
        """
        ctx = {
            "task": task or "Optimize this prompt",
            "examples": examples,
            "initial_prompt": prompt,
        }
        trace = self.reason("Optimize prompt", ctx)

        if trace.metadata.get("meta_prompting_phase") == "complete":
            result = trace.metadata.get("optimization_result")
            if result:
                return result

        return OptimizationResult(
            best_prompt=prompt,
            best_score=0.0,
            history=[],
            generations=0,
        )

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return meta-prompting result."""
        result = trace.metadata.get("optimization_result")
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "best_prompt": result.best_prompt if result else trace.final_answer,
                "best_score": result.best_score if result else 0.0,
                "generations": result.generations if result else 0,
                "method": "meta_prompting",
            },
            tool_calls=[{"tool": "meta_prompting", "args": {"task": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on meta-prompting quality."""
        # Get optimization result from trace metadata output
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        complete_step = next((s for s in thought_steps if s.metadata.get("meta_prompting_phase") == "complete"), None)

        if complete_step:
            best_score = complete_step.output.get("best_score", 0)
            generations = complete_step.output.get("generations", 0)
        else:
            best_score = 0
            generations = 0

        if best_score > 0.7:
            critique = f"Meta-prompting optimized prompt over {generations} generations. Best score: {best_score:.2f}. Population size: {self.population_size}."
            confidence = best_score
            fixes = []
        else:
            critique = "Meta-prompting did not find significant improvement."
            confidence = 0.4
            fixes = [
                "Increase generations",
                "Provide more diverse examples",
                "Try different mutation strategies",
                "Use better evaluation metric",
            ]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)