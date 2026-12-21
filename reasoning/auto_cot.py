"""
Automatic Chain-of-Thought Engine - P3-T5

Bootstraps few-shot examples from task description automatically.
Generates CoT examples by having the model reason about similar problems.
"""

from __future__ import annotations

import json
import re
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
from .cot_engine import CoTEngine, CoTStep
from .zero_shot_cot import ZeroShotCoTEngine


@dataclass(slots=True)
class CoTExample:
    """A single Chain-of-Thought few-shot example."""

    problem: str
    reasoning: str
    answer: str
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class AutoCoTEngine(ReasoningEngine):
    """
    Automatic Chain-of-Thought engine.

    Bootstraps few-shot CoT examples from task description by:
    1. Generating diverse problem variants from the task description
    2. Using zero-shot CoT to solve each variant
    3. Selecting high-quality reasoning traces as few-shot examples
    4. Using examples for few-shot CoT on target problem

    Based on Zhang et al. (2022) "Automatic Chain-of-Thought Prompting"
    """

    DEFAULT_SYSTEM_PROMPT = """You are an expert at generating diverse problem variations.
Given a task description, create similar but distinct problems that test the same reasoning skills."""

    EXAMPLE_SELECTION_PROMPT = """You are evaluating Chain-of-Thought examples for quality.
Rate each example on:
1. Correctness - Is the reasoning logically sound?
2. Clarity - Is the reasoning easy to follow?
3. Completeness - Does it reach a clear conclusion?

Output a JSON list of selected example indices (0-based)."""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        num_examples: int = 4,
        num_variants: int = 8,
        min_example_confidence: float = 0.7,
        system_prompt: str | None = None,
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.num_examples = num_examples
        self.num_variants = num_variants
        self.min_example_confidence = min_example_confidence
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.llm_client = llm_client

        # Sub-engines
        self.zero_shot_cot = ZeroShotCoTEngine(
            trace_dir=trace_dir,
            llm_client=llm_client,
        )
        self.cot_engine = CoTEngine(
            trace_dir=trace_dir,
            llm_client=llm_client,
        )

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Generate Auto-CoT reasoning trace with bootstrapped examples."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Step 1: Generate problem variants
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "num_variants": self.num_variants},
            output_data={"action": "generating_variants"},
            confidence=1.0,
            metadata={"auto_cot_phase": "variant_generation"},
        )

        variants = self._generate_variants(problem, context)

        # Step 2: Solve variants with zero-shot CoT
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_variants": len(variants)},
            output_data={"action": "solving_variants"},
            confidence=1.0,
            metadata={"auto_cot_phase": "variant_solving"},
        )

        examples = self._solve_variants(variants)

        # Step 3: Select best examples
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_candidates": len(examples)},
            output_data={"action": "selecting_examples"},
            confidence=1.0,
            metadata={"auto_cot_phase": "example_selection"},
        )

        selected_examples = self._select_examples(examples)

        # Step 4: Build few-shot prompt and solve target problem
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_selected": len(selected_examples)},
            output_data={"action": "solving_target"},
            confidence=1.0,
            metadata={"auto_cot_phase": "target_solving"},
        )

        final_trace = self._solve_with_examples(problem, context, selected_examples)

        # Merge traces
        for step in final_trace.steps:
            trace.add_step(step)

        trace.final_answer = final_trace.final_answer
        trace.status = TraceStatus.COMPLETED

        self._save_trace(trace)
        return trace

    def _generate_variants(self, problem: str, context: dict[str, Any]) -> list[str]:
        """Generate problem variants from the original problem."""
        if self.llm_client:
            return self._generate_variants_llm(problem, context)
        return self._generate_variants_heuristic(problem)

    def _generate_variants_llm(self, problem: str, context: dict[str, Any]) -> list[str]:
        """Generate variants using LLM."""
        # Would call LLM to generate variants
        # Fallback to heuristic for now
        return self._generate_variants_heuristic(problem)

    def _generate_variants_heuristic(self, problem: str) -> list[str]:
        """Heuristic variant generation."""
        variants = []
        problem_lower = problem.lower()

        # Template-based variations
        templates = [
            "Similar to: {problem}",
            "Consider a variant where: {problem}",
            "What if we change the constraints in: {problem}",
            "Extend the problem: {problem}",
            "Simplify the problem: {problem}",
            "Generalize: {problem}",
            "Apply to a different domain: {problem}",
            "Reverse the logic: {problem}",
        ]

        for i, template in enumerate(templates[:self.num_variants]):
            variant = template.format(problem=problem)
            variants.append(variant)

        return variants

    def _solve_variants(self, variants: list[str]) -> list[CoTExample]:
        """Solve each variant with zero-shot CoT."""
        examples = []

        for i, variant in enumerate(variants):
            # Solve with zero-shot CoT
            trace = self.zero_shot_cot.reason(variant, {})

            # Extract reasoning and answer
            thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
            cot_steps = [s for s in thought_steps if s.metadata.get("cot_step")]

            if cot_steps:
                reasoning = "\n".join(
                    f"Step {s.output.get('content', '')}: {s.output.get('reasoning', '')}"
                    for s in cot_steps
                )
                confidence = sum(s.confidence for s in cot_steps) / len(cot_steps)

                if confidence >= self.min_example_confidence:
                    examples.append(CoTExample(
                        problem=variant,
                        reasoning=reasoning,
                        answer=trace.final_answer or "",
                        confidence=confidence,
                        metadata={"variant_index": i},
                    ))

        return examples

    def _select_examples(self, examples: list[CoTExample]) -> list[CoTExample]:
        """Select best examples for few-shot prompting."""
        # Sort by confidence descending
        sorted_examples = sorted(examples, key=lambda e: e.confidence, reverse=True)
        return sorted_examples[:self.num_examples]

    def _solve_with_examples(
        self,
        problem: str,
        context: dict[str, Any],
        examples: list[CoTExample],
    ) -> ReasoningTrace:
        """Solve target problem using selected few-shot examples."""
        # Build few-shot prompt
        few_shot_prompt = self._build_few_shot_prompt(problem, context, examples)

        # Solve with CoT engine using few-shot prompt
        trace = self.cot_engine.reason(few_shot_prompt, context)

        # Add metadata about examples used
        for step in trace.steps:
            step.metadata["auto_cot"] = True
            step.metadata["num_examples"] = len(examples)

        return trace

    def _build_few_shot_prompt(
        self,
        problem: str,
        context: dict[str, Any],
        examples: list[CoTExample],
    ) -> str:
        """Build few-shot prompt with examples."""
        context_str = ""
        if context:
            context_str = "\nContext:\n" + "\n".join(f"- {k}: {v}" for k, v in context.items())

        example_blocks = []
        for i, ex in enumerate(examples, 1):
            example_blocks.append(
                f"Example {i}:\n"
                f"Problem: {ex.problem}\n"
                f"Reasoning: {ex.reasoning}\n"
                f"Answer: {ex.answer}\n"
            )

        examples_str = "\n".join(example_blocks) if example_blocks else "No examples available."

        return f"""{self.system_prompt}

Here are some examples of step-by-step reasoning:

{examples_str}

Now solve this problem:{context_str}

Problem: {problem}

Let's think step by step:"""

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return answer with Auto-CoT metadata."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        auto_cot_steps = [s for s in thought_steps if s.metadata.get("auto_cot")]

        return ActionResult(
            success=True,
            output={
                "answer": trace.final_answer,
                "method": "auto_cot",
                "num_examples_used": max((s.metadata.get("num_examples", 0) for s in auto_cot_steps), default=0),
                "phases_completed": list(set(s.metadata.get("auto_cot_phase") for s in thought_steps if s.metadata.get("auto_cot_phase"))),
            },
            tool_calls=[{"tool": "auto_cot", "args": {"problem": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on Auto-CoT quality."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        phases = set(s.metadata.get("auto_cot_phase") for s in thought_steps if s.metadata.get("auto_cot_phase"))

        critique_parts = [
            f"Auto-CoT completed phases: {', '.join(sorted(phases))}",
            f"Total reasoning steps: {len([s for s in thought_steps if s.metadata.get('cot_step')])}",
        ]

        fixes = []
        if "variant_generation" not in phases:
            fixes.append("Variant generation phase failed")
        if "example_selection" not in phases:
            fixes.append("Example selection phase failed - may have no quality examples")

        return Reflection(
            critique="; ".join(critique_parts),
            fixes=fixes,
            confidence=0.8 if len(phases) >= 3 else 0.5,
        )