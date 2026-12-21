"""
Chain-of-Thought (CoT) Engine - P3-T3

Standard Chain-of-Thought reasoning with explicit trace generation,
verbal reinforcement, and confidence scoring per step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from reasoning_engine import (
    ReasoningEngine,
    ReasoningTrace,
    ReasoningStep,
    StepType,
    ActionResult,
    Reflection,
    TraceStatus,
    create_trace,
)
from reasoning_trace import TraceQuery


@dataclass(slots=True)
class CoTStep:
    """A single Chain-of-Thought step with confidence scoring."""

    step_number: int
    content: str
    reasoning: str
    confidence: float
    reinforcement: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class CoTEngine(ReasoningEngine):
    """
    Standard Chain-of-Thought reasoning engine.

    Features:
    - Explicit trace generation with numbered steps
    - Verbal reinforcement (self-encouragement) at each step
    - Confidence scoring per reasoning step
    - Configurable number of reasoning steps
    - Step-by-step verbalization
    """

    DEFAULT_SYSTEM_PROMPT = """You are a careful reasoner. Think step by step and explain your reasoning clearly.
At each step, provide:
1. The logical deduction or inference
2. Your confidence in this step (0.0-1.0)
3. A brief verbal reinforcement (e.g., "This follows logically because...", "I'm confident because...")

Format each step as:
Step N: [reasoning]
Confidence: X.X
Reinforcement: [verbal reinforcement]"""

    def __init__(
        self,
        trace_dir: str | Path = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        max_steps: int = 10,
        min_confidence: float = 0.3,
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
        self.max_steps = max_steps
        self.min_confidence = min_confidence
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.llm_client = llm_client

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Generate Chain-of-Thought reasoning trace."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Build the CoT prompt
        prompt = self._build_cot_prompt(problem, context)

        # Generate reasoning steps
        cot_steps = self._generate_cot_steps(prompt, problem)

        # Add steps to trace
        for i, step in enumerate(cot_steps, 1):
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={
                    "problem": problem,
                    "step_number": i,
                    "prompt": prompt if i == 1 else None,
                },
                output_data={
                    "content": step.content,
                    "reasoning": step.reasoning,
                    "confidence": step.confidence,
                    "reinforcement": step.reinforcement,
                },
                confidence=step.confidence,
                metadata={
                    "cot_step": True,
                    "step_number": i,
                    "reinforcement": step.reinforcement,
                },
            )

            # Early stopping if confidence too low
            if step.confidence < self.min_confidence:
                self.add_step(
                    step_type=StepType.REFLECTION,
                    input_data={"problem": problem},
                    output_data={
                        "critique": f"Step {i} confidence ({step.confidence:.2f}) below threshold ({self.min_confidence}). Stopping early.",
                        "stopped_early": True,
                    },
                confidence=0.5,
                )
                break

        # Final answer synthesis
        final_answer = self._synthesize_final_answer(cot_steps, problem)
        trace.final_answer = final_answer
        trace.status = TraceStatus.COMPLETED

        self._save_trace(trace)
        return trace

    def _build_cot_prompt(self, problem: str, context: dict[str, Any]) -> str:
        """Build the CoT prompt with context."""
        context_str = ""
        if context:
            context_str = "\nContext:\n" + "\n".join(f"- {k}: {v}" for k, v in context.items())

        return f"""{self.system_prompt}

Problem: {problem}{context_str}

Let's think step by step:"""

    def _generate_cot_steps(self, prompt: str, problem: str) -> list[CoTStep]:
        """Generate CoT steps via LLM or fallback simulation."""
        if self.llm_client:
            return self._generate_with_llm(prompt)
        return self._generate_simulated(problem)

    def _generate_with_llm(self, prompt: str) -> list[CoTStep]:
        """Generate CoT steps using LLM client."""
        # This would call the actual LLM
        # For now, fall back to simulation
        return self._generate_simulated(prompt)

    def _generate_simulated(self, problem: str) -> list[CoTStep]:
        """Simulate CoT steps for testing/demo."""
        # Simulated reasoning steps based on problem analysis
        steps = []
        problem_lower = problem.lower()

        # Step 1: Problem understanding
        steps.append(CoTStep(
            step_number=1,
            content="Understand the problem",
            reasoning=f"The problem asks: {problem}. I need to identify key components and constraints.",
            confidence=0.95,
            reinforcement="This is straightforward problem understanding - I clearly see what is being asked.",
        ))

        # Step 2: Decomposition
        steps.append(CoTStep(
            step_number=2,
            content="Break down into sub-problems",
            reasoning="I'll decompose this into manageable sub-problems that can be solved independently.",
            confidence=0.9,
            reinforcement="Decomposition is a proven strategy for complex problems.",
        ))

        # Step 3: Analysis
        if "calculate" in problem_lower or "compute" in problem_lower or "math" in problem_lower:
            steps.append(CoTStep(
                step_number=3,
                content="Mathematical formulation",
                reasoning="This appears to be a computational problem. I'll set up the mathematical framework.",
                confidence=0.85,
                reinforcement="Mathematical formulation provides a precise foundation.",
            ))
        elif "code" in problem_lower or "implement" in problem_lower or "function" in problem_lower:
            steps.append(CoTStep(
                step_number=3,
                content="Code structure planning",
                reasoning="This is a coding task. I'll plan the function signature, data structures, and algorithm.",
                confidence=0.85,
                reinforcement="Good code structure prevents bugs and improves maintainability.",
            ))
        else:
            steps.append(CoTStep(
                step_number=3,
                content="Logical analysis",
                reasoning="I'll analyze the logical structure and identify the key reasoning path.",
                confidence=0.8,
                reinforcement="Logical analysis reveals the core argument structure.",
            ))

        # Step 4: Solution
        steps.append(CoTStep(
            step_number=4,
            content="Derive solution",
            reasoning="Based on the analysis, I can now derive the solution step by step.",
            confidence=0.88,
            reinforcement="Each step follows from the previous, building a solid chain.",
        ))

        # Step 5: Verification
        steps.append(CoTStep(
            step_number=5,
            content="Verify and validate",
            reasoning="Let me check the solution against the original problem constraints.",
            confidence=0.9,
            reinforcement="Verification catches errors and confirms correctness.",
        ))

        return steps[:self.max_steps]

    def _synthesize_final_answer(self, steps: list[CoTStep], problem: str) -> str:
        """Synthesize final answer from CoT steps."""
        if not steps:
            return "No reasoning steps generated."

        # Use the last step's content as base
        last_step = steps[-1]
        answer_parts = [f"Based on step-by-step reasoning:"]

        for step in steps:
            answer_parts.append(f"  Step {step.step_number}: {step.content} (confidence: {step.confidence:.2f})")

        answer_parts.append(f"\nFinal conclusion: {last_step.reasoning}")
        return "\n".join(answer_parts)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Execute actions based on CoT trace."""
        # CoT is primarily a reasoning strategy, action is returning the answer
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        final_answer = trace.final_answer or "No answer generated"

        return ActionResult(
            success=True,
            output={
                "answer": final_answer,
                "reasoning_steps": len(thought_steps),
                "average_confidence": sum(s.confidence for s in thought_steps) / max(len(thought_steps), 1),
            },
            tool_calls=[{"tool": "cot_reasoning", "args": {"problem": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on CoT trace quality."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)

        if not thought_steps:
            return Reflection(
                critique="No reasoning steps generated",
                fixes=["Increase max_steps or check LLM connectivity"],
                confidence=0.1,
            )

        avg_confidence = sum(s.confidence for s in thought_steps) / len(thought_steps)
        low_confidence_steps = [s for s in thought_steps if s.confidence < 0.7]

        critique_parts = [
            f"Generated {len(thought_steps)} reasoning steps",
            f"Average confidence: {avg_confidence:.2f}",
        ]

        fixes = []
        if low_confidence_steps:
            critique_parts.append(f"{len(low_confidence_steps)} steps below 0.7 confidence")
            fixes.append("Review low-confidence steps for logical gaps")

        if len(thought_steps) < 3:
            critique_parts.append("Few reasoning steps - may be insufficient for complex problems")
            fixes.append("Increase max_steps for deeper reasoning")

        if avg_confidence < 0.6:
            critique_parts.append("Overall low confidence - reasoning may be unreliable")
            fixes.append("Consider using a more powerful model or different prompting strategy")

        return Reflection(
            critique="; ".join(critique_parts),
            fixes=fixes,
            confidence=avg_confidence,
        )


# Import Path for type hints
from pathlib import Path