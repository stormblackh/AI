"""
Zero-Shot Chain-of-Thought Engine - P3-T4

Automatically injects "Let's think step by step" for zero-shot tasks
without requiring few-shot examples.
"""

from __future__ import annotations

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


class ZeroShotCoTEngine(ReasoningEngine):
    """
    Zero-Shot Chain-of-Thought engine.

    Automatically injects "Let's think step by step" trigger phrase
    to elicit step-by-step reasoning without few-shot examples.

    Based on Kojima et al. (2022) "Large Language Models are Zero-Shot Reasoners"
    """

    ZERO_SHOT_TRIGGER = "Let's think step by step."
    ZERO_SHOT_ANSWER_TRIGGER = "Therefore, the answer is"

    DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant that solves problems step by step.
When given a problem, think through it carefully and show your reasoning.
End with a clear final answer."""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        trigger_phrase: str = ZERO_SHOT_TRIGGER,
        answer_trigger: str = ZERO_SHOT_ANSWER_TRIGGER,
        system_prompt: str | None = None,
        llm_client: Any = None,
        cot_engine: CoTEngine | None = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.trigger_phrase = trigger_phrase
        self.answer_trigger = answer_trigger
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.llm_client = llm_client
        self.cot_engine = cot_engine or CoTEngine(
            trace_dir=trace_dir,
            llm_client=llm_client,
            system_prompt=system_prompt,
        )

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Generate zero-shot CoT reasoning trace."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Build zero-shot prompt with trigger
        prompt = self._build_zero_shot_prompt(problem, context)

        # Add initial step showing the prompt construction
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "context": context},
            output_data={
                "prompt": prompt,
                "trigger_used": self.trigger_phrase,
                "strategy": "zero_shot_cot",
            },
            confidence=1.0,
            metadata={"zero_shot": True, "trigger": self.trigger_phrase},
        )

        # Delegate to CoT engine for actual reasoning
        cot_trace = self.cot_engine.reason(prompt, context)

        # Copy steps from CoT trace (skip the first prompt step)
        for step in cot_trace.steps:
            trace.add_step(step)

        # Add answer extraction step
        final_answer = self._extract_answer(cot_trace.final_answer or "")
        trace.final_answer = final_answer
        trace.status = TraceStatus.COMPLETED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"cot_final": cot_trace.final_answer},
            output_data={
                "extracted_answer": final_answer,
                "answer_trigger": self.answer_trigger,
            },
            confidence=0.9,
            metadata={"answer_extraction": True},
        )

        self._save_trace(trace)
        return trace

    def _build_zero_shot_prompt(self, problem: str, context: dict[str, Any]) -> str:
        """Build zero-shot prompt with trigger phrase."""
        context_str = ""
        if context:
            context_str = "\nContext:\n" + "\n".join(f"- {k}: {v}" for k, v in context.items())

        return f"""{self.system_prompt}

Problem: {problem}{context_str}

{self.trigger_phrase}"""

    def _extract_answer(self, cot_output: str) -> str:
        """Extract final answer from CoT output."""
        # Look for answer trigger
        if self.answer_trigger in cot_output:
            parts = cot_output.split(self.answer_trigger)
            if len(parts) > 1:
                return parts[-1].strip()

        # Fallback: return last paragraph or last sentence
        paragraphs = [p.strip() for p in cot_output.split("\n\n") if p.strip()]
        if paragraphs:
            return paragraphs[-1]

        sentences = [s.strip() for s in cot_output.split(".") if s.strip()]
        if sentences:
            return sentences[-1] + "."

        return cot_output.strip() or "No answer extracted"

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return the extracted answer."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        zero_shot_steps = [s for s in thought_steps if s.metadata.get("zero_shot")]

        return ActionResult(
            success=True,
            output={
                "answer": trace.final_answer,
                "method": "zero_shot_cot",
                "trigger_phrase": self.trigger_phrase,
                "reasoning_steps": len([s for s in thought_steps if s.metadata.get("cot_step")]),
            },
            tool_calls=[{"tool": "zero_shot_cot", "args": {"problem": trace.problem}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on zero-shot CoT quality."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        cot_steps = [s for s in thought_steps if s.metadata.get("cot_step")]

        if not cot_steps:
            return Reflection(
                critique="Zero-shot CoT generated no reasoning steps",
                fixes=["Check trigger phrase effectiveness", "Verify LLM response"],
                confidence=0.1,
            )

        avg_confidence = sum(s.confidence for s in cot_steps) / len(cot_steps)

        critique = (
            f"Zero-shot CoT with trigger '{self.trigger_phrase}' generated "
            f"{len(cot_steps)} reasoning steps. Average confidence: {avg_confidence:.2f}. "
            f"Answer extracted using trigger '{self.answer_trigger}'."
        )

        fixes = []
        if avg_confidence < 0.6:
            fixes.append("Low confidence - consider few-shot CoT instead")
        if len(cot_steps) < 2:
            fixes.append("Too few steps - trigger may not be eliciting reasoning")

        return Reflection(critique=critique, fixes=fixes, confidence=avg_confidence)