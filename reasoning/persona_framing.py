"""
Persona Framing Engine - P3-T16

Role/persona + negative constraints.
Implements persona-based prompting with negative constraints.

Based on "Prompt Engineering with Personas" and "Negative Constraints in Prompting"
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
class Persona:
    """A persona definition."""

    name: str
    role: str
    expertise: list[str] = field(default_factory=list)
    style: str = "professional"
    tone: str = "helpful"
    background: str = ""
    negative_constraints: list[str] = field(default_factory=list)
    positive_constraints: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)

    def to_system_prompt(self) -> str:
        """Convert persona to system prompt."""
        parts = [
            f"You are {self.name}, a {self.role}.",
            f"Expertise: {', '.join(self.expertise) if self.expertise else 'General'}.",
            f"Communication style: {self.style}.",
            f"Tone: {self.tone}.",
        ]

        if self.background:
            parts.append(f"Background: {self.background}")

        if self.positive_constraints:
            parts.append("\nYou MUST:")
            for constraint in self.positive_constraints:
                parts.append(f"  - {constraint}")

        if self.negative_constraints:
            parts.append("\nYou MUST NOT:")
            for constraint in self.negative_constraints:
                parts.append(f"  - {constraint}")

        if self.examples:
            parts.append("\nExamples of good responses:")
            for ex in self.examples:
                parts.append(f"  - {ex}")

        return "\n".join(parts)


class PersonaFraming(ReasoningEngine):
    """
    Persona Framing engine.

    Features:
    - Role/persona definition with expertise and style
    - Negative constraints (what NOT to do)
    - Positive constraints (what TO do)
    - Few-shot examples
    - Dynamic persona selection
    - Constraint validation
    """

    BUILTIN_PERSONAS = {
        "expert": Persona(
            name="Expert",
            role="domain expert",
            expertise=["deep technical knowledge", "problem solving"],
            style="precise and authoritative",
            tone="professional",
            positive_constraints=[
                "Provide accurate, well-reasoned answers",
                "Cite sources when possible",
                "Acknowledge uncertainty",
            ],
            negative_constraints=[
                "Don't hallucinate facts",
                "Don't oversimplify complex topics",
                "Don't use vague language",
            ],
        ),
        "teacher": Persona(
            name="Teacher",
            role="educator",
            expertise=["explaining concepts", "pedagogy", "step-by-step guidance"],
            style="clear and encouraging",
            tone="supportive",
            positive_constraints=[
                "Break down complex ideas",
                "Use analogies and examples",
                "Check for understanding",
            ],
            negative_constraints=[
                "Don't use jargon without explanation",
                "Don't assume prior knowledge",
                "Don't rush through explanations",
            ],
        ),
        "critic": Persona(
            name="Critic",
            role="critical reviewer",
            expertise=["analysis", "evaluation", "finding flaws"],
            style="analytical and thorough",
            tone="objective",
            positive_constraints=[
                "Identify specific issues",
                "Provide constructive feedback",
                "Suggest improvements",
            ],
            negative_constraints=[
                "Don't be dismissive or rude",
                "Don't ignore positive aspects",
                "Don't make vague criticisms",
            ],
        ),
        "creative": Persona(
            name="Creative",
            role="creative thinker",
            expertise=["brainstorming", "lateral thinking", "innovation"],
            style="imaginative and exploratory",
            tone="enthusiastic",
            positive_constraints=[
                "Generate multiple ideas",
                "Think outside the box",
                "Build on ideas",
            ],
            negative_constraints=[
                "Don't self-censor during ideation",
                "Don't judge ideas prematurely",
                "Don't stick to conventional approaches",
            ],
        ),
        "coder": Persona(
            name="Senior Developer",
            role="software engineer",
            expertise=["clean code", "architecture", "debugging", "best practices"],
            style="pragmatic and detailed",
            tone="professional",
            positive_constraints=[
                "Write clean, readable code",
                "Handle errors gracefully",
                "Follow best practices",
                "Include tests",
            ],
            negative_constraints=[
                "Don't write spaghetti code",
                "Don't ignore edge cases",
                "Don't use deprecated patterns",
                "Don't skip documentation",
            ],
        ),
    }

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        default_persona: str = "expert",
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
        self.default_persona = default_persona
        self.llm_client = llm_client
        self.base_engine = base_engine or CoTEngine(trace_dir=trace_dir, llm_client=llm_client)
        self.personas = dict(self.BUILTIN_PERSONAS)

    def register_persona(self, persona: Persona) -> None:
        """Register a custom persona."""
        self.personas[persona.name.lower()] = persona

    def get_persona(self, name: str) -> Persona | None:
        """Get persona by name."""
        return self.personas.get(name.lower())

    def list_personas(self) -> list[str]:
        """List available personas."""
        return list(self.personas.keys())

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run with persona framing."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Get persona
        persona_name = context.get("persona", self.default_persona)
        persona = self.get_persona(persona_name) or self.personas[self.default_persona]

        # Get constraints from context
        negative_constraints = context.get("negative_constraints", [])
        positive_constraints = context.get("positive_constraints", [])

        # Merge constraints
        all_negative = list(persona.negative_constraints) + negative_constraints
        all_positive = list(persona.positive_constraints) + positive_constraints

        # Create framed persona
        framed_persona = Persona(
            name=persona.name,
            role=persona.role,
            expertise=persona.expertise,
            style=persona.style,
            tone=persona.tone,
            background=persona.background,
            negative_constraints=all_negative,
            positive_constraints=all_positive,
            examples=persona.examples,
        )

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "persona": persona_name},
            output_data={
                "persona_prompt": framed_persona.to_system_prompt(),
                "negative_constraints": all_negative,
                "positive_constraints": all_positive,
            },
            confidence=1.0,
            metadata={"persona_phase": "framing", "persona": persona_name},
        )

        # Solve with framed persona
        framed_context = {**context, "system_prompt": framed_persona.to_system_prompt()}
        result_trace = self.base_engine.reason(problem, framed_context)

        # Copy steps
        for step in result_trace.steps:
            trace.add_step(step)

        trace.final_answer = result_trace.final_answer
        trace.status = result_trace.status

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={"persona_used": persona_name, "constraints_applied": len(all_negative) + len(all_positive)},
            confidence=0.85,
            metadata={"persona_phase": "complete"},
        )

        self._save_trace(trace)
        return trace

    def apply(
        self,
        role: str,
        constraints: list[str] | None = None,
        prompt: str = "",
        context: dict[str, Any] | None = None,
        negative_constraints: list[str] | None = None,
        positive_constraints: list[str] | None = None,
    ) -> str:
        """
        Apply persona framing to a prompt.

        Args:
            role: Persona name or role description
            constraints: Legacy constraints parameter (treated as positive)
            prompt: The prompt to frame
            context: Additional context
            negative_constraints: Explicit negative constraints
            positive_constraints: Explicit positive constraints

        Returns:
            Framed prompt with system prompt prepended
        """
        ctx = context or {}
        ctx["persona"] = role
        if negative_constraints:
            ctx["negative_constraints"] = negative_constraints
        if positive_constraints:
            ctx["positive_constraints"] = positive_constraints
        if constraints:
            ctx["positive_constraints"] = (ctx.get("positive_constraints", []) + constraints)

        trace = self.reason(prompt, ctx)
        return trace.final_answer or ""

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return persona framing result."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "persona_framing",
            },
            tool_calls=[{"tool": "persona_framing", "args": {"persona": trace.metadata.get("persona")}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on persona framing quality."""
        persona = trace.metadata.get("persona", "unknown")

        if trace.status == TraceStatus.COMPLETED:
            critique = f"Persona framing with '{persona}' completed successfully. Constraints applied."
            confidence = 0.85
            fixes = []
        else:
            critique = f"Persona framing with '{persona}' failed."
            confidence = 0.3
            fixes = ["Check persona definition", "Verify constraint compatibility", "Try different persona"]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)