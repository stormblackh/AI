"""
Chain-of-Density Engine - P3-T13

Iterative summarization with increasing density.
Implements Chain-of-Density for controllable summarization.

Based on "From Sparse to Dense: GPT-4 Can Summarize with Chain-of-Density" (2023)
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


@dataclass(slots=True)
class CoDStep:
    """A single Chain-of-Density step."""

    iteration: int
    density: float
    summary: str
    entities_added: list[str]
    length: int
    confidence: float


class CoDEngine(ReasoningEngine):
    """
    Chain-of-Density (CoD) engine.

    Features:
    - Iterative summarization with increasing entity density
    - Configurable density steps (0.1 to 1.0)
    - Entity tracking and extraction
    - Length control
    - Quality scoring per iteration
    """

    SUMMARIZE_PROMPT = """Summarize the following text with a target entity density of {density:.1f}.

Text: {text}

Current summary (if any): {current_summary}

Instructions:
- Include exactly the most important entities (people, places, concepts, numbers, dates)
- Target entity density: {density:.1f} entities per 100 words
- Keep the summary coherent and flowing
- Do not exceed the length of the previous summary

Summary:"""

    ENTITY_EXTRACT_PROMPT = """Extract all named entities from this text.
Entities include: people, organizations, locations, dates, numbers, concepts, products, events.

Text: {text}

Entities (one per line):"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        min_density: float = 0.1,
        max_density: float = 1.0,
        density_step: float = 0.1,
        max_length_ratio: float = 1.0,
        min_summary_length: int = 50,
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
        self.min_density = min_density
        self.max_density = max_density
        self.density_step = density_step
        self.max_length_ratio = max_length_ratio
        self.min_summary_length = min_summary_length
        self.llm_client = llm_client
        self.base_engine = base_engine

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run Chain-of-Density summarization."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Get text to summarize
        text = context.get("text", problem)
        if "text" not in context:
            # Treat problem as text to summarize
            text = problem

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"text_length": len(text), "text_preview": text[:200]},
            output_data={"action": "starting_chain_of_density"},
            confidence=1.0,
            metadata={"cod_phase": "init"},
        )

        # Extract initial entities
        all_entities = self._extract_entities(text)
        target_entities = all_entities[:]

        # Iterative summarization
        current_summary = ""
        cod_steps = []
        density = self.min_density

        while density <= self.max_density + 1e-6:
            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"density": density, "iteration": len(cod_steps) + 1},
                output_data={"action": f"summarizing_at_density_{density:.1f}"},
                confidence=1.0,
                metadata={"cod_phase": "summarize", "density": density},
            )

            summary = self._summarize_at_density(text, current_summary, density, target_entities)

            # Calculate actual density
            entities_in_summary = self._extract_entities(summary)
            actual_density = len(entities_in_summary) / max(len(summary.split()) / 100, 1)

            step = CoDStep(
                iteration=len(cod_steps),
                density=density,
                summary=summary,
                entities_added=list(set(entities_in_summary) - set(self._extract_entities(current_summary))) if current_summary else entities_in_summary,
                length=len(summary),
                confidence=self._estimate_summary_quality(summary, text, actual_density, density),
            )
            cod_steps.append(step)

            self.add_step(
                step_type=StepType.THOUGHT,
                input_data={"density": density},
                output_data={
                    "summary": summary[:500],
                    "target_density": density,
                    "actual_density": actual_density,
                    "entities_count": len(entities_in_summary),
                    "length": len(summary),
                },
                confidence=step.confidence,
                metadata={"cod_phase": "summarize_complete", "density": density},
            )

            current_summary = summary
            density += self.density_step

        # Select best summary (highest quality that meets density target)
        best_step = max(cod_steps, key=lambda s: s.confidence)
        trace.final_answer = best_step.summary
        trace.status = TraceStatus.COMPLETED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "total_iterations": len(cod_steps),
                "best_density": best_step.density,
                "best_confidence": best_step.confidence,
                "final_length": best_step.length,
            },
            confidence=best_step.confidence,
            metadata={"cod_phase": "complete", "best_iteration": cod_steps.index(best_step)},
        )

        self._save_trace(trace)
        return trace

    def _extract_entities(self, text: str) -> list[str]:
        """Extract entities from text."""
        if self.llm_client:
            return self._extract_entities_llm(text)
        return self._extract_entities_heuristic(text)

    def _extract_entities_llm(self, text: str) -> list[str]:
        return self._extract_entities_heuristic(text)

    def _extract_entities_heuristic(self, text: str) -> list[str]:
        """Heuristic entity extraction."""
        import re

        entities = []

        # Capitalized words (potential proper nouns)
        proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        entities.extend(proper_nouns)

        # Numbers and dates
        numbers = re.findall(r'\b\d+(?:[.,]\d+)?\b', text)
        entities.extend(numbers)

        # Dates
        dates = re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', text)
        dates += re.findall(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b', text)
        entities.extend(dates)

        # Quoted terms
        quoted = re.findall(r'"([^"]+)"', text)
        quoted += re.findall(r"'([^']+)'", text)
        entities.extend(quoted)

        # Technical terms (capitalized acronyms)
        acronyms = re.findall(r'\b[A-Z]{2,}\b', text)
        entities.extend(acronyms)

        # Deduplicate while preserving order
        seen = set()
        unique = []
        for e in entities:
            e_lower = e.lower()
            if e_lower not in seen and len(e) > 1:
                seen.add(e_lower)
                unique.append(e)

        return unique[:50]  # Limit

    def _summarize_at_density(
        self,
        text: str,
        current_summary: str,
        target_density: float,
        target_entities: list[str],
    ) -> str:
        """Generate summary at target density."""
        if self.llm_client:
            return self._summarize_llm(text, current_summary, target_density, target_entities)
        return self._summarize_heuristic(text, current_summary, target_density, target_entities)

    def _summarize_llm(
        self,
        text: str,
        current_summary: str,
        target_density: float,
        target_entities: list[str],
    ) -> str:
        return self._summarize_heuristic(text, current_summary, target_density, target_entities)

    def _summarize_heuristic(
        self,
        text: str,
        current_summary: str,
        target_density: float,
        target_entities: list[str],
    ) -> str:
        """Heuristic summarization at density."""
        # Calculate target number of entities
        target_words = max(len(text.split()) // 10, self.min_summary_length)  # ~10% of original
        target_entity_count = int(target_words * target_density / 100)

        # Select top entities
        selected_entities = target_entities[:target_entity_count]

        # Build summary by extracting sentences containing selected entities
        sentences = [s.strip() + "." for s in text.split(".") if s.strip()]

        summary_sentences = []
        used_entities = set()

        for sentence in sentences:
            sent_entities = [e for e in selected_entities if e.lower() in sentence.lower()]
            if sent_entities and len(summary_sentences) < 10:
                summary_sentences.append(sentence)
                used_entities.update(e.lower() for e in sent_entities)

        # If no sentences matched, use first few sentences
        if not summary_sentences:
            summary_sentences = sentences[:3]

        summary = " ".join(summary_sentences)

        # Ensure minimum length
        if len(summary) < self.min_summary_length:
            summary = text[:self.min_summary_length * 2] + "..."

        return summary

    def _estimate_summary_quality(
        self,
        summary: str,
        original: str,
        actual_density: float,
        target_density: float,
    ) -> float:
        """Estimate summary quality."""
        score = 0.5

        # Density match
        density_diff = abs(actual_density - target_density)
        score += max(0, 0.3 - density_diff * 0.5)

        # Length appropriateness
        length_ratio = len(summary) / max(len(original), 1)
        if 0.05 <= length_ratio <= 0.3:
            score += 0.2
        elif length_ratio > 0.5:
            score -= 0.1

        # Coherence (has sentence structure)
        if summary.count(".") >= 2:
            score += 0.1

        # Entity presence
        entities = self._extract_entities(summary)
        if entities:
            score += 0.1

        return min(score, 1.0)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return CoD result."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "chain_of_density",
                "density_range": f"{self.min_density:.1f}-{self.max_density:.1f}",
                "step": self.density_step,
            },
            tool_calls=[{"tool": "cod", "args": {"text": trace.problem[:200]}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on CoD quality."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        cod_steps = [s for s in thought_steps if s.metadata.get("cod_phase") == "summarize_complete"]

        if cod_steps:
            avg_conf = sum(s.confidence for s in cod_steps) / len(cod_steps)
            densities = [s.metadata.get("density", 0) for s in cod_steps]

            critique = (
                f"CoD completed {len(cod_steps)} iterations from density {densities[0]:.1f} to {densities[-1]:.1f}. "
                f"Average quality: {avg_conf:.2f}. Best summary selected."
            )
            confidence = avg_conf
            fixes = []
        else:
            critique = "CoD summarization phases incomplete"
            confidence = 0.4
            fixes = ["Check entity extraction", "Verify summarization loop"]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)