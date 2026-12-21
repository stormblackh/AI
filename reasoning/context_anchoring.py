"""
Context Anchoring Engine - P3-T17

Anti Lost-in-the-Middle: Position-aware attention, key info injection.
Implements context anchoring to prevent information loss in long contexts.

Based on "Lost in the Middle: How Language Models Use Long Contexts" (Liu et al., 2023)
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
class AnchorPoint:
    """An anchor point in the context."""

    position: int  # Character position in context
    content: str
    importance: float  # 0.0-1.0
    anchor_type: str = "key_info"  # key_info, summary, question, constraint
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AnchoredContext:
    """Context with injected anchors."""

    original_context: str
    anchors: list[AnchorPoint]
    anchored_text: str
    anchor_positions: list[int]


class ContextAnchoring(ReasoningEngine):
    """
    Context Anchoring engine for anti Lost-in-the-Middle.

    Features:
    - Key information extraction and anchoring
    - Position-aware attention simulation
    - Periodic key info injection
    - Summary anchors at regular intervals
    - Query-relevant anchor retrieval
    - Configurable anchor density
    """

    EXTRACT_KEY_INFO_PROMPT = """Extract the most important information from this context that would be needed to answer the question.

Context: {context}
Question: {question}

Key information (bullet points):"""

    SUMMARIZE_SEGMENT_PROMPT = """Summarize this context segment in 1-2 sentences, preserving key facts.

Segment: {segment}

Summary:"""

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        segment_size: int = 2000,
        anchor_interval: int = 3,  # Inject anchor every N segments
        max_anchors: int = 10,
        key_info_weight: float = 1.5,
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
        self.segment_size = segment_size
        self.anchor_interval = anchor_interval
        self.max_anchors = max_anchors
        self.key_info_weight = key_info_weight
        self.llm_client = llm_client
        self.base_engine = base_engine or CoTEngine(trace_dir=trace_dir, llm_client=llm_client)

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run with context anchoring."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        # Get context text
        context_text = context.get("context", "")
        if not context_text and "text" in context:
            context_text = context["text"]

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"context_length": len(context_text), "problem": problem},
            output_data={"action": "anchoring_context"},
            confidence=1.0,
            metadata={"anchoring_phase": "init"},
        )

        # Create anchored context
        anchored = self._create_anchored_context(context_text, problem)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_anchors": len(anchored.anchors)},
            output_data={
                "anchors": [
                    {
                        "position": a.position,
                        "content": a.content[:100],
                        "importance": a.importance,
                        "type": a.anchor_type,
                    }
                    for a in anchored.anchors
                ],
            },
            confidence=0.85,
            metadata={"anchoring_phase": "anchored"},
        )

        # Solve with anchored context
        anchored_context = {**context, "context": anchored.anchored_text}
        result_trace = self.base_engine.reason(problem, anchored_context)

        # Copy steps
        for step in result_trace.steps:
            trace.add_step(step)

        trace.final_answer = result_trace.final_answer
        trace.status = result_trace.status

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={"anchored_context_length": len(anchored.anchored_text), "original_length": len(context_text)},
            confidence=0.9,
            metadata={"anchoring_phase": "complete"},
        )

        self._save_trace(trace)
        return trace

    def _create_anchored_context(self, context_text: str, question: str) -> AnchoredContext:
        """Create anchored version of context."""
        if len(context_text) <= self.segment_size:
            # Short context, just extract key info
            key_info = self._extract_key_info(context_text, question)
            anchored_text = self._inject_anchors(context_text, key_info, [])
            return AnchoredContext(
                original_context=context_text,
                anchors=key_info,
                anchored_text=anchored_text,
                anchor_positions=[a.position for a in key_info],
            )

        # Split into segments
        segments = self._split_into_segments(context_text)
        anchors = []

        # Extract key info from each segment
        for i, segment in enumerate(segments):
            segment_key_info = self._extract_key_info(segment, question)
            for aki in segment_key_info:
                aki.position = i * self.segment_size + aki.position
                anchors.append(aki)

            # Add segment summary as anchor at intervals
            if i % self.anchor_interval == 0 and i > 0:
                summary = self._summarize_segment(segment)
                anchors.append(AnchorPoint(
                    position=i * self.segment_size,
                    content=f"[Segment {i} Summary] {summary}",
                    importance=0.7,
                    anchor_type="summary",
                ))

        # Sort by importance and limit
        anchors.sort(key=lambda a: a.importance, reverse=True)
        anchors = anchors[:self.max_anchors]
        anchors.sort(key=lambda a: a.position)

        # Inject anchors
        anchored_text = self._inject_anchors(context_text, anchors, segments)

        return AnchoredContext(
            original_context=context_text,
            anchors=anchors,
            anchored_text=anchored_text,
            anchor_positions=[a.position for a in anchors],
        )

    def _split_into_segments(self, text: str) -> list[str]:
        """Split text into segments."""
        segments = []
        for i in range(0, len(text), self.segment_size):
            segments.append(text[i:i + self.segment_size])
        return segments

    def _extract_key_info(self, text: str, question: str) -> list[AnchorPoint]:
        """Extract key information as anchors."""
        if self.llm_client:
            return self._extract_key_info_llm(text, question)
        return self._extract_key_info_heuristic(text, question)

    def _extract_key_info_llm(self, text: str, question: str) -> list[AnchorPoint]:
        return self._extract_key_info_heuristic(text, question)

    def _extract_key_info_heuristic(self, text: str, question: str) -> list[AnchorPoint]:
        """Heuristic key info extraction."""
        anchors = []

        # Extract sentences with question-relevant keywords
        question_words = set(question.lower().split())
        stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can", "this", "that", "these", "those", "i", "you", "he", "she", "it", "we", "they", "what", "which", "who", "when", "where", "why", "how"}

        question_keywords = question_words - stop_words

        sentences = [s.strip() for s in text.split(".") if s.strip() and len(s) > 20]

        for i, sentence in enumerate(sentences):
            sentence_lower = sentence.lower()
            # Score relevance
            relevance = sum(1 for kw in question_keywords if kw in sentence_lower)

            # Also check for important patterns
            importance = relevance * 0.2
            if any(kw in sentence_lower for kw in ["important", "key", "critical", "must", "required", "constraint"]):
                importance += 0.5
            if any(kw in sentence_lower for kw in ["result", "answer", "solution", "conclusion", "therefore"]):
                importance += 0.3
            if any(char.isdigit() for char in sentence):
                importance += 0.1

            if importance > 0.3:
                # Find position in text
                pos = text.find(sentence)
                anchors.append(AnchorPoint(
                    position=pos if pos >= 0 else i * 100,
                    content=sentence,
                    importance=min(importance, 1.0),
                    anchor_type="key_info",
                ))

        return anchors

    def _summarize_segment(self, segment: str) -> str:
        """Summarize a segment."""
        if self.llm_client:
            return self._summarize_llm(segment)
        return self._summarize_heuristic(segment)

    def _summarize_llm(self, segment: str) -> str:
        return self._summarize_heuristic(segment)

    def _summarize_heuristic(self, segment: str) -> str:
        """Heuristic segment summary."""
        sentences = [s.strip() for s in segment.split(".") if s.strip()]
        if not sentences:
            return "Empty segment"

        # Take first and last sentence as summary
        if len(sentences) == 1:
            return sentences[0]
        return f"{sentences[0]}. ... {sentences[-1]}"

    def _inject_anchors(
        self,
        original_text: str,
        anchors: list[AnchorPoint],
        segments: list[str],
    ) -> str:
        """Inject anchors into text."""
        if not anchors:
            return original_text

        # Build anchored text by inserting markers
        # We'll prepend key info at the beginning and insert summaries at segment boundaries
        key_info_anchors = [a for a in anchors if a.anchor_type == "key_info"]
        summary_anchors = [a for a in anchors if a.anchor_type == "summary"]

        parts = []

        # Prepend key information
        if key_info_anchors:
            parts.append("=== KEY INFORMATION ===")
            for a in key_info_anchors[:5]:
                parts.append(f"• {a.content}")
            parts.append("=== END KEY INFORMATION ===\n")

        # Add original text with segment summaries
        if segments:
            for i, segment in enumerate(segments):
                parts.append(segment)
                # Insert summary anchors after segment
                for a in summary_anchors:
                    if abs(a.position - i * self.segment_size) < self.segment_size // 2:
                        parts.append(f"\n[ANCHOR: {a.content}]\n")
        else:
            parts.append(original_text)

        return "\n".join(parts)

    def inject_key_info(
        self,
        context: str,
        key_points: list[str],
        positions: list[int] | None = None,
    ) -> str:
        """
        Inject key information at specified positions.

        Args:
            context: Original context text
            key_points: Key information to inject
            positions: Character positions to inject at (None = auto)

        Returns:
            Anchored context
        """
        anchors = []
        for i, point in enumerate(key_points):
            pos = positions[i] if positions and i < len(positions) else i * (len(context) // max(len(key_points), 1))
            anchors.append(AnchorPoint(
                position=pos,
                content=point,
                importance=0.9,
                anchor_type="injected",
            ))

        return self._inject_anchors(context, anchors, [])

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return context anchoring result."""
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "context_anchoring",
            },
            tool_calls=[{"tool": "context_anchoring", "args": {"context_length": len(trace.metadata.get("context", ""))}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on context anchoring quality."""
        metadata = trace.metadata
        num_anchors = metadata.get("num_anchors", 0)

        if trace.status == TraceStatus.COMPLETED:
            critique = f"Context anchoring applied {num_anchors} anchors. Key information injected to prevent lost-in-the-middle."
            confidence = 0.85
            fixes = []
        else:
            critique = "Context anchoring failed during reasoning phase."
            confidence = 0.3
            fixes = ["Check base engine", "Verify anchor injection format"]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)