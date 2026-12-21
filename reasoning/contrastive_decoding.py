"""
Contrastive Decoding Engine - P3-T19

Self-consistency: Majority voting, weighted confidence, contrastive decoding.
Implements contrastive decoding for improved generation quality.

Based on "Self-Consistency Improves Chain of Thought Reasoning" (Wang et al., 2022)
and "Contrastive Decoding Improves Language Model Generation" (Li et al., 2022)
"""

from __future__ import annotations

from collections import Counter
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
from .zero_shot_cot import ZeroShotCoTEngine


@dataclass(slots=True)
class Candidate:
    """A generated candidate answer."""

    text: str
    confidence: float
    reasoning_trace: ReasoningTrace | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ContrastiveResult:
    """Result of contrastive decoding."""

    candidates: list[Candidate]
    best_candidate: Candidate
    vote_counts: dict[str, int]
    consensus_score: float
    method: str = "contrastive"


class ContrastiveDecoding(ReasoningEngine):
    """
    Contrastive Decoding engine for self-consistency.

    Features:
    - Multiple candidate generation (diverse sampling)
    - Majority voting
    - Weighted confidence voting
    - Contrastive decoding (amateur vs expert)
    - Self-consistency scoring
    - Configurable aggregation methods
    """

    def __init__(
        self,
        trace_dir: str = "logs/reasoning",
        max_context_entries: int = 1000,
        max_context_size: int = 10 * 1024 * 1024,
        auto_save: bool = True,
        stream_steps: bool = True,
        num_candidates: int = 5,
        temperature: float = 0.7,
        contrastive_alpha: float = 0.1,  # Weight for amateur model
        voting_method: str = "weighted",  # majority, weighted, contrastive
        base_engine: ReasoningEngine | None = None,
        amateur_engine: ReasoningEngine | None = None,
        llm_client: Any = None,
    ) -> None:
        super().__init__(
            trace_dir=trace_dir,
            max_context_entries=max_context_entries,
            max_context_size=max_context_size,
            auto_save=auto_save,
            stream_steps=stream_steps,
        )
        self.num_candidates = num_candidates
        self.temperature = temperature
        self.contrastive_alpha = contrastive_alpha
        self.voting_method = voting_method
        self.llm_client = llm_client
        self.base_engine = base_engine or CoTEngine(trace_dir=trace_dir, llm_client=llm_client)
        self.amateur_engine = amateur_engine or ZeroShotCoTEngine(trace_dir=trace_dir, llm_client=llm_client)

    def reason(self, problem: str, context: dict[str, Any]) -> ReasoningTrace:
        """Run contrastive decoding."""
        trace = create_trace(problem, metadata=context)
        self._current_trace = trace

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem, "num_candidates": self.num_candidates, "method": self.voting_method},
            output_data={"action": "generating_candidates"},
            confidence=1.0,
            metadata={"contrastive_phase": "generate"},
        )

        # Generate multiple candidates
        candidates = self._generate_candidates(problem, context)

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"num_candidates": len(candidates)},
            output_data={
                "candidates": [
                    {"text": c.text[:200], "confidence": c.confidence}
                    for c in candidates
                ],
            },
            confidence=0.8,
            metadata={"contrastive_phase": "candidates_generated"},
        )

        # Aggregate using voting method
        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"candidates": len(candidates), "method": self.voting_method},
            output_data={"action": "aggregating_votes"},
            confidence=1.0,
            metadata={"contrastive_phase": "aggregate"},
        )

        result = self._aggregate_candidates(candidates)

        trace.final_answer = result.best_candidate.text
        trace.status = TraceStatus.COMPLETED

        self.add_step(
            step_type=StepType.THOUGHT,
            input_data={"problem": problem},
            output_data={
                "best_candidate_confidence": result.best_candidate.confidence,
                "consensus_score": result.consensus_score,
                "vote_distribution": result.vote_counts,
            },
            confidence=result.consensus_score,
            metadata={"contrastive_phase": "complete"},
        )

        self._save_trace(trace)
        return trace

    def _generate_candidates(self, problem: str, context: dict[str, Any]) -> list[Candidate]:
        """Generate diverse candidates."""
        candidates = []

        for i in range(self.num_candidates):
            # Vary temperature for diversity
            temp = self.temperature + (i * 0.1) % 0.5

            # Use different engines for variety
            if i == 0:
                # First candidate: standard CoT
                engine = self.base_engine
            elif i == 1:
                # Second: zero-shot CoT
                engine = self.amateur_engine
            else:
                # Others: base with different context
                engine = self.base_engine

            # Generate candidate
            candidate_context = {**context, "temperature": temp, "candidate_id": i}
            trace = engine.reason(problem, candidate_context)

            candidate = Candidate(
                text=trace.final_answer or f"Candidate {i} failed",
                confidence=self._estimate_confidence(trace),
                reasoning_trace=trace,
                metadata={"candidate_id": i, "temperature": temp},
            )
            candidates.append(candidate)

        return candidates

    def _estimate_confidence(self, trace: ReasoningTrace) -> float:
        """Estimate confidence from trace."""
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        if not thought_steps:
            return 0.5

        # Average confidence of thought steps
        confidences = [s.confidence for s in thought_steps if s.confidence > 0]
        if confidences:
            return sum(confidences) / len(confidences)

        return 0.5

    def _aggregate_candidates(self, candidates: list[Candidate]) -> ContrastiveResult:
        """Aggregate candidates using voting method."""
        if self.voting_method == "majority":
            return self._majority_vote(candidates)
        elif self.voting_method == "weighted":
            return self._weighted_vote(candidates)
        elif self.voting_method == "contrastive":
            return self._contrastive_decode(candidates)
        else:
            return self._weighted_vote(candidates)

    def _majority_vote(self, candidates: list[Candidate]) -> ContrastiveResult:
        """Simple majority voting on normalized answers."""
        # Normalize answers for comparison
        normalized = [self._normalize_answer(c.text) for c in candidates]
        counts = Counter(normalized)

        # Find most common
        most_common, count = counts.most_common(1)[0]

        # Find candidate with this answer
        best_idx = normalized.index(most_common)
        best = candidates[best_idx]

        return ContrastiveResult(
            candidates=candidates,
            best_candidate=best,
            vote_counts=dict(counts),
            consensus_score=count / len(candidates),
            method="majority",
        )

    def _weighted_vote(self, candidates: list[Candidate]) -> ContrastiveResult:
        """Weighted voting by confidence."""
        normalized = [self._normalize_answer(c.text) for c in candidates]

        # Weight votes by confidence
        weighted_counts = Counter()
        for norm, cand in zip(normalized, candidates):
            weighted_counts[norm] += cand.confidence

        best_norm, best_weight = weighted_counts.most_common(1)[0]
        best_idx = normalized.index(best_norm)
        best = candidates[best_idx]

        total_weight = sum(weighted_counts.values())
        consensus = best_weight / total_weight if total_weight > 0 else 0

        return ContrastiveResult(
            candidates=candidates,
            best_candidate=best,
            vote_counts={k: v for k, v in weighted_counts.items()},
            consensus_score=consensus,
            method="weighted",
        )

    def _contrastive_decode(self, candidates: list[Candidate]) -> ContrastiveResult:
        """Contrastive decoding: expert vs amateur."""
        # Split candidates into expert and amateur
        expert_cands = candidates[:len(candidates)//2] if len(candidates) > 2 else candidates[:1]
        amateur_cands = candidates[len(candidates)//2:] if len(candidates) > 2 else candidates[1:]

        if not amateur_cands:
            return self._weighted_vote(candidates)

        # Get expert and amateur predictions
        expert_norm = [self._normalize_answer(c.text) for c in expert_cands]
        amateur_norm = [self._normalize_answer(c.text) for c in amateur_cands]

        expert_counts = Counter(expert_norm)
        amateur_counts = Counter(amateur_norm)

        # Contrastive score: expert - alpha * amateur
        contrastive_scores = {}
        all_answers = set(expert_counts.keys()) | set(amateur_counts.keys())

        for ans in all_answers:
            expert_score = expert_counts.get(ans, 0) / max(len(expert_cands), 1)
            amateur_score = amateur_counts.get(ans, 0) / max(len(amateur_cands), 1)
            contrastive_scores[ans] = expert_score - self.contrastive_alpha * amateur_score

        # Best contrastive answer
        best_ans = max(contrastive_scores, key=contrastive_scores.get)
        best_idx = expert_norm.index(best_ans) if best_ans in expert_norm else 0
        best = candidates[best_idx]

        # Consensus based on contrastive margin
        scores = list(contrastive_scores.values())
        consensus = (max(scores) - min(scores)) / max(max(scores), 1e-6) if scores else 0

        return ContrastiveResult(
            candidates=candidates,
            best_candidate=best,
            vote_counts={k: v for k, v in contrastive_scores.items()},
            consensus_score=max(0, min(1, consensus)),
            method="contrastive",
        )

    def _normalize_answer(self, text: str) -> str:
        """Normalize answer for comparison."""
        # Remove common prefixes/suffixes
        text = text.strip()

        # Remove "Answer:" prefixes
        for prefix in ["Answer:", "Final Answer:", "Solution:", "Result:"]:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()

        # Lowercase and remove punctuation for comparison
        import re
        normalized = re.sub(r'[^\w\s]', '', text.lower())
        normalized = re.sub(r'\s+', ' ', normalized).strip()

        return normalized

    def generate_multiple(
        self,
        prompt: str,
        n: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        """
        Generate multiple candidates for a prompt.

        Args:
            prompt: Input prompt
            n: Number of candidates (default: self.num_candidates)
            context: Additional context

        Returns:
            List of Candidate objects
        """
        num = n or self.num_candidates
        ctx = context or {}
        candidates = []

        for i in range(num):
            temp = self.temperature + (i * 0.1) % 0.5
            candidate_context = {**ctx, "temperature": temp, "candidate_id": i}
            trace = self.base_engine.reason(prompt, candidate_context)

            candidates.append(Candidate(
                text=trace.final_answer or f"Candidate {i} failed",
                confidence=self._estimate_confidence(trace),
                reasoning_trace=trace,
                metadata={"candidate_id": i, "temperature": temp},
            ))

        return candidates

    def vote(self, candidates: list[Candidate]) -> ContrastiveResult:
        """Vote on pre-generated candidates."""
        return self._aggregate_candidates(candidates)

    def act(self, trace: ReasoningTrace) -> ActionResult:
        """Return contrastive decoding result."""
        result = trace.metadata.get("result")
        return ActionResult(
            success=trace.status == TraceStatus.COMPLETED,
            output={
                "answer": trace.final_answer,
                "method": "contrastive_decoding",
                "voting_method": self.voting_method,
                "num_candidates": self.num_candidates,
                "consensus": result.consensus_score if result else 0.0,
            },
            tool_calls=[{"tool": "contrastive_decoding", "args": {"problem": trace.problem, "n": self.num_candidates}}],
        )

    def reflect(self, trace: ReasoningTrace, result: ActionResult) -> Reflection:
        """Reflect on contrastive decoding quality."""
        # Get contrastive result from trace metadata output
        thought_steps = trace.get_steps_by_type(StepType.THOUGHT)
        complete_step = next((s for s in thought_steps if s.metadata.get("contrastive_phase") == "complete"), None)

        if complete_step:
            consensus_score = complete_step.output.get("consensus_score", 0)
            method = "contrastive"  # Could extract from step
            num_candidates = self.num_candidates
        else:
            consensus_score = 0
            method = "unknown"
            num_candidates = self.num_candidates

        if consensus_score > 0.6:
            critique = (
                f"Contrastive decoding ({method}) achieved "
                f"consensus score of {consensus_score:.2f} "
                f"from {num_candidates} candidates."
            )
            confidence = consensus_score
            fixes = []
        else:
            critique = f"Low consensus ({consensus_score:.2f}) - candidates disagree significantly."
            confidence = consensus_score
            fixes = [
                "Increase num_candidates",
                "Adjust temperature range",
                "Use more diverse base engines",
                "Try different voting method",
            ]

        return Reflection(critique=critique, fixes=fixes, confidence=confidence)