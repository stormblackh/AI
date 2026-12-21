"""
Best-of-N Sampling with Verifiers - P9-T1

Generates N candidates, verifies with PRM/ORM/LLM-as-judge, selects best via weighted confidence.
Supports diversity penalty and temperature scheduling.
"""

from __future__ import annotations

import abc
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Generic, TypeVar

import numpy as np

T = TypeVar("T")


class VerifierType(str, Enum):
    """Types of verifiers for candidate evaluation."""
    PRM = "prm"  # Process Reward Model - step-level
    ORM = "orm"  # Outcome Reward Model - final answer
    LLM_JUDGE = "llm_judge"  # LLM-as-judge


class DiversityMethod(str, Enum):
    """Methods for diversity penalty."""
    EMBEDDING_COSINE = "embedding_cosine"  # Cosine similarity of embeddings
    JACCARD = "jaccard"  # Jaccard similarity of tokens
    EDIT_DISTANCE = "edit_distance"  # Normalized edit distance
    SEMANTIC_HASH = "semantic_hash"  # Semantic hash similarity


@dataclass(slots=True)
class Candidate(Generic[T]):
    """A generated candidate with metadata."""
    content: T
    score: float = 0.0  # Verifier score (0-1)
    confidence: float = 0.0  # Weighted confidence
    metadata: dict[str, Any] = field(default_factory=dict)
    generation_params: dict[str, Any] = field(default_factory=dict)
    verifier_scores: dict[VerifierType, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": str(self.content)[:500],  # Truncate for logging
            "score": self.score,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "generation_params": self.generation_params,
            "verifier_scores": {k.value: v for k, v in self.verifier_scores.items()},
        }


@dataclass(slots=True)
class BestOfNConfig:
    """Configuration for Best-of-N sampling."""
    n_candidates: int = 8  # Number of candidates to generate
    temperature: float = 0.7  # Initial temperature
    temperature_schedule: str = "linear"  # "linear", "cosine", "constant", "adaptive"
    min_temperature: float = 0.1
    max_temperature: float = 1.0

    # Verifier weights (should sum to 1.0)
    verifier_weights: dict[VerifierType, float] = field(default_factory=lambda: {
        VerifierType.PRM: 0.4,
        VerifierType.ORM: 0.4,
        VerifierType.LLM_JUDGE: 0.2,
    })

    # Diversity penalty
    diversity_penalty: float = 0.1  # Weight for diversity penalty
    diversity_method: DiversityMethod = DiversityMethod.EMBEDDING_COSINE
    diversity_threshold: float = 0.8  # Similarity threshold for penalty

    # Selection
    selection_method: str = "weighted_confidence"  # "weighted_confidence", "max_score", "majority_vote"
    min_confidence_threshold: float = 0.0  # Minimum confidence to accept

    # Generation
    generator_kwargs: dict[str, Any] = field(default_factory=dict)


class Verifier(abc.ABC, Generic[T]):
    """Abstract base class for verifiers."""

    @abc.abstractmethod
    def verify(self, candidate: Candidate[T], problem: str, context: dict[str, Any] | None = None) -> float:
        """Verify a candidate, return score 0.0-1.0."""
        pass

    @abc.abstractmethod
    def get_type(self) -> VerifierType:
        """Get verifier type."""
        pass


class PRMVerifier(Verifier[str]):
    """
    Process Reward Model - evaluates reasoning steps.

    In practice, this would use a trained PRM. Here we provide a heuristic
    implementation that can be replaced with a real model.
    """

    def __init__(
        self,
        llm_client: Callable[[str], str] | None = None,
        step_delimiter: str = "\n\n",
    ) -> None:
        self.llm_client = llm_client
        self.step_delimiter = step_delimiter

    def get_type(self) -> VerifierType:
        return VerifierType.PRM

    def verify(self, candidate: Candidate[str], problem: str, context: dict[str, Any] | None = None) -> float:
        """Evaluate reasoning process quality step by step."""
        content = candidate.content
        steps = self._split_steps(content)

        if not steps:
            return 0.1

        step_scores = []
        for i, step in enumerate(steps):
            score = self._evaluate_step(step, problem, i, len(steps), context)
            step_scores.append(score)

        # Weighted average: later steps matter more for final answer
        weights = np.linspace(0.5, 1.5, len(step_scores))
        weights = weights / weights.sum()
        final_score = float(np.average(step_scores, weights=weights))

        return max(0.0, min(1.0, final_score))

    def _split_steps(self, content: str) -> list[str]:
        """Split content into reasoning steps."""
        # Try multiple delimiters
        for delim in [self.step_delimiter, "\nStep ", "\n\n", ". "]:
            parts = [p.strip() for p in content.split(delim) if p.strip()]
            if len(parts) > 1:
                return parts
        return [content]  # Single step

    def _evaluate_step(
        self,
        step: str,
        problem: str,
        step_idx: int,
        total_steps: int,
        context: dict[str, Any] | None,
    ) -> float:
        """Evaluate a single reasoning step."""
        if self.llm_client:
            return self._evaluate_llm(step, problem, step_idx, total_steps, context)
        return self._evaluate_heuristic(step, problem, step_idx, total_steps)

    def _evaluate_llm(
        self,
        step: str,
        problem: str,
        step_idx: int,
        total_steps: int,
        context: dict[str, Any] | None,
    ) -> float:
        """Evaluate using LLM."""
        prompt = f"""Rate the quality of this reasoning step (0.0-1.0):

Problem: {problem}
Step {step_idx + 1}/{total_steps}: {step}

Consider:
- Logical validity
- Relevance to problem
- Progress toward solution
- Clarity and correctness

Return only a number between 0.0 and 1.0:"""
        try:
            response = self.llm_client(prompt)
            score = float(response.strip())
            return max(0.0, min(1.0, score))
        except Exception:
            return self._evaluate_heuristic(step, problem, step_idx, total_steps)

    def _evaluate_heuristic(
        self,
        step: str,
        problem: str,
        step_idx: int,
        total_steps: int,
    ) -> float:
        """Heuristic step evaluation."""
        score = 0.5  # Base

        # Positive indicators
        positive = ["therefore", "thus", "hence", "because", "since", "implies", "follows", "calculate", "compute", "derive"]
        for kw in positive:
            if kw in step.lower():
                score += 0.05

        # Negative indicators
        negative = ["maybe", "perhaps", "not sure", "unclear", "confused", "wrong", "error", "mistake"]
        for kw in negative:
            if kw in step.lower():
                score -= 0.1

        # Length bonus (more detail = better, up to a point)
        length_bonus = min(len(step) / 200, 0.2)
        score += length_bonus

        # Progress bonus (later steps get slight bonus)
        progress_bonus = (step_idx / max(total_steps - 1, 1)) * 0.1
        score += progress_bonus

        return max(0.0, min(1.0, score))


class ORMVerifier(Verifier[str]):
    """
    Outcome Reward Model - evaluates final answer correctness.

    In practice, this would use a trained ORM or ground truth comparison.
    """

    def __init__(
        self,
        llm_client: Callable[[str], str] | None = None,
        ground_truth: str | None = None,
        answer_extractor: Callable[[str], str] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.ground_truth = ground_truth
        self.answer_extractor = answer_extractor or self._default_extractor

    def get_type(self) -> VerifierType:
        return VerifierType.ORM

    def verify(self, candidate: Candidate[str], problem: str, context: dict[str, Any] | None = None) -> float:
        """Evaluate final answer correctness."""
        extracted = self.answer_extractor(candidate.content)

        if self.ground_truth:
            return self._compare_answers(extracted, self.ground_truth)

        if self.llm_client:
            return self._evaluate_llm(extracted, problem, context)

        return self._evaluate_heuristic(extracted, problem)

    def _default_extractor(self, content: str) -> str:
        """Extract answer from content."""
        # Look for common answer patterns
        patterns = [
            "answer is", "answer:", "final answer", "result is", "result:",
            "solution is", "solution:", "therefore", "hence", "thus"
        ]
        content_lower = content.lower()
        for pattern in patterns:
            idx = content_lower.find(pattern)
            if idx >= 0:
                # Extract text after pattern
                after = content[idx + len(pattern):].strip()
                # Take first sentence/line
                end = min(after.find("."), after.find("\n"))
                if end > 0:
                    return after[:end].strip()
                return after[:100].strip()
        # Fallback: last non-empty line
        lines = [l.strip() for l in content.split("\n") if l.strip()]
        return lines[-1] if lines else content[-200:]

    def _compare_answers(self, extracted: str, ground_truth: str) -> float:
        """Compare extracted answer with ground truth."""
        # Simple string similarity (can be replaced with semantic similarity)
        extracted = extracted.lower().strip()
        ground_truth = ground_truth.lower().strip()

        if extracted == ground_truth:
            return 1.0

        # Check if ground truth is contained in extracted
        if ground_truth in extracted or extracted in ground_truth:
            return 0.8

        # Token overlap
        ext_tokens = set(extracted.split())
        gt_tokens = set(ground_truth.split())
        if ext_tokens and gt_tokens:
            overlap = len(ext_tokens & gt_tokens) / len(ext_tokens | gt_tokens)
            return overlap * 0.7

        return 0.1

    def _evaluate_llm(self, answer: str, problem: str, context: dict[str, Any] | None) -> float:
        """Evaluate using LLM."""
        prompt = f"""Rate the correctness of this answer for the given problem (0.0-1.0):

Problem: {problem}
Proposed Answer: {answer}

Consider:
- Factual accuracy
- Completeness
- Relevance to the problem
- Logical consistency

Return only a number between 0.0 and 1.0:"""
        try:
            response = self.llm_client(prompt)
            return max(0.0, min(1.0, float(response.strip())))
        except Exception:
            return self._evaluate_heuristic(answer, problem)

    def _evaluate_heuristic(self, answer: str, problem: str) -> float:
        """Heuristic answer evaluation."""
        score = 0.4  # Base

        # Positive: specific, quantitative, definitive
        if any(kw in answer.lower() for kw in ["=", "is ", "equals", "result", "answer"]):
            score += 0.1
        if any(c.isdigit() for c in answer):
            score += 0.1
        if len(answer) > 20:
            score += 0.1

        # Negative: uncertain, vague
        if any(kw in answer.lower() for kw in ["maybe", "perhaps", "might", "could be", "not sure"]):
            score -= 0.2

        return max(0.0, min(1.0, score))


class LLMJudgeVerifier(Verifier[str]):
    """
    LLM-as-Judge verifier - uses LLM to evaluate candidate quality.

    Supports pairwise comparison and absolute scoring.
    """

    def __init__(
        self,
        llm_client: Callable[[str], str],
        criteria: list[str] | None = None,
        pairwise: bool = False,
    ) -> None:
        self.llm_client = llm_client
        self.criteria = criteria or [
            "Correctness",
            "Completeness",
            "Clarity",
            "Reasoning quality",
        ]
        self.pairwise = pairwise

    def get_type(self) -> VerifierType:
        return VerifierType.LLM_JUDGE

    def verify(self, candidate: Candidate[str], problem: str, context: dict[str, Any] | None = None) -> float:
        """Evaluate candidate using LLM judge."""
        if self.pairwise and context and "reference" in context:
            return self._pairwise_compare(candidate.content, context["reference"], problem)
        return self._absolute_score(candidate.content, problem, context)

    def _absolute_score(self, content: str, problem: str, context: dict[str, Any] | None) -> float:
        """Get absolute score from LLM."""
        criteria_str = "\n".join(f"- {c}" for c in self.criteria)
        prompt = f"""Evaluate this response on a scale of 0.0 to 1.0:

Problem: {problem}
Response: {content}

Criteria:
{criteria_str}

Provide a single overall score (0.0-1.0):"""
        try:
            response = self.llm_client(prompt)
            score = float(response.strip())
            return max(0.0, min(1.0, score))
        except Exception:
            return 0.5

    def _pairwise_compare(self, candidate: str, reference: str, problem: str) -> float:
        """Pairwise comparison with reference."""
        prompt = f"""Compare these two responses for the problem. Which is better?

Problem: {problem}

Response A: {candidate}

Response B: {reference}

Return "A" if A is better, "B" if B is better, or "tie" if equal:"""
        try:
            response = self.llm_client(prompt).strip().upper()
            if response == "A":
                return 0.7
            elif response == "B":
                return 0.3
            return 0.5
        except Exception:
            return 0.5


class DiversityCalculator:
    """Calculate diversity penalties between candidates."""

    def __init__(self, method: DiversityMethod = DiversityMethod.EMBEDDING_COSINE) -> None:
        self.method = method
        self._embedding_cache: dict[str, np.ndarray] = {}

    def calculate_similarity(self, a: str, b: str) -> float:
        """Calculate similarity between two strings (0=different, 1=identical)."""
        if self.method == DiversityMethod.EMBEDDING_COSINE:
            return self._cosine_similarity(a, b)
        elif self.method == DiversityMethod.JACCARD:
            return self._jaccard_similarity(a, b)
        elif self.method == DiversityMethod.EDIT_DISTANCE:
            return self._edit_distance_similarity(a, b)
        elif self.method == DiversityMethod.SEMANTIC_HASH:
            return self._semantic_hash_similarity(a, b)
        return 0.0

    def _cosine_similarity(self, a: str, b: str) -> float:
        """Cosine similarity using simple TF-IDF style vectors."""
        # Simple word-based vectors (replace with real embeddings in production)
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())

        if not words_a or not words_b:
            return 0.0

        all_words = words_a | words_b
        vec_a = np.array([1.0 if w in words_a else 0.0 for w in all_words])
        vec_b = np.array([1.0 if w in words_b else 0.0 for w in all_words])

        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    def _jaccard_similarity(self, a: str, b: str) -> float:
        """Jaccard similarity of token sets."""
        tokens_a = set(a.lower().split())
        tokens_b = set(b.lower().split())
        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)

    def _edit_distance_similarity(self, a: str, b: str) -> float:
        """Normalized edit distance similarity."""
        # Simple Levenshtein-like
        if len(a) < len(b):
            a, b = b, a
        if len(b) == 0:
            return 0.0

        previous_row = list(range(len(b) + 1))
        for i, ca in enumerate(a):
            current_row = [i + 1]
            for j, cb in enumerate(b):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (ca != cb)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        distance = previous_row[-1]
        max_len = max(len(a), len(b))
        return 1.0 - (distance / max_len)

    def _semantic_hash_similarity(self, a: str, b: str) -> float:
        """Semantic hash similarity (simhash)."""
        # Simple simhash implementation
        def simhash(text: str, bits: int = 64) -> int:
            words = text.lower().split()
            if not words:
                return 0
            v = [0] * bits
            for word in words:
                h = hash(word)
                for i in range(bits):
                    if h & (1 << i):
                        v[i] += 1
                    else:
                        v[i] -= 1
            fingerprint = 0
            for i in range(bits):
                if v[i] > 0:
                    fingerprint |= (1 << i)
            return fingerprint

        h1 = simhash(a)
        h2 = simhash(b)
        # Hamming distance
        xor = h1 ^ h2
        distance = bin(xor).count("1")
        return 1.0 - (distance / 64.0)


class TemperatureScheduler:
    """Temperature scheduling for generation diversity."""

    def __init__(
        self,
        initial_temp: float = 0.7,
        min_temp: float = 0.1,
        max_temp: float = 1.0,
        schedule: str = "linear",
    ) -> None:
        self.initial_temp = initial_temp
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.schedule = schedule

    def get_temperature(self, iteration: int, total: int, performance: float | None = None) -> float:
        """Get temperature for given iteration."""
        if self.schedule == "constant":
            return self.initial_temp

        progress = iteration / max(total - 1, 1)

        if self.schedule == "linear":
            temp = self.initial_temp * (1 - progress) + self.min_temp * progress
        elif self.schedule == "cosine":
            temp = self.min_temp + (self.initial_temp - self.min_temp) * (1 + math.cos(math.pi * progress)) / 2
        elif self.schedule == "exponential":
            temp = self.initial_temp * (self.min_temp / self.initial_temp) ** progress
        elif self.schedule == "adaptive" and performance is not None:
            # Lower temp if performance is good, higher if struggling
            temp = self.initial_temp * (1 - performance * 0.5)
        else:
            temp = self.initial_temp

        return max(self.min_temp, min(self.max_temp, temp))


class BestOfN(Generic[T]):
    """
    Best-of-N sampling with multiple verifiers and diversity penalty.

    Flow:
    1. Generate N candidates with temperature scheduling
    2. Verify each candidate with PRM, ORM, LLM-Judge
    3. Apply diversity penalty
    4. Select best via weighted confidence
    """

    def __init__(
        self,
        generator: Callable[[str, float, dict[str, Any]], T],
        verifiers: list[Verifier[T]] | None = None,
        config: BestOfNConfig | None = None,
        diversity_calculator: DiversityCalculator | None = None,
        temperature_scheduler: TemperatureScheduler | None = None,
    ) -> None:
        self.generator = generator
        self.config = config or BestOfNConfig()
        self.verifiers = verifiers or []
        self.diversity_calculator = diversity_calculator or DiversityCalculator(self.config.diversity_method)
        self.temperature_scheduler = temperature_scheduler or TemperatureScheduler(
            initial_temp=self.config.temperature,
            min_temp=self.config.min_temperature,
            max_temp=self.config.max_temperature,
            schedule=self.config.temperature_schedule,
        )

        # Validate verifier weights
        if self.verifiers:
            verifier_types = {v.get_type() for v in self.verifiers}
            weight_types = set(self.config.verifier_weights.keys())
            if not verifier_types.issuperset(weight_types):
                missing = weight_types - verifier_types
                raise ValueError(f"Missing verifiers for weights: {missing}")

    def add_verifier(self, verifier: Verifier[T]) -> None:
        """Add a verifier."""
        self.verifiers.append(verifier)

    def generate_candidates(
        self,
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> list[Candidate[T]]:
        """Generate N candidates with temperature scheduling."""
        candidates = []

        for i in range(self.config.n_candidates):
            # Get temperature for this iteration
            temp = self.temperature_scheduler.get_temperature(i, self.config.n_candidates)

            # Generate candidate
            gen_kwargs = {**self.config.generator_kwargs, "temperature": temp}
            content = self.generator(problem, temp, gen_kwargs)

            candidate = Candidate(
                content=content,
                generation_params={"temperature": temp, "iteration": i, **gen_kwargs},
                metadata={"problem": problem, "context": context or {}},
            )
            candidates.append(candidate)

        return candidates

    def verify_candidates(
        self,
        candidates: list[Candidate[T]],
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> list[Candidate[T]]:
        """Verify all candidates with all verifiers."""
        for candidate in candidates:
            verifier_scores = {}

            for verifier in self.verifiers:
                score = verifier.verify(candidate, problem, context)
                verifier_scores[verifier.get_type()] = score

            candidate.verifier_scores = verifier_scores
            candidate.score = self._compute_weighted_score(verifier_scores)

        return candidates

    def _compute_weighted_score(self, verifier_scores: dict[VerifierType, float]) -> float:
        """Compute weighted score from verifier scores."""
        total_weight = 0.0
        weighted_sum = 0.0

        for v_type, score in verifier_scores.items():
            weight = self.config.verifier_weights.get(v_type, 0.0)
            weighted_sum += score * weight
            total_weight += weight

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def apply_diversity_penalty(self, candidates: list[Candidate[T]]) -> list[Candidate[T]]:
        """Apply diversity penalty to candidate scores."""
        if len(candidates) <= 1:
            return candidates

        # Calculate pairwise similarities
        n = len(candidates)
        similarity_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                sim = self.diversity_calculator.calculate_similarity(
                    str(candidates[i].content),
                    str(candidates[j].content),
                )
                similarity_matrix[i, j] = sim
                similarity_matrix[j, i] = sim

        # For each candidate, compute average similarity to others
        for i in range(n):
            avg_sim = similarity_matrix[i].sum() / (n - 1) if n > 1 else 0.0

            # Apply penalty if too similar to others
            if avg_sim > self.config.diversity_threshold:
                penalty = self.config.diversity_penalty * (avg_sim - self.config.diversity_threshold)
                candidates[i].score = max(0.0, candidates[i].score - penalty)
                candidates[i].metadata["diversity_penalty"] = penalty
                candidates[i].metadata["avg_similarity"] = avg_sim

        return candidates

    def compute_confidence(self, candidates: list[Candidate[T]]) -> list[Candidate[T]]:
        """Compute weighted confidence for each candidate."""
        if not candidates:
            return candidates

        scores = [c.score for c in candidates]
        max_score = max(scores) if scores else 0.0
        min_score = min(scores) if scores else 0.0
        score_range = max_score - min_score

        for candidate in candidates:
            # Normalized score
            norm_score = (candidate.score - min_score) / score_range if score_range > 0 else 0.5

            # Verifier agreement (lower variance = higher confidence)
            verifier_values = list(candidate.verifier_scores.values())
            agreement = 1.0 - np.std(verifier_values) if len(verifier_values) > 1 else 1.0

            # Diversity bonus (lower similarity = higher confidence)
            diversity_bonus = 1.0 - candidate.metadata.get("avg_similarity", 0.0)

            # Weighted confidence
            confidence = (
                0.5 * norm_score +
                0.3 * agreement +
                0.2 * diversity_bonus
            )
            candidate.confidence = max(0.0, min(1.0, confidence))

        return candidates

    def select_best(
        self,
        candidates: list[Candidate[T]],
    ) -> Candidate[T] | None:
        """Select best candidate based on selection method."""
        if not candidates:
            return None

        # Filter by minimum confidence
        eligible = [c for c in candidates if c.confidence >= self.config.min_confidence_threshold]
        if not eligible:
            eligible = candidates  # Fallback to all

        if self.config.selection_method == "max_score":
            return max(eligible, key=lambda c: c.score)
        elif self.config.selection_method == "majority_vote":
            # For discrete outputs, could implement voting
            return max(eligible, key=lambda c: c.confidence)
        else:  # weighted_confidence (default)
            return max(eligible, key=lambda c: c.confidence)

    def run(
        self,
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> tuple[Candidate[T] | None, list[Candidate[T]]]:
        """
        Run full Best-of-N pipeline.

        Returns:
            Tuple of (best_candidate, all_candidates)
        """
        # 1. Generate candidates
        candidates = self.generate_candidates(problem, context)

        # 2. Verify candidates
        candidates = self.verify_candidates(candidates, problem, context)

        # 3. Apply diversity penalty
        candidates = self.apply_diversity_penalty(candidates)

        # 4. Compute confidence
        candidates = self.compute_confidence(candidates)

        # 5. Select best
        best = self.select_best(candidates)

        return best, candidates


# Convenience function for quick usage
def create_best_of_n(
    generator: Callable[[str, float, dict[str, Any]], str],
    llm_client: Callable[[str], str] | None = None,
    ground_truth: str | None = None,
    n_candidates: int = 8,
    temperature: float = 0.7,
) -> BestOfN[str]:
    """Create a BestOfN instance with default verifiers."""
    config = BestOfNConfig(
        n_candidates=n_candidates,
        temperature=temperature,
    )

    verifiers: list[Verifier[str]] = [
        PRMVerifier(llm_client),
        ORMVerifier(llm_client, ground_truth),
    ]

    if llm_client:
        verifiers.append(LLMJudgeVerifier(llm_client))

    return BestOfN(generator, verifiers, config)


# Example usage
if __name__ == "__main__":
    # Mock generator for testing
    def mock_generator(problem: str, temperature: float, kwargs: dict) -> str:
        templates = [
            f"Step 1: Analyze {problem}\nStep 2: Apply method\nAnswer: 42",
            f"First, understand {problem}\nThen, compute step by step\nResult: 42",
            f"Let me solve {problem}\nUsing formula: x = 42\nFinal answer: 42",
            f"Problem: {problem}\nReasoning: ...\nAnswer: 24",  # Wrong answer
            f"Solving {problem}...\nAnswer: 42",
        ]
        return random.choice(templates)

    # Mock LLM client
    def mock_llm(prompt: str) -> str:
        if "Rate the quality" in prompt:
            return "0.8"
        elif "Rate the correctness" in prompt:
            return "0.9"
        elif "Evaluate this response" in prompt:
            return "0.85"
        return "0.7"

    bon = create_best_of_n(
        generator=mock_generator,
        llm_client=mock_llm,
        ground_truth="42",
        n_candidates=5,
    )

    best, all_candidates = bon.run("What is the answer to life?")

    print(f"Best candidate: {best.content if best else 'None'}")
    print(f"Best score: {best.score if best else 'N/A'}")
    print(f"Best confidence: {best.confidence if best else 'N/A'}")
    print(f"\nAll candidates:")
    for i, c in enumerate(all_candidates):
        print(f"  {i}: score={c.score:.3f}, conf={c.confidence:.3f}, verifiers={c.verifier_scores}")