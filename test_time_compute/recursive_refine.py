"""
Recursive Self-Improvement - P9-T5

Iterative critique → revise → verify loop with convergence detection.
Integrates with SelfCorrection (P2-T10).
"""

from __future__ import annotations

import abc
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Generic, Optional, TypeVar

import numpy as np

T = TypeVar("T")


class ConvergenceReason(str, Enum):
    """Reasons for convergence."""
    MAX_ITERATIONS = "max_iterations"
    CRITIQUE_STABLE = "critique_stable"
    SCORE_PLATEAU = "score_plateau"
    NO_IMPROVEMENT = "no_improvement"
    VERIFIED = "verified"
    ERROR = "error"


@dataclass(slots=True)
class Critique(Generic[T]):
    """A critique of a candidate."""
    perspective: str
    severity: str  # low, medium, high, critical
    message: str
    location: Optional[str] = None
    suggestion: Optional[str] = None
    confidence: float = 0.8
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "perspective": self.perspective,
            "severity": self.severity,
            "message": self.message,
            "location": self.location,
            "suggestion": self.suggestion,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Critique":
        return cls(**data)


@dataclass(slots=True)
class Revision(Generic[T]):
    """A revision attempt."""
    iteration: int
    original: T
    revised: T
    critique: list[Critique[T]]
    diff: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VerificationResult(Generic[T]):
    """Result of verification."""
    passed: bool
    score: float  # 0-1
    details: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RefinementConfig:
    """Configuration for recursive refinement."""
    max_iterations: int = 5
    convergence_threshold: float = 0.1  # Critique similarity threshold
    score_plateau_threshold: float = 0.01  # Min score improvement
    min_iterations: int = 1

    # Critique
    critique_perspectives: list[str] = field(default_factory=lambda: [
        "correctness",
        "completeness",
        "clarity",
        "efficiency",
        "robustness",
    ])
    perspective_weights: dict[str, float] = field(default_factory=lambda: {
        "correctness": 1.0,
        "completeness": 0.8,
        "clarity": 0.6,
        "efficiency": 0.5,
        "robustness": 0.7,
    })

    # Verification
    verification_threshold: float = 0.8  # Score to consider verified
    require_verification: bool = True

    # Revision
    max_revision_length_ratio: float = 2.0  # Max length increase

    # Convergence
    similarity_metric: str = "jaccard"  # "jaccard", "cosine", "edit", "semantic"
    critique_history_size: int = 3  # Number of previous critiques to compare


@dataclass(slots=True)
class RefinementResult(Generic[T]):
    """Result of recursive refinement."""
    success: bool
    final_candidate: T
    best_candidate: T
    iterations: int
    convergence_reason: ConvergenceReason
    history: list[Revision[T]]
    scores: list[float]
    critiques_history: list[list[Critique[T]]]
    total_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class CritiqueGenerator(abc.ABC, Generic[T]):
    """Abstract critique generator."""

    @abc.abstractmethod
    def generate_critiques(
        self,
        candidate: T,
        problem: str,
        context: dict[str, Any] | None = None,
        iteration: int = 0,
    ) -> list[Critique[T]]:
        """Generate critiques for a candidate."""
        pass


class LLMCritiqueGenerator(CritiqueGenerator[str]):
    """LLM-based critique generator with multiple perspectives."""

    def __init__(
        self,
        llm_client: Callable[[str], str],
        config: RefinementConfig | None = None,
        custom_prompts: dict[str, str] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.config = config or RefinementConfig()
        self.custom_prompts = custom_prompts or {}

    def generate_critiques(
        self,
        candidate: str,
        problem: str,
        context: dict[str, Any] | None = None,
        iteration: int = 0,
    ) -> list[Critique[str]]:
        """Generate multi-perspective critiques."""
        all_critiques = []

        for perspective in self.config.critique_perspectives:
            prompt = self._build_prompt(perspective, candidate, problem, context, iteration)
            response = self.llm_client(prompt)
            critiques = self._parse_critiques(response, perspective)
            all_critiques.extend(critiques)

        return all_critiques

    def _build_prompt(
        self,
        perspective: str,
        candidate: str,
        problem: str,
        context: dict[str, Any] | None,
        iteration: int,
    ) -> str:
        """Build critique prompt for perspective."""
        if perspective in self.custom_prompts:
            base_prompt = self.custom_prompts[perspective]
        else:
            base_prompt = self._default_prompt(perspective)

        return f"""{base_prompt}

Problem: {problem}
Iteration: {iteration + 1}
Candidate:
```
{candidate}
```

Context: {json.dumps(context or {}, indent=2)}

Provide critiques in JSON format:
[
  {{
    "severity": "low|medium|high|critical",
    "message": "Specific issue description",
    "location": "Optional location reference",
    "suggestion": "Concrete fix suggestion",
    "confidence": 0.9
  }}
]"""

    def _default_prompt(self, perspective: str) -> str:
        """Default prompts for each perspective."""
        prompts = {
            "correctness": """Analyze for correctness issues:
- Logic errors, off-by-one, edge cases
- Incorrect algorithms or formulas
- Type mismatches, None handling
- Exception handling gaps
- Mathematical errors""",
            "completeness": """Analyze for completeness:
- Missing steps or explanations
- Unhandled cases or conditions
- Incomplete problem coverage
- Missing validation or verification
- Partial solutions""",
            "clarity": """Analyze for clarity:
- Ambiguous or confusing language
- Missing explanations for complex steps
- Poor structure or organization
- Jargon without definition
- Hard to follow reasoning""",
            "efficiency": """Analyze for efficiency:
- Redundant computations
- Suboptimal algorithms
- Unnecessary complexity
- Missing optimizations
- Resource waste""",
            "robustness": """Analyze for robustness:
- Edge case handling
- Error recovery
- Input validation
- Assumption checking
- Failure modes""",
        }
        return prompts.get(perspective, f"Analyze for {perspective} issues.")

    def _parse_critiques(self, response: str, perspective: str) -> list[Critique[str]]:
        """Parse LLM response into critiques."""
        critiques = []

        # Extract JSON
        json_str = self._extract_json(response)
        try:
            data = json.loads(json_str)
            if isinstance(data, list):
                for item in data:
                    critiques.append(Critique(
                        perspective=perspective,
                        severity=item.get("severity", "medium"),
                        message=item.get("message", ""),
                        location=item.get("location"),
                        suggestion=item.get("suggestion"),
                        confidence=item.get("confidence", 0.8),
                    ))
        except json.JSONDecodeError:
            # Fallback: parse as text lines
            for line in response.split("\n"):
                line = line.strip()
                if line and not line.startswith("#") and len(line) > 10:
                    critiques.append(Critique(
                        perspective=perspective,
                        severity="medium",
                        message=line,
                        confidence=0.5,
                    ))

        return critiques

    def _extract_json(self, text: str) -> str:
        """Extract JSON from response."""
        text = text.strip()
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            return text[start:end+1]
        return text


class Reviser(abc.ABC, Generic[T]):
    """Abstract reviser."""

    @abc.abstractmethod
    def revise(
        self,
        candidate: T,
        critiques: list[Critique[T]],
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> tuple[T, str]:
        """
        Revise candidate based on critiques.

        Returns:
            Tuple of (revised_candidate, diff_description)
        """
        pass


class LLMReviser(Reviser[str]):
    """LLM-based reviser."""

    def __init__(
        self,
        llm_client: Callable[[str], str],
        config: RefinementConfig | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.config = config or RefinementConfig()

    def revise(
        self,
        candidate: str,
        critiques: list[Critique[str]],
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Revise candidate using LLM."""
        if not critiques:
            return candidate, "No critiques to address"

        critique_summary = self._format_critiques(critiques)

        prompt = f"""Revise the following candidate to address all critiques.

Problem: {problem}

Original Candidate:
```
{candidate}
```

Critiques to Address:
{critique_summary}

Provide the complete revised candidate (no markdown, just the content):"""

        try:
            response = self.llm_client(prompt)
            revised = self._extract_content(response)

            # Validate length
            max_len = int(len(candidate) * self.config.max_revision_length_ratio)
            if len(revised) > max_len:
                revised = revised[:max_len] + "..."

            # Generate diff
            diff = self._generate_diff(candidate, revised)

            return revised, diff
        except Exception as e:
            return candidate, f"Revision failed: {e}"

    def _format_critiques(self, critiques: list[Critique[str]]) -> str:
        """Format critiques for prompt."""
        lines = []
        for i, c in enumerate(critiques, 1):
            lines.append(f"{i}. [{c.perspective}/{c.severity}] {c.message}")
            if c.suggestion:
                lines.append(f"   → Suggestion: {c.suggestion}")
            if c.location:
                lines.append(f"   → Location: {c.location}")
        return "\n".join(lines)

    def _extract_content(self, response: str) -> str:
        """Extract content from LLM response."""
        response = response.strip()
        if "```" in response:
            # Find code block
            parts = response.split("```")
            for part in parts:
                part = part.strip()
                if part and not part.startswith(("python", "json", "text")):
                    return part
        return response

    def _generate_diff(self, original: str, revised: str) -> str:
        """Generate simple diff description."""
        import difflib
        diff = list(difflib.unified_diff(
            original.splitlines(keepends=True),
            revised.splitlines(keepends=True),
            fromfile="original",
            tofile="revised",
            n=3,
        ))
        return "".join(diff[:50])  # Limit diff size


class Verifier(abc.ABC, Generic[T]):
    """Abstract verifier."""

    @abc.abstractmethod
    def verify(
        self,
        candidate: T,
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> VerificationResult[T]:
        """Verify candidate."""
        pass


class LLMVerifier(Verifier[str]):
    """LLM-based verifier."""

    def __init__(
        self,
        llm_client: Callable[[str], str],
        criteria: list[str] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.criteria = criteria or [
            "Correctness",
            "Completeness",
            "Clarity",
        ]

    def verify(
        self,
        candidate: str,
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> VerificationResult[str]:
        """Verify using LLM."""
        criteria_str = "\n".join(f"- {c}" for c in self.criteria)
        prompt = f"""Verify this solution (0.0-1.0):

Problem: {problem}
Solution: {candidate}

Criteria:
{criteria_str}

Return JSON: {{"score": 0.0-1.0, "passed": true/false, "details": {{}}, "errors": []}}"""
        try:
            response = self.llm_client(prompt)
            data = json.loads(self._extract_json(response))
            return VerificationResult(
                passed=data.get("passed", False),
                score=max(0.0, min(1.0, data.get("score", 0.0))),
                details=data.get("details", {}),
                errors=data.get("errors", []),
            )
        except Exception as e:
            return VerificationResult(
                passed=False,
                score=0.0,
                details={"error": str(e)},
                errors=[str(e)],
            )

    def _extract_json(self, text: str) -> str:
        text = text.strip()
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start:end+1]
        return text


class SimilarityCalculator:
    """Calculate similarity between critiques for convergence detection."""

    def __init__(self, method: str = "jaccard") -> None:
        self.method = method

    def calculate(self, critiques_a: list[Critique], critiques_b: list[Critique]) -> float:
        """Calculate similarity between two critique lists (0=different, 1=identical)."""
        if not critiques_a and not critiques_b:
            return 1.0
        if not critiques_a or not critiques_b:
            return 0.0

        # Convert critiques to sets of messages
        set_a = {c.message.lower().strip() for c in critiques_a}
        set_b = {c.message.lower().strip() for c in critiques_b}

        if self.method == "jaccard":
            return self._jaccard(set_a, set_b)
        elif self.method == "cosine":
            return self._cosine(set_a, set_b)
        elif self.method == "edit":
            return self._edit_similarity(critiques_a, critiques_b)
        elif self.method == "semantic":
            return self._semantic_similarity(critiques_a, critiques_b)
        return 0.0

    def _jaccard(self, set_a: set, set_b: set) -> float:
        if not set_a and not set_b:
            return 1.0
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    def _cosine(self, set_a: set, set_b: set) -> float:
        all_items = list(set_a | set_b)
        if not all_items:
            return 1.0
        vec_a = np.array([1.0 if item in set_a else 0.0 for item in all_items])
        vec_b = np.array([1.0 if item in set_b else 0.0 for item in all_items])
        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    def _edit_similarity(self, critiques_a: list[Critique], critiques_b: list[Critique]) -> float:
        """Average pairwise edit distance similarity."""
        if not critiques_a or not critiques_b:
            return 0.0

        total_sim = 0.0
        count = 0
        for ca in critiques_a:
            for cb in critiques_b:
                sim = self._string_similarity(ca.message, cb.message)
                total_sim += sim
                count += 1
        return total_sim / count if count > 0 else 0.0

    def _string_similarity(self, a: str, b: str) -> float:
        """Normalized edit distance similarity."""
        if len(a) < len(b):
            a, b = b, a
        if len(b) == 0:
            return 0.0

        prev_row = list(range(len(b) + 1))
        for i, ca in enumerate(a):
            curr_row = [i + 1]
            for j, cb in enumerate(b):
                ins = prev_row[j + 1] + 1
                del_ = curr_row[j] + 1
                sub = prev_row[j] + (ca != cb)
                curr_row.append(min(ins, del_, sub))
            prev_row = curr_row

        distance = prev_row[-1]
        max_len = max(len(a), len(b))
        return 1.0 - (distance / max_len)

    def _semantic_similarity(self, critiques_a: list[Critique], critiques_b: list[Critique]) -> float:
        """Semantic hash similarity (simhash)."""
        def simhash(texts: list[str], bits: int = 64) -> int:
            v = [0] * bits
            for text in texts:
                words = text.lower().split()
                for word in words:
                    h = hash(word)
                    for i in range(bits):
                        if h & (1 << i):
                            v[i] += 1
                        else:
                            v[i] -= 1
            fp = 0
            for i in range(bits):
                if v[i] > 0:
                    fp |= (1 << i)
            return fp

        texts_a = [c.message for c in critiques_a]
        texts_b = [c.message for c in critiques_b]

        h1 = simhash(texts_a)
        h2 = simhash(texts_b)
        xor = h1 ^ h2
        distance = bin(xor).count("1")
        return 1.0 - (distance / 64.0)


class RecursiveRefine(Generic[T]):
    """
    Recursive self-improvement: critique → revise → verify loop.

    Integrates with SelfCorrection (P2-T10).
    """

    def __init__(
        self,
        critique_generator: CritiqueGenerator[T],
        reviser: Reviser[T],
        verifier: Verifier[T] | None = None,
        config: RefinementConfig | None = None,
        similarity_calculator: SimilarityCalculator | None = None,
        on_iteration: Callable[[int, Revision[T], VerificationResult[T]], None] | None = None,
    ) -> None:
        self.critique_generator = critique_generator
        self.reviser = reviser
        self.verifier = verifier
        self.config = config or RefinementConfig()
        self.similarity_calculator = similarity_calculator or SimilarityCalculator(self.config.similarity_metric)
        self.on_iteration = on_iteration

        # History
        self.history: list[Revision[T]] = []
        self.scores: list[float] = []
        self.critiques_history: list[list[Critique[T]]] = []

    def refine(
        self,
        initial_candidate: T,
        problem: str,
        context: dict[str, Any] | None = None,
    ) -> RefinementResult[T]:
        """Run recursive refinement loop."""
        start_time = time.perf_counter()
        self.history.clear()
        self.scores.clear()
        self.critiques_history.clear()

        current = initial_candidate
        best_candidate = current
        best_score = -1.0
        previous_critiques: list[Critique[T]] = []
        convergence_reason = ConvergenceReason.MAX_ITERATIONS

        for iteration in range(self.config.max_iterations):
            # Step 1: Critique
            critiques = self.critique_generator.generate_critiques(
                current, problem, context, iteration
            )
            self.critiques_history.append(critiques)

            # Step 2: Verify current (before revision)
            verification = None
            if self.verifier:
                verification = self.verifier.verify(current, problem, context)
                self.scores.append(verification.score)

                if verification.score > best_score:
                    best_score = verification.score
                    best_candidate = current

                # Check if verified
                if verification.passed and verification.score >= self.config.verification_threshold:
                    convergence_reason = ConvergenceReason.VERIFIED
                    break

            # Check convergence (after min iterations)
            if iteration >= self.config.min_iterations:
                # Critique stability
                if previous_critiques:
                    similarity = self.similarity_calculator.calculate(previous_critiques, critiques)
                    if similarity >= (1.0 - self.config.convergence_threshold):
                        convergence_reason = ConvergenceReason.CRITIQUE_STABLE
                        break

                # Score plateau
                if len(self.scores) >= 2:
                    improvement = self.scores[-1] - self.scores[-2]
                    if improvement < self.config.score_plateau_threshold:
                        convergence_reason = ConvergenceReason.SCORE_PLATEAU
                        break

                # No improvement in best score
                if iteration >= 2 and best_score == self.scores[-2] == self.scores[-3]:
                    convergence_reason = ConvergenceReason.NO_IMPROVEMENT
                    break

            # Step 3: Revise
            revised, diff = self.reviser.revise(current, critiques, problem, context)

            # Record revision
            revision = Revision(
                iteration=iteration,
                original=current,
                revised=revised,
                critique=critiques,
                diff=diff,
                metadata={"verification_score": verification.score if verification else None},
            )
            self.history.append(revision)

            # Callback
            if self.on_iteration and verification:
                self.on_iteration(iteration, revision, verification)

            # Update for next iteration
            previous_critiques = critiques
            current = revised

        # Final verification of best candidate
        final_verification = None
        if self.verifier:
            final_verification = self.verifier.verify(best_candidate, problem, context)

        total_time = (time.perf_counter() - start_time) * 1000

        return RefinementResult(
            success=final_verification.passed if final_verification else True,
            final_candidate=current,
            best_candidate=best_candidate,
            iterations=len(self.history),
            convergence_reason=convergence_reason,
            history=self.history.copy(),
            scores=self.scores.copy(),
            critiques_history=self.critiques_history.copy(),
            total_time_ms=total_time,
            metadata={
                "best_score": best_score,
                "final_score": final_verification.score if final_verification else None,
            },
        )

    def get_best_revision(self) -> Revision[T] | None:
        """Get the revision with highest verification score."""
        if not self.history or not self.scores:
            return None
        best_idx = np.argmax(self.scores)
        return self.history[best_idx]

    def get_critique_trajectory(self) -> list[dict[str, Any]]:
        """Get trajectory of critique severity over iterations."""
        trajectory = []
        for i, critiques in enumerate(self.critiques_history):
            severity_counts = {"low": 0, "medium": 0, "high": 0, "critical": 0}
            for c in critiques:
                severity_counts[c.severity] = severity_counts.get(c.severity, 0) + 1
            trajectory.append({
                "iteration": i,
                "total_critiques": len(critiques),
                "severity_counts": severity_counts,
                "score": self.scores[i] if i < len(self.scores) else None,
            })
        return trajectory


# Integration with SelfCorrection (P2-T10)
def create_recursive_refine_from_self_correction(
    self_correction,  # SelfCorrection instance
    verifier: Verifier[str] | None = None,
    config: RefinementConfig | None = None,
) -> RecursiveRefine[str]:
    """
    Create RecursiveRefine from existing SelfCorrection.

    Reuses SelfCorrection's critique generator and fix applicator.
    """
    # Adapter classes to bridge interfaces
    class CritiqueAdapter(CritiqueGenerator[str]):
        def generate_critiques(self, candidate, problem, context, iteration):
            agg_critique = self_correction.critique_generator.critique(candidate, context)
            return agg_critique.critiques

    class ReviserAdapter(Reviser[str]):
        def revise(self, candidate, critiques, problem, context):
            # Convert critiques to AggregatedCritique format
            from self_correction import AggregatedCritique
            agg = AggregatedCritique(
                critiques=critiques,
                overall_severity=max((c.severity for c in critiques), default="low"),
                summary="; ".join(c.message for c in critiques),
                weighted_score=sum(c.confidence for c in critiques) / len(critiques) if critiques else 0,
            )
            fixed = self_correction.fix_applicator.apply(candidate, agg)
            diff = self_correction.fix_applicator.generate_diff(candidate, fixed)
            return fixed, diff

    return RecursiveRefine(
        critique_generator=CritiqueAdapter(),
        reviser=ReviserAdapter(),
        verifier=verifier,
        config=config,
    )


# Example usage
if __name__ == "__main__":
    # Mock LLM
    def mock_llm(prompt: str) -> str:
        if "Analyze for correctness" in prompt:
            return '[{"severity": "high", "message": "Division by zero risk", "suggestion": "Add check for zero denominator", "confidence": 0.9}]'
        elif "Analyze for completeness" in prompt:
            return '[{"severity": "medium", "message": "Missing edge case for negative input", "suggestion": "Handle negative numbers", "confidence": 0.8}]'
        elif "Analyze for clarity" in prompt:
            return '[{"severity": "low", "message": "Variable names unclear", "suggestion": "Use descriptive names", "confidence": 0.7}]'
        elif "Analyze for efficiency" in prompt:
            return '[{"severity": "low", "message": "Redundant computation", "suggestion": "Cache results", "confidence": 0.6}]'
        elif "Analyze for robustness" in prompt:
            return '[{"severity": "medium", "message": "No input validation", "suggestion": "Add validation", "confidence": 0.7}]'
        elif "Revise the following candidate" in prompt:
            return """def safe_divide(a, b):
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b

def process(value):
    if value < 0:
        value = abs(value)
    return safe_divide(10, value)"""
        elif "Verify this solution" in prompt:
            return '{"score": 0.9, "passed": true, "details": {}, "errors": []}'
        return '{"score": 0.5, "passed": false, "details": {}, "errors": ["generic"]}'

    config = RefinementConfig(
        max_iterations=5,
        convergence_threshold=0.1,
        verification_threshold=0.85,
    )

    critique_gen = LLMCritiqueGenerator(mock_llm, config)
    reviser = LLMReviser(mock_llm, config)
    verifier = LLMVerifier(mock_llm)

    refiner = RecursiveRefine(
        critique_generator=critique_gen,
        reviser=reviser,
        verifier=verifier,
        config=config,
    )

    initial = """def divide(a, b):
    return a / b

def process(value):
    return divide(10, value)"""

    result = refiner.refine(initial, "Write a safe division function")

    print(f"Success: {result.success}")
    print(f"Iterations: {result.iterations}")
    print(f"Convergence: {result.convergence_reason.value}")
    print(f"Time: {result.total_time_ms:.1f}ms")
    print(f"\nBest candidate:\n{result.best_candidate}")
    print(f"\nCritique trajectory:")
    for t in refiner.get_critique_trajectory():
        print(f"  Iter {t['iteration']}: {t['total_critiques']} critiques, score={t['score']}")