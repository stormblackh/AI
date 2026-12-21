"""
Adaptive Compute Allocation - P9-T6

Dynamic compute allocation based on query complexity.
Complexity estimator → thinking budget per query.
Token allocation: low/med/high thinking tokens (o1-style).
"""

from __future__ import annotations

import abc
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np


class TaskType(str, Enum):
    """Types of tasks for complexity estimation."""
    FACTUAL_QA = "factual_qa"
    REASONING = "reasoning"
    CODING = "coding"
    MATH = "math"
    CREATIVE = "creative"
    ANALYSIS = "analysis"
    PLANNING = "planning"
    DEBUGGING = "debugging"
    UNKNOWN = "unknown"


class ComplexityLevel(str, Enum):
    """Complexity levels."""
    TRIVIAL = "trivial"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


@dataclass(slots=True)
class ComputeBudget:
    """Compute budget allocation."""
    thinking_tokens: int
    max_iterations: int
    temperature: float
    verifier_passes: int
    search_width: int
    search_depth: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thinking_tokens": self.thinking_tokens,
            "max_iterations": self.max_iterations,
            "temperature": self.temperature,
            "verifier_passes": self.verifier_passes,
            "search_width": self.search_width,
            "search_depth": self.search_depth,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class ComplexitySignal:
    """A single complexity signal."""
    name: str
    value: float  # Normalized 0-1
    weight: float
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "weight": self.weight,
            "description": self.description,
        }


@dataclass(slots=True)
class ComplexityAnalysis:
    """Result of complexity analysis."""
    task_type: TaskType
    complexity_level: ComplexityLevel
    overall_score: float  # 0-1
    signals: list[ComplexitySignal]
    recommended_budget: ComputeBudget
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ComplexityEstimator(abc.ABC):
    """Abstract complexity estimator."""

    @abc.abstractmethod
    def estimate(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> ComplexityAnalysis:
        """Estimate query complexity."""
        pass


class HeuristicComplexityEstimator(ComplexityEstimator):
    """
    Heuristic-based complexity estimator.

    Uses multiple signals:
    - Token count
    - Entropy (vocabulary diversity)
    - Task type keywords
    - Few-shot examples
    - Question structure
    - Required reasoning steps
    """

    def __init__(
        self,
        task_type_keywords: dict[TaskType, list[str]] | None = None,
        signal_weights: dict[str, float] | None = None,
    ) -> None:
        self.task_type_keywords = task_type_keywords or self._default_keywords()
        self.signal_weights = signal_weights or self._default_weights()

    def _default_keywords(self) -> dict[TaskType, list[str]]:
        return {
            TaskType.FACTUAL_QA: [
                "what is", "who is", "when did", "where is", "define",
                "capital of", "population of", "author of",
            ],
            TaskType.REASONING: [
                "why", "how does", "explain", "reason", "because",
                "therefore", "implies", "deduce", "infer", "logic",
            ],
            TaskType.CODING: [
                "code", "function", "class", "algorithm", "implement",
                "debug", "fix", "refactor", "python", "javascript",
                "api", "database", "sql", "regex",
            ],
            TaskType.MATH: [
                "calculate", "solve", "equation", "derivative", "integral",
                "probability", "statistics", "matrix", "vector",
                "theorem", "proof", "compute",
            ],
            TaskType.CREATIVE: [
                "write", "create", "generate", "story", "poem",
                "brainstorm", "idea", "design", "imagine",
            ],
            TaskType.ANALYSIS: [
                "analyze", "compare", "evaluate", "assess", "review",
                "pros and cons", "trade-off", "critique", "examine",
            ],
            TaskType.PLANNING: [
                "plan", "strategy", "roadmap", "steps", "approach",
                "how to", "design system", "architecture",
            ],
            TaskType.DEBUGGING: [
                "error", "bug", "fail", "crash", "exception",
                "traceback", "not working", "broken", "issue",
            ],
        }

    def _default_weights(self) -> dict[str, float]:
        return {
            "token_count": 0.15,
            "entropy": 0.15,
            "task_type": 0.20,
            "few_shot": 0.10,
            "question_structure": 0.15,
            "reasoning_depth": 0.15,
            "domain_specificity": 0.10,
        }

    def estimate(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> ComplexityAnalysis:
        """Estimate complexity using heuristic signals."""
        signals = []

        # Signal 1: Token count
        token_signal = self._estimate_token_count(query)
        signals.append(token_signal)

        # Signal 2: Entropy (vocabulary diversity)
        entropy_signal = self._estimate_entropy(query)
        signals.append(entropy_signal)

        # Signal 3: Task type
        task_type, task_signal = self._estimate_task_type(query)
        signals.append(task_signal)

        # Signal 4: Few-shot examples
        few_shot_signal = self._estimate_few_shot(query, context)
        signals.append(few_shot_signal)

        # Signal 5: Question structure
        structure_signal = self._estimate_question_structure(query)
        signals.append(structure_signal)

        # Signal 6: Reasoning depth indicators
        reasoning_signal = self._estimate_reasoning_depth(query)
        signals.append(reasoning_signal)

        # Signal 7: Domain specificity
        domain_signal = self._estimate_domain_specificity(query)
        signals.append(domain_signal)

        # Compute weighted overall score
        overall_score = sum(s.value * self.signal_weights.get(s.name, 0) for s in signals)
        overall_score = max(0.0, min(1.0, overall_score))

        # Determine complexity level
        complexity_level = self._score_to_level(overall_score)

        # Generate recommended budget
        budget = self._compute_budget(overall_score, complexity_level, task_type)

        # Confidence based on signal agreement
        confidence = self._compute_confidence(signals)

        return ComplexityAnalysis(
            task_type=task_type,
            complexity_level=complexity_level,
            overall_score=overall_score,
            signals=signals,
            recommended_budget=budget,
            confidence=confidence,
            metadata={"query_length": len(query), "signal_count": len(signals)},
        )

    def _estimate_token_count(self, query: str) -> ComplexitySignal:
        """Estimate complexity from token count."""
        # Approximate token count (words * 1.3)
        word_count = len(query.split())
        token_count = word_count * 1.3

        # Normalize: 0-100 tokens -> 0-1
        normalized = min(token_count / 2000, 1.0)

        return ComplexitySignal(
            name="token_count",
            value=normalized,
            weight=self.signal_weights.get("token_count", 0.15),
            description=f"~{int(token_count)} tokens ({word_count} words)",
        )

    def _estimate_entropy(self, query: str) -> ComplexitySignal:
        """Estimate vocabulary entropy."""
        words = query.lower().split()
        if not words:
            return ComplexitySignal("entropy", 0.0, self.signal_weights.get("entropy", 0.15), "Empty query")

        # Unique word ratio
        unique_ratio = len(set(words)) / len(words)

        # Average word length (longer words = more specific/complex)
        avg_len = sum(len(w) for w in words) / len(words)
        len_factor = min(avg_len / 10, 1.0)

        entropy = (unique_ratio + len_factor) / 2

        return ComplexitySignal(
            name="entropy",
            value=entropy,
            weight=self.signal_weights.get("entropy", 0.15),
            description=f"Unique ratio: {unique_ratio:.2f}, Avg word len: {avg_len:.1f}",
        )

    def _estimate_task_type(self, query: str) -> tuple[TaskType, ComplexitySignal]:
        """Detect task type from keywords."""
        query_lower = query.lower()
        scores = {}

        for task_type, keywords in self.task_type_keywords.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            if score > 0:
                scores[task_type] = score

        if scores:
            task_type = max(scores, key=scores.get)
            # Normalize by max possible keywords
            max_kw = max(len(kw) for kw in self.task_type_keywords.values())
            normalized = min(scores[task_type] / 5, 1.0)
        else:
            task_type = TaskType.UNKNOWN
            normalized = 0.3  # Default moderate

        return task_type, ComplexitySignal(
            name="task_type",
            value=normalized,
            weight=self.signal_weights.get("task_type", 0.20),
            description=f"Detected: {task_type.value} (score: {scores.get(task_type, 0)})",
        )

    def _estimate_few_shot(self, query: str, context: dict[str, Any] | None) -> ComplexitySignal:
        """Estimate few-shot complexity."""
        few_shot_count = 0

        # Check context for examples
        if context:
            few_shot_count += len(context.get("examples", []))
            few_shot_count += len(context.get("few_shot", []))

        # Check query for example patterns
        example_patterns = [
            r"example\s*:",
            r"for instance\s*:",
            r"e\.g\.\s*",
            r"sample\s*:",
        ]
        for pattern in example_patterns:
            few_shot_count += len(re.findall(pattern, query, re.IGNORECASE))

        # Normalize: 0-5 examples -> 0-1
        normalized = min(few_shot_count / 5, 1.0)

        return ComplexitySignal(
            name="few_shot",
            value=normalized,
            weight=self.signal_weights.get("few_shot", 0.10),
            description=f"{few_shot_count} examples detected",
        )

    def _estimate_question_structure(self, query: str) -> ComplexitySignal:
        """Estimate complexity from question structure."""
        complexity = 0.0

        # Multiple questions
        question_marks = query.count("?")
        if question_marks > 1:
            complexity += min(question_marks * 0.1, 0.3)

        # Sub-questions (numbered, bullet points)
        sub_patterns = [
            r"^\d+\.\s",  # Numbered list
            r"^-\s",       # Bullet points
            r"^\*\s",      # Asterisk
        ]
        for pattern in sub_patterns:
            matches = len(re.findall(pattern, query, re.MULTILINE))
            complexity += min(matches * 0.05, 0.2)

        # Conditional language
        conditional = ["if", "when", "unless", "provided that", "assuming", "given that"]
        for word in conditional:
            if word in query.lower():
                complexity += 0.05

        # Comparative language
        comparative = ["compare", "versus", "vs", "difference", "similar", "contrast"]
        for word in comparative:
            if word in query.lower():
                complexity += 0.05

        normalized = max(0.0, min(1.0, complexity))

        return ComplexitySignal(
            name="question_structure",
            value=normalized,
            weight=self.signal_weights.get("question_structure", 0.15),
            description=f"Questions: {question_marks}, Conditionals: {sum(1 for w in conditional if w in query.lower())}",
        )

    def _estimate_reasoning_depth(self, query: str) -> ComplexitySignal:
        """Estimate required reasoning depth."""
        depth_indicators = {
            "step by step": 0.3,
            "first": 0.1, "then": 0.1, "next": 0.1, "finally": 0.1,
            "because": 0.15, "therefore": 0.15, "thus": 0.15, "hence": 0.15,
            "derive": 0.2, "prove": 0.25, "proof": 0.25,
            "analyze": 0.2, "evaluate": 0.2, "synthesize": 0.25,
            "recursive": 0.2, "iterative": 0.15, "induction": 0.25,
        }

        query_lower = query.lower()
        depth_score = 0.0
        for indicator, weight in depth_indicators.items():
            if indicator in query_lower:
                depth_score += weight

        normalized = min(depth_score, 1.0)

        return ComplexitySignal(
            name="reasoning_depth",
            value=normalized,
            weight=self.signal_weights.get("reasoning_depth", 0.15),
            description=f"Depth indicators found: {sum(1 for k in depth_indicators if k in query_lower)}",
        )

    def _estimate_domain_specificity(self, query: str) -> ComplexitySignal:
        """Estimate domain-specific complexity."""
        # Technical terms (capitalized acronyms, specialized vocabulary)
        technical_patterns = [
            r"\b[A-Z]{2,}\b",  # Acronyms
            r"\b\w+_\w+\b",     # Snake_case identifiers
            r"\b\w+\(\w*\)",    # Function calls
            r"[{}[\];]",        # Code punctuation
        ]

        tech_score = 0.0
        for pattern in technical_patterns:
            matches = len(re.findall(pattern, query))
            tech_score += min(matches * 0.1, 0.3)

        # Domain keywords
        domains = {
            "ml": ["neural", "gradient", "backprop", "tensor", "epoch", "batch"],
            "crypto": ["hash", "encrypt", "decrypt", "signature", "key", "blockchain"],
            "distributed": ["consensus", "raft", "paxos", "replication", "shard"],
            "compilers": ["ast", "parser", "lexer", "tokenize", "ir", "optimization"],
        }

        domain_score = 0.0
        for domain, keywords in domains.items():
            for kw in keywords:
                if kw in query.lower():
                    domain_score += 0.05

        normalized = min((tech_score + domain_score) / 2, 1.0)

        return ComplexitySignal(
            name="domain_specificity",
            value=normalized,
            weight=self.signal_weights.get("domain_specificity", 0.10),
            description=f"Technical patterns: {sum(len(re.findall(p, query)) for p in technical_patterns)}",
        )

    def _score_to_level(self, score: float) -> ComplexityLevel:
        """Convert score to complexity level."""
        if score < 0.15:
            return ComplexityLevel.TRIVIAL
        elif score < 0.35:
            return ComplexityLevel.LOW
        elif score < 0.55:
            return ComplexityLevel.MEDIUM
        elif score < 0.75:
            return ComplexityLevel.HIGH
        return ComplexityLevel.VERY_HIGH

    def _compute_budget(
        self,
        score: float,
        level: ComplexityLevel,
        task_type: TaskType,
    ) -> ComputeBudget:
        """Compute recommended budget from complexity."""
        # Base budgets per level
        base_budgets = {
            ComplexityLevel.TRIVIAL: ComputeBudget(
                thinking_tokens=128,
                max_iterations=1,
                temperature=0.3,
                verifier_passes=0,
                search_width=1,
                search_depth=1,
            ),
            ComplexityLevel.LOW: ComputeBudget(
                thinking_tokens=512,
                max_iterations=2,
                temperature=0.5,
                verifier_passes=1,
                search_width=2,
                search_depth=2,
            ),
            ComplexityLevel.MEDIUM: ComputeBudget(
                thinking_tokens=2048,
                max_iterations=3,
                temperature=0.7,
                verifier_passes=2,
                search_width=3,
                search_depth=3,
            ),
            ComplexityLevel.HIGH: ComputeBudget(
                thinking_tokens=8192,
                max_iterations=5,
                temperature=0.7,
                verifier_passes=3,
                search_width=5,
                search_depth=4,
            ),
            ComplexityLevel.VERY_HIGH: ComputeBudget(
                thinking_tokens=32768,
                max_iterations=8,
                temperature=0.8,
                verifier_passes=4,
                search_width=8,
                search_depth=5,
            ),
        }

        budget = base_budgets[level]

        # Task-type adjustments
        if task_type == TaskType.MATH:
            budget.thinking_tokens = int(budget.thinking_tokens * 1.5)
            budget.max_iterations += 1
        elif task_type == TaskType.CODING:
            budget.thinking_tokens = int(budget.thinking_tokens * 1.2)
            budget.verifier_passes += 1
        elif task_type == TaskType.REASONING:
            budget.search_depth += 1
            budget.max_iterations += 1
        elif task_type == TaskType.PLANNING:
            budget.search_width += 2
            budget.search_depth += 1

        # Score-based fine-tuning
        budget.thinking_tokens = int(budget.thinking_tokens * (0.5 + score))

        return budget

    def _compute_confidence(self, signals: list[ComplexitySignal]) -> float:
        """Compute confidence from signal agreement."""
        if len(signals) < 2:
            return 0.5

        values = [s.value for s in signals]
        mean_val = np.mean(values)
        std_val = np.std(values)

        # High confidence when signals agree (low std)
        # But also when mean is extreme (very simple or very complex)
        agreement = 1.0 - min(std_val * 2, 1.0)
        extremeness = abs(mean_val - 0.5) * 2  # 0 at 0.5, 1 at 0 or 1

        confidence = (agreement + extremeness) / 2
        return max(0.3, min(0.95, confidence))


class LLMComplexityEstimator(ComplexityEstimator):
    """LLM-based complexity estimator."""

    def __init__(
        self,
        llm_client: Callable[[str], str],
        fallback: ComplexityEstimator | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.fallback = fallback or HeuristicComplexityEstimator()

    def estimate(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> ComplexityAnalysis:
        """Estimate using LLM."""
        prompt = f"""Analyze the complexity of this query (0.0-1.0):

Query: {query}
Context: {json.dumps(context or {}, indent=2)}

Consider:
- Required reasoning steps
- Domain knowledge needed
- Ambiguity level
- Multi-step nature
- Technical depth

Return JSON:
{{
  "score": 0.0-1.0,
  "task_type": "factual_qa|reasoning|coding|math|creative|analysis|planning|debugging|unknown",
  "reasoning": "explanation",
  "signals": {{"signal_name": {{"value": 0.0-1.0, "description": "..."}}}}
}}"""
        try:
            response = self.llm_client(prompt)
            data = json.loads(self._extract_json(response))

            score = max(0.0, min(1.0, data.get("score", 0.5)))
            task_type_str = data.get("task_type", "unknown")
            task_type = TaskType(task_type_str) if task_type_str in TaskType.__members__ else TaskType.UNKNOWN

            # Build signals from LLM response
            signals = []
            for name, info in data.get("signals", {}).items():
                signals.append(ComplexitySignal(
                    name=name,
                    value=info.get("value", 0.5),
                    weight=1.0 / len(data.get("signals", {1})),
                    description=info.get("description", ""),
                ))

            # Use heuristic for level and budget
            heuristic = HeuristicComplexityEstimator()
            level = heuristic._score_to_level(score)
            budget = heuristic._compute_budget(score, level, task_type)

            return ComplexityAnalysis(
                task_type=task_type,
                complexity_level=level,
                overall_score=score,
                signals=signals,
                recommended_budget=budget,
                confidence=0.8,
                metadata={"llm_reasoning": data.get("reasoning", "")},
            )
        except Exception:
            # Fallback to heuristic
            return self.fallback.estimate(query, context)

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


class AdaptiveComputeAllocator:
    """
    Adaptive compute allocator.

    Uses complexity estimator to determine thinking budget.
    Supports o1-style token allocation.
    """

    def __init__(
        self,
        estimator: ComplexityEstimator,
        min_budget: ComputeBudget | None = None,
        max_budget: ComputeBudget | None = None,
        budget_overrides: dict[TaskType, ComputeBudget] | None = None,
    ) -> None:
        self.estimator = estimator
        self.min_budget = min_budget or ComputeBudget(
            thinking_tokens=64,
            max_iterations=1,
            temperature=0.1,
            verifier_passes=0,
            search_width=1,
            search_depth=1,
        )
        self.max_budget = max_budget or ComputeBudget(
            thinking_tokens=65536,
            max_iterations=10,
            temperature=1.0,
            verifier_passes=5,
            search_width=16,
            search_depth=8,
        )
        self.budget_overrides = budget_overrides or {}

        # History for adaptive learning
        self.history: list[tuple[ComplexityAnalysis, float]] = []  # (analysis, actual_performance)

    def allocate(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> tuple[ComplexityAnalysis, ComputeBudget]:
        """
        Allocate compute budget for a query.

        Returns:
            Tuple of (complexity_analysis, compute_budget)
        """
        # Estimate complexity
        analysis = self.estimator.estimate(query, context)

        # Get recommended budget
        budget = analysis.recommended_budget

        # Apply task-type overrides
        if analysis.task_type in self.budget_overrides:
            override = self.budget_overrides[analysis.task_type]
            budget = self._merge_budgets(budget, override)

        # Clamp to min/max
        budget = self._clamp_budget(budget)

        # Add metadata
        budget.metadata.update({
            "complexity_score": analysis.overall_score,
            "complexity_level": analysis.complexity_level.value,
            "task_type": analysis.task_type.value,
            "estimator_confidence": analysis.confidence,
        })

        return analysis, budget

    def _merge_budgets(self, base: ComputeBudget, override: ComputeBudget) -> ComputeBudget:
        """Merge budgets, taking max of each field."""
        return ComputeBudget(
            thinking_tokens=max(base.thinking_tokens, override.thinking_tokens),
            max_iterations=max(base.max_iterations, override.max_iterations),
            temperature=max(base.temperature, override.temperature),
            verifier_passes=max(base.verifier_passes, override.verifier_passes),
            search_width=max(base.search_width, override.search_width),
            search_depth=max(base.search_depth, override.search_depth),
            metadata={**base.metadata, **override.metadata},
        )

    def _clamp_budget(self, budget: ComputeBudget) -> ComputeBudget:
        """Clamp budget to min/max bounds."""
        return ComputeBudget(
            thinking_tokens=max(self.min_budget.thinking_tokens,
                              min(self.max_budget.thinking_tokens, budget.thinking_tokens)),
            max_iterations=max(self.min_budget.max_iterations,
                             min(self.max_budget.max_iterations, budget.max_iterations)),
            temperature=max(self.min_budget.temperature,
                          min(self.max_budget.temperature, budget.temperature)),
            verifier_passes=max(self.min_budget.verifier_passes,
                              min(self.max_budget.verifier_passes, budget.verifier_passes)),
            search_width=max(self.min_budget.search_width,
                           min(self.max_budget.search_width, budget.search_width)),
            search_depth=max(self.min_budget.search_depth,
                           min(self.max_budget.search_depth, budget.search_depth)),
            metadata=budget.metadata,
        )

    def record_performance(
        self,
        analysis: ComplexityAnalysis,
        performance: float,  # 0-1, actual quality/success
    ) -> None:
        """Record actual performance for adaptive learning."""
        self.history.append((analysis, performance))

        # Keep last 1000 entries
        if len(self.history) > 1000:
            self.history = self.history[-1000:]

    def get_adaptation_stats(self) -> dict[str, Any]:
        """Get adaptation statistics."""
        if not self.history:
            return {"entries": 0}

        scores = [a.overall_score for a, _ in self.history]
        performances = [p for _, p in self.history]

        # Correlation between predicted complexity and actual performance
        correlation = np.corrcoef(scores, performances)[0, 1] if len(scores) > 1 else 0

        # Accuracy by complexity level
        level_perf = {}
        for analysis, perf in self.history:
            level = analysis.complexity_level.value
            if level not in level_perf:
                level_perf[level] = []
            level_perf[level].append(perf)

        level_stats = {
            level: {"mean": np.mean(vals), "count": len(vals)}
            for level, vals in level_perf.items()
        }

        return {
            "entries": len(self.history),
            "complexity_performance_correlation": float(correlation),
            "mean_predicted_complexity": float(np.mean(scores)),
            "mean_actual_performance": float(np.mean(performances)),
            "by_level": level_stats,
        }

    def calibrate_thresholds(self) -> dict[str, float]:
        """Calibrate complexity thresholds based on history."""
        if len(self.history) < 50:
            return {}

        # Find optimal thresholds that maximize performance prediction
        # This is a simplified version - in practice would use more sophisticated ML
        scores = [a.overall_score for a, _ in self.history]
        performances = [p for _, p in self.history]

        # Percentile-based thresholds
        thresholds = {
            "trivial_max": float(np.percentile(scores, 15)),
            "low_max": float(np.percentile(scores, 35)),
            "medium_max": float(np.percentile(scores, 55)),
            "high_max": float(np.percentile(scores, 75)),
        }

        return thresholds


# Convenience functions
def create_adaptive_compute(
    llm_client: Callable[[str], str] | None = None,
    use_llm_estimator: bool = False,
) -> AdaptiveComputeAllocator:
    """Create adaptive compute allocator with default settings."""
    if use_llm_estimator and llm_client:
        estimator = LLMComplexityEstimator(llm_client)
    else:
        estimator = HeuristicComplexityEstimator()

    return AdaptiveComputeAllocator(estimator)


def estimate_complexity(
    query: str,
    context: dict[str, Any] | None = None,
    llm_client: Callable[[str], str] | None = None,
) -> ComplexityAnalysis:
    """Quick complexity estimation."""
    allocator = create_adaptive_compute(llm_client)
    analysis, _ = allocator.allocate(query, context)
    return analysis


# Example usage
if __name__ == "__main__":
    # Test queries of varying complexity
    queries = [
        "What is 2+2?",  # Trivial
        "What is the capital of France?",  # Low
        "Explain how a hash map works.",  # Medium
        "Write a Python function to implement a binary search tree with insertion, deletion, and traversal.",  # High
        "Design a distributed consensus algorithm for a fault-tolerant system with 1000 nodes, considering network partitions, latency, and Byzantine failures. Provide pseudocode and prove correctness.",  # Very High
    ]

    allocator = create_adaptive_compute()

    for query in queries:
        analysis, budget = allocator.allocate(query)
        print(f"\nQuery: {query[:60]}...")
        print(f"  Task: {analysis.task_type.value}")
        print(f"  Level: {analysis.complexity_level.value} (score: {analysis.overall_score:.3f})")
        print(f"  Confidence: {analysis.confidence:.2f}")
        print(f"  Budget: {budget.thinking_tokens} tokens, {budget.max_iterations} iter, "
              f"temp={budget.temperature}, verify={budget.verifier_passes}, "
              f"search={budget.search_width}x{budget.search_depth}")
        print(f"  Signals:")
        for s in analysis.signals:
            print(f"    {s.name}: {s.value:.2f} ({s.description})")