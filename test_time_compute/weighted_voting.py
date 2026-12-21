"""
Weighted Voting with Calibration - P9-T7

Majority voting with per-agent, per-task calibration.
Methods: majority, weighted confidence, Bayesian model averaging.
Calibration: temperature scaling, Platt scaling.
"""

from __future__ import annotations

import abc
import hashlib
import json
import math
import pickle
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Generic, Optional, TypeVar

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

T = TypeVar("T")


class VotingMethod(str, Enum):
    """Voting aggregation methods."""
    MAJORITY = "majority"  # Simple majority
    WEIGHTED_CONFIDENCE = "weighted_confidence"  # Weight by confidence
    BAYESIAN_AVERAGING = "bayesian_averaging"  # Bayesian model averaging
    WEIGHTED_MAJORITY = "weighted_majority"  # Weight by agent reliability
    RANKED_CHOICE = "ranked_choice"  # Instant runoff


class CalibrationMethod(str, Enum):
    """Calibration methods."""
    NONE = "none"
    TEMPERATURE_SCALING = "temperature_scaling"
    PLATT_SCALING = "platt_scaling"
    ISOTONIC_REGRESSION = "isotonic_regression"
    BETA_CALIBRATION = "beta_calibration"


@dataclass(slots=True)
class AgentVote(Generic[T]):
    """A single agent's vote."""
    agent_id: str
    answer: T
    confidence: float  # 0-1, agent's self-reported confidence
    metadata: dict[str, Any] = field(default_factory=dict)
    task_type: str = "general"
    calibrated_confidence: float | None = None  # After calibration

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "answer": str(self.answer)[:200],
            "confidence": self.confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "metadata": self.metadata,
            "task_type": self.task_type,
        }


@dataclass(slots=True)
class VotingResult(Generic[T]):
    """Result of weighted voting."""
    winning_answer: T
    method: VotingMethod
    votes: list[AgentVote[T]]
    weights: dict[str, float]  # Agent weights used
    confidence: float  # Overall confidence in result
    calibration_applied: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "winning_answer": str(self.winning_answer)[:200],
            "method": self.method.value,
            "votes": [v.to_dict() for v in self.votes],
            "weights": self.weights,
            "confidence": self.confidence,
            "calibration_applied": self.calibration_applied,
            "details": self.details,
        }


@dataclass(slots=True)
class CalibrationConfig:
    """Configuration for calibration."""
    method: CalibrationMethod = CalibrationMethod.TEMPERATURE_SCALING
    temperature: float = 1.0  # For temperature scaling
    platt_a: float = 1.0  # For Platt scaling
    platt_b: float = 0.0  # For Platt scaling
    min_samples: int = 10  # Minimum samples for calibration
    per_agent: bool = True  # Calibrate per agent
    per_task_type: bool = True  # Calibrate per task type


@dataclass(slots=True)
class AgentReliability:
    """Track agent reliability over time."""
    agent_id: str
    total_votes: int = 0
    correct_votes: int = 0
    avg_confidence: float = 0.0
    calibration_data: list[tuple[float, bool]] = field(default_factory=list)  # (confidence, correct)
    task_reliability: dict[str, float] = field(default_factory=dict)  # task_type -> accuracy

    @property
    def overall_accuracy(self) -> float:
        return self.correct_votes / self.total_votes if self.total_votes > 0 else 0.5

    def update(self, confidence: float, correct: bool, task_type: str = "general") -> None:
        """Update reliability with new vote outcome."""
        self.total_votes += 1
        if correct:
            self.correct_votes += 1

        # Update running average confidence
        self.avg_confidence = ((self.total_votes - 1) * self.avg_confidence + confidence) / self.total_votes

        # Store for calibration
        self.calibration_data.append((confidence, correct))
        if len(self.calibration_data) > 1000:
            self.calibration_data = self.calibration_data[-1000:]

        # Update task-specific reliability
        if task_type not in self.task_reliability:
            self.task_reliability[task_type] = 0.5
        # Exponential moving average
        alpha = 0.1
        self.task_reliability[task_type] = (
            (1 - alpha) * self.task_reliability[task_type] + alpha * (1.0 if correct else 0.0)
        )

    def get_weight(self, task_type: str = "general", default: float = 1.0) -> float:
        """Get agent weight for task type."""
        if task_type in self.task_reliability:
            return max(0.1, self.task_reliability[task_type] * 2)  # Scale to ~0.2-2.0
        return default


class Calibrator(abc.ABC):
    """Abstract calibrator."""

    @abc.abstractmethod
    def calibrate(self, confidence: float) -> float:
        """Calibrate a confidence score."""
        pass

    @abc.abstractmethod
    def fit(self, confidences: list[float], outcomes: list[bool]) -> None:
        """Fit calibrator on historical data."""
        pass

    @abc.abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Get calibrator parameters."""
        pass

    @abc.abstractmethod
    def set_params(self, params: dict[str, Any]) -> None:
        """Set calibrator parameters."""
        pass


class TemperatureScalingCalibrator(Calibrator):
    """
    Temperature scaling calibration.

    Learns a single temperature parameter T to soften/sharpen probabilities:
    p_calibrated = softmax(logits / T)
    For binary: p_calibrated = sigmoid(logit / T)
    """

    def __init__(self, initial_temperature: float = 1.0) -> None:
        self.temperature = initial_temperature
        self._fitted = False

    def calibrate(self, confidence: float) -> float:
        """Apply temperature scaling."""
        if not self._fitted or self.temperature == 1.0:
            return confidence

        # Convert to logit, scale, convert back
        # Avoid extreme values
        eps = 1e-7
        confidence = max(eps, min(1 - eps, confidence))
        logit = math.log(confidence / (1 - confidence))
        scaled_logit = logit / self.temperature
        calibrated = 1 / (1 + math.exp(-scaled_logit))
        return calibrated

    def fit(self, confidences: list[float], outcomes: list[bool]) -> None:
        """Fit temperature by minimizing NLL."""
        if len(confidences) < 2:
            self.temperature = 1.0
            self._fitted = True
            return

        # Convert to arrays
        y_true = np.array(outcomes, dtype=float)
        y_prob = np.array(confidences, dtype=float)

        # Clip to avoid numerical issues
        eps = 1e-7
        y_prob = np.clip(y_prob, eps, 1 - eps)

        # Negative log likelihood objective
        def nll(temp):
            logits = np.log(y_prob / (1 - y_prob)) / temp
            probs = 1 / (1 + np.exp(-logits))
            probs = np.clip(probs, eps, 1 - eps)
            return -np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs))

        # Optimize
        result = minimize(nll, x0=[self.temperature], bounds=[(0.01, 10.0)], method="L-BFGS-B")
        self.temperature = float(result.x[0])
        self._fitted = True

    def get_params(self) -> dict[str, Any]:
        return {"temperature": self.temperature, "fitted": self._fitted}

    def set_params(self, params: dict[str, Any]) -> None:
        self.temperature = params.get("temperature", 1.0)
        self._fitted = params.get("fitted", False)


class PlattScalingCalibrator(Calibrator):
    """
    Platt scaling calibration.

    Learns sigmoid parameters: p_calibrated = 1 / (1 + exp(A * logit + B))
    """

    def __init__(self) -> None:
        self.A = 1.0
        self.B = 0.0
        self._fitted = False

    def calibrate(self, confidence: float) -> float:
        """Apply Platt scaling."""
        if not self._fitted:
            return confidence

        eps = 1e-7
        confidence = max(eps, min(1 - eps, confidence))
        logit = math.log(confidence / (1 - confidence))
        calibrated_logit = self.A * logit + self.B
        calibrated = 1 / (1 + math.exp(-calibrated_logit))
        return calibrated

    def fit(self, confidences: list[float], outcomes: list[bool]) -> None:
        """Fit Platt scaling parameters."""
        if len(confidences) < 5:
            self._fitted = False
            return

        y_true = np.array(outcomes, dtype=float)
        y_prob = np.array(confidences, dtype=float)
        eps = 1e-7
        y_prob = np.clip(y_prob, eps, 1 - eps)
        logits = np.log(y_prob / (1 - y_prob))

        # Objective: minimize NLL of sigmoid(A*logit + B)
        def nll(params):
            A, B = params
            probs = 1 / (1 + np.exp(-(A * logits + B)))
            probs = np.clip(probs, eps, 1 - eps)
            return -np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs))

        result = minimize(nll, x0=[self.A, self.B], method="L-BFGS-B")
        self.A, self.B = float(result.x[0]), float(result.x[1])
        self._fitted = True

    def get_params(self) -> dict[str, Any]:
        return {"A": self.A, "B": self.B, "fitted": self._fitted}

    def set_params(self, params: dict[str, Any]) -> None:
        self.A = params.get("A", 1.0)
        self.B = params.get("B", 0.0)
        self._fitted = params.get("fitted", False)


class IsotonicRegressionCalibrator(Calibrator):
    """
    Isotonic regression calibration.

    Non-parametric monotonic calibration.
    """

    def __init__(self) -> None:
        self._boundaries: list[float] = []
        self._values: list[float] = []
        self._fitted = False

    def calibrate(self, confidence: float) -> float:
        """Apply isotonic calibration."""
        if not self._fitted or not self._boundaries:
            return confidence

        # Find interval
        for i, boundary in enumerate(self._boundaries):
            if confidence <= boundary:
                return self._values[i]
        return self._values[-1]

    def fit(self, confidences: list[float], outcomes: list[bool]) -> None:
        """Fit isotonic regression using PAVA (Pool Adjacent Violators Algorithm)."""
        if len(confidences) < 5:
            self._fitted = False
            return

        # Sort by confidence
        pairs = sorted(zip(confidences, outcomes))
        x = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs], dtype=float)

        # PAVA
        n = len(x)
        values = y.copy()
        weights = np.ones(n)

        # Pool adjacent violators
        i = 0
        while i < n - 1:
            if values[i] > values[i + 1]:
                # Pool
                total_weight = weights[i] + weights[i + 1]
                pooled_value = (weights[i] * values[i] + weights[i + 1] * values[i + 1]) / total_weight
                values[i] = values[i + 1] = pooled_value
                weights[i] = weights[i + 1] = total_weight
                # Check previous
                if i > 0:
                    i -= 1
                continue
            i += 1

        # Create step function
        unique_indices = []
        for i in range(n):
            if i == 0 or values[i] != values[i - 1]:
                unique_indices.append(i)

        self._boundaries = [x[i] for i in unique_indices[1:]] + [1.0]
        self._values = [values[i] for i in unique_indices]
        self._fitted = True

    def get_params(self) -> dict[str, Any]:
        return {
            "boundaries": self._boundaries,
            "values": self._values,
            "fitted": self._fitted,
        }

    def set_params(self, params: dict[str, Any]) -> None:
        self._boundaries = params.get("boundaries", [])
        self._values = params.get("values", [])
        self._fitted = params.get("fitted", False)


class BetaCalibrationCalibrator(Calibrator):
    """
    Beta calibration.

    Generalization of Platt scaling using Beta distribution.
    """

    def __init__(self) -> None:
        self.a = 1.0
        self.b = 1.0
        self.c = 0.0
        self._fitted = False

    def calibrate(self, confidence: float) -> float:
        """Apply Beta calibration."""
        if not self._fitted:
            return confidence

        eps = 1e-7
        confidence = max(eps, min(1 - eps, confidence))
        # Beta calibration: p = 1 / (1 + (1/p - 1)^a * exp(b * log(p/(1-p)) + c))
        # Simplified version
        logit = math.log(confidence / (1 - confidence))
        calibrated_logit = self.a * logit + self.b * confidence + self.c
        calibrated = 1 / (1 + math.exp(-calibrated_logit))
        return calibrated

    def fit(self, confidences: list[float], outcomes: list[bool]) -> None:
        """Fit Beta calibration parameters."""
        if len(confidences) < 10:
            self._fitted = False
            return

        y_true = np.array(outcomes, dtype=float)
        y_prob = np.array(confidences, dtype=float)
        eps = 1e-7
        y_prob = np.clip(y_prob, eps, 1 - eps)
        logits = np.log(y_prob / (1 - y_prob))

        def nll(params):
            a, b, c = params
            calibrated_logits = a * logits + b * y_prob + c
            probs = 1 / (1 + np.exp(-calibrated_logits))
            probs = np.clip(probs, eps, 1 - eps)
            return -np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs))

        result = minimize(nll, x0=[self.a, self.b, self.c], method="L-BFGS-B")
        self.a, self.b, self.c = float(result.x[0]), float(result.x[1]), float(result.x[2])
        self._fitted = True

    def get_params(self) -> dict[str, Any]:
        return {"a": self.a, "b": self.b, "c": self.c, "fitted": self._fitted}

    def set_params(self, params: dict[str, Any]) -> None:
        self.a = params.get("a", 1.0)
        self.b = params.get("b", 1.0)
        self.c = params.get("c", 0.0)
        self._fitted = params.get("fitted", False)


def create_calibrator(method: CalibrationMethod) -> Calibrator:
    """Factory for calibrators."""
    calibrators = {
        CalibrationMethod.NONE: lambda: None,
        CalibrationMethod.TEMPERATURE_SCALING: TemperatureScalingCalibrator,
        CalibrationMethod.PLATT_SCALING: PlattScalingCalibrator,
        CalibrationMethod.ISOTONIC_REGRESSION: IsotonicRegressionCalibrator,
        CalibrationMethod.BETA_CALIBRATION: BetaCalibrationCalibrator,
    }
    factory = calibrators.get(method)
    if factory is None:
        raise ValueError(f"Unknown calibration method: {method}")
    return factory()


class WeightedVoting(Generic[T]):
    """
    Weighted voting with calibration.

    Supports multiple voting methods and per-agent/task calibration.
    """

    def __init__(
        self,
        method: VotingMethod = VotingMethod.WEIGHTED_CONFIDENCE,
        calibration_config: CalibrationConfig | None = None,
        agent_reliabilities: dict[str, AgentReliability] | None = None,
        default_weight: float = 1.0,
    ) -> None:
        self.method = method
        self.calibration_config = calibration_config or CalibrationConfig()
        self.agent_reliabilities = agent_reliabilities or {}
        self.default_weight = default_weight

        # Calibrators per agent/task
        self.calibrators: dict[str, Calibrator] = {}

    def _get_calibrator_key(self, agent_id: str, task_type: str) -> str:
        """Get calibrator key."""
        if self.calibration_config.per_agent and self.calibration_config.per_task_type:
            return f"{agent_id}:{task_type}"
        elif self.calibration_config.per_agent:
            return agent_id
        elif self.calibration_config.per_task_type:
            return task_type
        return "global"

    def _get_or_create_calibrator(self, key: str) -> Calibrator | None:
        """Get or create calibrator for key."""
        if self.calibration_config.method == CalibrationMethod.NONE:
            return None

        if key not in self.calibrators:
            self.calibrators[key] = create_calibrator(self.calibration_config.method)
        return self.calibrators[key]

    def calibrate_votes(self, votes: list[AgentVote[T]]) -> list[AgentVote[T]]:
        """Calibrate vote confidences."""
        if self.calibration_config.method == CalibrationMethod.NONE:
            return votes

        # Group by calibrator key
        groups: dict[str, list[AgentVote[T]]] = {}
        for vote in votes:
            key = self._get_calibrator_key(vote.agent_id, vote.task_type)
            groups.setdefault(key, []).append(vote)

        # Calibrate each group
        for key, group_votes in groups.items():
            calibrator = self._get_or_create_calibrator(key)
            if calibrator is None:
                continue

            # Fit if enough data
            agent_id = group_votes[0].agent_id
            reliability = self.agent_reliabilities.get(agent_id)
            if reliability and len(reliability.calibration_data) >= self.calibration_config.min_samples:
                confidences = [c for c, _ in reliability.calibration_data]
                outcomes = [o for _, o in reliability.calibration_data]
                calibrator.fit(confidences, outcomes)

            # Apply calibration
            for vote in group_votes:
                vote.calibrated_confidence = calibrator.calibrate(vote.confidence)

        return votes

    def _get_agent_weight(self, agent_id: str, task_type: str) -> float:
        """Get weight for agent."""
        reliability = self.agent_reliabilities.get(agent_id)
        if reliability:
            return reliability.get_weight(task_type, self.default_weight)
        return self.default_weight

    def _normalize_answer(self, answer: T) -> str:
        """Normalize answer for comparison."""
        return str(answer).strip().lower()

    def vote(self, votes: list[AgentVote[T]]) -> VotingResult[T]:
        """Run weighted voting."""
        if not votes:
            raise ValueError("No votes provided")

        # Calibrate confidences
        votes = self.calibrate_votes(votes)

        # Get weights
        weights = {v.agent_id: self._get_agent_weight(v.agent_id, v.task_type) for v in votes}

        # Apply voting method
        if self.method == VotingMethod.MAJORITY:
            winner, confidence, details = self._majority_vote(votes)
        elif self.method == VotingMethod.WEIGHTED_CONFIDENCE:
            winner, confidence, details = self._weighted_confidence_vote(votes, weights)
        elif self.method == VotingMethod.BAYESIAN_AVERAGING:
            winner, confidence, details = self._bayesian_averaging(votes, weights)
        elif self.method == VotingMethod.WEIGHTED_MAJORITY:
            winner, confidence, details = self._weighted_majority_vote(votes, weights)
        elif self.method == VotingMethod.RANKED_CHOICE:
            winner, confidence, details = self._ranked_choice_vote(votes, weights)
        else:
            winner, confidence, details = self._weighted_confidence_vote(votes, weights)

        return VotingResult(
            winning_answer=winner,
            method=self.method,
            votes=votes,
            weights=weights,
            confidence=confidence,
            calibration_applied=self.calibration_config.method != CalibrationMethod.NONE,
            details=details,
        )

    def _majority_vote(self, votes: list[AgentVote[T]]) -> tuple[T, float, dict[str, Any]]:
        """Simple majority vote."""
        answer_counts = Counter(self._normalize_answer(v.answer) for v in votes)
        winner_norm, count = answer_counts.most_common(1)[0]
        total = len(votes)

        # Find original answer
        winner = next(v.answer for v in votes if self._normalize_answer(v.answer) == winner_norm)

        confidence = count / total
        details = {"counts": dict(answer_counts), "total": total}

        return winner, confidence, details

    def _weighted_confidence_vote(
        self,
        votes: list[AgentVote[T]],
        weights: dict[str, float],
    ) -> tuple[T, float, dict[str, Any]]:
        """Weight by (calibrated) confidence * agent weight."""
        answer_scores: dict[str, float] = {}
        answer_originals: dict[str, T] = {}

        for vote in votes:
            norm = self._normalize_answer(vote.answer)
            conf = vote.calibrated_confidence if vote.calibrated_confidence is not None else vote.confidence
            weight = weights.get(vote.agent_id, self.default_weight)
            score = conf * weight

            answer_scores[norm] = answer_scores.get(norm, 0.0) + score
            if norm not in answer_originals:
                answer_originals[norm] = vote.answer

        # Normalize scores
        total_score = sum(answer_scores.values())
        if total_score > 0:
            answer_scores = {k: v / total_score for k, v in answer_scores.items()}

        winner_norm = max(answer_scores, key=answer_scores.get)
        winner = answer_originals[winner_norm]
        confidence = answer_scores[winner_norm]

        details = {"scores": answer_scores, "total_weight": total_score}

        return winner, confidence, details

    def _bayesian_averaging(
        self,
        votes: list[AgentVote[T]],
        weights: dict[str, float],
    ) -> tuple[T, float, dict[str, Any]]:
        """
        Bayesian model averaging.

        Treats each agent as a model with reliability as prior.
        """
        answer_posteriors: dict[str, float] = {}
        answer_originals: dict[str, T] = {}

        # Prior: uniform or based on agent reliability
        for vote in votes:
            norm = self._normalize_answer(vote.answer)
            conf = vote.calibrated_confidence if vote.calibrated_confidence is not None else vote.confidence
            weight = weights.get(vote.agent_id, self.default_weight)

            # Likelihood: confidence * reliability
            likelihood = conf * weight

            # Prior: agent's historical accuracy
            reliability = self.agent_reliabilities.get(vote.agent_id)
            prior = reliability.overall_accuracy if reliability else 0.5

            # Posterior (simplified: likelihood * prior)
            posterior = likelihood * prior

            answer_posteriors[norm] = answer_posteriors.get(norm, 0.0) + posterior
            if norm not in answer_originals:
                answer_originals[norm] = vote.answer

        # Normalize
        total = sum(answer_posteriors.values())
        if total > 0:
            answer_posteriors = {k: v / total for k, v in answer_posteriors.items()}

        winner_norm = max(answer_posteriors, key=answer_posteriors.get)
        winner = answer_originals[winner_norm]
        confidence = answer_posteriors[winner_norm]

        details = {"posteriors": answer_posteriors}

        return winner, confidence, details

    def _weighted_majority_vote(
        self,
        votes: list[AgentVote[T]],
        weights: dict[str, float],
    ) -> tuple[T, float, dict[str, Any]]:
        """Weighted majority: each agent's vote counts as their weight."""
        answer_weights: dict[str, float] = {}
        answer_originals: dict[str, T] = {}

        for vote in votes:
            norm = self._normalize_answer(vote.answer)
            weight = weights.get(vote.agent_id, self.default_weight)
            answer_weights[norm] = answer_weights.get(norm, 0.0) + weight
            if norm not in answer_originals:
                answer_originals[norm] = vote.answer

        total_weight = sum(answer_weights.values())
        winner_norm = max(answer_weights, key=answer_weights.get)
        winner = answer_originals[winner_norm]
        confidence = answer_weights[winner_norm] / total_weight if total_weight > 0 else 0.0

        details = {"weighted_counts": answer_weights, "total_weight": total_weight}

        return winner, confidence, details

    def _ranked_choice_vote(
        self,
        votes: list[AgentVote[T]],
        weights: dict[str, float],
    ) -> tuple[T, float, dict[str, Any]]:
        """Instant runoff voting (requires ranked preferences, approximated)."""
        # Simplified: use weighted confidence as ranking
        return self._weighted_confidence_vote(votes, weights)

    def update_reliability(
        self,
        agent_id: str,
        confidence: float,
        correct: bool,
        task_type: str = "general",
    ) -> None:
        """Update agent reliability after ground truth is known."""
        if agent_id not in self.agent_reliabilities:
            self.agent_reliabilities[agent_id] = AgentReliability(agent_id=agent_id)

        self.agent_reliabilities[agent_id].update(confidence, correct, task_type)

        # Invalidate calibrator for this agent/task
        key = self._get_calibrator_key(agent_id, task_type)
        if key in self.calibrators:
            del self.calibrators[key]

    def get_agent_stats(self, agent_id: str) -> dict[str, Any] | None:
        """Get agent reliability stats."""
        reliability = self.agent_reliabilities.get(agent_id)
        if not reliability:
            return None
        return {
            "agent_id": agent_id,
            "total_votes": reliability.total_votes,
            "accuracy": reliability.overall_accuracy,
            "avg_confidence": reliability.avg_confidence,
            "task_reliability": reliability.task_reliability,
        }

    def save_calibrators(self, path: str) -> None:
        """Save calibrators to disk."""
        data = {k: v.get_params() for k, v in self.calibrators.items()}
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load_calibrators(self, path: str) -> None:
        """Load calibrators from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        for key, params in data.items():
            calibrator = create_calibrator(self.calibration_config.method)
            if calibrator:
                calibrator.set_params(params)
                self.calibrators[key] = calibrator


# Convenience functions
def create_weighted_voting(
    method: VotingMethod = VotingMethod.WEIGHTED_CONFIDENCE,
    calibration: CalibrationMethod = CalibrationMethod.TEMPERATURE_SCALING,
) -> WeightedVoting[str]:
    """Create WeightedVoting with defaults."""
    config = CalibrationConfig(method=calibration)
    return WeightedVoting(method=method, calibration_config=config)


def quick_vote(
    answers: list[tuple[str, float]],  # (answer, confidence)
    agent_ids: list[str] | None = None,
    method: VotingMethod = VotingMethod.WEIGHTED_CONFIDENCE,
) -> tuple[str, float]:
    """Quick voting without full setup."""
    agent_ids = agent_ids or [f"agent_{i}" for i in range(len(answers))]
    votes = [
        AgentVote(agent_id=aid, answer=ans, confidence=conf)
        for (ans, conf), aid in zip(answers, agent_ids)
    ]
    voter = create_weighted_voting(method, CalibrationMethod.NONE)
    result = voter.vote(votes)
    return result.winning_answer, result.confidence


# Example usage
if __name__ == "__main__":
    # Simulate multiple agents answering
    votes = [
        AgentVote("agent_1", "42", 0.9, task_type="math"),
        AgentVote("agent_2", "42", 0.8, task_type="math"),
        AgentVote("agent_3", "24", 0.7, task_type="math"),
        AgentVote("agent_4", "42", 0.6, task_type="math"),
        AgentVote("agent_5", "42", 0.85, task_type="math"),
    ]

    # Setup with calibration
    config = CalibrationConfig(
        method=CalibrationMethod.TEMPERATURE_SCALING,
        per_agent=True,
        per_task_type=True,
    )
    voter = WeightedVoting(
        method=VotingMethod.WEIGHTED_CONFIDENCE,
        calibration_config=config,
    )

    # Add some reliability history
    voter.agent_reliabilities["agent_1"] = AgentReliability("agent_1")
    voter.agent_reliabilities["agent_1"].update(0.9, True, "math")
    voter.agent_reliabilities["agent_1"].update(0.8, True, "math")
    voter.agent_reliabilities["agent_1"].update(0.7, False, "math")

    voter.agent_reliabilities["agent_3"] = AgentReliability("agent_3")
    voter.agent_reliabilities["agent_3"].update(0.7, False, "math")
    voter.agent_reliabilities["agent_3"].update(0.6, False, "math")

    # Vote
    result = voter.vote(votes)

    print(f"Winner: {result.winning_answer}")
    print(f"Method: {result.method.value}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Calibration applied: {result.calibration_applied}")
    print(f"Agent weights: {result.weights}")
    print(f"Details: {result.details}")

    # Test calibration
    print("\n--- Calibration Test ---")
    cal = TemperatureScalingCalibrator()
    confidences = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    outcomes = [True, True, True, True, False, False, False, False, False]
    cal.fit(confidences, outcomes)
    print(f"Fitted temperature: {cal.temperature:.3f}")
    for c in [0.9, 0.7, 0.5, 0.3]:
        print(f"  {c:.1f} -> {cal.calibrate(c):.3f}")