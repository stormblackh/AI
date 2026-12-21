"""
Penalty Tuning Module - Phase 6 Task 3
Repetition/Frequency/Presence penalty auto-tuning per model/task.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np


class PenaltyType(Enum):
    """Types of penalties."""
    REPETITION = "repetition"       # Repetition penalty (CTRL-style)
    FREQUENCY = "frequency"         # Frequency penalty (OpenAI-style)
    PRESENCE = "presence"           # Presence penalty (OpenAI-style)
    LENGTH = "length"               # Length penalty (beam search)


class TuningStrategy(Enum):
    """Auto-tuning strategies."""
    FIXED = "fixed"
    HEURISTIC = "heuristic"         # Rule-based heuristics
    ADAPTIVE = "adaptive"           # Online adaptation
    BAYESIAN = "bayesian"           # Bayesian optimization
    REINFORCEMENT = "reinforcement" # RL-based tuning
    PER_MODEL = "per_model"         # Model-specific presets
    PER_TASK = "per_task"           # Task-specific presets


class ModelFamily(Enum):
    """Known model families for presets."""
    GPT = "gpt"
    LLAMA = "llama"
    MISTRAL = "mistral"
    QWEN = "qwen"
    YI = "yi"
    GEMMA = "gemma"
    PHI = "phi"
    CUSTOM = "custom"


@dataclass
class PenaltyConfig:
    """Configuration for penalties."""
    # Base penalties
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    length_penalty: float = 1.0

    # Tuning
    strategy: TuningStrategy = TuningStrategy.HEURISTIC
    model_family: ModelFamily = ModelFamily.CUSTOM
    task_type: Optional[str] = None

    # Adaptive parameters
    window_size: int = 100
    min_repetition_penalty: float = 1.0
    max_repetition_penalty: float = 2.0
    min_frequency_penalty: float = -2.0
    max_frequency_penalty: float = 2.0
    min_presence_penalty: float = -2.0
    max_presence_penalty: float = 2.0

    # Heuristic thresholds
    repetition_threshold: float = 0.3
    diversity_target: float = 0.7

    # Callbacks
    on_penalty_change: Optional[Callable[[dict[str, float]], None]] = None


@dataclass
class PenaltyState:
    """Current state of penalties during generation."""
    token_counts: Counter = field(default_factory=Counter)
    token_frequencies: dict[int, float] = field(default_factory=dict)
    unique_tokens: set = field(default_factory=set)
    total_tokens: int = 0
    repetition_score: float = 0.0
    diversity_score: float = 1.0

    # History for adaptation
    recent_tokens: deque = field(default_factory=lambda: deque(maxlen=1000))
    penalty_history: list[dict[str, float]] = field(default_factory=list)


class PenaltyCalculator:
    """Calculates penalty values for logits."""

    def __init__(self, config: PenaltyConfig):
        self.config = config
        self.state = PenaltyState()

    def calculate_penalties(self, logits: np.ndarray, token_ids: list[int]) -> np.ndarray:
        """Apply all penalties to logits."""
        penalized_logits = logits.copy()

        # Repetition penalty (CTRL-style: divide logits for repeated tokens)
        if self.config.repetition_penalty != 1.0:
            penalized_logits = self._apply_repetition_penalty(
                penalized_logits, token_ids
            )

        # Frequency penalty (subtract frequency * penalty)
        if self.config.frequency_penalty != 0.0:
            penalized_logits = self._apply_frequency_penalty(
                penalized_logits, token_ids
            )

        # Presence penalty (subtract penalty if token has appeared)
        if self.config.presence_penalty != 0.0:
            penalized_logits = self._apply_presence_penalty(
                penalized_logits, token_ids
            )

        return penalized_logits

    def _apply_repetition_penalty(
        self, logits: np.ndarray, token_ids: list[int]
    ) -> np.ndarray:
        """Apply repetition penalty (divide logits for seen tokens)."""
        penalty = self.config.repetition_penalty
        if penalty == 1.0:
            return logits

        for token_id in set(token_ids):
            if 0 <= token_id < len(logits):
                if logits[token_id] > 0:
                    logits[token_id] /= penalty
                else:
                    logits[token_id] *= penalty
        return logits

    def _apply_frequency_penalty(
        self, logits: np.ndarray, token_ids: list[int]
    ) -> np.ndarray:
        """Apply frequency penalty (subtract count * penalty)."""
        penalty = self.config.frequency_penalty
        if penalty == 0.0:
            return logits

        for token_id, count in self.state.token_counts.items():
            if 0 <= token_id < len(logits):
                logits[token_id] -= count * penalty
        return logits

    def _apply_presence_penalty(
        self, logits: np.ndarray, token_ids: list[int]
    ) -> np.ndarray:
        """Apply presence penalty (subtract penalty if token appeared)."""
        penalty = self.config.presence_penalty
        if penalty == 0.0:
            return logits

        for token_id in self.state.unique_tokens:
            if 0 <= token_id < len(logits):
                logits[token_id] -= penalty
        return logits

    def update_state(self, token_id: int):
        """Update internal state with new token."""
        self.state.token_counts[token_id] += 1
        self.state.unique_tokens.add(token_id)
        self.state.total_tokens += 1
        self.state.recent_tokens.append(token_id)

        # Update frequencies
        self.state.token_frequencies[token_id] = (
            self.state.token_counts[token_id] / self.state.total_tokens
        )

        # Calculate repetition score (fraction of repeated tokens)
        if self.state.total_tokens > 1:
            repeated = sum(1 for c in self.state.token_counts.values() if c > 1)
            self.state.repetition_score = repeated / len(self.state.token_counts)
            self.state.diversity_score = 1.0 - self.state.repetition_score

    def get_current_penalties(self) -> dict[str, float]:
        """Get current penalty values."""
        return {
            "repetition_penalty": self.config.repetition_penalty,
            "frequency_penalty": self.config.frequency_penalty,
            "presence_penalty": self.config.presence_penalty,
            "length_penalty": self.config.length_penalty,
        }

    def reset(self):
        """Reset state for new generation."""
        self.state = PenaltyState()


class HeuristicTuner:
    """Rule-based heuristic penalty tuner."""

    def __init__(self, config: PenaltyConfig):
        self.config = config

    def get_initial_penalties(self) -> dict[str, float]:
        """Get initial penalties based on model family and task."""
        penalties = {
            "repetition_penalty": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "length_penalty": 1.0,
        }

        # Model family presets
        model_presets = {
            ModelFamily.GPT: {"repetition_penalty": 1.1, "frequency_penalty": 0.0, "presence_penalty": 0.0},
            ModelFamily.LLAMA: {"repetition_penalty": 1.15, "frequency_penalty": 0.1, "presence_penalty": 0.0},
            ModelFamily.MISTRAL: {"repetition_penalty": 1.1, "frequency_penalty": 0.0, "presence_penalty": 0.1},
            ModelFamily.QWEN: {"repetition_penalty": 1.05, "frequency_penalty": 0.0, "presence_penalty": 0.0},
            ModelFamily.YI: {"repetition_penalty": 1.1, "frequency_penalty": 0.0, "presence_penalty": 0.0},
            ModelFamily.GEMMA: {"repetition_penalty": 1.1, "frequency_penalty": 0.0, "presence_penalty": 0.0},
            ModelFamily.PHI: {"repetition_penalty": 1.1, "frequency_penalty": 0.0, "presence_penalty": 0.0},
        }

        if self.config.model_family in model_presets:
            penalties.update(model_presets[self.config.model_family])

        # Task-specific adjustments
        task_adjustments = {
            "creative": {"repetition_penalty": 1.2, "presence_penalty": 0.3},
            "code": {"repetition_penalty": 1.05, "frequency_penalty": 0.1},
            "reasoning": {"repetition_penalty": 1.1, "presence_penalty": 0.1},
            "factual": {"repetition_penalty": 1.0, "frequency_penalty": 0.0},
            "conversation": {"repetition_penalty": 1.1, "presence_penalty": 0.2},
            "summarization": {"repetition_penalty": 1.15, "frequency_penalty": 0.1},
            "translation": {"repetition_penalty": 1.05, "frequency_penalty": 0.0},
        }

        if self.config.task_type and self.config.task_type in task_adjustments:
            penalties.update(task_adjustments[self.config.task_type])

        return penalties

    def adjust_penalties(self, state: PenaltyState) -> dict[str, float]:
        """Adjust penalties based on generation state."""
        penalties = {
            "repetition_penalty": self.config.repetition_penalty,
            "frequency_penalty": self.config.frequency_penalty,
            "presence_penalty": self.config.presence_penalty,
            "length_penalty": self.config.length_penalty,
        }

        # If repetition is high, increase repetition penalty
        if state.repetition_score > self.config.repetition_threshold:
            factor = 1 + (state.repetition_score - self.config.repetition_threshold)
            new_rep = penalties["repetition_penalty"] * factor
            penalties["repetition_penalty"] = min(new_rep, self.config.max_repetition_penalty)

            # Also increase presence penalty to encourage diversity
            new_pres = penalties["presence_penalty"] + 0.1 * factor
            penalties["presence_penalty"] = min(new_pres, self.config.max_presence_penalty)

        # If diversity is low, increase presence penalty
        if state.diversity_score < self.config.diversity_target:
            factor = (self.config.diversity_target - state.diversity_score) / self.config.diversity_target
            new_pres = penalties["presence_penalty"] + 0.2 * factor
            penalties["presence_penalty"] = min(new_pres, self.config.max_presence_penalty)

        return penalties


class AdaptiveTuner:
    """Online adaptive penalty tuner."""

    def __init__(self, config: PenaltyConfig):
        self.config = config
        self.learning_rate = 0.05
        self.momentum = 0.9
        self.velocity = {
            "repetition_penalty": 0.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
        }

    def update(self, state: PenaltyState, reward: float) -> dict[str, float]:
        """Update penalties based on reward signal."""
        penalties = {
            "repetition_penalty": self.config.repetition_penalty,
            "frequency_penalty": self.config.frequency_penalty,
            "presence_penalty": self.config.presence_penalty,
            "length_penalty": self.config.length_penalty,
        }

        # Compute gradients based on state metrics
        rep_grad = (state.repetition_score - self.config.repetition_threshold) * self.learning_rate
        div_grad = (self.config.diversity_target - state.diversity_score) * self.learning_rate

        # Update with momentum
        self.velocity["repetition_penalty"] = (
            self.momentum * self.velocity["repetition_penalty"] + rep_grad
        )
        self.velocity["presence_penalty"] = (
            self.momentum * self.velocity["presence_penalty"] + div_grad
        )

        penalties["repetition_penalty"] = np.clip(
            penalties["repetition_penalty"] + self.velocity["repetition_penalty"],
            self.config.min_repetition_penalty,
            self.config.max_repetition_penalty,
        )
        penalties["presence_penalty"] = np.clip(
            penalties["presence_penalty"] + self.velocity["presence_penalty"],
            self.config.min_presence_penalty,
            self.config.max_presence_penalty,
        )

        return penalties


class BayesianTuner:
    """Bayesian optimization for penalty tuning (simplified)."""

    def __init__(self, config: PenaltyConfig):
        self.config = config
        self.history: list[tuple[dict[str, float], float]] = []  # (params, score)
        self.param_bounds = {
            "repetition_penalty": (config.min_repetition_penalty, config.max_repetition_penalty),
            "frequency_penalty": (config.min_frequency_penalty, config.max_frequency_penalty),
            "presence_penalty": (config.min_presence_penalty, config.max_presence_penalty),
        }

    def suggest(self) -> dict[str, float]:
        """Suggest next parameters to try (simplified random search)."""
        if len(self.history) < 5:
            # Random exploration initially
            return {
                "repetition_penalty": np.random.uniform(*self.param_bounds["repetition_penalty"]),
                "frequency_penalty": np.random.uniform(*self.param_bounds["frequency_penalty"]),
                "presence_penalty": np.random.uniform(*self.param_bounds["presence_penalty"]),
                "length_penalty": 1.0,
            }

        # Simple exploitation: return best so far with small noise
        best_params, _ = max(self.history, key=lambda x: x[1])
        return {
            k: np.clip(v + np.random.normal(0, 0.05), *self.param_bounds.get(k, (-2, 2)))
            for k, v in best_params.items()
        }

    def observe(self, params: dict[str, float], score: float):
        """Record observation."""
        self.history.append((params, score))

    def get_best(self) -> dict[str, float]:
        """Get best parameters found."""
        if not self.history:
            return {
                "repetition_penalty": 1.1,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "length_penalty": 1.0,
            }
        best_params, _ = max(self.history, key=lambda x: x[1])
        return best_params


class PenaltyTuner:
    """Main penalty tuning orchestrator."""

    def __init__(self, config: Optional[PenaltyConfig] = None):
        self.config = config or PenaltyConfig()
        self.calculator = PenaltyCalculator(self.config)
        self.heuristic_tuner = HeuristicTuner(self.config)
        self.adaptive_tuner = AdaptiveTuner(self.config)
        self.bayesian_tuner = BayesianTuner(self.config)
        self._current_strategy = self.config.strategy
        self._initialized = False

    def initialize(self, model_family: Optional[ModelFamily] = None, task_type: Optional[str] = None):
        """Initialize tuner with model/task info."""
        if model_family:
            self.config.model_family = model_family
        if task_type:
            self.config.task_type = task_type

        initial_penalties = self.heuristic_tuner.get_initial_penalties()
        self.config.repetition_penalty = initial_penalties["repetition_penalty"]
        self.config.frequency_penalty = initial_penalties["frequency_penalty"]
        self.config.presence_penalty = initial_penalties["presence_penalty"]
        self.config.length_penalty = initial_penalties["length_penalty"]

        self._initialized = True

    def get_penalties(self, state: Optional[PenaltyState] = None) -> dict[str, float]:
        """Get current penalty values, optionally adapted."""
        if not self._initialized:
            self.initialize()

        if state is None:
            state = self.calculator.state

        strategy = self.config.strategy

        if strategy == TuningStrategy.FIXED:
            return self.calculator.get_current_penalties()

        elif strategy == TuningStrategy.HEURISTIC:
            return self.heuristic_tuner.adjust_penalties(state)

        elif strategy == TuningStrategy.ADAPTIVE:
            # Use a simple reward based on diversity
            reward = state.diversity_score - state.repetition_score
            return self.adaptive_tuner.update(state, reward)

        elif strategy == TuningStrategy.BAYESIAN:
            return self.bayesian_tuner.suggest()

        elif strategy == TuningStrategy.PER_MODEL:
            return self.heuristic_tuner.get_initial_penalties()

        elif strategy == TuningStrategy.PER_TASK:
            return self.heuristic_tuner.get_initial_penalties()

        return self.calculator.get_current_penalties()

    def apply_penalties(
        self,
        logits: np.ndarray,
        token_ids: list[int],
        state: Optional[PenaltyState] = None,
    ) -> np.ndarray:
        """Apply penalties to logits."""
        if state is None:
            state = self.calculator.state

        # Update penalties based on state
        current_penalties = self.get_penalties(state)
        self.config.repetition_penalty = current_penalties["repetition_penalty"]
        self.config.frequency_penalty = current_penalties["frequency_penalty"]
        self.config.presence_penalty = current_penalties["presence_penalty"]
        self.config.length_penalty = current_penalties["length_penalty"]

        # Notify callback
        if self.config.on_penalty_change:
            self.config.on_penalty_change(current_penalties)

        return self.calculator.calculate_penalties(logits, token_ids)

    def step(self, token_id: int):
        """Record a generated token."""
        self.calculator.update_state(token_id)

    def record_reward(self, reward: float):
        """Record reward for Bayesian/RL tuning."""
        if self.config.strategy == TuningStrategy.BAYESIAN:
            self.bayesian_tuner.observe(self.calculator.get_current_penalties(), reward)

    def reset(self):
        """Reset for new generation."""
        self.calculator.reset()

    def get_state(self) -> PenaltyState:
        """Get current state."""
        return self.calculator.state


def create_penalty_tuner(
    strategy: TuningStrategy = TuningStrategy.HEURISTIC,
    model_family: ModelFamily = ModelFamily.CUSTOM,
    task_type: Optional[str] = None,
    **kwargs,
) -> PenaltyTuner:
    """Factory function to create a PenaltyTuner."""
    config = PenaltyConfig(
        strategy=strategy,
        model_family=model_family,
        task_type=task_type,
        **kwargs,
    )
    tuner = PenaltyTuner(config)
    tuner.initialize(model_family, task_type)
    return tuner


# Preset configurations
MODEL_PRESETS = {
    ModelFamily.GPT: PenaltyConfig(
        model_family=ModelFamily.GPT,
        repetition_penalty=1.1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
    ),
    ModelFamily.LLAMA: PenaltyConfig(
        model_family=ModelFamily.LLAMA,
        repetition_penalty=1.15,
        frequency_penalty=0.1,
        presence_penalty=0.0,
    ),
    ModelFamily.MISTRAL: PenaltyConfig(
        model_family=ModelFamily.MISTRAL,
        repetition_penalty=1.1,
        frequency_penalty=0.0,
        presence_penalty=0.1,
    ),
    ModelFamily.QWEN: PenaltyConfig(
        model_family=ModelFamily.QWEN,
        repetition_penalty=1.05,
        frequency_penalty=0.0,
        presence_penalty=0.0,
    ),
    ModelFamily.YI: PenaltyConfig(
        model_family=ModelFamily.YI,
        repetition_penalty=1.1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
    ),
    ModelFamily.GEMMA: PenaltyConfig(
        model_family=ModelFamily.GEMMA,
        repetition_penalty=1.1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
    ),
    ModelFamily.PHI: PenaltyConfig(
        model_family=ModelFamily.PHI,
        repetition_penalty=1.1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
    ),
}

TASK_PRESETS = {
    "creative": PenaltyConfig(task_type="creative", repetition_penalty=1.2, presence_penalty=0.3),
    "code": PenaltyConfig(task_type="code", repetition_penalty=1.05, frequency_penalty=0.1),
    "reasoning": PenaltyConfig(task_type="reasoning", repetition_penalty=1.1, presence_penalty=0.1),
    "factual": PenaltyConfig(task_type="factual", repetition_penalty=1.0, frequency_penalty=0.0),
    "conversation": PenaltyConfig(task_type="conversation", repetition_penalty=1.1, presence_penalty=0.2),
    "summarization": PenaltyConfig(task_type="summarization", repetition_penalty=1.15, frequency_penalty=0.1),
    "translation": PenaltyConfig(task_type="translation", repetition_penalty=1.05, frequency_penalty=0.0),
}