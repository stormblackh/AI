"""
Dynamic Sampling Module - Phase 6 Task 1
Temperature/Top-P/Min-P scheduling adaptive per task, entropy-based.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np


class SamplingStrategy(Enum):
    """Sampling strategy types."""
    FIXED = "fixed"
    ADAPTIVE_TEMPERATURE = "adaptive_temperature"
    ADAPTIVE_TOP_P = "adaptive_top_p"
    ADAPTIVE_MIN_P = "adaptive_min_p"
    ENTROPY_BASED = "entropy_based"
    TASK_AWARE = "task_aware"
    CURRICULUM = "curriculum"


class TaskType(Enum):
    """Task types for task-aware sampling."""
    CREATIVE_WRITING = "creative_writing"
    CODE_GENERATION = "code_generation"
    REASONING = "reasoning"
    FACTUAL_QA = "factual_qa"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    CONVERSATIONAL = "conversational"
    STRUCTURED_OUTPUT = "structured_output"


@dataclass
class SamplingSchedule:
    """Defines how sampling parameters evolve over generation steps."""
    name: str
    initial_temperature: float = 1.0
    final_temperature: float = 0.7
    initial_top_p: float = 0.95
    final_top_p: float = 0.9
    initial_min_p: float = 0.0
    final_min_p: float = 0.05
    steps: int = 100
    curve: str = "linear"  # linear, exponential, cosine, sigmoid

    def get_params_at_step(self, step: int) -> dict[str, float]:
        """Get sampling parameters at a specific step."""
        progress = min(step / max(self.steps, 1), 1.0)
        progress = self._apply_curve(progress)

        return {
            "temperature": self._lerp(self.initial_temperature, self.final_temperature, progress),
            "top_p": self._lerp(self.initial_top_p, self.final_top_p, progress),
            "min_p": self._lerp(self.initial_min_p, self.final_min_p, progress),
        }

    def _apply_curve(self, x: float) -> float:
        if self.curve == "linear":
            return x
        elif self.curve == "exponential":
            return 1 - math.exp(-5 * x)
        elif self.curve == "cosine":
            return (1 - math.cos(math.pi * x)) / 2
        elif self.curve == "sigmoid":
            return 1 / (1 + math.exp(-10 * (x - 0.5)))
        return x

    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t


@dataclass
class DynamicSamplingConfig:
    """Configuration for dynamic sampling."""
    strategy: SamplingStrategy = SamplingStrategy.ENTROPY_BASED
    task_type: Optional[TaskType] = None
    schedule: Optional[SamplingSchedule] = None

    # Entropy-based parameters
    target_entropy: float = 2.5
    entropy_window: int = 10
    min_temperature: float = 0.1
    max_temperature: float = 2.0
    temperature_adaptation_rate: float = 0.1

    # Min-P parameters
    min_p_base: float = 0.05
    min_p_scale: float = 0.5

    # Top-P parameters
    top_p_min: float = 0.5
    top_p_max: float = 0.99

    # Task-aware presets
    task_presets: dict[TaskType, dict[str, float]] = field(default_factory=lambda: {
        TaskType.CREATIVE_WRITING: {"temperature": 1.0, "top_p": 0.95, "min_p": 0.05},
        TaskType.CODE_GENERATION: {"temperature": 0.2, "top_p": 0.95, "min_p": 0.1},
        TaskType.REASONING: {"temperature": 0.6, "top_p": 0.9, "min_p": 0.05},
        TaskType.FACTUAL_QA: {"temperature": 0.1, "top_p": 0.9, "min_p": 0.1},
        TaskType.SUMMARIZATION: {"temperature": 0.3, "top_p": 0.9, "min_p": 0.05},
        TaskType.TRANSLATION: {"temperature": 0.3, "top_p": 0.95, "min_p": 0.1},
        TaskType.CONVERSATIONAL: {"temperature": 0.7, "top_p": 0.9, "min_p": 0.05},
        TaskType.STRUCTURED_OUTPUT: {"temperature": 0.1, "top_p": 0.95, "min_p": 0.2},
    })

    # Callbacks
    on_params_change: Optional[Callable[[dict[str, float]], None]] = None


class EntropyController:
    """Controls sampling parameters based on token entropy."""

    def __init__(self, config: DynamicSamplingConfig):
        self.config = config
        self.entropy_history: list[float] = []
        self.current_temperature = 1.0

    def update(self, logits: np.ndarray) -> dict[str, float]:
        """Update sampling parameters based on logits entropy."""
        probs = self._softmax(logits)
        entropy = self._compute_entropy(probs)

        self.entropy_history.append(entropy)
        if len(self.entropy_history) > self.config.entropy_window:
            self.entropy_history.pop(0)

        avg_entropy = np.mean(self.entropy_history)
        entropy_diff = self.config.target_entropy - avg_entropy

        # Adapt temperature based on entropy difference
        temp_adjustment = entropy_diff * self.config.temperature_adaptation_rate
        self.current_temperature = np.clip(
            self.current_temperature + temp_adjustment,
            self.config.min_temperature,
            self.config.max_temperature,
        )

        # Adaptive top-p based on entropy
        top_p = np.clip(
            0.9 + (avg_entropy - self.config.target_entropy) * 0.05,
            self.config.top_p_min,
            self.config.top_p_max,
        )

        # Min-p scales with temperature
        min_p = self.config.min_p_base * (1 + self.current_temperature * self.config.min_p_scale)

        params = {
            "temperature": float(self.current_temperature),
            "top_p": float(top_p),
            "min_p": float(min_p),
        }

        if self.config.on_params_change:
            self.config.on_params_change(params)

        return params

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / np.sum(exp_logits)

    @staticmethod
    def _compute_entropy(probs: np.ndarray) -> float:
        # Add small epsilon to avoid log(0)
        probs = probs[probs > 1e-10]
        return -np.sum(probs * np.log(probs))


class SamplingScheduler:
    """Manages sampling parameter schedules."""

    def __init__(self, schedule: SamplingSchedule):
        self.schedule = schedule
        self.current_step = 0

    def step(self) -> dict[str, float]:
        """Get params for current step and advance."""
        params = self.schedule.get_params_at_step(self.current_step)
        self.current_step += 1
        return params

    def reset(self):
        self.current_step = 0

    def get_remaining_steps(self) -> int:
        return max(self.schedule.steps - self.current_step, 0)


class TaskAwareSampler:
    """Sampler that adapts to task type."""

    def __init__(self, config: DynamicSamplingConfig):
        self.config = config
        self.base_params = config.task_presets.get(
            config.task_type,
            config.task_presets[TaskType.CONVERSATIONAL]
        ).copy()

    def get_params(self, context: Optional[dict[str, Any]] = None) -> dict[str, float]:
        """Get sampling parameters, optionally adjusted by context."""
        params = self.base_params.copy()

        if context:
            # Adjust for context length
            if "context_length" in context:
                length = context["context_length"]
                if length > 8000:
                    params["temperature"] *= 0.9
                    params["top_p"] = min(params["top_p"] + 0.02, 0.99)

            # Adjust for structured output requirements
            if context.get("requires_structured_output"):
                params["temperature"] = min(params["temperature"], 0.3)
                params["min_p"] = max(params["min_p"], 0.15)

        return params


class DynamicSampler:
    """Main dynamic sampling orchestrator."""

    def __init__(self, config: Optional[DynamicSamplingConfig] = None):
        self.config = config or DynamicSamplingConfig()
        self.entropy_controller = EntropyController(self.config)
        self.scheduler: Optional[SamplingScheduler] = None
        self.task_sampler: Optional[TaskAwareSampler] = None
        self._initialize_strategy()

    def _initialize_strategy(self):
        if self.config.schedule:
            self.scheduler = SamplingScheduler(self.config.schedule)

        if self.config.task_type:
            self.task_sampler = TaskAwareSampler(self.config)

    def get_sampling_params(
        self,
        logits: Optional[np.ndarray] = None,
        step: Optional[int] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> dict[str, float]:
        """Get current sampling parameters based on strategy."""
        strategy = self.config.strategy

        if strategy == SamplingStrategy.FIXED:
            return self.config.task_presets.get(
                self.config.task_type or TaskType.CONVERSATIONAL,
                {"temperature": 0.7, "top_p": 0.9, "min_p": 0.05}
            )

        elif strategy == SamplingStrategy.ENTROPY_BASED:
            if logits is None:
                raise ValueError("Logits required for entropy-based sampling")
            return self.entropy_controller.update(logits)

        elif strategy in (SamplingStrategy.ADAPTIVE_TEMPERATURE,
                          SamplingStrategy.ADAPTIVE_TOP_P,
                          SamplingStrategy.ADAPTIVE_MIN_P):
            if self.scheduler:
                return self.scheduler.step()
            return {"temperature": 1.0, "top_p": 0.95, "min_p": 0.05}

        elif strategy == SamplingStrategy.TASK_AWARE:
            if self.task_sampler:
                return self.task_sampler.get_params(context)
            return {"temperature": 0.7, "top_p": 0.9, "min_p": 0.05}

        elif strategy == SamplingStrategy.CURRICULUM:
            # Start conservative, become more creative
            progress = step / 100 if step else 0
            return {
                "temperature": 0.3 + 0.7 * progress,
                "top_p": 0.9 + 0.05 * progress,
                "min_p": 0.1 * (1 - progress),
            }

        return {"temperature": 0.7, "top_p": 0.9, "min_p": 0.05}

    def apply_sampling(
        self,
        logits: np.ndarray,
        params: Optional[dict[str, float]] = None,
    ) -> tuple[int, dict[str, float]]:
        """Apply sampling to logits and return sampled token."""
        if params is None:
            params = self.get_sampling_params(logits=logits)

        temperature = params.get("temperature", 1.0)
        top_p = params.get("top_p", 0.95)
        min_p = params.get("min_p", 0.0)

        # Apply temperature
        scaled_logits = logits / max(temperature, 1e-6)

        # Softmax
        probs = self._softmax(scaled_logits)

        # Min-P filtering
        if min_p > 0:
            max_prob = np.max(probs)
            threshold = max_prob * min_p
            probs[probs < threshold] = 0
            probs = probs / np.sum(probs) if np.sum(probs) > 0 else probs

        # Top-P (nucleus) filtering
        if top_p < 1.0:
            sorted_indices = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_indices]
            cumsum = np.cumsum(sorted_probs)
            cutoff_idx = np.searchsorted(cumsum, top_p)
            if cutoff_idx < len(sorted_indices):
                mask = np.zeros_like(probs, dtype=bool)
                mask[sorted_indices[:cutoff_idx + 1]] = True
                probs[~mask] = 0
                probs = probs / np.sum(probs) if np.sum(probs) > 0 else probs

        # Sample
        token_id = int(np.random.choice(len(probs), p=probs))

        return token_id, params

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / np.sum(exp_logits)

    def reset(self):
        """Reset internal state."""
        self.entropy_controller.entropy_history.clear()
        self.entropy_controller.current_temperature = 1.0
        if self.scheduler:
            self.scheduler.reset()


def create_dynamic_sampler(
    strategy: SamplingStrategy = SamplingStrategy.ENTROPY_BASED,
    task_type: Optional[TaskType] = None,
    schedule: Optional[SamplingSchedule] = None,
    **kwargs,
) -> DynamicSampler:
    """Factory function to create a DynamicSampler."""
    config = DynamicSamplingConfig(
        strategy=strategy,
        task_type=task_type,
        schedule=schedule,
        **kwargs,
    )
    return DynamicSampler(config)


# Predefined schedules
PREDEFINED_SCHEDULES = {
    "creative": SamplingSchedule(
        name="creative",
        initial_temperature=1.0,
        final_temperature=0.8,
        initial_top_p=0.95,
        final_top_p=0.9,
        steps=50,
        curve="cosine",
    ),
    "reasoning": SamplingSchedule(
        name="reasoning",
        initial_temperature=0.8,
        final_temperature=0.3,
        initial_top_p=0.9,
        final_top_p=0.95,
        steps=100,
        curve="exponential",
    ),
    "code": SamplingSchedule(
        name="code",
        initial_temperature=0.3,
        final_temperature=0.1,
        initial_top_p=0.95,
        final_top_p=0.98,
        steps=200,
        curve="linear",
    ),
    "conversation": SamplingSchedule(
        name="conversation",
        initial_temperature=0.9,
        final_temperature=0.7,
        initial_top_p=0.9,
        final_top_p=0.9,
        steps=50,
        curve="sigmoid",
    ),
}