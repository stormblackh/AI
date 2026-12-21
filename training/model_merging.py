"""
Model Merging Module - Phase 7 Task 15
SLERP/TIES/DARE merging (mergekit, task arithmetic, Frankenmerges).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np


class MergingMethod(Enum):
    """Model merging methods."""
    SLERP = "slerp"                    # Spherical Linear Interpolation
    LINEAR = "linear"                  # Linear interpolation (weight averaging)
    TIES = "ties"                      # TIES-Merging (Yadav et al.)
    DARE = "dare"                      # DARE (Yu et al.) - Drop And REscale
    TASK_ARITHMETIC = "task_arithmetic"  # Task Arithmetic (Ilharco et al.)
    FISHER = "fisher"                  # Fisher-weighted merging
    REGMEAN = "regmean"                # RegMean (Jin et al.)
    FRANKENMERGE = "frankenmerge"      # Layer-wise Frankenstein merge
    PASSTHROUGH = "passthrough"        # Passthrough (keep base)


class MergeStrategy(Enum):
    """High-level merge strategies."""
    AVERAGE = "average"                # Simple average
    WEIGHTED = "weighted"              # Weighted average
    SLERP = "slerp"                    # SLERP interpolation
    TIES = "ties"                      # TIES
    DARE_TIES = "dare_ties"            # DARE + TIES
    FRANKEN = "franken"                # Layer-wise selection


@dataclass
class ModelMergeConfig:
    """Configuration for model merging."""
    method: MergingMethod = MergingMethod.LINEAR
    strategy: MergeStrategy = MergeStrategy.WEIGHTED

    # Models to merge
    base_model: str = ""               # Base/pre-trained model
    models: list[str] = field(default_factory=list)  # Fine-tuned models to merge
    weights: Optional[list[float]] = None  # Weights for each model

    # SLERP parameters
    slerp_t: float = 0.5               # Interpolation factor [0, 1]

    # TIES parameters
    ties_k: float = 0.5                # Top-k fraction to keep
    ties_density: float = 1.0          # Density scaling

    # DARE parameters
    dare_p: float = 0.5                # Drop probability
    dare_rescale: bool = True          # Rescale remaining weights

    # Task Arithmetic
    task_scaling: float = 1.0          # Scaling factor for task vectors

    # Frankenmerge
    layer_selection: Optional[dict[str, int]] = None  # layer -> model_index

    # General
    dtype: str = "float32"             # Computation dtype
    device: str = "cpu"                # Device for merging
    output_path: str = "./merged_model"
    save_tokenizer: bool = True

    # Callbacks
    on_layer_merged: Optional[callable] = None
    on_complete: Optional[callable] = None


@dataclass
class MergeResult:
    """Result of model merging."""
    merged_model_path: str
    method: MergingMethod
    models_used: list[str]
    weights_used: list[float]
    config: ModelMergeConfig
    statistics: dict = field(default_factory=dict)


class ModelLoader:
    """Load and manage model weights."""

    def __init__(self, device: str = "cpu", dtype: str = "float32"):
        self.device = device
        self.dtype = getattr(np, dtype) if hasattr(np, dtype) else np.float32
        self._models: dict[str, dict[str, np.ndarray]] = {}

    def load_model(self, model_path: str) -> dict[str, np.ndarray]:
        """Load model weights as numpy arrays."""
        if model_path in self._models:
            return self._models[model_path]

        try:
            import torch
            from transformers import AutoModelForCausalLM
        except ImportError:
            raise RuntimeError("torch/transformers not installed")

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,  # Load in fp32 for merging
            device_map=self.device,
            low_cpu_mem_usage=True,
        )

        # Convert to numpy
        state_dict = {}
        for name, param in model.state_dict().items():
            state_dict[name] = param.cpu().numpy().astype(self.dtype)

        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        self._models[model_path] = state_dict
        return state_dict

    def get_parameter_names(self, model_path: str) -> list[str]:
        """Get parameter names without loading full model."""
        weights = self.load_model(model_path)
        return list(weights.keys())

    def clear_cache(self):
        self._models.clear()


class BaseMerger(ABC):
    """Abstract base merger."""

    def __init__(self, config: ModelMergeConfig):
        self.config = config
        self.loader = ModelLoader(config.device, config.dtype)

    @abstractmethod
    def merge(self) -> MergeResult:
        pass

    def _load_all_models(self) -> list[dict[str, np.ndarray]]:
        """Load all models to merge."""
        all_models = [self.config.base_model] + self.config.models
        return [self.loader.load_model(m) for m in all_models]

    def _get_weights(self) -> list[float]:
        """Get merge weights."""
        num_models = len(self.config.models)
        if self.config.weights:
            return self.config.weights
        return [1.0 / num_models] * num_models

    def _save_merged(self, merged_state: dict[str, np.ndarray], base_model_path: str) -> str:
        """Save merged model."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise RuntimeError("torch/transformers not installed")

        output_path = Path(self.config.output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Load base model architecture
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )

        # Load merged weights
        merged_torch = {k: torch.from_numpy(v) for k, v in merged_state.items()}
        model.load_state_dict(merged_torch, strict=False)

        # Save
        model.save_pretrained(str(output_path))

        # Save tokenizer
        if self.config.save_tokenizer:
            tokenizer = AutoTokenizer.from_pretrained(base_model_path)
            tokenizer.save_pretrained(str(output_path))

        return str(output_path)


class LinearMerger(BaseMerger):
    """Linear weight averaging merger."""

    def merge(self) -> MergeResult:
        model_states = self._load_all_models()
        weights = self._get_weights()

        # Base model weight
        base_weight = 1.0 - sum(weights) if sum(weights) < 1.0 else 0.0
        all_weights = [base_weight] + weights

        # Merge
        merged_state = {}
        param_names = model_states[0].keys()

        for name in param_names:
            stacked = np.stack([state[name] * w for state, w in zip(model_states, all_weights)])
            merged_state[name] = np.sum(stacked, axis=0)

            if self.config.on_layer_merged:
                self.config.on_layer_merged(name, merged_state[name])

        output_path = self._save_merged(merged_state, self.config.base_model)

        return MergeResult(
            merged_model_path=output_path,
            method=MergingMethod.LINEAR,
            models_used=[self.config.base_model] + self.config.models,
            weights_used=all_weights,
            config=self.config,
            statistics={"num_parameters": sum(p.size for p in merged_state.values())},
        )


class SLERPMerger(BaseMerger):
    """Spherical Linear Interpolation merger."""

    def merge(self) -> MergeResult:
        if len(self.config.models) != 1:
            raise ValueError("SLERP requires exactly 1 model to merge with base")

        model_states = self._load_all_models()  # [base, model]
        t = self.config.slerp_t

        merged_state = {}
        param_names = model_states[0].keys()

        for name in param_names:
            base_param = model_states[0][name].flatten()
            model_param = model_states[1][name].flatten()

            # SLERP
            merged_flat = self._slerp(base_param, model_param, t)
            merged_state[name] = merged_flat.reshape(model_states[0][name].shape)

            if self.config.on_layer_merged:
                self.config.on_layer_merged(name, merged_state[name])

        output_path = self._save_merged(merged_state, self.config.base_model)

        return MergeResult(
            merged_model_path=output_path,
            method=MergingMethod.SLERP,
            models_used=[self.config.base_model, self.config.models[0]],
            weights_used=[1 - t, t],
            config=self.config,
            statistics={"num_parameters": sum(p.size for p in merged_state.values())},
        )

    def _slerp(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        """Spherical linear interpolation."""
        # Normalize
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b) + 1e-8)

        # Compute angle
        dot = np.clip(np.dot(a_norm, b_norm), -1.0, 1.0)
        omega = np.arccos(dot)
        sin_omega = np.sin(omega)

        if sin_omega < 1e-6:
            # Vectors are nearly parallel, use linear interpolation
            return (1 - t) * a + t * b

        # SLERP formula
        return (np.sin((1 - t) * omega) / sin_omega) * a + (np.sin(t * omega) / sin_omega) * b


class TIESMerger(BaseMerger):
    """TIES-Merging: Trim, Elect Sign, Merge."""

    def merge(self) -> MergeResult:
        model_states = self._load_all_models()
        weights = self._get_weights()

        # Compute task vectors (fine-tuned - base)
        base_state = model_states[0]
        task_vectors = []
        for i, state in enumerate(model_states[1:]):
            tv = {}
            for name in base_state:
                tv[name] = (state[name] - base_state[name]) * weights[i]
            task_vectors.append(tv)

        # TIES merging
        merged_state = base_state.copy()
        param_names = base_state.keys()

        for name in param_names:
            # Collect task vector values for this parameter
            tv_values = np.stack([tv[name].flatten() for tv in task_vectors])

            # Trim: keep top-k by magnitude
            k = int(self.config.ties_k * tv_values.shape[1])
            if k > 0:
                magnitudes = np.abs(tv_values)
                top_k_indices = np.argpartition(magnitudes, -k, axis=1)[:, -k:]

                # Create mask
                mask = np.zeros_like(tv_values, dtype=bool)
                for i in range(tv_values.shape[0]):
                    mask[i, top_k_indices[i]] = True

                # Elect sign: majority sign
                masked_values = np.where(mask, tv_values, 0)
                signs = np.sign(masked_values)
                majority_sign = np.sign(np.sum(signs, axis=0))

                # Merge: sum values with majority sign
                merged_tv = np.sum(masked_values * (signs == majority_sign), axis=0)
                merged_tv = merged_tv * majority_sign * self.config.ties_density

                # Reshape and add to base
                merged_state[name] = base_state[name] + merged_tv.reshape(base_state[name].shape)

            if self.config.on_layer_merged:
                self.config.on_layer_merged(name, merged_state[name])

        output_path = self._save_merged(merged_state, self.config.base_model)

        return MergeResult(
            merged_model_path=output_path,
            method=MergingMethod.TIES,
            models_used=[self.config.base_model] + self.config.models,
            weights_used=weights,
            config=self.config,
            statistics={"num_parameters": sum(p.size for p in merged_state.values())},
        )


class DAREMerger(BaseMerger):
    """DARE: Drop And REscale."""

    def merge(self) -> MergeResult:
        model_states = self._load_all_models()
        weights = self._get_weights()

        base_state = model_states[0]
        task_vectors = []
        for i, state in enumerate(model_states[1:]):
            tv = {}
            for name in base_state:
                tv[name] = (state[name] - base_state[name]) * weights[i]
            task_vectors.append(tv)

        # DARE merging
        merged_state = base_state.copy()
        param_names = base_state.keys()

        for name in param_names:
            tv_values = np.stack([tv[name].flatten() for tv in task_vectors])

            # Drop: randomly zero out with probability p
            mask = np.random.random(tv_values.shape) > self.config.dare_p
            dropped = tv_values * mask

            # Rescale: divide by (1-p) to maintain expected magnitude
            if self.config.dare_rescale:
                dropped = dropped / (1 - self.config.dare_p)

            # Sum dropped task vectors
            merged_tv = np.sum(dropped, axis=0)

            merged_state[name] = base_state[name] + merged_tv.reshape(base_state[name].shape)

            if self.config.on_layer_merged:
                self.config.on_layer_merged(name, merged_state[name])

        output_path = self._save_merged(merged_state, self.config.base_model)

        return MergeResult(
            merged_model_path=output_path,
            method=MergingMethod.DARE,
            models_used=[self.config.base_model] + self.config.models,
            weights_used=weights,
            config=self.config,
            statistics={"num_parameters": sum(p.size for p in merged_state.values())},
        )


class TaskArithmeticMerger(BaseMerger):
    """Task Arithmetic: Add task vectors to base."""

    def merge(self) -> MergeResult:
        model_states = self._load_all_models()
        weights = self._get_weights()

        base_state = model_states[0]
        scaling = self.config.task_scaling

        # Compute and add task vectors
        merged_state = base_state.copy()
        param_names = base_state.keys()

        for name in param_names:
            task_sum = np.zeros_like(base_state[name])
            for i, state in enumerate(model_states[1:]):
                tv = (state[name] - base_state[name]) * weights[i] * scaling
                task_sum += tv

            merged_state[name] = base_state[name] + task_sum

            if self.config.on_layer_merged:
                self.config.on_layer_merged(name, merged_state[name])

        output_path = self._save_merged(merged_state, self.config.base_model)

        return MergeResult(
            merged_model_path=output_path,
            method=MergingMethod.TASK_ARITHMETIC,
            models_used=[self.config.base_model] + self.config.models,
            weights_used=weights,
            config=self.config,
            statistics={"num_parameters": sum(p.size for p in merged_state.values())},
        )


class FrankenMerger(BaseMerger):
    """Frankenmerge: Layer-wise model selection."""

    def merge(self) -> MergeResult:
        if not self.config.layer_selection:
            raise ValueError("Frankenmerge requires layer_selection config")

        model_states = self._load_all_models()
        # model_states[0] = base, model_states[1:] = models to pick from

        merged_state = {}
        param_names = model_states[0].keys()

        # Group parameters by layer
        layer_params = {}
        for name in param_names:
            # Extract layer index from parameter name
            # e.g., "model.layers.12.self_attn.q_proj.weight" -> layer 12
            parts = name.split('.')
            layer_idx = None
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                        break
                    except ValueError:
                        pass

            if layer_idx is not None:
                if layer_idx not in layer_params:
                    layer_params[layer_idx] = []
                layer_params[layer_idx].append(name)

        # Merge each layer from selected model
        for layer_idx, names in layer_params.items():
            model_idx = self.config.layer_selection.get(f"layer_{layer_idx}", 0)
            model_idx = min(model_idx, len(model_states) - 1)

            source_state = model_states[model_idx]
            for name in names:
                merged_state[name] = source_state[name].copy()

                if self.config.on_layer_merged:
                    self.config.on_layer_merged(name, merged_state[name])

        # Handle non-layer parameters (embeddings, norm, lm_head)
        for name in param_names:
            if name not in merged_state:
                merged_state[name] = model_states[0][name].copy()

        output_path = self._save_merged(merged_state, self.config.base_model)

        return MergeResult(
            merged_model_path=output_path,
            method=MergingMethod.FRANKENMERGE,
            models_used=[self.config.base_model] + self.config.models,
            weights_used=[1.0] + [0.0] * len(self.config.models),
            config=self.config,
            statistics={"num_parameters": sum(p.size for p in merged_state.values())},
        )


class ModelMerger:
    """Main model merging orchestrator."""

    def __init__(self, config: ModelMergeConfig):
        self.config = config
        self.merger = self._create_merger()

    def _create_merger(self) -> BaseMerger:
        if self.config.method == MergingMethod.LINEAR:
            return LinearMerger(self.config)
        elif self.config.method == MergingMethod.SLERP:
            return SLERPMerger(self.config)
        elif self.config.method == MergingMethod.TIES:
            return TIESMerger(self.config)
        elif self.config.method == MergingMethod.DARE:
            return DAREMerger(self.config)
        elif self.config.method == MergingMethod.TASK_ARITHMETIC:
            return TaskArithmeticMerger(self.config)
        elif self.config.method == MergingMethod.FRANKENMERGE:
            return FrankenMerger(self.config)
        else:
            raise ValueError(f"Method {self.config.method} not implemented")

    def merge(self) -> MergeResult:
        """Execute model merging."""
        result = self.merger.merge()

        if self.config.on_complete:
            self.config.on_complete(result)

        return result


def create_model_merger(
    method: MergingMethod = MergingMethod.LINEAR,
    base_model: str = "",
    models: Optional[list[str]] = None,
    **kwargs,
) -> ModelMerger:
    """Factory function to create a ModelMerger."""
    config = ModelMergeConfig(
        method=method,
        base_model=base_model,
        models=models or [],
        **kwargs,
    )
    return ModelMerger(config)


# MergeKit-compatible configuration
def create_mergekit_config(
    method: MergingMethod,
    models: list[dict],  # [{"model": "path", "parameters": {...}}, ...]
    **kwargs,
) -> dict:
    """Generate MergeKit-compatible YAML configuration."""
    config = {
        "merge_method": method.value,
        "models": models,
        "dtype": kwargs.get("dtype", "float16"),
    }

    if method == MergingMethod.SLERP:
        config["parameters"] = {"t": kwargs.get("slerp_t", 0.5)}
    elif method == MergingMethod.TIES:
        config["parameters"] = {
            "k": kwargs.get("ties_k", 0.5),
            "density": kwargs.get("ties_density", 1.0),
        }
    elif method == MergingMethod.DARE:
        config["parameters"] = {
            "p": kwargs.get("dare_p", 0.5),
            "rescale": kwargs.get("dare_rescale", True),
        }
    elif method == MergingMethod.TASK_ARITHMETIC:
        config["parameters"] = {"scaling": kwargs.get("task_scaling", 1.0)}

    return config


# Utility functions
def compute_task_vector(base_state: dict, finetuned_state: dict) -> dict:
    """Compute task vector (fine-tuned - base)."""
    return {
        name: finetuned_state[name] - base_state[name]
        for name in base_state
        if name in finetuned_state
    }


def apply_task_vector(base_state: dict, task_vector: dict, scaling: float = 1.0) -> dict:
    """Apply task vector to base model."""
    return {
        name: base_state[name] + task_vector.get(name, 0) * scaling
        for name in base_state
    }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two flattened arrays."""
    a_flat = a.flatten()
    b_flat = b.flatten()
    return np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-8)