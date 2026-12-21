"""
Experiment Tracking Module - Phase 7 Task 3
W&B, MLflow, TensorBoard integration (config, metrics, artifacts).
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np


class TrackingBackend(Enum):
    """Supported tracking backends."""
    WANDB = "wandb"
    MLFLOW = "mlflow"
    TENSORBOARD = "tensorboard"
    CLEARML = "clearml"
    NEPTUNE = "neptune"
    COMET = "comet"
    LOCAL = "local"  # JSONL file logging


@dataclass
class ExperimentConfig:
    """Experiment tracking configuration."""
    backend: TrackingBackend = TrackingBackend.LOCAL
    project_name: str = "ai-swarm-training"
    experiment_name: Optional[str] = None
    run_name: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    # Backend-specific
    wandb_entity: Optional[str] = None
    wandb_api_key: Optional[str] = None
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_id: Optional[str] = None
    tensorboard_log_dir: str = "./tb_logs"
    clearml_project: Optional[str] = None
    neptune_project: Optional[str] = None
    neptune_api_token: Optional[str] = None
    comet_api_key: Optional[str] = None
    comet_workspace: Optional[str] = None

    # Logging
    log_config: bool = True
    log_metrics: bool = True
    log_artifacts: bool = True
    log_model: bool = False
    log_gradients: bool = False
    log_parameters: bool = True

    # Frequency
    log_every_n_steps: int = 10
    eval_every_n_steps: int = 100

    # Artifacts
    artifact_dir: str = "./artifacts"
    save_code: bool = True

    # Resume
    resume: bool = False
    run_id: Optional[str] = None


class TrackingClient(ABC):
    """Abstract tracking client."""

    @abstractmethod
    def init(self, config: ExperimentConfig, run_config: dict) -> str:
        """Initialize tracking run. Returns run ID."""
        pass

    @abstractmethod
    def log_config(self, config: dict):
        pass

    @abstractmethod
    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        pass

    @abstractmethod
    def log_parameters(self, params: dict):
        pass

    @abstractmethod
    def log_artifact(self, path: str, name: Optional[str] = None, type: Optional[str] = None):
        pass

    @abstractmethod
    def log_model(self, path: str, name: str = "model"):
        pass

    @abstractmethod
    def log_gradients(self, gradients: dict, step: int):
        pass

    @abstractmethod
    def set_summary(self, summary: dict):
        pass

    @abstractmethod
    def finish(self, status: str = "success"):
        pass


class WandbClient(TrackingClient):
    """Weights & Biases client."""

    def __init__(self):
        self._wandb = None
        self._run = None

    def _ensure_wandb(self):
        if self._wandb is None:
            try:
                import wandb
                self._wandb = wandb
            except ImportError:
                raise RuntimeError("wandb not installed. Install with: pip install wandb")

    def init(self, config: ExperimentConfig, run_config: dict) -> str:
        self._ensure_wandb()

        if config.wandb_api_key:
            self._wandb.login(key=config.wandb_api_key)

        self._run = self._wandb.init(
            project=config.project_name,
            entity=config.wandb_entity,
            name=config.run_name,
            tags=config.tags,
            notes=config.notes,
            config=run_config if config.log_config else None,
            resume=config.resume,
            id=config.run_id,
            dir=config.artifact_dir,
        )

        if config.save_code:
            self._run.log_code(".")

        return self._run.id

    def log_config(self, config: dict):
        if self._run:
            self._run.config.update(config)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        if self._run:
            self._run.log(metrics, step=step)

    def log_parameters(self, params: dict):
        if self._run:
            self._run.config.update(params)

    def log_artifact(self, path: str, name: Optional[str] = None, type: Optional[str] = None):
        if self._run:
            artifact = self._wandb.Artifact(name or Path(path).name, type=type or "file")
            artifact.add_file(path)
            self._run.log_artifact(artifact)

    def log_model(self, path: str, name: str = "model"):
        if self._run:
            artifact = self._wandb.Artifact(name, type="model")
            artifact.add_dir(path)
            self._run.log_artifact(artifact)

    def log_gradients(self, gradients: dict, step: int):
        if self._run and hasattr(self._wandb, "log_gradients"):
            self._wandb.log_gradients(gradients, step=step)

    def set_summary(self, summary: dict):
        if self._run:
            self._run.summary.update(summary)

    def finish(self, status: str = "success"):
        if self._run:
            self._run.finish(exit_code=0 if status == "success" else 1)


class MlflowClient(TrackingClient):
    """MLflow client."""

    def __init__(self):
        self._mlflow = None
        self._run_id = None

    def _ensure_mlflow(self):
        if self._mlflow is None:
            try:
                import mlflow
                self._mlflow = mlflow
            except ImportError:
                raise RuntimeError("mlflow not installed. Install with: pip install mlflow")

    def init(self, config: ExperimentConfig, run_config: dict) -> str:
        self._ensure_mlflow()

        if config.mlflow_tracking_uri:
            self._mlflow.set_tracking_uri(config.mlflow_tracking_uri)

        if config.mlflow_experiment_id:
            experiment = self._mlflow.get_experiment(config.mlflow_experiment_id)
        else:
            experiment = self._mlflow.get_experiment_by_name(config.project_name)
            if experiment is None:
                experiment_id = self._mlflow.create_experiment(config.project_name)
                experiment = self._mlflow.get_experiment(experiment_id)

        self._mlflow.set_experiment(experiment.name)

        run = self._mlflow.start_run(
            run_name=config.run_name,
            run_id=config.run_id,
        )
        self._run_id = run.info.run_id

        if config.log_config:
            self._mlflow.log_params(run_config)

        for tag in config.tags:
            self._mlflow.set_tag(tag.split("=")[0], tag.split("=")[1] if "=" in tag else "true")

        return self._run_id

    def log_config(self, config: dict):
        if self._run_id:
            self._mlflow.log_params(config)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        if self._run_id:
            for k, v in metrics.items():
                self._mlflow.log_metric(k, v, step=step)

    def log_parameters(self, params: dict):
        if self._run_id:
            self._mlflow.log_params(params)

    def log_artifact(self, path: str, name: Optional[str] = None, type: Optional[str] = None):
        if self._run_id:
            self._mlflow.log_artifact(path, artifact_path=name)

    def log_model(self, path: str, name: str = "model"):
        if self._run_id:
            self._mlflow.log_artifacts(path, artifact_path=name)

    def log_gradients(self, gradients: dict, step: int):
        # MLflow doesn't have native gradient logging
        pass

    def set_summary(self, summary: dict):
        if self._run_id:
            for k, v in summary.items():
                self._mlflow.log_metric(f"summary_{k}", v)

    def finish(self, status: str = "success"):
        if self._run_id:
            self._mlflow.end_run(status="FINISHED" if status == "success" else "FAILED")


class TensorBoardClient(TrackingClient):
    """TensorBoard client."""

    def __init__(self):
        self._writer = None
        self._log_dir = None

    def init(self, config: ExperimentConfig, run_config: dict) -> str:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            raise RuntimeError("tensorboard not installed. Install with: pip install tensorboard")

        run_name = config.run_name or f"run_{int(time.time())}"
        self._log_dir = Path(config.tensorboard_log_dir) / run_name
        self._log_dir.mkdir(parents=True, exist_ok=True)

        self._writer = SummaryWriter(log_dir=str(self._log_dir))

        # Log config as text
        if config.log_config:
            self._writer.add_text("config", json.dumps(run_config, indent=2), 0)

        return run_name

    def log_config(self, config: dict):
        if self._writer:
            self._writer.add_text("config_update", json.dumps(config, indent=2), 0)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        if self._writer:
            step = step or 0
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._writer.add_scalar(k, v, step)

    def log_parameters(self, params: dict):
        if self._writer:
            self._writer.add_text("parameters", json.dumps(params, indent=2), 0)

    def log_artifact(self, path: str, name: Optional[str] = None, type: Optional[str] = None):
        # TensorBoard doesn't have artifact logging
        pass

    def log_model(self, path: str, name: str = "model"):
        pass

    def log_gradients(self, gradients: dict, step: int):
        if self._writer:
            for k, v in gradients.items():
                if isinstance(v, np.ndarray):
                    self._writer.add_histogram(f"gradients/{k}", v, step)

    def set_summary(self, summary: dict):
        if self._writer:
            for k, v in summary.items():
                self._writer.add_scalar(f"summary/{k}", v, 0)

    def finish(self, status: str = "success"):
        if self._writer:
            self._writer.close()


class LocalClient(TrackingClient):
    """Local JSONL file logging client."""

    def __init__(self):
        self._log_file = None
        self._run_id = None

    def init(self, config: ExperimentConfig, run_config: dict) -> str:
        run_name = config.run_name or f"run_{int(time.time())}"
        log_dir = Path(config.artifact_dir) / run_name
        log_dir.mkdir(parents=True, exist_ok=True)

        self._log_file = log_dir / "metrics.jsonl"
        self._run_id = run_name

        # Write config
        if config.log_config:
            with open(log_dir / "config.json", 'w') as f:
                json.dump(run_config, f, indent=2)

        return self._run_id

    def log_config(self, config: dict):
        if self._log_file:
            with open(self._log_file.parent / "config_update.json", 'w') as f:
                json.dump(config, f, indent=2)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        if self._log_file:
            entry = {
                "timestamp": time.time(),
                "step": step,
                "metrics": metrics,
            }
            with open(self._log_file, 'a') as f:
                f.write(json.dumps(entry) + '\n')

    def log_parameters(self, params: dict):
        if self._log_file:
            with open(self._log_file.parent / "parameters.json", 'w') as f:
                json.dump(params, f, indent=2)

    def log_artifact(self, path: str, name: Optional[str] = None, type: Optional[str] = None):
        if self._log_file:
            import shutil
            dest = self._log_file.parent / "artifacts" / (name or Path(path).name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(path).is_dir():
                shutil.copytree(path, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(path, dest)

    def log_model(self, path: str, name: str = "model"):
        self.log_artifact(path, name, "model")

    def log_gradients(self, gradients: dict, step: int):
        pass

    def set_summary(self, summary: dict):
        if self._log_file:
            with open(self._log_file.parent / "summary.json", 'w') as f:
                json.dump(summary, f, indent=2)

    def finish(self, status: str = "success"):
        if self._log_file:
            with open(self._log_file.parent / "status.txt", 'w') as f:
                f.write(status)


class ExperimentTracker:
    """Unified experiment tracker."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.client = self._create_client()
        self.run_id = None
        self._step = 0
        self._start_time = time.time()

    def _create_client(self) -> TrackingClient:
        if self.config.backend == TrackingBackend.WANDB:
            return WandbClient()
        elif self.config.backend == TrackingBackend.MLFLOW:
            return MlflowClient()
        elif self.config.backend == TrackingBackend.TENSORBOARD:
            return TensorBoardClient()
        elif self.config.backend == TrackingBackend.LOCAL:
            return LocalClient()
        else:
            raise ValueError(f"Backend {self.config.backend} not yet implemented")

    def start(self, run_config: dict) -> str:
        """Start tracking run."""
        self.run_id = self.client.init(self.config, run_config)
        return self.run_id

    def log_config(self, config: dict):
        """Log configuration."""
        if self.config.log_config:
            self.client.log_config(config)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        """Log metrics."""
        if self.config.log_metrics:
            self.client.log_metrics(metrics, step or self._step)

    def log_parameters(self, params: dict):
        """Log hyperparameters."""
        if self.config.log_parameters:
            self.client.log_parameters(params)

    def log_artifact(self, path: str, name: Optional[str] = None, type: Optional[str] = None):
        """Log artifact."""
        if self.config.log_artifacts:
            self.client.log_artifact(path, name, type)

    def log_model(self, path: str, name: str = "model"):
        """Log model."""
        if self.config.log_model:
            self.client.log_model(path, name)

    def log_gradients(self, gradients: dict, step: Optional[int] = None):
        """Log gradients."""
        if self.config.log_gradients:
            self.client.log_gradients(gradients, step or self._step)

    def set_summary(self, summary: dict):
        """Set run summary."""
        self.client.set_summary(summary)

    def step(self, increment: int = 1):
        """Increment step counter."""
        self._step += increment

    def finish(self, status: str = "success"):
        """Finish tracking run."""
        duration = time.time() - self._start_time
        self.set_summary({"duration_seconds": duration})
        self.client.finish(status)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish("failed" if exc_type else "success")


class MultiTracker:
    """Track to multiple backends simultaneously."""

    def __init__(self, configs: list[ExperimentConfig]):
        self.trackers = [ExperimentTracker(c) for c in configs]
        self.run_ids = []

    def start(self, run_config: dict) -> list[str]:
        self.run_ids = [t.start(run_config) for t in self.trackers]
        return self.run_ids

    def log_config(self, config: dict):
        for t in self.trackers:
            t.log_config(config)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        for t in self.trackers:
            t.log_metrics(metrics, step)

    def log_parameters(self, params: dict):
        for t in self.trackers:
            t.log_parameters(params)

    def log_artifact(self, path: str, name: Optional[str] = None, type: Optional[str] = None):
        for t in self.trackers:
            t.log_artifact(path, name, type)

    def log_model(self, path: str, name: str = "model"):
        for t in self.trackers:
            t.log_model(path, name)

    def log_gradients(self, gradients: dict, step: Optional[int] = None):
        for t in self.trackers:
            t.log_gradients(gradients, step)

    def set_summary(self, summary: dict):
        for t in self.trackers:
            t.set_summary(summary)

    def step(self, increment: int = 1):
        for t in self.trackers:
            t.step(increment)

    def finish(self, status: str = "success"):
        for t in self.trackers:
            t.finish(status)


def create_experiment_tracker(
    backend: TrackingBackend = TrackingBackend.LOCAL,
    project_name: str = "ai-swarm-training",
    **kwargs,
) -> ExperimentTracker:
    """Factory function to create an ExperimentTracker."""
    config = ExperimentConfig(backend=backend, project_name=project_name, **kwargs)
    return ExperimentTracker(config)


# Integration with training pipeline
class TrackingCallback:
    """Callback for integrating tracking with training."""

    def __init__(self, tracker: ExperimentTracker, log_every: int = 10):
        self.tracker = tracker
        self.log_every = log_every
        self.last_log_step = 0

    def on_log(self, args, state, control, **kwargs):
        if state.global_step - self.last_log_step >= self.log_every:
            metrics = {}
            for log in state.log_history:
                if "loss" in log:
                    metrics["train/loss"] = log["loss"]
                if "learning_rate" in log:
                    metrics["train/learning_rate"] = log["learning_rate"]
                if "grad_norm" in log:
                    metrics["train/grad_norm"] = log["grad_norm"]

            if metrics:
                self.tracker.log_metrics(metrics, state.global_step)
                self.last_log_step = state.global_step

    def on_evaluate(self, args, state, control, **kwargs):
        # Log eval metrics
        pass

    def on_save(self, args, state, control, **kwargs):
        # Log model checkpoint as artifact
        pass