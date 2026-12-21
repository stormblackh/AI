"""
Knowledge Distillation Module - Phase 7 Task 14
Teacher→Student: logits, hidden states, progressive distillation.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class DistillationMethod(Enum):
    """Knowledge distillation methods."""
    LOGITS = "logits"                    # Standard logits distillation (Hinton et al.)
    HIDDEN_STATES = "hidden_states"      # Hidden state matching (PKD, FitNet)
    ATTENTION = "attention"              # Attention map transfer
    PROGRESSIVE = "progressive"          # Progressive distillation
    FEATURE = "feature"                  # Intermediate feature matching
    RELATIONAL = "relational"            # Relational knowledge distillation
    ONLINE = "online"                    # Online distillation (both train)
    SELF_DISTILLATION = "self_distillation"  # Self-distillation (born-again)


class LossType(Enum):
    """Distillation loss types."""
    KL_DIV = "kl_div"                    # KL divergence
    MSE = "mse"                          # Mean squared error
    COSINE = "cosine"                    # Cosine similarity
    L1 = "l1"                            # L1 loss
    SMOOTH_L1 = "smooth_l1"              # Smooth L1
    CORRELATION = "correlation"          # Correlation congruence


@dataclass
class DistillationConfig:
    """Configuration for knowledge distillation."""
    method: DistillationMethod = DistillationMethod.LOGITS
    loss_type: LossType = LossType.KL_DIV

    # Models
    teacher_model: str = ""
    student_model: str = ""
    teacher_config: dict = field(default_factory=dict)
    student_config: dict = field(default_factory=dict)

    # Training
    temperature: float = 4.0
    alpha: float = 0.5  # Weight for distillation loss vs task loss
    beta: float = 1.0   # Weight for hidden state loss

    # Progressive distillation
    num_stages: int = 3
    stage_epochs: list[int] = field(default_factory=lambda: [1, 2, 3])
    layer_mapping: Optional[list[tuple[int, int]]] = None  # (teacher_layer, student_layer)

    # Hidden state matching
    match_layers: list[int] = field(default_factory=lambda: [-1])  # Which layers to match
    projection_dim: Optional[int] = None  # Project to common dim

    # Data
    train_data_path: str = ""
    eval_data_path: Optional[str] = None
    max_seq_length: int = 4096
    batch_size: int = 4

    # Optimization
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 1000

    # Logging
    log_every: int = 10
    eval_every: int = 100
    save_every: int = 500
    output_dir: str = "./distillation_output"

    # Callbacks
    on_stage_complete: Optional[callable] = None
    on_step: Optional[callable] = None


@dataclass
class DistillationState:
    """State during distillation."""
    current_stage: int = 0
    current_step: int = 0
    current_epoch: int = 0
    best_loss: float = float('inf')
    teacher_model: Any = None
    student_model: Any = None
    optimizer: Any = None
    scheduler: Any = None


class DistillationLoss(ABC):
    """Abstract distillation loss."""

    @abstractmethod
    def compute(self, teacher_outputs: Any, student_outputs: Any, **kwargs) -> dict[str, Any]:
        """Compute distillation loss. Returns dict with 'loss' and optional components."""
        pass


class LogitsDistillationLoss(DistillationLoss):
    """Standard logits distillation loss (KL divergence)."""

    def __init__(self, temperature: float = 4.0, loss_type: LossType = LossType.KL_DIV):
        self.temperature = temperature
        self.loss_type = loss_type

    def compute(
        self,
        teacher_logits: "torch.Tensor",
        student_logits: "torch.Tensor",
        labels: Optional["torch.Tensor"] = None,
        **kwargs,
    ) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        # Temperature-scaled softmax
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)

        # KL divergence
        kl_loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='batchmean',
        ) * (self.temperature ** 2)

        result = {"distill_loss": kl_loss}

        # Add task loss if labels provided
        if labels is not None:
            task_loss = F.cross_entropy(
                student_logits.view(-1, student_logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
            result["task_loss"] = task_loss
            result["loss"] = kl_loss + task_loss
        else:
            result["loss"] = kl_loss

        return result


class HiddenStateDistillationLoss(DistillationLoss):
    """Hidden state matching loss."""

    def __init__(
        self,
        loss_type: LossType = LossType.MSE,
        projection_dim: Optional[int] = None,
    ):
        self.loss_type = loss_type
        self.projection_dim = projection_dim
        self._projections = {}

    def compute(
        self,
        teacher_hidden: list["torch.Tensor"],
        student_hidden: list["torch.Tensor"],
        layer_mapping: Optional[list[tuple[int, int]]] = None,
        **kwargs,
    ) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        losses = {}

        if layer_mapping is None:
            # Match by index
            layer_mapping = list(zip(range(len(teacher_hidden)), range(len(student_hidden))))

        for t_idx, s_idx in layer_mapping:
            if t_idx >= len(teacher_hidden) or s_idx >= len(student_hidden):
                continue

            t_hidden = teacher_hidden[t_idx]
            s_hidden = student_hidden[s_idx]

            # Project if dimensions differ
            if t_hidden.size(-1) != s_hidden.size(-1):
                key = (t_hidden.size(-1), s_hidden.size(-1))
                if key not in self._projections:
                    import torch.nn as nn
                    self._projections[key] = nn.Linear(
                        t_hidden.size(-1), s_hidden.size(-1)
                    ).to(t_hidden.device)

                t_hidden = self._projections[key](t_hidden)

            # Compute loss
            if self.loss_type == LossType.MSE:
                loss = F.mse_loss(s_hidden, t_hidden)
            elif self.loss_type == LossType.COSINE:
                loss = 1 - F.cosine_similarity(s_hidden, t_hidden, dim=-1).mean()
            elif self.loss_type == LossType.L1:
                loss = F.l1_loss(s_hidden, t_hidden)
            else:
                loss = F.mse_loss(s_hidden, t_hidden)

            losses[f"layer_{t_idx}_{s_idx}"] = loss

        total_loss = sum(losses.values()) / len(losses) if losses else torch.tensor(0.0)
        return {"distill_loss": total_loss, **losses}


class AttentionDistillationLoss(DistillationLoss):
    """Attention map transfer loss."""

    def __init__(self, loss_type: LossType = LossType.MSE):
        self.loss_type = loss_type

    def compute(
        self,
        teacher_attentions: list["torch.Tensor"],
        student_attentions: list["torch.Tensor"],
        **kwargs,
    ) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        losses = {}
        for i, (t_attn, s_attn) in enumerate(zip(teacher_attentions, student_attentions)):
            # t_attn: [batch, heads, seq, seq]
            if t_attn.shape != s_attn.shape:
                continue

            if self.loss_type == LossType.MSE:
                loss = F.mse_loss(s_attn, t_attn)
            elif self.loss_type == LossType.KL_DIV:
                # Flatten attention maps
                t_flat = t_attn.view(-1, t_attn.size(-1))
                s_flat = s_attn.view(-1, s_attn.size(-1))
                loss = F.kl_div(
                    F.log_softmax(s_flat, dim=-1),
                    F.softmax(t_flat, dim=-1),
                    reduction='batchmean',
                )
            else:
                loss = F.mse_loss(s_attn, t_attn)

            losses[f"attention_layer_{i}"] = loss

        total_loss = sum(losses.values()) / len(losses) if losses else torch.tensor(0.0)
        return {"distill_loss": total_loss, **losses}


class ProgressiveDistiller:
    """Progressive distillation orchestrator."""

    def __init__(self, config: DistillationConfig):
        self.config = config
        self.state = DistillationState()
        self.losses = self._create_losses()

    def _create_losses(self) -> dict[str, DistillationLoss]:
        losses = {
            "logits": LogitsDistillationLoss(
                temperature=self.config.temperature,
                loss_type=self.config.loss_type,
            ),
            "hidden": HiddenStateDistillationLoss(
                loss_type=self.config.loss_type,
                projection_dim=self.config.projection_dim,
            ),
            "attention": AttentionDistillationLoss(
                loss_type=self.config.loss_type,
            ),
        }
        return losses

    def setup_models(self):
        """Initialize teacher and student models."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoConfig
        except ImportError:
            raise RuntimeError("transformers not installed")

        # Load teacher
        self.state.teacher_model = AutoModelForCausalLM.from_pretrained(
            self.config.teacher_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            output_hidden_states=True,
            output_attentions=True,
            **self.config.teacher_config,
        )
        self.state.teacher_model.eval()
        for param in self.state.teacher_model.parameters():
            param.requires_grad = False

        # Load student
        student_config = AutoConfig.from_pretrained(self.config.student_model)
        self.state.student_model = AutoModelForCausalLM.from_pretrained(
            self.config.student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            output_hidden_states=True,
            output_attentions=True,
            **self.config.student_config,
        )
        self.state.student_model.train()

        # Create layer mapping if not provided
        if self.config.layer_mapping is None:
            teacher_layers = len(self.state.teacher_model.model.layers)
            student_layers = len(self.state.student_model.model.layers)
            self.config.layer_mapping = self._create_layer_mapping(
                teacher_layers, student_layers
            )

    def _create_layer_mapping(self, teacher_layers: int, student_layers: int) -> list[tuple[int, int]]:
        """Create progressive layer mapping."""
        mapping = []
        for i in range(student_layers):
            # Map student layer to corresponding teacher layer
            t_idx = int(i * teacher_layers / student_layers)
            mapping.append((t_idx, i))
        return mapping

    def train_step(
        self,
        batch: dict,
        optimizer,
        scheduler=None,
    ) -> dict[str, float]:
        """Single training step."""
        import torch

        self.state.student_model.train()
        optimizer.zero_grad()

        # Forward pass - student
        student_outputs = self.state.student_model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            labels=batch.get("labels"),
            output_hidden_states=True,
            output_attentions=True,
        )

        # Forward pass - teacher (no grad)
        with torch.no_grad():
            teacher_outputs = self.state.teacher_model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                output_hidden_states=True,
                output_attentions=True,
            )

        # Compute losses
        total_loss = 0
        loss_dict = {}

        # Logits distillation
        if self.config.method in (DistillationMethod.LOGITS, DistillationMethod.PROGRESSIVE):
            logits_loss = self.losses["logits"].compute(
                teacher_logits=teacher_outputs.logits,
                student_logits=student_outputs.logits,
                labels=batch.get("labels"),
            )
            total_loss += self.config.alpha * logits_loss["loss"]
            loss_dict.update({f"logits_{k}": v.item() if hasattr(v, 'item') else v
                             for k, v in logits_loss.items()})

        # Hidden state distillation
        if self.config.method in (DistillationMethod.HIDDEN_STATES, DistillationMethod.PROGRESSIVE):
            hidden_loss = self.losses["hidden"].compute(
                teacher_hidden=teacher_outputs.hidden_states,
                student_hidden=student_outputs.hidden_states,
                layer_mapping=self.config.layer_mapping,
            )
            total_loss += self.config.beta * hidden_loss["distill_loss"]
            loss_dict.update({f"hidden_{k}": v.item() if hasattr(v, 'item') else v
                             for k, v in hidden_loss.items()})

        # Attention distillation
        if self.config.method == DistillationMethod.ATTENTION:
            attn_loss = self.losses["attention"].compute(
                teacher_attentions=teacher_outputs.attentions,
                student_attentions=student_outputs.attentions,
            )
            total_loss += self.config.beta * attn_loss["distill_loss"]
            loss_dict.update({f"attn_{k}": v.item() if hasattr(v, 'item') else v
                             for k, v in attn_loss.items()})

        # Backward
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.state.student_model.parameters(), 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()

        loss_dict["total_loss"] = total_loss.item()
        return loss_dict

    def run_stage(self, stage: int, dataloader, optimizer, scheduler=None) -> dict:
        """Run one distillation stage."""
        self.state.current_stage = stage
        stage_losses = []

        for epoch in range(self.config.stage_epochs[stage] if stage < len(self.config.stage_epochs) else 1):
            self.state.current_epoch = epoch
            epoch_losses = []

            for step, batch in enumerate(dataloader):
                self.state.current_step += 1
                loss_dict = self.train_step(batch, optimizer, scheduler)
                epoch_losses.append(loss_dict)

                if self.state.current_step % self.config.log_every == 0:
                    self._log_metrics(loss_dict)

                if self.config.on_step:
                    self.config.on_step(self.state.current_step, loss_dict)

            avg_loss = np.mean([l["total_loss"] for l in epoch_losses])
            stage_losses.append(avg_loss)

        if self.config.on_stage_complete:
            self.config.on_stage_complete(stage, {"avg_loss": np.mean(stage_losses)})

        return {"stage": stage, "losses": stage_losses}

    def _log_metrics(self, metrics: dict):
        """Log metrics (placeholder for experiment tracking)."""
        pass

    def distill(self, train_dataloader, eval_dataloader=None) -> dict:
        """Run full progressive distillation."""
        try:
            import torch
            from torch.optim import AdamW
            from torch.optim.lr_scheduler import CosineAnnealingLR
        except ImportError:
            raise RuntimeError("torch not installed")

        self.setup_models()

        # Optimizer
        optimizer = AdamW(
            self.state.student_model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Scheduler
        scheduler = CosineAnnealingLR(optimizer, T_max=self.config.max_steps)

        results = {"stages": []}

        for stage in range(self.config.num_stages):
            stage_result = self.run_stage(stage, train_dataloader, optimizer, scheduler)
            results["stages"].append(stage_result)

            # Evaluate
            if eval_dataloader:
                eval_result = self.evaluate(eval_dataloader)
                results[f"eval_stage_{stage}"] = eval_result

        return results

    def evaluate(self, dataloader) -> dict:
        """Evaluate student model."""
        import torch

        self.state.student_model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                outputs = self.state.student_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask"),
                    labels=batch.get("labels"),
                )
                total_loss += outputs.loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return {"eval_loss": avg_loss, "perplexity": np.exp(avg_loss)}

    def save_student(self, path: str):
        """Save student model."""
        self.state.student_model.save_pretrained(path)


class KnowledgeDistiller:
    """Main knowledge distillation orchestrator."""

    def __init__(self, config: DistillationConfig):
        self.config = config
        self.distiller = ProgressiveDistiller(config)

    def distill(
        self,
        train_dataloader,
        eval_dataloader=None,
    ) -> dict:
        """Run distillation."""
        return self.distiller.distill(train_dataloader, eval_dataloader)

    def save(self, path: str):
        """Save student model."""
        self.distiller.save_student(path)


def create_distiller(
    method: DistillationMethod = DistillationMethod.LOGITS,
    teacher_model: str = "",
    student_model: str = "",
    **kwargs,
) -> KnowledgeDistiller:
    """Factory function to create a KnowledgeDistiller."""
    config = DistillationConfig(
        method=method,
        teacher_model=teacher_model,
        student_model=student_model,
        **kwargs,
    )
    return KnowledgeDistiller(config)


# Utility functions
def create_layer_mapping(teacher_layers: int, student_layers: int, strategy: str = "uniform") -> list[tuple[int, int]]:
    """Create layer mapping between teacher and student."""
    if strategy == "uniform":
        mapping = []
        for i in range(student_layers):
            t_idx = int(i * teacher_layers / student_layers)
            mapping.append((t_idx, i))
        return mapping
    elif strategy == "last":
        # Map student layers to last teacher layers
        offset = teacher_layers - student_layers
        return [(i + offset, i) for i in range(student_layers)]
    elif strategy == "first":
        # Map student layers to first teacher layers
        return [(i, i) for i in range(student_layers)]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")