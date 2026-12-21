"""
Training Pipeline Module - Phase 7 Task 1
Unified orchestrator: data → config → train → eval → export → deploy.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


class TrainingStage(Enum):
    """Training pipeline stages."""
    DATA_PREPARATION = "data_preparation"
    CONFIG_VALIDATION = "config_validation"
    MODEL_INITIALIZATION = "model_initialization"
    TRAINING = "training"
    EVALUATION = "evaluation"
    EXPORT = "export"
    DEPLOYMENT = "deployment"
    COMPLETE = "complete"
    FAILED = "failed"


class TrainingMethod(Enum):
    """Training methods."""
    SFT = "sft"                    # Supervised Fine-Tuning
    LORA = "lora"                  # LoRA
    QLORA = "qlora"                # QLoRA
    DORA = "dora"                  # DoRA
    DPO = "dpo"                    # Direct Preference Optimization
    GRPO = "grpo"                  # Group Relative Policy Optimization
    ORPO = "orpo"                  # Odds Ratio Preference Optimization
    KTO = "kto"                    # Kahneman-Tversky Optimization
    RLHF = "rlhf"                  # RLHF
    RLAIF = "rlaif"                # RLAIF
    FULL_FINETUNE = "full_finetune"  # Full fine-tuning
    CONTINUED_PRETRAIN = "continued_pretrain"


class ExportFormat(Enum):
    """Model export formats."""
    SAFETENSORS = "safetensors"
    PYTORCH = "pytorch"
    GGUF = "gguf"
    ONNX = "onnx"
    TENSORRT = "tensorrt"
    AWQ = "awq"
    GPTQ = "gptq"
    EXL2 = "exl2"


@dataclass
class ModelConfig:
    """Model configuration."""
    model_name_or_path: str
    model_family: str = "llama"
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = True
    use_flash_attention: bool = True
    gradient_checkpointing: bool = True


@dataclass
class LoRAConfig:
    """LoRA configuration."""
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class QuantizationConfig:
    """Quantization configuration."""
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class TrainingHyperparameters:
    """Training hyperparameters."""
    # Core
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"

    # Batch
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 4096

    # Optimization
    optim: str = "adamw_torch"
    max_grad_norm: float = 1.0
    num_train_epochs: float = 3.0
    max_steps: int = -1

    # Logging/Eval
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 500
    eval_strategy: str = "steps"

    # Mixed precision
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True

    # Dataloader
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    remove_unused_columns: bool = False


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    eval_dataset: Optional[str] = None
    metrics: list[str] = field(default_factory=lambda: ["perplexity", "accuracy", "bleu", "rouge"])
    eval_batch_size: int = 4
    max_eval_samples: Optional[int] = None
    generation_config: dict[str, Any] = field(default_factory=lambda: {
        "max_new_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.9,
        "do_sample": True,
    })


@dataclass
class ExportConfig:
    """Export configuration."""
    format: ExportFormat = ExportFormat.SAFETENSORS
    output_dir: str = "./exports"
    merge_lora: bool = True
    quantization: Optional[QuantizationConfig] = None
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
    hub_token: Optional[str] = None


@dataclass
class DeploymentConfig:
    """Deployment configuration."""
    target: str = "local"  # local, vllm, sglang, tgi, ollama, lambda, modal
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingPipelineConfig:
    """Complete training pipeline configuration."""
    # Identification
    run_name: str
    output_dir: str = "./runs"
    seed: int = 42

    # Components
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: Optional[LoRAConfig] = None
    quantization: Optional[QuantizationConfig] = None
    training: TrainingHyperparameters = field(default_factory=TrainingHyperparameters)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    deployment: DeploymentConfig = field(default_factory=DeploymentConfig)

    # Method
    method: TrainingMethod = TrainingMethod.LORA

    # Data (references to data pipeline)
    train_data_path: str = "./data/train.jsonl"
    eval_data_path: Optional[str] = "./data/eval.jsonl"
    data_config: Optional[Any] = None  # DataPipelineConfig

    # Tracking
    experiment_tracker: Optional[Any] = None  # ExperimentTracker

    # Callbacks
    on_stage_complete: Optional[Callable[[TrainingStage, dict], None]] = None
    on_checkpoint: Optional[Callable[[int, dict], None]] = None
    on_error: Optional[Callable[[Exception, TrainingStage], None]] = None


class StageExecutor(ABC):
    """Abstract base for stage executors."""

    @abstractmethod
    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        """Execute the stage."""
        pass

    @abstractmethod
    def validate(self, config: TrainingPipelineConfig) -> bool:
        """Validate configuration for this stage."""
        pass


class DataPreparationExecutor(StageExecutor):
    """Data preparation stage."""

    def validate(self, config: TrainingPipelineConfig) -> bool:
        return Path(config.train_data_path).exists()

    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        from .data_pipeline import DataPipeline, create_data_pipeline

        if config.data_config:
            pipeline = create_data_pipeline(config.data_config)
            train_dataset = pipeline.prepare_dataset(config.train_data_path)
            eval_dataset = pipeline.prepare_dataset(config.eval_data_path) if config.eval_data_path else None

            context["train_dataset"] = train_dataset
            context["eval_dataset"] = eval_dataset
            context["data_stats"] = pipeline.get_statistics()

        return {"status": "success", "stage": TrainingStage.DATA_PREPARATION.value}


class ConfigValidationExecutor(StageExecutor):
    """Configuration validation stage."""

    def validate(self, config: TrainingPipelineConfig) -> bool:
        return True

    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        # Validate model path
        model_path = Path(config.model.model_name_or_path)
        if not model_path.exists() and not self._is_hf_model(config.model.model_name_or_path):
            raise ValueError(f"Model not found: {config.model.model_name_or_path}")

        # Validate hyperparameters
        if config.training.per_device_train_batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if config.training.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")

        context["config_validated"] = True
        return {"status": "success", "stage": TrainingStage.CONFIG_VALIDATION.value}

    def _is_hf_model(self, model_id: str) -> bool:
        return "/" in model_id and not Path(model_id).exists()


class ModelInitializationExecutor(StageExecutor):
    """Model initialization stage."""

    def validate(self, config: TrainingPipelineConfig) -> bool:
        return True

    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        # Lazy import to avoid torch dependency at module load
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError as e:
            raise RuntimeError(f"Required dependencies not installed: {e}")

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.model_name_or_path,
            trust_remote_code=config.model.trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Quantization config
        bnb_config = None
        if config.quantization and (config.quantization.load_in_4bit or config.quantization.load_in_8bit):
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=config.quantization.load_in_4bit,
                load_in_8bit=config.quantization.load_in_8bit,
                bnb_4bit_quant_type=config.quantization.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=getattr(torch, config.quantization.bnb_4bit_compute_dtype),
                bnb_4bit_use_double_quant=config.quantization.bnb_4bit_use_double_quant,
            )

        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            config.model.model_name_or_path,
            quantization_config=bnb_config,
            torch_dtype=getattr(torch, config.model.torch_dtype),
            trust_remote_code=config.model.trust_remote_code,
            use_flash_attention_2=config.model.use_flash_attention,
        )

        # Prepare for k-bit training
        if bnb_config:
            model = prepare_model_for_kbit_training(model)

        # Apply LoRA
        if config.lora and config.method in (TrainingMethod.LORA, TrainingMethod.QLORA, TrainingMethod.DORA):
            lora_config = LoraConfig(
                r=config.lora.r,
                lora_alpha=config.lora.alpha,
                lora_dropout=config.lora.dropout,
                target_modules=config.lora.target_modules,
                bias=config.lora.bias,
                task_type=config.lora.task_type,
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        # Gradient checkpointing
        if config.model.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        context["model"] = model
        context["tokenizer"] = tokenizer

        return {"status": "success", "stage": TrainingStage.MODEL_INITIALIZATION.value}


class TrainingExecutor(StageExecutor):
    """Training stage."""

    def validate(self, config: TrainingPipelineConfig) -> bool:
        return "model" in config.__dict__ or True  # Will be in context

    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        try:
            from transformers import Trainer, TrainingArguments
        except ImportError:
            raise RuntimeError("transformers not installed")

        model = context["model"]
        tokenizer = context["tokenizer"]
        train_dataset = context.get("train_dataset")
        eval_dataset = context.get("eval_dataset")

        # Training arguments
        training_args = TrainingArguments(
            output_dir=config.output_dir,
            run_name=config.run_name,
            seed=config.seed,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            warmup_ratio=config.training.warmup_ratio,
            lr_scheduler_type=config.training.lr_scheduler_type,
            per_device_train_batch_size=config.training.per_device_train_batch_size,
            per_device_eval_batch_size=config.training.per_device_eval_batch_size,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            max_seq_length=config.training.max_seq_length,
            optim=config.training.optim,
            max_grad_norm=config.training.max_grad_norm,
            num_train_epochs=config.training.num_train_epochs,
            max_steps=config.training.max_steps,
            logging_steps=config.training.logging_steps,
            eval_steps=config.training.eval_steps,
            save_steps=config.training.save_steps,
            evaluation_strategy=config.training.eval_strategy,
            bf16=config.training.bf16,
            fp16=config.training.fp16,
            tf32=config.training.tf32,
            dataloader_num_workers=config.training.dataloader_num_workers,
            dataloader_pin_memory=config.training.dataloader_pin_memory,
            remove_unused_columns=config.training.remove_unused_columns,
            report_to="none",  # We handle tracking separately
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
        )

        # Custom trainer with callbacks
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            callbacks=[PipelineCallback(config, context)],
        )

        # Train
        train_result = trainer.train()

        context["trainer"] = trainer
        context["train_result"] = train_result

        return {
            "status": "success",
            "stage": TrainingStage.TRAINING.value,
            "train_loss": train_result.training_loss,
            "metrics": train_result.metrics,
        }


class EvaluationExecutor(StageExecutor):
    """Evaluation stage."""

    def validate(self, config: TrainingPipelineConfig) -> bool:
        return True

    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        trainer = context.get("trainer")
        if not trainer:
            return {"status": "skipped", "stage": TrainingStage.EVALUATION.value}

        eval_results = trainer.evaluate()
        context["eval_results"] = eval_results

        # Generate samples if configured
        if config.evaluation.eval_dataset:
            gen_results = self._generate_samples(
                trainer.model,
                context["tokenizer"],
                config.evaluation,
            )
            context["generation_samples"] = gen_results

        return {
            "status": "success",
            "stage": TrainingStage.EVALUATION.value,
            "metrics": eval_results,
        }

    def _generate_samples(self, model, tokenizer, eval_config: EvaluationConfig) -> list[dict]:
        # Placeholder for generation
        return []


class ExportExecutor(StageExecutor):
    """Export stage."""

    def validate(self, config: TrainingPipelineConfig) -> bool:
        return True

    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        trainer = context.get("trainer")
        if not trainer:
            return {"status": "skipped", "stage": TrainingStage.EXPORT.value}

        output_dir = Path(config.export.output_dir) / config.run_name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        if config.export.merge_lora and config.lora:
            trainer.model.merge_and_unload()

        trainer.save_model(str(output_dir))
        context["tokenizer"].save_pretrained(str(output_dir))

        # Quantization export
        if config.export.quantization:
            self._export_quantized(trainer.model, config.export, output_dir)

        # Push to hub
        if config.export.push_to_hub and config.export.hub_model_id:
            trainer.push_to_hub(config.export.hub_model_id, token=config.export.hub_token)

        context["export_path"] = str(output_dir)

        return {
            "status": "success",
            "stage": TrainingStage.EXPORT.value,
            "export_path": str(output_dir),
        }

    def _export_quantized(self, model, export_config: ExportConfig, output_dir: Path):
        # Placeholder for quantization export
        pass


class DeploymentExecutor(StageExecutor):
    """Deployment stage."""

    def validate(self, config: TrainingPipelineConfig) -> bool:
        return True

    def execute(self, config: TrainingPipelineConfig, context: dict) -> dict:
        deploy_config = config.deployment
        export_path = context.get("export_path")

        if not export_path:
            return {"status": "skipped", "stage": TrainingStage.DEPLOYMENT.value}

        if deploy_config.target == "vllm":
            self._deploy_vllm(export_path, deploy_config.config)
        elif deploy_config.target == "ollama":
            self._deploy_ollama(export_path, deploy_config.config)
        elif deploy_config.target == "local":
            pass  # Already available locally

        context["deployment"] = {"target": deploy_config.target, "path": export_path}

        return {"status": "success", "stage": TrainingStage.DEPLOYMENT.value}

    def _deploy_vllm(self, model_path: str, config: dict):
        # Placeholder for vLLM deployment
        pass

    def _deploy_ollama(self, model_path: str, config: dict):
        # Placeholder for Ollama deployment
        pass


class PipelineCallback:
    """Callback for training pipeline integration."""

    def __init__(self, pipeline_config: TrainingPipelineConfig, context: dict):
        self.config = pipeline_config
        self.context = context

    def on_log(self, args, state, control, **kwargs):
        if self.config.on_checkpoint and state.global_step % self.config.training.save_steps == 0:
            self.config.on_checkpoint(state.global_step, {"loss": state.log_history[-1] if state.log_history else {}})

    def on_evaluate(self, args, state, control, **kwargs):
        pass

    def on_save(self, args, state, control, **kwargs):
        pass


class TrainingPipeline:
    """Unified training pipeline orchestrator."""

    def __init__(self, config: TrainingPipelineConfig):
        self.config = config
        self.context: dict[str, Any] = {}
        self.current_stage = TrainingStage.DATA_PREPARATION
        self.stage_history: list[dict] = []

        # Initialize executors
        self.executors: dict[TrainingStage, StageExecutor] = {
            TrainingStage.DATA_PREPARATION: DataPreparationExecutor(),
            TrainingStage.CONFIG_VALIDATION: ConfigValidationExecutor(),
            TrainingStage.MODEL_INITIALIZATION: ModelInitializationExecutor(),
            TrainingStage.TRAINING: TrainingExecutor(),
            TrainingStage.EVALUATION: EvaluationExecutor(),
            TrainingStage.EXPORT: ExportExecutor(),
            TrainingStage.DEPLOYMENT: DeploymentExecutor(),
        }

    def run(self, stages: Optional[list[TrainingStage]] = None) -> dict:
        """Run the complete pipeline or specific stages."""
        if stages is None:
            stages = [
                TrainingStage.DATA_PREPARATION,
                TrainingStage.CONFIG_VALIDATION,
                TrainingStage.MODEL_INITIALIZATION,
                TrainingStage.TRAINING,
                TrainingStage.EVALUATION,
                TrainingStage.EXPORT,
                TrainingStage.DEPLOYMENT,
            ]

        for stage in stages:
            self.current_stage = stage
            executor = self.executors.get(stage)

            if not executor:
                continue

            # Validate
            if not executor.validate(self.config):
                result = {"status": "failed", "stage": stage.value, "error": "Validation failed"}
                self.stage_history.append(result)
                if self.config.on_error:
                    self.config.on_error(ValueError(f"Validation failed for {stage}"), stage)
                self.current_stage = TrainingStage.FAILED
                break

            try:
                # Execute
                result = executor.execute(self.config, self.context)
                self.stage_history.append(result)

                if self.config.on_stage_complete:
                    self.config.on_stage_complete(stage, result)

                if result.get("status") == "failed":
                    self.current_stage = TrainingStage.FAILED
                    break

            except Exception as e:
                result = {"status": "failed", "stage": stage.value, "error": str(e)}
                self.stage_history.append(result)
                if self.config.on_error:
                    self.config.on_error(e, stage)
                self.current_stage = TrainingStage.FAILED
                break

        self.current_stage = TrainingStage.COMPLETE
        return {
            "status": "complete" if self.current_stage == TrainingStage.COMPLETE else "failed",
            "stages": self.stage_history,
            "context": {k: v for k, v in self.context.items() if not callable(v)},
        }

    def run_stage(self, stage: TrainingStage) -> dict:
        """Run a single stage."""
        return self.run([stage])

    def get_status(self) -> dict:
        """Get pipeline status."""
        return {
            "current_stage": self.current_stage.value,
            "completed_stages": [s["stage"] for s in self.stage_history if s.get("status") == "success"],
            "failed_stages": [s["stage"] for s in self.stage_history if s.get("status") == "failed"],
        }

    def save_checkpoint(self, path: str):
        """Save pipeline state."""
        state = {
            "config": self.config.__dict__,
            "current_stage": self.current_stage.value,
            "stage_history": self.stage_history,
            "context_keys": list(self.context.keys()),
        }
        with open(path, 'w') as f:
            json.dump(state, f, indent=2, default=str)

    def load_checkpoint(self, path: str):
        """Load pipeline state."""
        with open(path, 'r') as f:
            state = json.load(f)
        self.current_stage = TrainingStage(state["current_stage"])
        self.stage_history = state["stage_history"]


def create_training_pipeline(
    run_name: str,
    model_name: str,
    method: TrainingMethod = TrainingMethod.LORA,
    output_dir: str = "./runs",
    **kwargs,
) -> TrainingPipeline:
    """Factory function to create a TrainingPipeline."""
    config = TrainingPipelineConfig(
        run_name=run_name,
        model=ModelConfig(model_name_or_path=model_name),
        method=method,
        output_dir=output_dir,
        **kwargs,
    )
    return TrainingPipeline(config)