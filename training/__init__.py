"""
Training Package - Phase 7
Fine-tuning pipeline, data processing, experiment tracking, synthetic data, distillation, and model merging.
"""

from .training_pipeline import (
    TrainingPipelineConfig,
    TrainingPipeline,
    TrainingStage,
    create_training_pipeline,
)
from .data_pipeline import (
    DataPipelineConfig,
    DataPipeline,
    TokenizerConfig,
    PackingStrategy,
    create_data_pipeline,
)
from .experiment_tracking import (
    ExperimentConfig,
    ExperimentTracker,
    TrackingBackend,
    create_experiment_tracker,
)
from .synthetic_data import (
    SyntheticDataConfig,
    SyntheticDataGenerator,
    RejectionSampler,
    EvolutionStrategy,
    create_synthetic_generator,
)
from .distillation import (
    DistillationConfig,
    KnowledgeDistiller,
    DistillationMethod,
    create_distiller,
)
from .model_merging import (
    ModelMergeConfig,
    ModelMerger,
    MergingMethod,
    MergeResult,
    create_model_merger,
)

__all__ = [
    # Training Pipeline
    "TrainingPipelineConfig",
    "TrainingPipeline",
    "TrainingStage",
    "create_training_pipeline",
    # Data Pipeline
    "DataPipelineConfig",
    "DataPipeline",
    "TokenizerConfig",
    "PackingStrategy",
    "create_data_pipeline",
    # Experiment Tracking
    "ExperimentConfig",
    "ExperimentTracker",
    "TrackingBackend",
    "create_experiment_tracker",
    # Synthetic Data
    "SyntheticDataConfig",
    "SyntheticDataGenerator",
    "RejectionSampler",
    "EvolutionStrategy",
    "create_synthetic_generator",
    # Distillation
    "DistillationConfig",
    "KnowledgeDistiller",
    "DistillationMethod",
    "create_distiller",
    # Model Merging
    "ModelMergeConfig",
    "ModelMerger",
    "MergingMethod",
    "MergeResult",
    "create_model_merger",
]

__version__ = "7.0.0"