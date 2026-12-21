"""
Inference Engine Package - Phase 6
Dynamic sampling, constrained decoding, penalty tuning, and inference optimization.
"""

from .dynamic_sampling import (
    DynamicSamplingConfig,
    DynamicSampler,
    SamplingSchedule,
    EntropyController,
    create_dynamic_sampler,
)
from .constrained_decoding import (
    ConstrainedDecodingConfig,
    GrammarConstraint,
    RegexConstraint,
    CFGConstraint,
    ConstrainedDecoder,
    create_constrained_decoder,
)
from .penalty_tuning import (
    PenaltyConfig,
    PenaltyTuner,
    PenaltyType,
    TuningStrategy,
    ModelFamily,
    PenaltyState,
    PenaltyCalculator,
    HeuristicTuner,
    AdaptiveTuner,
    BayesianTuner,
    create_penalty_tuner,
    MODEL_PRESETS,
    TASK_PRESETS,
)

__all__ = [
    # Dynamic Sampling
    "DynamicSamplingConfig",
    "DynamicSampler",
    "SamplingSchedule",
    "EntropyController",
    "create_dynamic_sampler",
    # Constrained Decoding
    "ConstrainedDecodingConfig",
    "GrammarConstraint",
    "RegexConstraint",
    "CFGConstraint",
    "ConstrainedDecoder",
    "create_constrained_decoder",
    # Penalty Tuning
    "PenaltyConfig",
    "PenaltyTuner",
    "RepetitionPenalty",
    "FrequencyPenalty",
    "PresencePenalty",
    "create_penalty_tuner",
]

__version__ = "6.0.0"