"""
Test-Time Compute & Inference Scaling - Phase 9

This package provides test-time compute scaling techniques:

- best_of_n: Best-of-N sampling with multiple verifiers (PRM, ORM, LLM-Judge)
- verifier_guided: Verifier-guided search with step-level verification and backtracking
- recursive_refine: Recursive self-improvement (critique → revise → verify)
- adaptive_compute: Dynamic compute allocation based on query complexity
- weighted_voting: Majority voting with calibration (temperature, Platt, isotonic)

Example usage:
    from test_time_compute import create_best_of_n, create_adaptive_compute, create_weighted_voting

    # Best-of-N
    bon = create_best_of_n(generator, llm_client, ground_truth="42")
    best, all_candidates = bon.run("What is the answer?")

    # Adaptive Compute
    allocator = create_adaptive_compute()
    analysis, budget = allocator.allocate("Design a distributed system...")
    print(f"Budget: {budget.thinking_tokens} tokens")

    # Weighted Voting
    voter = create_weighted_voting()
    result = voter.vote(votes)
"""

from .best_of_n import (
    BestOfN,
    BestOfNConfig,
    Candidate,
    VerifierType,
    DiversityMethod,
    Verifier,
    PRMVerifier,
    ORMVerifier,
    LLMJudgeVerifier,
    DiversityCalculator,
    TemperatureScheduler,
    create_best_of_n,
)

from .verifier_guided import (
    VerifierGuidedSearch,
    VerifierGuidedConfig,
    VerifierGuidedResult,
    StepVerifier,
    PRMStepVerifier,
    ORMStepVerifier,
    LLMJudgeStepVerifier,
    StepVerificationResult,
    VerifiedStep,
    create_verifier_guided_from_tot,
    SearchStrategy,
)

from .recursive_refine import (
    RecursiveRefine,
    RefinementConfig,
    RefinementResult,
    Critique,
    Revision,
    VerificationResult,
    CritiqueGenerator,
    LLMCritiqueGenerator,
    Reviser,
    LLMReviser,
    Verifier,
    LLMVerifier,
    SimilarityCalculator,
    ConvergenceReason,
    create_recursive_refine_from_self_correction,
)

from .adaptive_compute import (
    AdaptiveComputeAllocator,
    ComplexityEstimator,
    HeuristicComplexityEstimator,
    LLMComplexityEstimator,
    ComplexityAnalysis,
    ComplexitySignal,
    ComputeBudget,
    TaskType,
    ComplexityLevel,
    create_adaptive_compute,
    estimate_complexity,
)

from .weighted_voting import (
    WeightedVoting,
    VotingMethod,
    CalibrationMethod,
    AgentVote,
    VotingResult,
    CalibrationConfig,
    AgentReliability,
    Calibrator,
    TemperatureScalingCalibrator,
    PlattScalingCalibrator,
    IsotonicRegressionCalibrator,
    BetaCalibrationCalibrator,
    create_calibrator,
    create_weighted_voting,
    quick_vote,
)

__all__ = [
    # best_of_n
    "BestOfN",
    "BestOfNConfig",
    "Candidate",
    "VerifierType",
    "DiversityMethod",
    "Verifier",
    "PRMVerifier",
    "ORMVerifier",
    "LLMJudgeVerifier",
    "DiversityCalculator",
    "TemperatureScheduler",
    "create_best_of_n",
    # verifier_guided
    "VerifierGuidedSearch",
    "VerifierGuidedConfig",
    "VerifierGuidedResult",
    "StepVerifier",
    "PRMStepVerifier",
    "ORMStepVerifier",
    "LLMJudgeStepVerifier",
    "StepVerificationResult",
    "VerifiedStep",
    "create_verifier_guided_from_tot",
    "SearchStrategy",
    # recursive_refine
    "RecursiveRefine",
    "RefinementConfig",
    "RefinementResult",
    "Critique",
    "Revision",
    "VerificationResult",
    "CritiqueGenerator",
    "LLMCritiqueGenerator",
    "Reviser",
    "LLMReviser",
    "Verifier as RefineVerifier",
    "LLMVerifier",
    "SimilarityCalculator",
    "ConvergenceReason",
    "create_recursive_refine_from_self_correction",
    # adaptive_compute
    "AdaptiveComputeAllocator",
    "ComplexityEstimator",
    "HeuristicComplexityEstimator",
    "LLMComplexityEstimator",
    "ComplexityAnalysis",
    "ComplexitySignal",
    "ComputeBudget",
    "TaskType",
    "ComplexityLevel",
    "create_adaptive_compute",
    "estimate_complexity",
    # weighted_voting
    "WeightedVoting",
    "VotingMethod",
    "CalibrationMethod",
    "AgentVote",
    "VotingResult",
    "CalibrationConfig as VotingCalibrationConfig",
    "AgentReliability",
    "Calibrator",
    "TemperatureScalingCalibrator",
    "PlattScalingCalibrator",
    "IsotonicRegressionCalibrator",
    "BetaCalibrationCalibrator",
    "create_calibrator",
    "create_weighted_voting",
    "quick_vote",
]

__version__ = "1.0.0"