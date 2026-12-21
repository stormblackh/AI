"""
P5-T2: Cascade Router - Cost/Quality Tradeoff with Automatic Escalation

Implements a cascade routing pattern that:
- Tries cheap/fast models first
- Evaluates confidence/quality of result
- Escalates to more capable models if needed
- Tracks cost/quality tradeoffs
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from .model_router import ModelRouter, ModelCapability, RouteDecision, TaskComplexity, ModelSize

logger = logging.getLogger(__name__)


class EscalationReason(Enum):
    """Reasons for escalation"""
    LOW_CONFIDENCE = "low_confidence"
    QUALITY_THRESHOLD = "quality_threshold"
    TASK_FAILURE = "task_failure"
    TOOL_REQUIRED = "tool_required"
    CONTEXT_TOO_LONG = "context_too_long"
    DOMAIN_MISMATCH = "domain_mismatch"
    EXPLICIT_REQUEST = "explicit_request"


class CascadeStrategy(Enum):
    """Cascade escalation strategies"""
    CONSERVATIVE = "conservative"   # Escalate only on failure
    BALANCED = "balanced"           # Escalate on low confidence
    AGGRESSIVE = "aggressive"       # Escalate proactively for quality
    COST_OPTIMIZED = "cost_optimized"  # Minimize cost, accept lower quality


@dataclass
class CascadeStep:
    """Single step in the cascade"""
    model: ModelCapability
    prompt: str
    response: Optional[str] = None
    confidence: float = 0.0
    quality_score: float = 0.0
    cost: float = 0.0
    latency_ms: float = 0.0
    success: bool = False
    error: Optional[str] = None
    escalation_reason: Optional[EscalationReason] = None
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CascadeResult:
    """Final result of cascade execution"""
    final_response: str
    final_model: ModelCapability
    steps: List[CascadeStep]
    total_cost: float
    total_latency_ms: float
    escalated: bool
    escalation_count: int
    final_confidence: float
    final_quality: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class QualityEvaluator:
    """Evaluates response quality for escalation decisions"""

    def __init__(self, router: ModelRouter):
        self.router = router

    async def evaluate(
        self,
        prompt: str,
        response: str,
        model: ModelCapability,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float]:
        """
        Evaluate response quality and confidence.
        Returns: (confidence, quality_score) both 0-1
        """
        # Simple heuristic evaluation
        # In production, this could use a separate judge model

        confidence = 0.5  # Base
        quality = 0.5

        # Length check
        response_len = len(response.split())
        prompt_len = len(prompt.split())

        if response_len < 10:
            confidence *= 0.5
            quality *= 0.5
        elif response_len < prompt_len * 0.1:
            confidence *= 0.7
            quality *= 0.7

        # Check for error indicators
        error_indicators = [
            "i don't know", "i cannot", "unable to", "error",
            "sorry", "i'm not sure", "as an ai", "i apologize"
        ]
        response_lower = response.lower()
        error_count = sum(1 for ind in error_indicators if ind in response_lower)
        if error_count > 0:
            confidence *= 0.6 ** error_count
            quality *= 0.7 ** error_count

        # Check for code/completeness if coding task
        if "coding" in model.strengths or context.get("code_generation"):
            code_indicators = ["def ", "function", "class ", "import ", "return ", "```"]
            code_count = sum(1 for ind in code_indicators if ind in response)
            if code_count > 0:
                confidence = min(1.0, confidence + 0.1 * code_count)
                quality = min(1.0, quality + 0.1 * code_count)

        # Check for reasoning depth
        reasoning_indicators = ["because", "therefore", "however", "furthermore",
                                "consequently", "analysis", "reasoning", "step"]
        reasoning_count = sum(1 for ind in reasoning_indicators if ind in response_lower)
        if reasoning_count > 2:
            confidence = min(1.0, confidence + 0.05 * reasoning_count)
            quality = min(1.0, quality + 0.05 * reasoning_count)

        # Model reliability factor
        confidence *= model.reliability_score
        quality *= model.reliability_score

        return confidence, quality


class CascadeRouter:
    """
    Cascade router that tries models in sequence, escalating based on
    quality/confidence thresholds until satisfactory result or max steps.
    """

    def __init__(
        self,
        base_router: Optional[ModelRouter] = None,
        strategy: CascadeStrategy = CascadeStrategy.BALANCED,
        max_steps: int = 4,
        confidence_threshold: float = 0.7,
        quality_threshold: float = 0.65,
        cost_budget: Optional[float] = None,
        latency_budget_ms: Optional[float] = None,
        evaluator: Optional[QualityEvaluator] = None,
    ):
        self.base_router = base_router or ModelRouter()
        self.strategy = strategy
        self.max_steps = max_steps
        self.confidence_threshold = confidence_threshold
        self.quality_threshold = quality_threshold
        self.cost_budget = cost_budget
        self.latency_budget_ms = latency_budget_ms
        self.evaluator = evaluator or QualityEvaluator(self.base_router)

        # Strategy-specific thresholds
        self._adjust_thresholds_for_strategy()

    def _adjust_thresholds_for_strategy(self):
        """Adjust thresholds based on strategy"""
        if self.strategy == CascadeStrategy.CONSERVATIVE:
            self.confidence_threshold = 0.5
            self.quality_threshold = 0.5
        elif self.strategy == CascadeStrategy.AGGRESSIVE:
            self.confidence_threshold = 0.8
            self.quality_threshold = 0.75
        elif self.strategy == CascadeStrategy.COST_OPTIMIZED:
            self.confidence_threshold = 0.6
            self.quality_threshold = 0.55

    def _get_cascade_models(
        self,
        initial_decision: RouteDecision,
        required_strengths: Optional[Set[str]] = None,
    ) -> List[ModelCapability]:
        """Get ordered list of models for cascade"""
        models = [initial_decision.model]
        models.extend(initial_decision.fallback_models)

        # Add larger models if not present
        current_size_idx = list(ModelSize).index(initial_decision.model.size)
        for size in list(ModelSize)[current_size_idx + 1:]:
            candidates = self.base_router.registry.list_models(size=size)
            if required_strengths:
                candidates = [m for m in candidates if required_strengths.issubset(m.strengths)]
            models.extend(candidates)

        # Deduplicate preserving order
        seen = set()
        unique = []
        for m in models:
            if m.name not in seen:
                seen.add(m.name)
                unique.append(m)

        return unique[:self.max_steps]

    async def execute(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        required_strengths: Optional[Set[str]] = None,
        executor: Optional[Callable[[ModelCapability, str], Any]] = None,
        on_step: Optional[Callable[[CascadeStep], Any]] = None,
    ) -> CascadeResult:
        """
        Execute cascade routing.

        Args:
            prompt: Task prompt
            context: Additional context
            required_strengths: Required capabilities
            executor: Async function(model, prompt) -> response
            on_step: Callback for each step completion

        Returns:
            CascadeResult with final response and metadata
        """
        # Initial routing decision
        initial_decision = self.base_router.route(
            prompt, context, required_strengths
        )

        # Get cascade sequence
        cascade_models = self._get_cascade_models(initial_decision, required_strengths)

        steps = []
        total_cost = 0.0
        total_latency = 0.0
        final_response = ""
        final_model = cascade_models[0]
        escalated = False
        escalation_count = 0

        # Default executor (mock for testing)
        if executor is None:
            async def default_executor(model: ModelCapability, p: str) -> str:
                # Simulate model response
                await asyncio.sleep(model.avg_latency_ms / 1000 * 0.1)  # Scaled down for testing
                return f"[Response from {model.name}] {p[:100]}..."
            executor = default_executor

        for i, model in enumerate(cascade_models):
            step_start = time.time()

            # Check budgets
            if self.cost_budget and total_cost >= self.cost_budget:
                break
            if self.latency_budget_ms and total_latency >= self.latency_budget_ms:
                break

            # Execute step
            try:
                response = await executor(model, prompt)
                latency = (time.time() - step_start) * 1000
                cost = model.cost_per_1k_tokens * (len(prompt.split()) * 1.5 / 1000)

                # Evaluate quality
                confidence, quality = await self.evaluator.evaluate(
                    prompt, response, model, context
                )

                step = CascadeStep(
                    model=model,
                    prompt=prompt,
                    response=response,
                    confidence=confidence,
                    quality_score=quality,
                    cost=cost,
                    latency_ms=latency,
                    success=True,
                )

            except Exception as e:
                latency = (time.time() - step_start) * 1000
                step = CascadeStep(
                    model=model,
                    prompt=prompt,
                    response="",
                    confidence=0.0,
                    quality_score=0.0,
                    cost=0.0,
                    latency_ms=latency,
                    success=False,
                    error=str(e),
                    escalation_reason=EscalationReason.TASK_FAILURE,
                )

            steps.append(step)
            total_cost += step.cost
            total_latency += step.latency_ms

            if on_step:
                await on_step(step) if asyncio.iscoroutinefunction(on_step) else on_step(step)

            # Check if we should continue or escalate
            if step.success:
                final_response = step.response
                final_model = model

                # Check thresholds
                should_escalate = self._should_escalate(step, i, len(cascade_models))

                if not should_escalate:
                    # Good enough, stop here
                    break
                else:
                    escalated = True
                    escalation_count += 1
                    step.escalation_reason = self._get_escalation_reason(step)
                    logger.info(f"Escalating from {model.name}: {step.escalation_reason.value}")
            else:
                # Failure, escalate
                escalated = True
                escalation_count += 1
                logger.warning(f"Step failed on {model.name}: {step.error}")

        final_confidence = steps[-1].confidence if steps else 0.0
        final_quality = steps[-1].quality_score if steps else 0.0

        return CascadeResult(
            final_response=final_response,
            final_model=final_model,
            steps=steps,
            total_cost=total_cost,
            total_latency_ms=total_latency,
            escalated=escalated,
            escalation_count=escalation_count,
            final_confidence=final_confidence,
            final_quality=final_quality,
            metadata={
                "strategy": self.strategy.value,
                "initial_model": cascade_models[0].name,
                "models_tried": [s.model.name for s in steps],
            }
        )

    def _should_escalate(self, step: CascadeStep, step_idx: int, total_steps: int) -> bool:
        """Determine if we should escalate to next model"""
        # Last step - no escalation possible
        if step_idx >= total_steps - 1:
            return False

        # Check confidence threshold
        if step.confidence < self.confidence_threshold:
            return True

        # Check quality threshold
        if step.quality_score < self.quality_threshold:
            return True

        # Strategy-specific logic
        if self.strategy == CascadeStrategy.AGGRESSIVE:
            # Escalate if not near-perfect
            if step.confidence < 0.9 or step.quality_score < 0.85:
                return True

        return False

    def _get_escalation_reason(self, step: CascadeStep) -> EscalationReason:
        """Determine escalation reason"""
        if not step.success:
            return EscalationReason.TASK_FAILURE
        if step.confidence < self.confidence_threshold:
            return EscalationReason.LOW_CONFIDENCE
        if step.quality_score < self.quality_threshold:
            return EscalationReason.QUALITY_THRESHOLD
        return EscalationReason.QUALITY_THRESHOLD

    def execute_sync(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        required_strengths: Optional[Set[str]] = None,
        executor: Optional[Callable[[ModelCapability, str], str]] = None,
        on_step: Optional[Callable[[CascadeStep], None]] = None,
    ) -> CascadeResult:
        """Synchronous version of execute"""
        return asyncio.run(self.execute(prompt, context, required_strengths, executor, on_step))


class AdaptiveCascadeRouter(CascadeRouter):
    """
    Adaptive cascade router that learns from past executions
    to optimize model selection and thresholds.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.execution_history: List[CascadeResult] = []
        self.model_performance: Dict[str, Dict[str, float]] = {}

    async def execute(self, *args, **kwargs) -> CascadeResult:
        result = await super().execute(*args, **kwargs)
        self._learn_from_result(result)
        return result

    def _learn_from_result(self, result: CascadeResult):
        """Update model performance stats"""
        self.execution_history.append(result)

        for step in result.steps:
            model_name = step.model.name
            if model_name not in self.model_performance:
                self.model_performance[model_name] = {
                    "total_calls": 0,
                    "successes": 0,
                    "avg_confidence": 0.0,
                    "avg_quality": 0.0,
                    "avg_latency": 0.0,
                    "avg_cost": 0.0,
                }

            perf = self.model_performance[model_name]
            perf["total_calls"] += 1
            if step.success:
                perf["successes"] += 1

            # Exponential moving average
            alpha = 0.1
            perf["avg_confidence"] = (1 - alpha) * perf["avg_confidence"] + alpha * step.confidence
            perf["avg_quality"] = (1 - alpha) * perf["avg_quality"] + alpha * step.quality_score
            perf["avg_latency"] = (1 - alpha) * perf["avg_latency"] + alpha * step.latency_ms
            perf["avg_cost"] = (1 - alpha) * perf["avg_cost"] + alpha * step.cost

    def get_model_ranking(self) -> List[Tuple[str, float]]:
        """Get models ranked by learned performance"""
        rankings = []
        for model_name, perf in self.model_performance.items():
            if perf["total_calls"] < 3:
                continue  # Not enough data
            score = (
                perf["avg_confidence"] * 0.3 +
                perf["avg_quality"] * 0.3 +
                (1.0 / (1.0 + perf["avg_latency"] / 1000)) * 0.2 +
                (1.0 / (1.0 + perf["avg_cost"] * 1000)) * 0.2
            )
            rankings.append((model_name, score))

        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings

    def optimize_cascade_order(self, initial_models: List[ModelCapability]) -> List[ModelCapability]:
        """Reorder cascade based on learned performance"""
        rankings = {name: score for name, score in self.get_model_ranking()}
        return sorted(initial_models, key=lambda m: rankings.get(m.name, 0), reverse=True)