"""
P5-T1: Model Router - Semantic + Complexity Routing

Routes tasks to appropriate models based on:
- Task complexity analysis
- Semantic understanding of task type
- Model capabilities, cost, and latency
- Confidence thresholds for fallback
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class TaskComplexity(Enum):
    """Task complexity levels"""
    TRIVIAL = 1      # Simple lookup, formatting
    SIMPLE = 2       # Basic reasoning, short generation
    MODERATE = 3     # Multi-step reasoning, code generation
    COMPLEX = 4      # Deep reasoning, architecture design
    EXPERT = 5       # Specialized domain, novel problems


class ModelSize(Enum):
    """Model size categories"""
    TINY = "tiny"           # < 1B params, fast, cheap
    SMALL = "small"         # 1-7B params
    MEDIUM = "medium"       # 7-30B params
    LARGE = "large"         # 30-100B params
    XLARGE = "xlarge"       # 100B+ params


@dataclass
class ModelCapability:
    """Model capability profile"""
    name: str
    size: ModelSize
    provider: str
    max_tokens: int
    context_window: int
    strengths: Set[str] = field(default_factory=set)  # e.g., {"coding", "reasoning", "creative"}
    cost_per_1k_tokens: float = 0.0
    avg_latency_ms: float = 0.0
    reliability_score: float = 1.0  # 0-1
    supports_streaming: bool = True
    supports_tools: bool = False
    supports_vision: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RouteDecision:
    """Routing decision result"""
    model: ModelCapability
    confidence: float  # 0-1
    complexity: TaskComplexity
    reasoning: str
    fallback_models: List[ModelCapability] = field(default_factory=list)
    estimated_cost: float = 0.0
    estimated_latency_ms: float = 0.0


class ComplexityAnalyzer:
    """Analyzes task complexity from prompt/content"""

    # Keywords that indicate complexity
    COMPLEXITY_INDICATORS = {
        TaskComplexity.TRIVIAL: [
            "format", "convert", "extract", "list", "summarize briefly",
            "translate", "rewrite", "correct", "simple"
        ],
        TaskComplexity.SIMPLE: [
            "explain", "describe", "compare", "generate", "write",
            "create", "implement basic", "refactor simple"
        ],
        TaskComplexity.MODERATE: [
            "design", "architect", "optimize", "debug", "analyze",
            "implement", "build", "develop", "multi-step", "pipeline"
        ],
        TaskComplexity.COMPLEX: [
            "research", "investigate", "novel", "innovative", "complex system",
            "distributed", "scalable", "production-grade", "enterprise"
        ],
        TaskComplexity.EXPERT: [
            "cutting-edge", "state-of-the-art", "theoretical", "proof",
            "formal verification", "novel algorithm", "breakthrough"
        ],
    }

    DOMAIN_KEYWORDS = {
        "coding": ["code", "function", "class", "api", "database", "sql", "python", "javascript", "typescript", "rust", "go"],
        "reasoning": ["logic", "proof", "deduce", "infer", "reason", "analyze", "syllogism"],
        "creative": ["story", "poem", "creative", "novel", "fiction", "narrative", "character"],
        "math": ["calculate", "equation", "formula", "theorem", "proof", "derivative", "integral"],
        "vision": ["image", "photo", "visual", "diagram", "chart", "screenshot", "ocr"],
        "research": ["research", "literature", "survey", "paper", "study", "analysis", "findings"],
    }

    def __init__(self):
        self._compile_patterns()

    def _compile_patterns(self):
        """Pre-compile regex patterns for efficiency"""
        import re
        self.patterns = {}
        for complexity, keywords in self.COMPLEXITY_INDICATORS.items():
            pattern = r"\b(" + "|".join(re.escape(k) for k in keywords) + r")\b"
            self.patterns[complexity] = re.compile(pattern, re.IGNORECASE)

        self.domain_patterns = {}
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            pattern = r"\b(" + "|".join(re.escape(k) for k in keywords) + r")\b"
            self.domain_patterns[domain] = re.compile(pattern, re.IGNORECASE)

    def analyze(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> tuple[TaskComplexity, Set[str]]:
        """
        Analyze prompt and return (complexity, detected_domains)
        """
        scores = {c: 0 for c in TaskComplexity}
        domains = set()

        # Check complexity indicators
        for complexity, pattern in self.patterns.items():
            matches = len(pattern.findall(prompt))
            scores[complexity] = matches * complexity.value

        # Check domain keywords
        for domain, pattern in self.domain_patterns.items():
            if pattern.search(prompt):
                domains.add(domain)

        # Context-based adjustments
        if context:
            if context.get("multi_step", False):
                scores[TaskComplexity.MODERATE] += 3
                scores[TaskComplexity.COMPLEX] += 2
            if context.get("requires_tools", False):
                scores[TaskComplexity.MODERATE] += 2
            if context.get("code_generation", False):
                domains.add("coding")
                scores[TaskComplexity.MODERATE] += 2

        # Length-based heuristic
        word_count = len(prompt.split())
        if word_count > 500:
            scores[TaskComplexity.COMPLEX] += 2
        elif word_count > 200:
            scores[TaskComplexity.MODERATE] += 1

        # Select highest scoring complexity
        best_complexity = max(scores, key=scores.get)
        if scores[best_complexity] == 0:
            best_complexity = TaskComplexity.SIMPLE

        return best_complexity, domains


class ModelRegistry:
    """Registry of available models with their capabilities"""

    def __init__(self):
        self.models: Dict[str, ModelCapability] = {}
        self._register_default_models()

    def _register_default_models(self):
        """Register default model configurations"""
        defaults = [
            ModelCapability(
                name="gpt-4o-mini",
                size=ModelSize.SMALL,
                provider="openai",
                max_tokens=16384,
                context_window=128000,
                strengths={"coding", "reasoning", "general"},
                cost_per_1k_tokens=0.00015,
                avg_latency_ms=800,
                reliability_score=0.95,
                supports_tools=True,
                supports_vision=True,
            ),
            ModelCapability(
                name="gpt-4o",
                size=ModelSize.LARGE,
                provider="openai",
                max_tokens=16384,
                context_window=128000,
                strengths={"coding", "reasoning", "creative", "analysis", "vision"},
                cost_per_1k_tokens=0.005,
                avg_latency_ms=1500,
                reliability_score=0.98,
                supports_tools=True,
                supports_vision=True,
            ),
            ModelCapability(
                name="claude-3-5-sonnet",
                size=ModelSize.LARGE,
                provider="anthropic",
                max_tokens=8192,
                context_window=200000,
                strengths={"coding", "reasoning", "analysis", "creative"},
                cost_per_1k_tokens=0.003,
                avg_latency_ms=1200,
                reliability_score=0.97,
                supports_tools=True,
                supports_vision=True,
            ),
            ModelCapability(
                name="claude-3-haiku",
                size=ModelSize.SMALL,
                provider="anthropic",
                max_tokens=4096,
                context_window=200000,
                strengths={"coding", "reasoning", "speed"},
                cost_per_1k_tokens=0.00025,
                avg_latency_ms=500,
                reliability_score=0.94,
                supports_tools=True,
                supports_vision=True,
            ),
            ModelCapability(
                name="llama-3.1-8b",
                size=ModelSize.SMALL,
                provider="local",
                max_tokens=4096,
                context_window=131072,
                strengths={"coding", "reasoning", "privacy"},
                cost_per_1k_tokens=0.0,
                avg_latency_ms=300,
                reliability_score=0.90,
                supports_tools=True,
            ),
            ModelCapability(
                name="llama-3.1-70b",
                size=ModelSize.MEDIUM,
                provider="local",
                max_tokens=4096,
                context_window=131072,
                strengths={"coding", "reasoning", "analysis", "privacy"},
                cost_per_1k_tokens=0.0,
                avg_latency_ms=800,
                reliability_score=0.92,
                supports_tools=True,
            ),
            ModelCapability(
                name="gemini-1.5-flash",
                size=ModelSize.SMALL,
                provider="google",
                max_tokens=8192,
                context_window=1000000,
                strengths={"reasoning", "long_context", "vision", "speed"},
                cost_per_1k_tokens=0.000075,
                avg_latency_ms=600,
                reliability_score=0.93,
                supports_tools=True,
                supports_vision=True,
            ),
            ModelCapability(
                name="gemini-1.5-pro",
                size=ModelSize.LARGE,
                provider="google",
                max_tokens=8192,
                context_window=2000000,
                strengths={"reasoning", "long_context", "vision", "analysis"},
                cost_per_1k_tokens=0.00125,
                avg_latency_ms=1000,
                reliability_score=0.96,
                supports_tools=True,
                supports_vision=True,
            ),
        ]
        for model in defaults:
            self.register(model)

    def register(self, model: ModelCapability):
        """Register a model"""
        self.models[model.name] = model
        logger.info(f"Registered model: {model.name} ({model.size.value})")

    def unregister(self, name: str):
        """Unregister a model"""
        if name in self.models:
            del self.models[name]
            logger.info(f"Unregistered model: {name}")

    def get(self, name: str) -> Optional[ModelCapability]:
        """Get model by name"""
        return self.models.get(name)

    def list_models(self, size: Optional[ModelSize] = None,
                    strengths: Optional[Set[str]] = None,
                    max_cost: Optional[float] = None) -> List[ModelCapability]:
        """Filter models by criteria"""
        results = list(self.models.values())

        if size:
            results = [m for m in results if m.size == size]
        if strengths:
            results = [m for m in results if strengths.issubset(m.strengths)]
        if max_cost is not None:
            results = [m for m in results if m.cost_per_1k_tokens <= max_cost]

        return results

    def get_by_size_order(self, ascending: bool = True) -> List[ModelCapability]:
        """Get models ordered by size"""
        size_order = {
            ModelSize.TINY: 0, ModelSize.SMALL: 1, ModelSize.MEDIUM: 2,
            ModelSize.LARGE: 3, ModelSize.XLARGE: 4
        }
        return sorted(self.models.values(),
                      key=lambda m: size_order[m.size],
                      reverse=not ascending)


class ModelRouter:
    """
    Main router class that selects optimal model based on task complexity,
    semantic requirements, cost constraints, and confidence thresholds.
    """

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        analyzer: Optional[ComplexityAnalyzer] = None,
        confidence_threshold: float = 0.7,
        cost_weight: float = 0.3,
        latency_weight: float = 0.2,
        quality_weight: float = 0.5,
    ):
        self.registry = registry or ModelRegistry()
        self.analyzer = analyzer or ComplexityAnalyzer()
        self.confidence_threshold = confidence_threshold
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.quality_weight = quality_weight

        # Complexity to model size mapping
        self.complexity_size_map = {
            TaskComplexity.TRIVIAL: [ModelSize.TINY, ModelSize.SMALL],
            TaskComplexity.SIMPLE: [ModelSize.SMALL, ModelSize.MEDIUM],
            TaskComplexity.MODERATE: [ModelSize.MEDIUM, ModelSize.LARGE],
            TaskComplexity.COMPLEX: [ModelSize.LARGE, ModelSize.XLARGE],
            TaskComplexity.EXPERT: [ModelSize.XLARGE, ModelSize.LARGE],
        }

    def route(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        required_strengths: Optional[Set[str]] = None,
        max_cost_per_1k: Optional[float] = None,
        max_latency_ms: Optional[float] = None,
        prefer_provider: Optional[str] = None,
    ) -> RouteDecision:
        """
        Route a task to the best model.

        Args:
            prompt: The task prompt
            context: Additional context (multi_step, requires_tools, etc.)
            required_strengths: Required model capabilities
            max_cost_per_1k: Maximum cost per 1k tokens
            max_latency_ms: Maximum acceptable latency
            prefer_provider: Preferred provider

        Returns:
            RouteDecision with selected model and metadata
        """
        # Analyze complexity and domains
        complexity, domains = self.analyzer.analyze(prompt, context)
        required_strengths = required_strengths or set()
        required_strengths.update(domains)

        # Get candidate models
        candidates = self._get_candidates(
            complexity, required_strengths, max_cost_per_1k,
            max_latency_ms, prefer_provider
        )

        if not candidates:
            # Fallback to any available model
            candidates = list(self.registry.models.values())
            if not candidates:
                raise ValueError("No models available in registry")

        # Score candidates
        scored = self._score_candidates(candidates, complexity, required_strengths)
        best_model, best_score = scored[0]

        # Calculate confidence
        confidence = self._calculate_confidence((best_model, best_score), scored, complexity)

        # Get fallbacks
        fallbacks = [s[0] for s in scored[1:4]]  # Top 3 alternatives

        # Estimate cost and latency
        estimated_tokens = len(prompt.split()) * 1.5  # rough estimate
        estimated_cost = best_model.cost_per_1k_tokens * (estimated_tokens / 1000)
        estimated_latency = best_model.avg_latency_ms

        reasoning = self._generate_reasoning((best_model, best_score), complexity, domains, confidence)

        return RouteDecision(
            model=best_model,
            confidence=confidence,
            complexity=complexity,
            reasoning=reasoning,
            fallback_models=fallbacks,
            estimated_cost=estimated_cost,
            estimated_latency_ms=estimated_latency,
        )

    def _get_candidates(
        self,
        complexity: TaskComplexity,
        required_strengths: Set[str],
        max_cost: Optional[float],
        max_latency: Optional[float],
        prefer_provider: Optional[str],
    ) -> List[ModelCapability]:
        """Filter models based on constraints"""
        # Start with complexity-appropriate sizes
        target_sizes = self.complexity_size_map.get(complexity, [ModelSize.MEDIUM])
        candidates = []
        for size in target_sizes:
            candidates.extend(self.registry.list_models(size=size))

        # If no candidates in target sizes, expand search
        if not candidates:
            candidates = list(self.registry.models.values())

        # Filter by strengths
        if required_strengths:
            candidates = [m for m in candidates if required_strengths.issubset(m.strengths)]

        # Filter by cost
        if max_cost is not None:
            candidates = [m for m in candidates if m.cost_per_1k_tokens <= max_cost]

        # Filter by latency
        if max_latency is not None:
            candidates = [m for m in candidates if m.avg_latency_ms <= max_latency]

        # Filter by provider
        if prefer_provider:
            candidates = [m for m in candidates if m.provider == prefer_provider]

        return candidates

    def _score_candidates(
        self,
        candidates: List[ModelCapability],
        complexity: TaskComplexity,
        required_strengths: Set[str],
    ) -> List[tuple[ModelCapability, float]]:
        """Score and rank candidates"""
        scored = []
        for model in candidates:
            score = 0.0

            # Size appropriateness
            size_scores = {
                ModelSize.TINY: {TaskComplexity.TRIVIAL: 1.0, TaskComplexity.SIMPLE: 0.7},
                ModelSize.SMALL: {TaskComplexity.TRIVIAL: 0.8, TaskComplexity.SIMPLE: 1.0, TaskComplexity.MODERATE: 0.7},
                ModelSize.MEDIUM: {TaskComplexity.SIMPLE: 0.8, TaskComplexity.MODERATE: 1.0, TaskComplexity.COMPLEX: 0.7},
                ModelSize.LARGE: {TaskComplexity.MODERATE: 0.8, TaskComplexity.COMPLEX: 1.0, TaskComplexity.EXPERT: 0.8},
                ModelSize.XLARGE: {TaskComplexity.COMPLEX: 0.8, TaskComplexity.EXPERT: 1.0},
            }
            score += size_scores.get(model.size, {}).get(complexity, 0.5) * self.quality_weight

            # Strength match
            strength_match = len(required_strengths & model.strengths) / max(len(required_strengths), 1)
            score += strength_match * self.quality_weight

            # Cost efficiency (lower is better)
            if model.cost_per_1k_tokens > 0:
                cost_score = 1.0 / (1.0 + model.cost_per_1k_tokens * 1000)
            else:
                cost_score = 1.0  # Free local models
            score += cost_score * self.cost_weight

            # Latency efficiency (lower is better)
            latency_score = 1.0 / (1.0 + model.avg_latency_ms / 1000)
            score += latency_score * self.latency_weight

            # Reliability
            score += model.reliability_score * 0.1

            scored.append((model, score))

        # Sort by score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _calculate_confidence(
        self,
        best: tuple[ModelCapability, float],
        all_scored: List[tuple[ModelCapability, float]],
        complexity: TaskComplexity,
    ) -> float:
        """Calculate routing confidence"""
        best_model, best_score = best

        # Base confidence from score
        confidence = min(best_score, 1.0)

        # Reduce if top candidates are close
        if len(all_scored) > 1:
            second_score = all_scored[1][1]
            gap = best_score - second_score
            if gap < 0.1:
                confidence *= 0.8
            elif gap < 0.2:
                confidence *= 0.9

        # Reduce for high complexity with small models
        if complexity in (TaskComplexity.COMPLEX, TaskComplexity.EXPERT):
            if best_model.size in (ModelSize.TINY, ModelSize.SMALL):
                confidence *= 0.7

        # Reduce for low reliability
        confidence *= best_model.reliability_score

        return max(0.1, min(1.0, confidence))

    def _generate_reasoning(
        self,
        best: tuple[ModelCapability, float],
        complexity: TaskComplexity,
        domains: Set[str],
        confidence: float,
    ) -> str:
        """Generate human-readable routing reasoning"""
        model, score = best
        parts = [
            f"Task complexity: {complexity.name}",
            f"Selected model: {model.name} ({model.size.value}, {model.provider})",
            f"Match score: {score:.2f}",
            f"Confidence: {confidence:.0%}",
        ]
        if domains:
            parts.append(f"Detected domains: {', '.join(sorted(domains))}")
        parts.append(f"Strengths: {', '.join(sorted(model.strengths))}")
        return " | ".join(parts)

    async def route_async(self, *args, **kwargs) -> RouteDecision:
        """Async version of route (for consistency with other routers)"""
        # Route is CPU-bound, run in executor
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.route(*args, **kwargs))

    def register_model(self, model: ModelCapability):
        """Register a new model"""
        self.registry.register(model)

    def update_model(self, name: str, **updates):
        """Update model properties"""
        model = self.registry.get(name)
        if model:
            for key, value in updates.items():
                if hasattr(model, key):
                    setattr(model, key, value)
            logger.info(f"Updated model: {name}")

    def get_routing_stats(self) -> Dict[str, Any]:
        """Get router statistics"""
        return {
            "total_models": len(self.registry.models),
            "models_by_size": {
                size.value: len(self.registry.list_models(size=size))
                for size in ModelSize
            },
            "models_by_provider": {},
            "confidence_threshold": self.confidence_threshold,
        }


# Convenience function for quick routing
_default_router: Optional[ModelRouter] = None


def get_default_router() -> ModelRouter:
    """Get or create default router instance"""
    global _default_router
    if _default_router is None:
        _default_router = ModelRouter()
    return _default_router


def route_task(prompt: str, **kwargs) -> RouteDecision:
    """Quick routing using default router"""
    return get_default_router().route(prompt, **kwargs)