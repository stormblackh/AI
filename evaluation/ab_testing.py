"""
P8-T8: A/B Testing Framework

Provides comprehensive A/B testing for AI systems:
- Traffic splitting with consistent hashing
- Statistical significance testing (chi-square, t-test, z-test)
- Shadow testing (canary deployments)
- Metrics: conversion, latency, cost, quality scores
- Auto-promotion of winners
- Sequential testing support
"""

import asyncio
import hashlib
import json
import logging
import math
import random
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from pathlib import Path
import threading

logger = logging.getLogger(__name__)


class ExperimentStatus(Enum):
    """Experiment status."""
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED = "stopped"


class VariantStatus(Enum):
    """Variant status in experiment."""
    ACTIVE = "active"
    PAUSED = "paused"
    WINNER = "winner"
    LOSER = "loser"


class MetricType(Enum):
    """Metric types for experiments."""
    CONVERSION = "conversion"      # Binary: success/failure
    CONTINUOUS = "continuous"      # Numeric: latency, cost, score
    COUNT = "count"                # Count: tokens, requests
    RATIO = "ratio"                # Ratio: success rate


@dataclass
class Variant:
    """Experiment variant (treatment)."""
    name: str
    config: Dict[str, Any] = field(default_factory=dict)
    traffic_weight: float = 1.0    # Relative weight for traffic split
    status: VariantStatus = VariantStatus.ACTIVE
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "config": self.config,
            "traffic_weight": self.traffic_weight,
            "status": self.status.value,
            "metadata": self.metadata,
        }


@dataclass
class ExperimentMetric:
    """Metric definition for experiment."""
    name: str
    metric_type: MetricType
    higher_is_better: bool = True
    minimum_detectable_effect: float = 0.01  # 1% relative change
    baseline_value: Optional[float] = None
    
    def __post_init__(self):
        # Handle string to enum conversion
        if isinstance(self.metric_type, str):
            self.metric_type = MetricType(self.metric_type)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "metric_type": self.metric_type.value,
            "higher_is_better": self.higher_is_better,
            "minimum_detectable_effect": self.minimum_detectable_effect,
            "baseline_value": self.baseline_value,
        }


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    name: str
    description: str = ""
    variants: List[Variant] = field(default_factory=list)
    metrics: List[ExperimentMetric] = field(default_factory=list)
    
    # Traffic allocation
    total_traffic_fraction: float = 1.0  # Fraction of total traffic in experiment
    sticky_sessions: bool = True         # Consistent assignment per user
    
    # Statistical settings
    confidence_level: float = 0.95
    power: float = 0.8
    max_duration_days: int = 30
    min_sample_size: int = 100
    
    # Auto-promotion
    auto_promote: bool = False
    promotion_threshold: float = 0.95    # Posterior probability for auto-promote
    
    # Shadow testing
    shadow_mode: bool = False
    shadow_variant: Optional[str] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "variants": [v.to_dict() for v in self.variants],
            "metrics": [m.to_dict() for m in self.metrics],
            "total_traffic_fraction": self.total_traffic_fraction,
            "sticky_sessions": self.sticky_sessions,
            "confidence_level": self.confidence_level,
            "power": self.power,
            "max_duration_days": self.max_duration_days,
            "min_sample_size": self.min_sample_size,
            "auto_promote": self.auto_promote,
            "promotion_threshold": self.promotion_threshold,
            "shadow_mode": self.shadow_mode,
            "shadow_variant": self.shadow_variant,
            "metadata": self.metadata,
        }


@dataclass
class ExperimentResult:
    """Results for a variant in experiment."""
    variant_name: str
    sample_size: int = 0
    conversions: int = 0
    conversion_rate: float = 0.0
    continuous_sum: float = 0.0
    continuous_values: List[float] = field(default_factory=list)
    continuous_mean: float = 0.0
    continuous_std: float = 0.0
    
    # Statistical results
    p_value: float = 1.0
    confidence_interval: Tuple[float, float] = (0.0, 0.0)
    relative_improvement: float = 0.0
    probability_best: float = 0.0
    is_significant: bool = False
    is_winner: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_name": self.variant_name,
            "sample_size": self.sample_size,
            "conversions": self.conversions,
            "conversion_rate": self.conversion_rate,
            "continuous_mean": self.continuous_mean,
            "continuous_std": self.continuous_std,
            "p_value": self.p_value,
            "confidence_interval": list(self.confidence_interval),
            "relative_improvement": self.relative_improvement,
            "probability_best": self.probability_best,
            "is_significant": self.is_significant,
            "is_winner": self.is_winner,
        }


@dataclass
class Experiment:
    """Running experiment with state."""
    config: ExperimentConfig
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    
    # Results
    results: Dict[str, ExperimentResult] = field(default_factory=dict)
    
    # Assignment tracking
    _assignments: Dict[str, str] = field(default_factory=dict)  # user_id -> variant
    _lock: threading.Lock = field(default_factory=threading.Lock)
    
    def get_variant_names(self) -> List[str]:
        return [v.name for v in self.config.variants if v.status == VariantStatus.ACTIVE]
    
    def get_variant(self, name: str) -> Optional[Variant]:
        for v in self.config.variants:
            if v.name == name:
                return v
        return None
    
    def get_traffic_weights(self) -> Dict[str, float]:
        """Get normalized traffic weights for active variants."""
        active = [v for v in self.config.variants if v.status == VariantStatus.ACTIVE]
        total = sum(v.traffic_weight for v in active)
        if total == 0:
            return {v.name: 1.0 / len(active) for v in active}
        return {v.name: v.traffic_weight / total for v in active}
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }


class StatisticalTest(ABC):
    """Abstract statistical test."""
    
    @abstractmethod
    def test(
        self,
        control: ExperimentResult,
        treatment: ExperimentResult,
        metric: ExperimentMetric,
    ) -> Tuple[float, Tuple[float, float]]:
        """Return (p_value, confidence_interval)."""
        pass


class ChiSquareTest(StatisticalTest):
    """Chi-square test for conversion rates."""
    
    def test(
        self,
        control: ExperimentResult,
        treatment: ExperimentResult,
        metric: ExperimentMetric,
    ) -> Tuple[float, Tuple[float, float]]:
        # 2x2 contingency table
        # Control: conversions, non-conversions
        # Treatment: conversions, non-conversions
        a = control.conversions
        b = control.sample_size - control.conversions
        c = treatment.conversions
        d = treatment.sample_size - treatment.conversions
        
        # Chi-square statistic
        n = a + b + c + d
        if n == 0:
            return 1.0, (0.0, 0.0)
        
        expected_a = (a + c) * (a + b) / n
        expected_b = (b + d) * (a + b) / n
        expected_c = (a + c) * (c + d) / n
        expected_d = (b + d) * (c + d) / n
        
        chi2 = 0
        for obs, exp in [(a, expected_a), (b, expected_b), (c, expected_c), (d, expected_d)]:
            if exp > 0:
                chi2 += (obs - exp) ** 2 / exp
        
        # P-value from chi-square distribution (1 degree of freedom)
        p_value = 1 - self._chi2_cdf(chi2, 1)
        
        # Confidence interval for difference in proportions
        p1 = a / (a + b) if (a + b) > 0 else 0
        p2 = c / (c + d) if (c + d) > 0 else 0
        se = math.sqrt(p1 * (1 - p1) / (a + b) + p2 * (1 - p2) / (c + d)) if (a + b) > 0 and (c + d) > 0 else 0
        diff = p2 - p1
        z = self._normal_ppf(0.975)  # 95% CI
        ci = (diff - z * se, diff + z * se)
        
        return p_value, ci
    
    def _chi2_cdf(self, x: float, df: int) -> float:
        """Chi-square CDF approximation."""
        # Using incomplete gamma function approximation
        import math
        if x <= 0:
            return 0.0
        # Simple approximation for df=1
        return math.erf(math.sqrt(x / 2))
    
    def _normal_ppf(self, p: float) -> float:
        """Normal percent point function (inverse CDF)."""
        # Approximation
        if p <= 0 or p >= 1:
            return 0
        # Rational approximation
        a1 = -39.6968302866538
        a2 = 220.946098424521
        a3 = -275.928510446969
        a4 = 138.357751867269
        a5 = -30.6647980661472
        a6 = 2.50662827745924
        
        b1 = -54.4760987982241
        b2 = 161.585836858041
        b3 = -155.698979859887
        b4 = 66.8013118877197
        b5 = -13.2806815528857
        
        c1 = -0.00778489400243029
        c2 = -0.322396458041136
        c3 = -2.40075827716184
        c4 = -2.54973253934373
        c5 = 4.37466414146497
        c6 = 2.93816398269878
        
        d1 = 0.00778469570904146
        d2 = 0.32246712907004
        d3 = 2.445134137143
        d4 = 3.75440866190742
        
        p_low = 0.02425
        p_high = 1 - p_low
        
        if p < p_low:
            q = math.sqrt(-2 * math.log(p))
            return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / \
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
        elif p <= p_high:
            q = p - 0.5
            r = q * q
            return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / \
                   (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1)
        else:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / \
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)


class TTest(StatisticalTest):
    """Student's t-test for continuous metrics."""
    
    def test(
        self,
        control: ExperimentResult,
        treatment: ExperimentResult,
        metric: ExperimentMetric,
    ) -> Tuple[float, Tuple[float, float]]:
        if control.sample_size < 2 or treatment.sample_size < 2:
            return 1.0, (0.0, 0.0)
        
        # Welch's t-test (unequal variances)
        mean1, mean2 = control.continuous_mean, treatment.continuous_mean
        var1, var2 = control.continuous_std ** 2, treatment.continuous_std ** 2
        n1, n2 = control.sample_size, treatment.sample_size
        
        # T-statistic
        se = math.sqrt(var1 / n1 + var2 / n2)
        if se == 0:
            return 1.0, (0.0, 0.0)
        
        t_stat = (mean2 - mean1) / se
        
        # Degrees of freedom (Welch-Satterthwaite)
        df = (var1 / n1 + var2 / n2) ** 2 / \
             ((var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1))
        
        # P-value (two-tailed)
        p_value = 2 * (1 - self._t_cdf(abs(t_stat), df))
        
        # Confidence interval
        t_crit = self._t_ppf(0.975, df)
        diff = mean2 - mean1
        ci = (diff - t_crit * se, diff + t_crit * se)
        
        return p_value, ci
    
    def _t_cdf(self, t: float, df: float) -> float:
        """Student's t CDF approximation."""
        # Use beta function relationship
        if df <= 0:
            return 0.5
        x = df / (t * t + df)
        # Incomplete beta function approximation
        # Simplified: use normal approximation for large df
        if df > 30:
            return self._normal_cdf(t)
        # For small df, use approximation
        return 0.5 + 0.5 * self._beta_inc(0.5, df / 2, 0, x)
    
    def _beta_inc(self, a: float, b: float, x1: float, x2: float) -> float:
        """Incomplete beta function (simplified)."""
        # Very rough approximation
        return min(1.0, max(0.0, x2 - x1))
    
    def _t_ppf(self, p: float, df: float) -> float:
        """t-distribution percent point function."""
        if df > 30:
            return self._normal_ppf(p)
        # Approximation for small df
        return self._normal_ppf(p) * (1 + 1 / (4 * df))
    
    def _normal_cdf(self, x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))
    
    def _normal_ppf(self, p: float) -> float:
        if p <= 0 or p >= 1:
            return 0
        # Rational approximation (same as chi-square)
        a1 = -39.6968302866538
        a2 = 220.946098424521
        a3 = -275.928510446969
        a4 = 138.357751867269
        a5 = -30.6647980661472
        a6 = 2.50662827745924
        b1 = -54.4760987982241
        b2 = 161.585836858041
        b3 = -155.698979859887
        b4 = 66.8013118877197
        b5 = -13.2806815528857
        c1 = -0.00778489400243029
        c2 = -0.322396458041136
        c3 = -2.40075827716184
        c4 = -2.54973253934373
        c5 = 4.37466414146497
        c6 = 2.93816398269878
        d1 = 0.00778469570904146
        d2 = 0.32246712907004
        d3 = 2.445134137143
        d4 = 3.75440866190742
        p_low = 0.02425
        p_high = 1 - p_low
        if p < p_low:
            q = math.sqrt(-2 * math.log(p))
            return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / \
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
        elif p <= p_high:
            q = p - 0.5
            r = q * q
            return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / \
                   (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1)
        else:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / \
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)


class ZTest(StatisticalTest):
    """Z-test for proportions (large samples)."""
    
    def test(
        self,
        control: ExperimentResult,
        treatment: ExperimentResult,
        metric: ExperimentMetric,
    ) -> Tuple[float, Tuple[float, float]]:
        if control.sample_size == 0 or treatment.sample_size == 0:
            return 1.0, (0.0, 0.0)
        
        p1 = control.conversions / control.sample_size
        p2 = treatment.conversions / treatment.sample_size
        
        # Pooled proportion
        p_pool = (control.conversions + treatment.conversions) / \
                 (control.sample_size + treatment.sample_size)
        
        se = math.sqrt(p_pool * (1 - p_pool) * (1/control.sample_size + 1/treatment.sample_size))
        if se == 0:
            return 1.0, (0.0, 0.0)
        
        z = (p2 - p1) / se
        p_value = 2 * (1 - self._normal_cdf(abs(z)))
        
        # CI for difference
        se_diff = math.sqrt(p1 * (1-p1)/control.sample_size + p2 * (1-p2)/treatment.sample_size)
        z_crit = self._normal_ppf(0.975)
        diff = p2 - p1
        ci = (diff - z_crit * se_diff, diff + z_crit * se_diff)
        
        return p_value, ci
    
    def _normal_cdf(self, x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))
    
    def _normal_ppf(self, p: float) -> float:
        if p <= 0 or p >= 1:
            return 0
        a1 = -39.6968302866538
        a2 = 220.946098424521
        a3 = -275.928510446969
        a4 = 138.357751867269
        a5 = -30.6647980661472
        a6 = 2.50662827745924
        b1 = -54.4760987982241
        b2 = 161.585836858041
        b3 = -155.698979859887
        b4 = 66.8013118877197
        b5 = -13.2806815528857
        c1 = -0.00778489400243029
        c2 = -0.322396458041136
        c3 = -2.40075827716184
        c4 = -2.54973253934373
        c5 = 4.37466414146497
        c6 = 2.93816398269878
        d1 = 0.00778469570904146
        d2 = 0.32246712907004
        d3 = 2.445134137143
        d4 = 3.75440866190742
        p_low = 0.02425
        p_high = 1 - p_low
        if p < p_low:
            q = math.sqrt(-2 * math.log(p))
            return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / \
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
        elif p <= p_high:
            q = p - 0.5
            r = q * q
            return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / \
                   (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1)
        else:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / \
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)


class SequentialTest:
    """Sequential probability ratio test (SPRT) for early stopping."""
    
    def __init__(self, alpha: float = 0.05, beta: float = 0.2, mde: float = 0.01):
        self.alpha = alpha  # Type I error
        self.beta = beta    # Type II error
        self.mde = mde      # Minimum detectable effect
        
        # Boundaries
        self.upper_bound = math.log((1 - beta) / alpha)
        self.lower_bound = math.log(beta / (1 - alpha))
    
    def update(self, control_conversions: int, control_total: int,
               treatment_conversions: int, treatment_total: int) -> Tuple[str, float]:
        """
        Update SPRT with new data.
        
        Returns: (decision, log_likelihood_ratio)
        Decision: "continue", "accept_treatment", "accept_control"
        """
        if control_total == 0 or treatment_total == 0:
            return "continue", 0.0
        
        p_control = control_conversions / control_total
        p_treatment = treatment_conversions / treatment_total
        
        # Log-likelihood ratio
        # H0: p_treatment = p_control
        # H1: p_treatment = p_control + mde
        p0 = p_control
        p1 = min(1.0, p_control + self.mde)
        
        if p0 == 0 or p0 == 1 or p1 == 0 or p1 == 1:
            return "continue", 0.0
        
        llr = (treatment_conversions * math.log(p1 / p0) +
               (treatment_total - treatment_conversions) * math.log((1 - p1) / (1 - p0)))
        
        if llr >= self.upper_bound:
            return "accept_treatment", llr
        elif llr <= self.lower_bound:
            return "accept_control", llr
        return "continue", llr


class ABTest:
    """
    A/B Testing engine.
    
    Features:
    - Multiple variants with weighted traffic splitting
    - Consistent user assignment (sticky sessions)
    - Multiple metric types (conversion, continuous, count)
    - Statistical testing (chi-square, t-test, z-test, sequential)
    - Shadow testing / canary deployments
    - Auto-promotion of winners
    - Real-time results
    """
    
    def __init__(
        self,
        experiment: Experiment,
        assignment_function: Optional[Callable[[str], str]] = None,
    ):
        self.experiment = experiment
        self.assignment_function = assignment_function or self._default_assignment
        
        # Initialize results
        for variant in experiment.config.variants:
            if variant.status == VariantStatus.ACTIVE:
                self.experiment.results[variant.name] = ExperimentResult(variant_name=variant.name)
        
        # Statistical tests
        self._tests = {
            MetricType.CONVERSION: ChiSquareTest(),
            MetricType.CONTINUOUS: TTest(),
            MetricType.COUNT: TTest(),
            MetricType.RATIO: ZTest(),
        }
        
        # Sequential test
        self._sequential = SequentialTest(
            alpha=1 - experiment.config.confidence_level,
            beta=1 - experiment.config.power,
            mde=experiment.config.metrics[0].minimum_detectable_effect if experiment.config.metrics else 0.01,
        )
        
        # Shadow testing results
        self._shadow_results: Dict[str, List[Dict]] = defaultdict(list)
    
    def _default_assignment(self, user_id: str) -> str:
        """Default consistent hashing assignment."""
        weights = self.experiment.get_traffic_weights()
        if not weights:
            return "control"
        
        # Hash user_id to [0, 1)
        hash_val = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        position = (hash_val % 10000) / 10000.0
        
        # Find variant
        cumulative = 0.0
        for variant_name, weight in weights.items():
            cumulative += weight
            if position <= cumulative:
                return variant_name
        
        return list(weights.keys())[-1]
    
    def assign(self, user_id: str, context: Optional[Dict] = None) -> str:
        """Assign user to variant."""
        with self.experiment._lock:
            # Check existing assignment
            if self.experiment.config.sticky_sessions and user_id in self.experiment._assignments:
                return self.experiment._assignments[user_id]
            
            # Check if in experiment traffic
            if random.random() > self.experiment.config.total_traffic_fraction:
                return "control"  # Not in experiment
            
            # Assign
            variant = self.assignment_function(user_id)
            self.experiment._assignments[user_id] = variant
            return variant
    
    def record_conversion(self, user_id: str, metric_name: str, value: float = 1.0):
        """Record a conversion event."""
        variant = self.experiment._assignments.get(user_id)
        if not variant or variant not in self.experiment.results:
            return
        
        result = self.experiment.results[variant]
        
        # Find metric
        metric = next((m for m in self.experiment.config.metrics if m.name == metric_name), None)
        if not metric:
            return
        
        with self.experiment._lock:
            if metric.metric_type == MetricType.CONVERSION:
                result.sample_size += 1
                result.conversions += int(value)
                result.conversion_rate = result.conversions / result.sample_size if result.sample_size > 0 else 0
            elif metric.metric_type == MetricType.CONTINUOUS:
                result.sample_size += 1
                result.continuous_values.append(value)
                result.continuous_sum += value
                result.continuous_mean = result.continuous_sum / result.sample_size
                # Update std incrementally (Welford's algorithm)
                if result.sample_size > 1:
                    delta = value - result.continuous_mean
                    result.continuous_std = math.sqrt(
                        ((result.sample_size - 2) * result.continuous_std ** 2 + delta * (value - result.continuous_mean)) / (result.sample_size - 1)
                    )
            elif metric.metric_type == MetricType.COUNT:
                result.sample_size += 1
                result.continuous_values.append(value)
                result.continuous_sum += value
                result.continuous_mean = result.continuous_sum / result.sample_size
            elif metric.metric_type == MetricType.RATIO:
                result.sample_size += 1
                result.conversions += int(value)
                result.conversion_rate = result.conversions / result.sample_size if result.sample_size > 0 else 0
    
    def record_shadow(self, user_id: str, variant: str, metrics: Dict[str, float]):
        """Record shadow test metrics (doesn't affect main experiment)."""
        self._shadow_results[variant].append({
            "user_id": user_id,
            "metrics": metrics,
            "timestamp": time.time(),
        })
    
    def analyze(self) -> Dict[str, Any]:
        """Run statistical analysis on current results."""
        if not self.experiment.config.metrics:
            return {"error": "No metrics defined"}
        
        metric = self.experiment.config.metrics[0]  # Primary metric
        test = self._tests.get(metric.metric_type, ChiSquareTest())
        
        # Find control variant (first active variant)
        active_variants = [v for v in self.experiment.config.variants if v.status == VariantStatus.ACTIVE]
        if len(active_variants) < 2:
            return {"error": "Need at least 2 active variants"}
        
        control_name = active_variants[0].name
        control_result = self.experiment.results.get(control_name)
        if not control_result:
            return {"error": "No control data"}
        
        analysis = {
            "metric": metric.name,
            "control": control_name,
            "variants": {},
            "winner": None,
            "significant_variants": [],
        }
        
        best_improvement = -float('inf')
        best_variant = None
        
        for variant in active_variants[1:]:
            treatment_result = self.experiment.results.get(variant.name)
            if not treatment_result or treatment_result.sample_size < self.experiment.config.min_sample_size:
                continue
            
            p_value, ci = test.test(control_result, treatment_result, metric)
            
            # Calculate relative improvement
            if metric.metric_type in (MetricType.CONVERSION, MetricType.RATIO):
                baseline = control_result.conversion_rate
                treatment_rate = treatment_result.conversion_rate
                relative_improvement = (treatment_rate - baseline) / baseline if baseline > 0 else 0
            else:
                baseline = control_result.continuous_mean
                treatment_mean = treatment_result.continuous_mean
                relative_improvement = (treatment_mean - baseline) / abs(baseline) if baseline != 0 else 0
            
            # Adjust for higher_is_better
            if not metric.higher_is_better:
                relative_improvement = -relative_improvement
            
            is_significant = p_value < (1 - self.experiment.config.confidence_level)
            
            treatment_result.p_value = p_value
            treatment_result.confidence_interval = ci
            treatment_result.relative_improvement = relative_improvement
            treatment_result.is_significant = is_significant
            
            analysis["variants"][variant.name] = treatment_result.to_dict()
            
            if is_significant and relative_improvement > best_improvement:
                best_improvement = relative_improvement
                best_variant = variant.name
        
        # Mark winner
        if best_variant:
            self.experiment.results[best_variant].is_winner = True
            analysis["winner"] = best_variant
            analysis["significant_variants"].append(best_variant)
        
        # Sequential test
        if metric.metric_type in (MetricType.CONVERSION, MetricType.RATIO):
            decision, llr = self._sequential.update(
                control_result.conversions, control_result.sample_size,
                self.experiment.results.get(best_variant, ExperimentResult("")).conversions if best_variant else 0,
                self.experiment.results.get(best_variant, ExperimentResult("")).sample_size if best_variant else 0,
            )
            analysis["sequential_decision"] = decision
            analysis["sequential_llr"] = llr
        
        return analysis
    
    def should_stop(self) -> Tuple[bool, str]:
        """Check if experiment should stop."""
        # Check duration
        if self.experiment.started_at:
            elapsed_days = (time.time() - self.experiment.started_at) / 86400
            if elapsed_days >= self.experiment.config.max_duration_days:
                return True, "max_duration_reached"
        
        # Check sequential test
        analysis = self.analyze()
        if analysis.get("sequential_decision") in ("accept_treatment", "accept_control"):
            return True, f"sequential_{analysis['sequential_decision']}"
        
        # Check sample size
        for result in self.experiment.results.values():
            if result.sample_size >= self.experiment.config.min_sample_size * 10:
                return True, "sufficient_sample"
        
        return False, "continue"
    
    def promote_winner(self) -> Optional[str]:
        """Promote winning variant as new default."""
        analysis = self.analyze()
        winner = analysis.get("winner")
        
        if winner and self.experiment.config.auto_promote:
            # Update variant statuses
            for variant in self.experiment.config.variants:
                if variant.name == winner:
                    variant.status = VariantStatus.WINNER
                elif variant.status == VariantStatus.ACTIVE:
                    variant.status = VariantStatus.LOSER
            
            self.experiment.status = ExperimentStatus.COMPLETED
            self.experiment.ended_at = time.time()
            
            logger.info(f"Auto-promoted winner: {winner}")
            return winner
        
        return winner
    
    def get_results_summary(self) -> Dict[str, Any]:
        """Get formatted results summary."""
        analysis = self.analyze()
        
        return {
            "experiment": self.experiment.config.name,
            "status": self.experiment.status.value,
            "duration_days": (time.time() - self.experiment.started_at) / 86400 if self.experiment.started_at else 0,
            "total_users": len(self.experiment._assignments),
            "primary_metric": analysis.get("metric"),
            "control": analysis.get("control"),
            "winner": analysis.get("winner"),
            "variants": analysis.get("variants", {}),
            "should_stop": self.should_stop()[0],
            "stop_reason": self.should_stop()[1],
        }


class ExperimentManager:
    """
    Manage multiple experiments.
    
    Features:
    - Experiment registry
    - Concurrent experiment handling
    - User assignment across experiments
    - Results aggregation
    - Persistence
    """
    
    def __init__(self):
        self.experiments: Dict[str, Experiment] = {}
        self.ab_tests: Dict[str, ABTest] = {}
        self._lock = threading.Lock()
    
    def create_experiment(self, config: ExperimentConfig) -> Experiment:
        """Create and register new experiment."""
        with self._lock:
            experiment = Experiment(config=config)
            self.experiments[config.name] = experiment
            self.ab_tests[config.name] = ABTest(experiment)
            return experiment
    
    def load_experiment(self, config_dict: Dict) -> Experiment:
        """Load experiment from dict."""
        config = ExperimentConfig(**config_dict)
        # Convert variants
        config.variants = [Variant(**v) for v in config_dict.get("variants", [])]
        config.metrics = [ExperimentMetric(**m) for m in config_dict.get("metrics", [])]
        return self.create_experiment(config)
    
    def start_experiment(self, name: str) -> bool:
        """Start an experiment."""
        with self._lock:
            if name in self.experiments:
                exp = self.experiments[name]
                if exp.status == ExperimentStatus.DRAFT:
                    exp.status = ExperimentStatus.RUNNING
                    exp.started_at = time.time()
                    logger.info(f"Started experiment: {name}")
                    return True
        return False
    
    def stop_experiment(self, name: str, reason: str = "manual") -> bool:
        """Stop an experiment."""
        with self._lock:
            if name in self.experiments:
                exp = self.experiments[name]
                if exp.status == ExperimentStatus.RUNNING:
                    exp.status = ExperimentStatus.STOPPED
                    exp.ended_at = time.time()
                    logger.info(f"Stopped experiment: {name} ({reason})")
                    return True
        return False
    
    def pause_experiment(self, name: str) -> bool:
        """Pause an experiment."""
        with self._lock:
            if name in self.experiments:
                exp = self.experiments[name]
                if exp.status == ExperimentStatus.RUNNING:
                    exp.status = ExperimentStatus.PAUSED
                    return True
        return False
    
    def resume_experiment(self, name: str) -> bool:
        """Resume a paused experiment."""
        with self._lock:
            if name in self.experiments:
                exp = self.experiments[name]
                if exp.status == ExperimentStatus.PAUSED:
                    exp.status = ExperimentStatus.RUNNING
                    return True
        return False
    
    def assign_user(self, user_id: str, experiment_names: Optional[List[str]] = None) -> Dict[str, str]:
        """Assign user to variants across experiments."""
        assignments = {}
        
        experiments = self.experiments.values()
        if experiment_names:
            experiments = [self.experiments[n] for n in experiment_names if n in self.experiments]
        
        for exp in experiments:
            if exp.status == ExperimentStatus.RUNNING:
                ab_test = self.ab_tests.get(exp.config.name)
                if ab_test:
                    variant = ab_test.assign(user_id)
                    assignments[exp.config.name] = variant
        
        return assignments
    
    def record_conversion(self, user_id: str, experiment_name: str, metric_name: str, value: float = 1.0):
        """Record conversion for user in experiment."""
        ab_test = self.ab_tests.get(experiment_name)
        if ab_test:
            ab_test.record_conversion(user_id, metric_name, value)
    
    def record_shadow(self, user_id: str, experiment_name: str, variant: str, metrics: Dict[str, float]):
        """Record shadow test metrics."""
        ab_test = self.ab_tests.get(experiment_name)
        if ab_test:
            ab_test.record_shadow(user_id, variant, metrics)
    
    def get_results(self, name: str) -> Optional[Dict[str, Any]]:
        """Get experiment results."""
        ab_test = self.ab_tests.get(name)
        if ab_test:
            return ab_test.get_results_summary()
        return None
    
    def get_all_results(self) -> Dict[str, Any]:
        """Get results for all experiments."""
        return {name: test.get_results_summary() for name, test in self.ab_tests.items()}
    
    def export_experiment(self, name: str, path: Union[str, Path]):
        """Export experiment to JSON."""
        exp = self.experiments.get(name)
        if exp:
            Path(path).write_text(json.dumps(exp.to_dict(), indent=2, default=str))
    
    def check_auto_promote(self) -> List[str]:
        """Check and promote winners for all experiments."""
        promoted = []
        for name, ab_test in self.ab_tests.items():
            winner = ab_test.promote_winner()
            if winner:
                promoted.append(f"{name}: {winner}")
        return promoted


def create_experiment(
    name: str,
    variants: List[Dict[str, Any]],
    metrics: List[Dict[str, Any]],
    **kwargs
) -> ExperimentConfig:
    """Factory to create experiment config."""
    variant_objs = [Variant(**v) for v in variants]
    metric_objs = [ExperimentMetric(**m) for m in metrics]
    
    return ExperimentConfig(
        name=name,
        variants=variant_objs,
        metrics=metric_objs,
        **kwargs
    )


if __name__ == "__main__":
    # Demo
    manager = ExperimentManager()
    
    # Create experiment
    config = create_experiment(
        name="model_comparison",
        description="Compare GPT-4 vs GPT-3.5 for customer support",
        variants=[
            {"name": "control", "config": {"model": "gpt-3.5-turbo"}, "traffic_weight": 1.0},
            {"name": "treatment", "config": {"model": "gpt-4"}, "traffic_weight": 1.0},
        ],
        metrics=[
            {"name": "resolution_rate", "metric_type": "conversion", "higher_is_better": True},
            {"name": "latency_ms", "metric_type": "continuous", "higher_is_better": False},
            {"name": "cost_usd", "metric_type": "continuous", "higher_is_better": False},
        ],
        confidence_level=0.95,
        min_sample_size=100,
        auto_promote=True,
    )
    
    manager.create_experiment(config)
    manager.start_experiment("model_comparison")
    
    # Simulate traffic
    ab_test = manager.ab_tests["model_comparison"]
    
    import random
    for i in range(500):
        user_id = f"user_{i}"
        variant = ab_test.assign(user_id)
        
        # Simulate metrics
        if variant == "control":
            resolved = random.random() < 0.72  # 72% resolution
            latency = random.gauss(1200, 200)
            cost = random.gauss(0.002, 0.0005)
        else:
            resolved = random.random() < 0.82  # 82% resolution
            latency = random.gauss(2500, 300)
            cost = random.gauss(0.008, 0.001)
        
        ab_test.record_conversion(user_id, "resolution_rate", 1.0 if resolved else 0.0)
        ab_test.record_conversion(user_id, "latency_ms", latency)
        ab_test.record_conversion(user_id, "cost_usd", cost)
    
    # Get results
    results = manager.get_results("model_comparison")
    print(json.dumps(results, indent=2))
    
    # Check promotion
    promoted = manager.check_auto_promote()
    print(f"\nPromoted: {promoted}")