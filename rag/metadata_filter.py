"""
P4-T10: Metadata Filtering with Time-Decay Weighting

Provides flexible metadata filtering for retrieval:
- Exact match, range, and set operations
- Time-decay weighting (exponential, linear, reciprocal)
- Composable filter expressions
- Integration with vector search scores
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


class FilterOperator(Enum):
    """Filter operators."""

    EQ = "eq"  # Equal
    NE = "ne"  # Not equal
    GT = "gt"  # Greater than
    GTE = "gte"  # Greater than or equal
    LT = "lt"  # Less than
    LTE = "lte"  # Less than or equal
    IN = "in"  # In set
    NIN = "nin"  # Not in set
    CONTAINS = "contains"  # String contains
    REGEX = "regex"  # Regex match
    EXISTS = "exists"  # Field exists
    MISSING = "missing"  # Field missing


class DecayFunction(Enum):
    """Time decay functions."""

    EXPONENTIAL = "exponential"  # e^(-lambda * t)
    LINEAR = "linear"  # max(0, 1 - lambda * t)
    RECIPROCAL = "reciprocal"  # 1 / (1 + lambda * t)
    GAUSSIAN = "gaussian"  # e^(-(t^2) / (2*sigma^2))
    NONE = "none"  # No decay


@dataclass
class MetadataFilterConfig:
    """Configuration for MetadataFilter."""

    # Time decay
    decay_function: DecayFunction = DecayFunction.EXPONENTIAL
    decay_rate: float = 0.01  # Lambda for exponential/linear, 1/sigma for gaussian
    decay_field: str = "timestamp"  # Field to use for time decay
    decay_time_unit: str = "days"  # seconds, minutes, hours, days
    max_age: float | None = None  # Maximum age to consider (in time_unit)
    half_life: float | None = None  # Half-life for exponential (overrides decay_rate)

    # Score combination
    combine_method: str = "multiply"  # multiply, add, max, weighted
    metadata_weight: float = 0.3  # Weight for metadata score vs vector score
    vector_weight: float = 0.7

    # Filter defaults
    default_filters: dict[str, Any] = field(default_factory=dict)


@dataclass
class FilterCondition:
    """Single filter condition."""

    field: str
    operator: FilterOperator
    value: Any
    weight: float = 1.0  # Weight for soft filtering


@dataclass
class FilterExpression:
    """Composable filter expression."""

    conditions: list[FilterCondition] = field(default_factory=list)
    logic: str = "AND"  # AND, OR

    def add(self, field: str, operator: FilterOperator, value: Any, weight: float = 1.0) -> FilterExpression:
        """Add a condition (chainable)."""
        self.conditions.append(FilterCondition(field, operator, value, weight))
        return self

    def and_(self, field: str, operator: FilterOperator, value: Any, weight: float = 1.0) -> FilterExpression:
        """Add AND condition."""
        return self.add(field, operator, value, weight)

    def or_(self, field: str, operator: FilterOperator, value: Any, weight: float = 1.0) -> FilterExpression:
        """Add OR condition (changes logic to OR)."""
        self.logic = "OR"
        return self.add(field, operator, value, weight)


class MetadataFilter:
    """
    Metadata filtering with time-decay weighting.

    Usage:
        config = MetadataFilterConfig(decay_function=DecayFunction.EXPONENTIAL, decay_rate=0.01)
        filter = MetadataFilter(config)

        # Build filter
        expr = FilterExpression().and_("source", FilterOperator.EQ, "github").and_("language", FilterOperator.IN, ["python", "js"])

        # Apply to search results
        filtered_results = filter.apply(results, expr)
    """

    def __init__(self, config: MetadataFilterConfig | None = None):
        self.config = config or MetadataFilterConfig()
        self._decay_cache: dict[float, float] = {}

    def _get_time_value(self, metadata: dict[str, Any]) -> float | None:
        """Extract time value from metadata."""
        field = self.config.decay_field
        if field not in metadata:
            return None

        value = metadata[field]

        # Handle different time formats
        if isinstance(value, (int, float)):
            # Assume Unix timestamp
            return float(value)
        elif isinstance(value, str):
            try:
                # Try parsing ISO format
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return dt.timestamp()
            except ValueError:
                try:
                    return float(value)
                except ValueError:
                    return None
        elif isinstance(value, datetime):
            return value.timestamp()

        return None

    def _compute_age(self, timestamp: float) -> float:
        """Compute age in configured time unit."""
        now = time.time()
        age_seconds = now - timestamp

        unit_multipliers = {
            "seconds": 1,
            "minutes": 60,
            "hours": 3600,
            "days": 86400,
            "weeks": 604800,
            "months": 2592000,
            "years": 31536000,
        }

        multiplier = unit_multipliers.get(self.config.decay_time_unit, 86400)
        return age_seconds / multiplier

    def _compute_decay(self, age: float) -> float:
        """Compute decay weight for given age."""
        # Check cache
        if age in self._decay_cache:
            return self._decay_cache[age]

        # Check max age
        if self.config.max_age is not None and age > self.config.max_age:
            return 0.0

        # Compute decay rate from half-life if provided
        if self.config.half_life is not None:
            decay_rate = math.log(2) / self.config.half_life
        else:
            decay_rate = self.config.decay_rate

        func = self.config.decay_function

        if func == DecayFunction.EXPONENTIAL:
            weight = math.exp(-decay_rate * age)
        elif func == DecayFunction.LINEAR:
            weight = max(0.0, 1.0 - decay_rate * age)
        elif func == DecayFunction.RECIPROCAL:
            weight = 1.0 / (1.0 + decay_rate * age)
        elif func == DecayFunction.GAUSSIAN:
            weight = math.exp(-(age**2) / (2 * decay_rate**2))
        else:  # NONE
            weight = 1.0

        # Cache and return
        self._decay_cache[age] = weight
        return weight

    def _evaluate_condition(self, metadata: dict[str, Any], condition: FilterCondition) -> tuple[bool, float]:
        """Evaluate a single filter condition. Returns (matches, weight)."""
        field = condition.field
        operator = condition.operator
        value = condition.value

        # Handle missing field
        if field not in metadata:
            if operator == FilterOperator.EXISTS:
                return (False, 0.0)
            elif operator == FilterOperator.MISSING:
                return (True, condition.weight)
            return (False, 0.0)

        meta_value = metadata[field]

        # Evaluate based on operator
        matches = False

        if operator == FilterOperator.EQ:
            matches = meta_value == value
        elif operator == FilterOperator.NE:
            matches = meta_value != value
        elif operator == FilterOperator.GT:
            matches = meta_value > value
        elif operator == FilterOperator.GTE:
            matches = meta_value >= value
        elif operator == FilterOperator.LT:
            matches = meta_value < value
        elif operator == FilterOperator.LTE:
            matches = meta_value <= value
        elif operator == FilterOperator.IN:
            matches = meta_value in value if isinstance(value, (list, set, tuple)) else False
        elif operator == FilterOperator.NIN:
            matches = meta_value not in value if isinstance(value, (list, set, tuple)) else True
        elif operator == FilterOperator.CONTAINS:
            matches = str(value).lower() in str(meta_value).lower()
        elif operator == FilterOperator.REGEX:
            import re
            matches = bool(re.search(value, str(meta_value)))
        elif operator == FilterOperator.EXISTS:
            matches = True
        elif operator == FilterOperator.MISSING:
            matches = False

        return (matches, condition.weight if matches else 0.0)

    def evaluate_expression(self, metadata: dict[str, Any], expr: FilterExpression) -> tuple[bool, float]:
        """Evaluate filter expression. Returns (matches, combined_weight)."""
        if not expr.conditions:
            return (True, 1.0)

        results = []
        for condition in expr.conditions:
            matches, weight = self._evaluate_condition(metadata, condition)
            results.append((matches, weight))

        if expr.logic == "AND":
            all_match = all(r[0] for r in results)
            # For AND, weight is product of weights (or min)
            combined_weight = min(r[1] for r in results) if all_match else 0.0
            return (all_match, combined_weight)
        else:  # OR
            any_match = any(r[0] for r in results)
            # For OR, weight is max of weights
            combined_weight = max(r[1] for r in results) if any_match else 0.0
            return (any_match, combined_weight)

    def apply(
        self,
        results: list[dict[str, Any]],
        expression: FilterExpression | None = None,
        vector_scores: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Apply metadata filter to results.

        Args:
            results: List of result dicts with 'metadata' field
            expression: FilterExpression to apply
            vector_scores: Optional vector similarity scores to combine with

        Returns:
            Filtered and re-scored results
        """
        if not results:
            return []

        # Apply default filters
        default_expr = FilterExpression()
        for field, value in self.config.default_filters.items():
            default_expr.and_(field, FilterOperator.EQ, value)

        # Combine with provided expression
        if expression:
            if default_expr.conditions:
                # Create combined expression
                combined = FilterExpression()
                combined.conditions = default_expr.conditions + expression.conditions
                combined.logic = "AND"
                expression = combined

        filtered = []

        for i, result in enumerate(results):
            metadata = result.get("metadata", {})

            # Evaluate filter expression
            if expression:
                matches, filter_weight = self.evaluate_expression(metadata, expression)
                if not matches:
                    continue
            else:
                filter_weight = 1.0

            # Compute time decay
            time_value = self._get_time_value(metadata)
            if time_value is not None:
                age = self._compute_age(time_value)
                decay_weight = self._compute_decay(age)
            else:
                decay_weight = 1.0

            # Combine weights
            metadata_score = filter_weight * decay_weight

            # Combine with vector score if provided
            if vector_scores and i < len(vector_scores):
                vector_score = vector_scores[i]
                method = self.config.combine_method

                if method == "multiply":
                    combined_score = vector_score * metadata_score
                elif method == "add":
                    combined_score = (
                        self.config.vector_weight * vector_score + self.config.metadata_weight * metadata_score
                    )
                elif method == "max":
                    combined_score = max(vector_score, metadata_score)
                elif method == "weighted":
                    combined_score = (
                        self.config.vector_weight * vector_score + self.config.metadata_weight * metadata_score
                    )
                else:
                    combined_score = vector_score * metadata_score
            else:
                combined_score = metadata_score

            # Create new result with updated score
            new_result = result.copy()
            new_result["metadata_score"] = metadata_score
            new_result["filter_weight"] = filter_weight
            new_result["decay_weight"] = decay_weight
            new_result["combined_score"] = combined_score

            filtered.append(new_result)

        # Sort by combined score
        filtered.sort(key=lambda x: x.get("combined_score", 0), reverse=True)

        return filtered

    def filter_by_time_range(
        self,
        results: list[dict[str, Any]],
        start_time: float | None = None,
        end_time: float | None = None,
        time_field: str = "timestamp",
    ) -> list[dict[str, Any]]:
        """Filter results by time range."""
        expr = FilterExpression()

        if start_time is not None:
            expr.and_(time_field, FilterOperator.GTE, start_time)
        if end_time is not None:
            expr.and_(time_field, FilterOperator.LTE, end_time)

        return self.apply(results, expr)

    def filter_by_tags(
        self,
        results: list[dict[str, Any]],
        tags: list[str],
        tag_field: str = "tags",
        match_all: bool = False,
    ) -> list[dict[str, Any]]:
        """Filter results by tags."""
        expr = FilterExpression()

        if match_all:
            for tag in tags:
                expr.and_(tag_field, FilterOperator.CONTAINS, tag)
        else:
            # At least one tag matches
            expr.logic = "OR"
            for tag in tags:
                expr.or_(tag_field, FilterOperator.CONTAINS, tag)

        return self.apply(results, expr)

    def filter_by_source(
        self,
        results: list[dict[str, Any]],
        sources: list[str],
        source_field: str = "source",
    ) -> list[dict[str, Any]]:
        """Filter results by source."""
        expr = FilterExpression().and_(source_field, FilterOperator.IN, sources)
        return self.apply(results, expr)

    def filter_by_author(
        self,
        results: list[dict[str, Any]],
        authors: list[str],
        author_field: str = "author",
    ) -> list[dict[str, Any]]:
        """Filter results by author."""
        expr = FilterExpression().and_(author_field, FilterOperator.IN, authors)
        return self.apply(results, expr)

    def get_decay_stats(self) -> dict[str, Any]:
        """Get decay function statistics."""
        return {
            "function": self.config.decay_function.value,
            "rate": self.config.decay_rate,
            "half_life": self.config.half_life,
            "time_unit": self.config.decay_time_unit,
            "max_age": self.config.max_age,
            "cache_size": len(self._decay_cache),
        }