"""
P12-T4: Schema minification - remove unused params, compress descriptions, token budget.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class MinificationStrategy(Enum):
    REQUIRED_ONLY = "required_only"
    FREQUENCY_BASED = "frequency_based"
    LLM_SUMMARIZE = "llm_summarize"
    TOKEN_BUDGET = "token_budget"


@dataclass
class MinificationConfig:
    """Configuration for schema minification."""
    strategy: MinificationStrategy = MinificationStrategy.REQUIRED_ONLY
    max_tokens: int = 2000
    keep_descriptions: bool = True
    max_description_length: int = 100
    keep_examples: bool = False
    remove_nullable: bool = True
    remove_defaults: bool = False
    required_only: bool = False
    frequency_threshold: float = 0.5
    custom_keep_params: set[str] = field(default_factory=set)


@dataclass
class MinificationResult:
    """Result of schema minification."""
    original_schema: dict
    minified_schema: dict
    original_tokens: int
    minified_tokens: int
    reduction_ratio: float
    removed_params: list[str]
    kept_params: list[str]


class TokenEstimator:
    """Estimate token count for JSON schema."""

    # Rough token estimates
    TOKEN_PER_CHAR = 0.25  # ~4 chars per token
    BASE_OVERHEAD = 50  # Base tokens for schema structure

    @classmethod
    def estimate(cls, schema: dict) -> int:
        """Estimate token count for a schema."""
        json_str = json.dumps(schema, separators=(",", ":"))
        return int(len(json_str) * cls.TOKEN_PER_CHAR) + cls.BASE_OVERHEAD

    @classmethod
    def estimate_string(cls, text: str) -> int:
        """Estimate tokens for a string."""
        return int(len(text) * cls.TOKEN_PER_CHAR)


class SchemaMinifier:
    """
    Minify JSON schemas for context window optimization.
    Supports multiple strategies: required-only, frequency-based, token budget.
    """

    def __init__(self, config: Optional[MinificationConfig] = None):
        self.config = config or MinificationConfig()
        self._param_frequency: dict[str, int] = {}
        self._total_calls: int = 0

    def record_usage(self, tool_name: str, params_used: list[str]) -> None:
        """Record parameter usage for frequency-based minification."""
        self._total_calls += 1
        for param in params_used:
            key = f"{tool_name}.{param}"
            self._param_frequency[key] = self._param_frequency.get(key, 0) + 1

    def get_frequency(self, tool_name: str, param: str) -> float:
        """Get usage frequency for a parameter (0.0 to 1.0)."""
        if self._total_calls == 0:
            return 0.0
        key = f"{tool_name}.{param}"
        return self._param_frequency.get(key, 0) / self._total_calls

    def minify_schema(self, schema: dict, tool_name: str = "") -> MinificationResult:
        """
        Minify a JSON schema according to configured strategy.

        Args:
            schema: JSON schema to minify
            tool_name: Name of the tool (for frequency tracking)

        Returns:
            MinificationResult with original and minified schemas
        """
        original_tokens = TokenEstimator.estimate(schema)

        # Apply strategy
        if self.config.strategy == MinificationStrategy.REQUIRED_ONLY:
            minified = self._minify_required_only(schema, tool_name)
        elif self.config.strategy == MinificationStrategy.FREQUENCY_BASED:
            minified = self._minify_frequency_based(schema, tool_name)
        elif self.config.strategy == MinificationStrategy.TOKEN_BUDGET:
            minified = self._minify_token_budget(schema, tool_name)
        elif self.config.strategy == MinificationStrategy.LLM_SUMMARIZE:
            minified = self._minify_llm_summarize(schema, tool_name)
        else:
            minified = schema

        minified_tokens = TokenEstimator.estimate(minified)

        # Track removed/kept params
        original_props = schema.get("properties", {})
        minified_props = minified.get("properties", {})
        removed = [k for k in original_props if k not in minified_props]
        kept = list(minified_props.keys())

        return MinificationResult(
            original_schema=schema,
            minified_schema=minified,
            original_tokens=original_tokens,
            minified_tokens=minified_tokens,
            reduction_ratio=1.0 - (minified_tokens / original_tokens) if original_tokens > 0 else 0.0,
            removed_params=removed,
            kept_params=kept,
        )

    def _minify_required_only(self, schema: dict, tool_name: str) -> dict:
        """Keep only required parameters."""
        result = self._deep_copy(schema)
        props = result.get("properties", {})
        required = set(result.get("required", []))

        # Always keep custom keep params
        required.update(self.config.custom_keep_params)

        # Filter properties
        result["properties"] = {k: v for k, v in props.items() if k in required}

        # Clean up descriptions if needed
        if not self.config.keep_descriptions:
            self._remove_descriptions(result)

        return result

    def _minify_frequency_based(self, schema: dict, tool_name: str) -> dict:
        """Keep parameters based on usage frequency."""
        result = self._deep_copy(schema)
        props = result.get("properties", {})
        required = set(result.get("required", []))
        required.update(self.config.custom_keep_params)

        filtered = {}
        for name, prop in props.items():
            if name in required:
                filtered[name] = prop
            else:
                freq = self.get_frequency(tool_name, name)
                if freq >= self.config.frequency_threshold:
                    filtered[name] = prop

        result["properties"] = filtered

        # Update required to only include kept required params
        result["required"] = [r for r in result.get("required", []) if r in filtered]

        if not self.config.keep_descriptions:
            self._remove_descriptions(result)

        return result

    def _minify_token_budget(self, schema: dict, tool_name: str) -> dict:
        """Minify to fit within token budget."""
        result = self._deep_copy(schema)

        # First, try required only
        current = self._minify_required_only(schema, tool_name)
        current_tokens = TokenEstimator.estimate(current)

        if current_tokens <= self.config.max_tokens:
            return current

        # If still too large, progressively remove optional params by frequency
        props = current.get("properties", {})
        required = set(current.get("required", []))
        optional = [(k, v) for k, v in props.items() if k not in required]

        # Sort optional by frequency (ascending - remove least used first)
        optional.sort(key=lambda x: self.get_frequency(tool_name, x[0]))

        for name, prop in optional:
            if current_tokens <= self.config.max_tokens:
                break
            del current["properties"][name]
            current_tokens = TokenEstimator.estimate(current)

        # If still too large, truncate descriptions
        if current_tokens > self.config.max_tokens and self.config.keep_descriptions:
            self._truncate_descriptions(current, self.config.max_description_length)
            current_tokens = TokenEstimator.estimate(current)

        # If still too large, remove descriptions entirely
        if current_tokens > self.config.max_tokens:
            self._remove_descriptions(current)

        return current

    def _minify_llm_summarize(self, schema: dict, tool_name: str) -> dict:
        """Use LLM to summarize schema (placeholder for LLM integration)."""
        # This would call an LLM to generate a concise summary
        # For now, fall back to token budget strategy
        return self._minify_token_budget(schema, tool_name)

    def _deep_copy(self, obj: Any) -> Any:
        """Deep copy a JSON-serializable object."""
        return json.loads(json.dumps(obj))

    def _remove_descriptions(self, schema: dict) -> None:
        """Remove all description fields from schema."""
        if isinstance(schema, dict):
            schema.pop("description", None)
            schema.pop("examples", None)
            for value in schema.values():
                self._remove_descriptions(value)
        elif isinstance(schema, list):
            for item in schema:
                self._remove_descriptions(item)

    def _truncate_descriptions(self, schema: dict, max_len: int) -> None:
        """Truncate description fields to max length."""
        if isinstance(schema, dict):
            if "description" in schema and isinstance(schema["description"], str):
                desc = schema["description"]
                if len(desc) > max_len:
                    schema["description"] = desc[:max_len] + "..."
            for value in schema.values():
                self._truncate_descriptions(value, max_len)
        elif isinstance(schema, list):
            for item in schema:
                self._truncate_descriptions(item, max_len)

    def minify_tool_set(self, schemas: dict[str, dict]) -> dict[str, MinificationResult]:
        """Minify multiple tool schemas."""
        results = {}
        for name, schema in schemas.items():
            results[name] = self.minify_schema(schema, name)
        return results

    def create_minified_registry(self, schemas: dict[str, dict]) -> dict[str, dict]:
        """Create a registry with minified schemas."""
        results = self.minify_tool_set(schemas)
        return {name: result.minified_schema for name, result in results.items()}


class ProgressiveMinifier:
    """
    Progressive minification - start with full schema, progressively reduce
    based on context window pressure.
    """

    def __init__(self, base_minifier: SchemaMinifier):
        self.base = base_minifier
        self.levels = [
            MinificationConfig(strategy=MinificationStrategy.REQUIRED_ONLY, keep_descriptions=True),
            MinificationConfig(strategy=MinificationStrategy.FREQUENCY_BASED, keep_descriptions=True, frequency_threshold=0.3),
            MinificationConfig(strategy=MinificationStrategy.TOKEN_BUDGET, max_tokens=1500, keep_descriptions=True),
            MinificationConfig(strategy=MinificationStrategy.TOKEN_BUDGET, max_tokens=1000, keep_descriptions=False),
            MinificationConfig(strategy=MinificationStrategy.TOKEN_BUDGET, max_tokens=500, keep_descriptions=False),
        ]

    def minify_progressive(
        self,
        schema: dict,
        tool_name: str,
        max_tokens: int,
    ) -> MinificationResult:
        """Find the first minification level that fits within token budget."""
        for config in self.levels:
            if config.max_tokens and config.max_tokens > max_tokens:
                continue

            minifier = SchemaMinifier(config)
            # Copy frequency data
            minifier._param_frequency = self.base._param_frequency.copy()
            minifier._total_calls = self.base._total_calls

            result = minifier.minify_schema(schema, tool_name)
            if result.minified_tokens <= max_tokens:
                return result

        # Return most aggressive minification
        minifier = SchemaMinifier(self.levels[-1])
        minifier._param_frequency = self.base._param_frequency.copy()
        minifier._total_calls = self.base._total_calls
        return minifier.minify_schema(schema, tool_name)


def create_openai_function_schema(
    name: str,
    description: str,
    params: dict,
    required: list[str] = None,
) -> dict:
    """Create an OpenAI function calling schema."""
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": params,
            "required": required or [],
        },
    }


def minify_for_openai(
    functions: list[dict],
    max_tokens: int = 3000,
) -> list[dict]:
    """Minify a list of OpenAI function schemas to fit token budget."""
    minifier = SchemaMinifier(MinificationConfig(
        strategy=MinificationStrategy.TOKEN_BUDGET,
        max_tokens=max_tokens // len(functions) if functions else max_tokens,
    ))

    results = []
    for func in functions:
        schema = func.get("parameters", {})
        result = minifier.minify_schema(schema, func.get("name", ""))
        results.append({
            **func,
            "parameters": result.minified_schema,
        })

    return results