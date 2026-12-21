"""
P14-T1: Token-Efficient Serialization

Provides serialization to token-efficient formats (TOML, YAML, Markdown tables)
vs JSON, with automatic format selection based on token count estimation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import tiktoken
import toml
import yaml


class Format(Enum):
    """Supported serialization formats."""
    JSON = "json"
    TOML = "toml"
    YAML = "yaml"
    MARKDOWN_TABLE = "markdown_table"


@dataclass
class SerializationResult:
    """Result of serialization with token metadata."""
    data: str
    format: Format
    token_count: int
    char_count: int

    def __str__(self) -> str:
        return self.data


class TokenEfficientSerializer:
    """
    Serializes data to token-efficient formats.

    Supports JSON, TOML, YAML, and Markdown tables.
    Automatically selects the most token-efficient format.
    """

    # Tokenizer for token counting (cl100k_base = GPT-4/3.5-turbo tokenizer)
    _ENCODER = tiktoken.get_encoding("cl100k_base")

    def __init__(self, encoder_name: str = "cl100k_base"):
        """
        Initialize serializer with specific tokenizer.

        Args:
            encoder_name: Tiktoken encoder name (default: cl100k_base)
        """
        self._encoder = tiktoken.get_encoding(encoder_name)

    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for a string.

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        return len(self._encoder.encode(text))

    def _serialize_json(self, data: Any) -> str:
        """Serialize to compact JSON."""
        return json.dumps(data, separators=(",", ":"), ensure_ascii=False)

    def _serialize_toml(self, data: Any) -> str:
        """Serialize to TOML."""
        return toml.dumps(data)

    def _serialize_yaml(self, data: Any) -> str:
        """Serialize to YAML (compact flow style)."""
        return yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False)

    def _serialize_markdown_table(self, data: Any) -> str:
        """
        Serialize to Markdown table.

        Works best with list of dicts (tabular data).
        For other types, falls back to YAML in code block.
        """
        if isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
            # Tabular data - create markdown table
            keys = list(data[0].keys())
            # Header
            header = "| " + " | ".join(keys) + " |"
            separator = "| " + " | ".join(["---"] * len(keys)) + " |"
            rows = []
            for item in data:
                row = "| " + " | ".join(str(item.get(k, "")) for k in keys) + " |"
                rows.append(row)
            return "\n".join([header, separator] + rows)
        else:
            # Non-tabular: wrap YAML in code block
            yaml_str = self._serialize_yaml(data)
            return f"```yaml\n{yaml_str}```"

    def _serialize(self, data: Any, fmt: Format) -> str:
        """Serialize data to specified format."""
        serializers = {
            Format.JSON: self._serialize_json,
            Format.TOML: self._serialize_toml,
            Format.YAML: self._serialize_yaml,
            Format.MARKDOWN_TABLE: self._serialize_markdown_table,
        }
        return serializers[fmt](data)

    def serialize(
        self,
        data: Any,
        format: Format | str | None = None,
        *,
        auto_select: bool = True,
    ) -> SerializationResult:
        """
        Serialize data to a format.

        Args:
            data: Data to serialize
            format: Target format (None for auto-select)
            auto_select: If True and format is None, auto-select most efficient

        Returns:
            SerializationResult with data, format, token count
        """
        if isinstance(format, str):
            format = Format(format.lower())

        if format is not None and not auto_select:
            serialized = self._serialize(data, format)
            return SerializationResult(
                data=serialized,
                format=format,
                token_count=self.estimate_tokens(serialized),
                char_count=len(serialized),
            )

        # Auto-select: try all formats, pick smallest token count
        best_result = None
        best_tokens = math.inf

        for fmt in Format:
            serialized = self._serialize(data, fmt)
            tokens = self.estimate_tokens(serialized)
            if tokens < best_tokens:
                best_tokens = tokens
                best_result = SerializationResult(
                    data=serialized,
                    format=fmt,
                    token_count=tokens,
                    char_count=len(serialized),
                )

        return best_result

    def compare_formats(self, data: Any) -> dict[Format, SerializationResult]:
        """
        Compare all formats for given data.

        Returns:
            Dict mapping format to SerializationResult
        """
        results = {}
        for fmt in Format:
            serialized = self._serialize(data, fmt)
            results[fmt] = SerializationResult(
                data=serialized,
                format=fmt,
                token_count=self.estimate_tokens(serialized),
                char_count=len(serialized),
            )
        return results


def serialize(
    data: Any,
    format: Format | str | None = None,
    *,
    auto_select: bool = True,
    encoder_name: str = "cl100k_base",
) -> SerializationResult:
    """
    Convenience function for one-shot serialization.

    Args:
        data: Data to serialize
        format: Target format
        auto_select: Auto-select most efficient format
        encoder_name: Tiktoken encoder to use

    Returns:
        SerializationResult
    """
    serializer = TokenEfficientSerializer(encoder_name)
    return serializer.serialize(data, format, auto_select=auto_select)


def estimate_tokens(text: str, encoder_name: str = "cl100k_base") -> int:
    """
    Convenience function for token estimation.

    Args:
        text: Input text
        encoder_name: Tiktoken encoder name

    Returns:
        Estimated token count
    """
    encoder = tiktoken.get_encoding(encoder_name)
    return len(encoder.encode(text))