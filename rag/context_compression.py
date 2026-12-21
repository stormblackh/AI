"""
P4-T11: Context Compression

Implements context compression for efficient LLM inference:
1. LLMLingua: Token-level compression using small LM
2. Selective Context: Token budget allocation per section
3. Extractive compression: Keep only relevant sentences
4. Abstractive compression: Summarize context sections

Supports integration with LLMLingua-2 and custom compression strategies.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class CompressionMethod(Enum):
    """Context compression methods."""

    LLMLINGUA = "llmlingua"  # LLMLingua-2 token-level compression
    SELECTIVE = "selective"  # Budget allocation per section
    EXTRACTIVE = "extractive"  # Keep relevant sentences
    ABSTRACTIVE = "abstractive"  # Summarize sections
    NONE = "none"  # No compression


class BudgetAllocation(Enum):
    """How to allocate token budget across sections."""

    UNIFORM = "uniform"  # Equal budget per section
    RELEVANCE = "relevance"  # Proportional to relevance score
    RECENCY = "recency"  # More budget to recent sections
    IMPORTANCE = "importance"  # Based on section importance metadata
    CUSTOM = "custom"  # Custom allocation function


@dataclass
class CompressionConfig:
    """Configuration for ContextCompression."""

    # Method
    method: CompressionMethod = CompressionMethod.SELECTIVE

    # LLMLingua settings
    llmlingua_model: str = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
    llmlingua_device: str = "cpu"
    llmlingua_rate: float = 0.5  # Compression ratio (0-1)
    llmlingua_target_token: int | None = None  # Target tokens (alternative to rate)

    # Selective context settings
    budget_allocation: BudgetAllocation = BudgetAllocation.RELEVANCE
    total_budget: int = 4000  # Total token budget
    min_section_budget: int = 100  # Minimum tokens per section
    section_separator: str = "\n\n---\n\n"

    # Extractive settings
    extractive_method: str = "bm25"  # bm25, embedding, tfidf
    extractive_top_k: int = 5  # Sentences per section

    # Abstractive settings
    summarizer_model: str | None = None  # LLM for summarization
    summarizer_prompt: str | None = None
    summary_max_tokens: int = 200

    # General
    tokenizer: Callable[[str], list[int]] | None = None  # Custom tokenizer
    preserve_metadata: bool = True  # Keep metadata in compressed context

    # Cache
    enable_cache: bool = True
    cache_dir: str | None = None


@dataclass
class ContextSection:
    """A section of context with metadata."""

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    relevance_score: float = 1.0
    importance: float = 1.0
    timestamp: float | None = None

    # Computed
    token_count: int = 0
    allocated_budget: int = 0
    compressed_content: str = ""


@dataclass
class CompressionResult:
    """Result of context compression."""

    original_sections: list[ContextSection]
    compressed_sections: list[ContextSection]
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    method: CompressionMethod
    metadata: dict[str, Any] = field(default_factory=dict)


class ContextCompression:
    """
    Context compression for efficient LLM inference.

    Usage:
        config = CompressionConfig(method=CompressionMethod.SELECTIVE, total_budget=4000)
        compressor = ContextCompression(config)
        result = compressor.compress(sections, query="user query")
    """

    def __init__(self, config: CompressionConfig | None = None):
        self.config = config or CompressionConfig()
        self._llmlingua: Any = None
        self._summarizer: Any = None
        self._tokenizer = config.tokenizer or self._default_tokenizer
        self._cache: dict[str, str] = {}

    def _default_tokenizer(self, text: str) -> list[int]:
        """Default tokenizer (character-based approximation)."""
        # Rough approximation: 1 token ≈ 4 characters for English
        return list(range(len(text) // 4 + 1))

    def _get_llmlingua(self) -> Any:
        """Get or create LLMLingua compressor."""
        if self._llmlingua is not None:
            return self._llmlingua

        try:
            from llmlingua import PromptCompressor

            logger.info(f"Loading LLMLingua model: {self.config.llmlingua_model}")
            self._llmlingua = PromptCompressor(
                model_name=self.config.llmlingua_model,
                device_map=self.config.llmlingua_device,
            )
        except ImportError:
            logger.warning("llmlingua not installed. Install with: pip install llmlingua")
            raise
        except Exception as e:
            logger.warning(f"Failed to load LLMLingua: {e}")
            raise

        return self._llmlingua

    def _get_summarizer(self) -> Any:
        """Get or create summarizer."""
        if self._summarizer is not None:
            return self._summarizer

        if self.config.summarizer_model:
            # Would initialize LLM here
            logger.warning("Summarizer model configured but not implemented")
        return None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self._tokenizer(text))

    def compress(
        self,
        sections: list[ContextSection],
        query: str | None = None,
        budget: int | None = None,
    ) -> CompressionResult:
        """
        Compress context sections.

        Args:
            sections: List of ContextSection objects
            query: Optional query for relevance-based compression
            budget: Optional token budget override

        Returns:
            CompressionResult with compressed sections
        """
        if not sections:
            return CompressionResult(
                original_sections=[],
                compressed_sections=[],
                original_tokens=0,
                compressed_tokens=0,
                compression_ratio=1.0,
                method=self.config.method,
            )

        # Compute token counts
        for section in sections:
            section.token_count = self.count_tokens(section.content)

        original_tokens = sum(s.token_count for s in sections)
        target_budget = budget or self.config.total_budget

        # If already under budget, return as-is
        if original_tokens <= target_budget:
            for section in sections:
                section.compressed_content = section.content
                section.allocated_budget = section.token_count
            return CompressionResult(
                original_sections=sections,
                compressed_sections=sections,
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                compression_ratio=1.0,
                method=self.config.method,
            )

        # Apply compression method
        if self.config.method == CompressionMethod.LLMLINGUA:
            compressed = self._compress_llmlingua(sections, query, target_budget)
        elif self.config.method == CompressionMethod.SELECTIVE:
            compressed = self._compress_selective(sections, query, target_budget)
        elif self.config.method == CompressionMethod.EXTRACTIVE:
            compressed = self._compress_extractive(sections, query, target_budget)
        elif self.config.method == CompressionMethod.ABSTRACTIVE:
            compressed = self._compress_abstractive(sections, query, target_budget)
        else:
            compressed = sections

        compressed_tokens = sum(s.allocated_budget for s in compressed)
        ratio = compressed_tokens / original_tokens if original_tokens > 0 else 1.0

        return CompressionResult(
            original_sections=sections,
            compressed_sections=compressed,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            compression_ratio=ratio,
            method=self.config.method,
        )

    def _compress_llmlingua(
        self, sections: list[ContextSection], query: str | None, budget: int
    ) -> list[ContextSection]:
        """Compress using LLMLingua."""
        llmlingua = self._get_llmlingua()

        # Combine all sections
        full_context = self.config.section_separator.join(s.content for s in sections)

        # Build prompt for LLMLingua
        if query:
            prompt = f"Question: {query}\n\nContext: {full_context}"
        else:
            prompt = full_context

        # Compress
        rate = self.config.llmlingua_rate
        if self.config.llmlingua_target_token:
            rate = self.config.llmlingua_target_token / self.count_tokens(prompt)

        compressed = llmlingua.compress_prompt(
            prompt,
            rate=rate,
            force_tokens=["Question:", "Context:", "Answer:"],
            drop_consecutive=True,
        )

        # Split back into sections (approximate)
        compressed_text = compressed["compressed_prompt"]
        # Simple split by separator
        parts = compressed_text.split(self.config.section_separator)

        result = []
        for i, section in enumerate(sections):
            if i < len(parts):
                section.compressed_content = parts[i].strip()
            else:
                section.compressed_content = ""
            section.allocated_budget = self.count_tokens(section.compressed_content)
            result.append(section)

        return result

    def _compress_selective(
        self, sections: list[ContextSection], query: str | None, budget: int
    ) -> list[ContextSection]:
        """Compress using selective budget allocation."""
        # Compute allocation weights
        weights = []
        for section in sections:
            if self.config.budget_allocation == BudgetAllocation.UNIFORM:
                weight = 1.0
            elif self.config.budget_allocation == BudgetAllocation.RELEVANCE:
                weight = max(0.1, section.relevance_score)
            elif self.config.budget_allocation == BudgetAllocation.RECENCY:
                if section.timestamp:
                    # More recent = higher weight
                    age = time.time() - section.timestamp
                    weight = 1.0 / (1.0 + age / 86400)  # Decay over days
                else:
                    weight = 1.0
            elif self.config.budget_allocation == BudgetAllocation.IMPORTANCE:
                weight = max(0.1, section.importance)
            else:  # CUSTOM
                weight = 1.0
            weights.append(weight)

        # Normalize weights
        total_weight = sum(weights)
        if total_weight == 0:
            weights = [1.0] * len(sections)
            total_weight = len(sections)

        # Allocate budget
        min_budget = self.config.min_section_budget
        remaining_budget = budget - min_budget * len(sections)

        if remaining_budget < 0:
            # Not enough budget for minimums, distribute evenly
            per_section = budget // len(sections)
            for section in sections:
                section.allocated_budget = per_section
        else:
            # Allocate proportionally
            for i, section in enumerate(sections):
                allocated = min_budget + int(remaining_budget * weights[i] / total_weight)
                section.allocated_budget = min(allocated, section.token_count)

        # Truncate each section to allocated budget
        for section in sections:
            section.compressed_content = self._truncate_to_budget(
                section.content, section.allocated_budget
            )
            section.allocated_budget = self.count_tokens(section.compressed_content)

        return sections

    def _compress_extractive(
        self, sections: list[ContextSection], query: str | None, budget: int
    ) -> list[ContextSection]:
        """Compress by extracting relevant sentences."""
        if not query:
            # Without query, use first N sentences
            return self._compress_selective(sections, query, budget)

        # Score sentences by relevance to query
        for section in sections:
            sentences = self._split_sentences(section.content)
            if not sentences:
                section.compressed_content = ""
                section.allocated_budget = 0
                continue

            # Score sentences (simple BM25-like or embedding-based)
            scored_sentences = self._score_sentences(sentences, query, section)
            scored_sentences.sort(key=lambda x: x[1], reverse=True)

            # Select top sentences within budget
            selected = []
            tokens = 0
            for sent, score in scored_sentences[: self.config.extractive_top_k]:
                sent_tokens = self.count_tokens(sent)
                if tokens + sent_tokens <= section.allocated_budget or not selected:
                    selected.append(sent)
                    tokens += sent_tokens
                else:
                    break

            section.compressed_content = " ".join(selected)
            section.allocated_budget = tokens

        return sections

    def _compress_abstractive(
        self, sections: list[ContextSection], query: str | None, budget: int
    ) -> list[ContextSection]:
        """Compress by summarizing each section."""
        summarizer = self._get_summarizer()
        if not summarizer:
            logger.warning("No summarizer available, falling back to selective")
            return self._compress_selective(sections, query, budget)

        per_section_budget = budget // len(sections) if sections else budget

        for section in sections:
            if section.token_count <= per_section_budget:
                section.compressed_content = section.content
                section.allocated_budget = section.token_count
                continue

            # Build summarization prompt
            prompt = self.config.summarizer_prompt or (
                f"Summarize the following text in {per_section_budget} tokens or less, "
                f"focusing on information relevant to: {query or 'general understanding'}\n\n"
                f"{section.content}"
            )

            summary = summarizer.generate(prompt)
            section.compressed_content = summary
            section.allocated_budget = self.count_tokens(summary)

        return sections

    def _truncate_to_budget(self, text: str, budget: int) -> str:
        """Truncate text to token budget."""
        tokens = self._tokenizer(text)
        if len(tokens) <= budget:
            return text

        # Find character position corresponding to budget
        # Approximate: 1 token ≈ 4 chars
        char_budget = budget * 4
        truncated = text[:char_budget]

        # Try to cut at sentence boundary
        last_period = truncated.rfind(".")
        last_newline = truncated.rfind("\n")
        cut_pos = max(last_period, last_newline)

        if cut_pos > char_budget * 0.5:  # Only use if not too much loss
            truncated = truncated[: cut_pos + 1]

        return truncated + " [...]"

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _score_sentences(
        self, sentences: list[str], query: str, section: ContextSection
    ) -> list[tuple[str, float]]:
        """Score sentences by relevance to query."""
        # Simple TF-IDF-like scoring
        query_terms = set(query.lower().split())

        scored = []
        for sent in sentences:
            sent_terms = set(sent.lower().split())
            overlap = len(query_terms & sent_terms)
            score = overlap / max(1, len(query_terms))
            scored.append((sent, score))

        return scored

    def build_compressed_prompt(
        self,
        sections: list[ContextSection],
        query: str,
        template: str | None = None,
    ) -> str:
        """Build final prompt with compressed context."""
        default_template = """Context:
{context}

Question: {query}

Answer:"""

        template = template or default_template
        context = self.config.section_separator.join(s.compressed_content or s.content for s in sections)

        return template.format(context=context, query=query)

    def clear_cache(self) -> None:
        """Clear compression cache."""
        self._cache.clear()