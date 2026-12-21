"""
P14-T5: Curriculum Learning Scheduler

Difficulty scoring and easy→hard scheduling for training data.
Signals: length, perplexity, rarity, reasoning steps.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import tiktoken


class DifficultySignal(Enum):
    """Signals used for difficulty scoring."""
    LENGTH = "length"              # Token/character length
    PERPLEXITY = "perplexity"      # Model perplexity (requires model)
    RARITY = "rarity"              # Token/word rarity (inverse frequency)
    REASONING_STEPS = "reasoning_steps"  # Number of reasoning steps
    VOCAB_COMPLEXITY = "vocab_complexity"  # Vocabulary complexity
    STRUCTURAL_DEPTH = "structural_depth"  # AST/nesting depth


@dataclass
class DifficultyScore:
    """Difficulty score for a sample."""
    sample_id: str
    overall: float
    signals: dict[DifficultySignal, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CurriculumBatch:
    """A batch in the curriculum schedule."""
    epoch: int
    samples: list[str]  # sample_ids
    avg_difficulty: float
    difficulty_range: tuple[float, float]


class DifficultyScorer:
    """
    Computes difficulty scores for samples using multiple signals.
    """

    def __init__(
        self,
        encoder_name: str = "cl100k_base",
        reference_corpus: list[str] | None = None,
        perplexity_model: Callable[[str], float] | None = None,
    ):
        """
        Initialize scorer.

        Args:
            encoder_name: Tiktoken encoder for tokenization
            reference_corpus: Corpus for rarity computation (token frequencies)
            perplexity_model: Function that returns perplexity for text (optional)
        """
        self.encoder = tiktoken.get_encoding(encoder_name)
        self.perplexity_model = perplexity_model

        # Compute token frequencies from reference corpus
        self._token_freq: dict[int, float] = {}
        self._word_freq: dict[str, float] = {}
        if reference_corpus:
            self._build_frequencies(reference_corpus)

    def _build_frequencies(self, corpus: list[str]) -> None:
        """Build token and word frequency distributions."""
        token_counts: dict[int, int] = {}
        word_counts: dict[str, int] = {}
        total_tokens = 0
        total_words = 0

        for text in corpus:
            tokens = self.encoder.encode(text)
            total_tokens += len(tokens)
            for tok in tokens:
                token_counts[tok] = token_counts.get(tok, 0) + 1

            words = re.findall(r"\b\w+\b", text.lower())
            total_words += len(words)
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1

        # Normalize to probabilities
        self._token_freq = {k: v / total_tokens for k, v in token_counts.items()}
        self._word_freq = {k: v / total_words for k, v in word_counts.items()}

    def score_length(self, text: str) -> float:
        """Score based on token length (normalized 0-1)."""
        tokens = self.encoder.encode(text)
        # Log scale, normalize to ~0-1 range (assuming max ~8k tokens)
        return min(1.0, math.log(len(tokens) + 1) / math.log(8192))

    def score_perplexity(self, text: str) -> float:
        """Score based on model perplexity (requires model)."""
        if self.perplexity_model is None:
            return 0.5  # Neutral if no model
        try:
            ppl = self.perplexity_model(text)
            # Normalize: typical perplexity range 10-100 for LM
            return min(1.0, max(0.0, (math.log(ppl) - math.log(10)) / (math.log(100) - math.log(10))))
        except Exception:
            return 0.5

    def score_rarity(self, text: str) -> float:
        """Score based on token/word rarity (inverse frequency)."""
        if not self._token_freq and not self._word_freq:
            return 0.5

        tokens = self.encoder.encode(text)
        words = re.findall(r"\b\w+\b", text.lower())

        # Average inverse frequency (rarity)
        token_rarity = 0.0
        if tokens and self._token_freq:
            token_rarity = sum(
                -math.log(self._token_freq.get(t, 1e-10)) for t in tokens
            ) / len(tokens)
            # Normalize: max log prob ~ -log(1e-10) ≈ 23
            token_rarity = min(1.0, token_rarity / 23.0)

        word_rarity = 0.0
        if words and self._word_freq:
            word_rarity = sum(
                -math.log(self._word_freq.get(w, 1e-10)) for w in words
            ) / len(words)
            word_rarity = min(1.0, word_rarity / 23.0)

        return (token_rarity + word_rarity) / 2

    def score_reasoning_steps(self, text: str) -> float:
        """Score based on detected reasoning steps."""
        # Heuristics for reasoning steps
        step_indicators = [
            r"step \d+",
            r"first[,:]",
            r"second[,:]",
            r"third[,:]",
            r"then[,:]",
            r"next[,:]",
            r"finally[,:]",
            r"therefore[,:]",
            r"because[,:]",
            r"since[,:]",
            r"let'?s",
            r"we (need to|must|should|can)",
            r"\d+\.\s",  # Numbered lists
            r"[-*]\s",   # Bullet points
        ]

        count = 0
        text_lower = text.lower()
        for pattern in step_indicators:
            count += len(re.findall(pattern, text_lower))

        # Also count sentences with reasoning connectives
        reasoning_connectives = [
            "therefore", "thus", "hence", "consequently",
            "because", "since", "as a result", "so that",
            "in order to", "given that", "assuming",
        ]
        for conn in reasoning_connectives:
            count += text_lower.count(conn)

        # Normalize: 0-10+ steps -> 0-1
        return min(1.0, count / 10.0)

    def score_vocab_complexity(self, text: str) -> float:
        """Score based on vocabulary complexity (type-token ratio, word length)."""
        words = re.findall(r"\b\w+\b", text.lower())
        if not words:
            return 0.0

        # Type-token ratio
        unique_words = set(words)
        ttr = len(unique_words) / len(words)

        # Average word length
        avg_len = sum(len(w) for w in words) / len(words)
        # Normalize: 3-12 chars -> 0-1
        len_score = min(1.0, max(0.0, (avg_len - 3) / 9))

        return (ttr + len_score) / 2

    def score_structural_depth(self, text: str) -> float:
        """Score based on structural nesting (brackets, parentheses, indentation)."""
        max_depth = 0
        current_depth = 0
        for char in text:
            if char in "([{":
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif char in ")]}":
                current_depth = max(0, current_depth - 1)

        # Also check indentation levels
        lines = text.split("\n")
        indent_depths = []
        for line in lines:
            if line.strip():
                indent = len(line) - len(line.lstrip())
                indent_depths.append(indent // 4)  # Assume 4-space indent

        max_indent = max(indent_depths) if indent_depths else 0

        # Normalize: depth 0-10 -> 0-1
        return min(1.0, max(max_depth, max_indent) / 10.0)

    def score_sample(self, sample_id: str, text: str, signals: list[DifficultySignal] | None = None) -> DifficultyScore:
        """
        Compute difficulty score for a sample.

        Args:
            sample_id: Sample identifier
            text: Sample text
            signals: Signals to use (None = all available)

        Returns:
            DifficultyScore with overall and per-signal scores
        """
        if signals is None:
            signals = [
                DifficultySignal.LENGTH,
                DifficultySignal.RARITY,
                DifficultySignal.REASONING_STEPS,
                DifficultySignal.VOCAB_COMPLEXITY,
                DifficultySignal.STRUCTURAL_DEPTH,
            ]
            if self.perplexity_model:
                signals.append(DifficultySignal.PERPLEXITY)

        signal_scores = {}
        for signal in signals:
            if signal == DifficultySignal.LENGTH:
                signal_scores[signal] = self.score_length(text)
            elif signal == DifficultySignal.PERPLEXITY:
                signal_scores[signal] = self.score_perplexity(text)
            elif signal == DifficultySignal.RARITY:
                signal_scores[signal] = self.score_rarity(text)
            elif signal == DifficultySignal.REASONING_STEPS:
                signal_scores[signal] = self.score_reasoning_steps(text)
            elif signal == DifficultySignal.VOCAB_COMPLEXITY:
                signal_scores[signal] = self.score_vocab_complexity(text)
            elif signal == DifficultySignal.STRUCTURAL_DEPTH:
                signal_scores[signal] = self.score_structural_depth(text)

        # Weighted average (can be customized)
        weights = {
            DifficultySignal.LENGTH: 0.2,
            DifficultySignal.PERPLEXITY: 0.2,
            DifficultySignal.RARITY: 0.15,
            DifficultySignal.REASONING_STEPS: 0.2,
            DifficultySignal.VOCAB_COMPLEXITY: 0.15,
            DifficultySignal.STRUCTURAL_DEPTH: 0.1,
        }

        total_weight = sum(weights.get(s, 0) for s in signal_scores)
        overall = sum(
            signal_scores[s] * weights.get(s, 1.0 / len(signal_scores))
            for s in signal_scores
        ) / max(total_weight, 1e-10)

        return DifficultyScore(
            sample_id=sample_id,
            overall=overall,
            signals=signal_scores,
            metadata={"text_length": len(text), "token_count": len(self.encoder.encode(text))},
        )

    def score_batch(self, samples: dict[str, str], signals: list[DifficultySignal] | None = None) -> list[DifficultyScore]:
        """Score multiple samples."""
        return [self.score_sample(sid, text, signals) for sid, text in samples.items()]


class CurriculumScheduler:
    """
    Curriculum learning scheduler: easy → hard.

    Creates batches that progressively increase in difficulty.
    """

    def __init__(
        self,
        scorer: DifficultyScorer | None = None,
        encoder_name: str = "cl100k_base",
        reference_corpus: list[str] | None = None,
        perplexity_model: Callable[[str], float] | None = None,
    ):
        """
        Initialize scheduler.

        Args:
            scorer: Pre-configured DifficultyScorer (or create new)
            encoder_name: Tiktoken encoder
            reference_corpus: Corpus for rarity scoring
            perplexity_model: Model for perplexity scoring
        """
        self.scorer = scorer or DifficultyScorer(
            encoder_name=encoder_name,
            reference_corpus=reference_corpus,
            perplexity_model=perplexity_model,
        )

    def score(self, samples: dict[str, str], signals: list[DifficultySignal] | None = None) -> list[DifficultyScore]:
        """
        Score samples for difficulty.

        Args:
            samples: Dict mapping sample_id -> text
            signals: Difficulty signals to use

        Returns:
            List of DifficultyScore sorted by difficulty (easy first)
        """
        scores = self.scorer.score_batch(samples, signals)
        return sorted(scores, key=lambda s: s.overall)

    def schedule(
        self,
        samples: dict[str, str],
        epochs: int,
        batch_size: int | None = None,
        signals: list[DifficultySignal] | None = None,
        schedule_type: str = "linear",
    ) -> list[CurriculumBatch]:
        """
        Create curriculum schedule: easy → hard over epochs.

        Args:
            samples: Dict mapping sample_id -> text
            epochs: Number of epochs
            batch_size: Samples per batch (None = all samples per epoch)
            signals: Difficulty signals to use
            schedule_type: "linear", "exponential", "sqrt", "step"

        Returns:
            List of CurriculumBatch for each epoch
        """
        # Score all samples
        scored = self.score(samples, signals)

        if batch_size is None:
            batch_size = len(samples)

        num_batches = (len(scored) + batch_size - 1) // batch_size
        batches_per_epoch = max(1, num_batches // epochs)

        schedule = []

        if schedule_type == "linear":
            # Linear progression: each epoch gets progressively harder samples
            for epoch in range(epochs):
                # Determine difficulty range for this epoch
                start_idx = epoch * len(scored) // epochs
                end_idx = (epoch + 1) * len(scored) // epochs
                epoch_samples = scored[start_idx:end_idx]

                # Split into batches
                for i in range(0, len(epoch_samples), batch_size):
                    batch_samples = epoch_samples[i:i + batch_size]
                    if not batch_samples:
                        continue
                    difficulties = [s.overall for s in batch_samples]
                    schedule.append(CurriculumBatch(
                        epoch=epoch,
                        samples=[s.sample_id for s in batch_samples],
                        avg_difficulty=sum(difficulties) / len(difficulties),
                        difficulty_range=(min(difficulties), max(difficulties)),
                    ))

        elif schedule_type == "exponential":
            # Exponential: spend more epochs on easy samples
            for epoch in range(epochs):
                # Exponential spacing
                progress = (epoch / (epochs - 1)) if epochs > 1 else 1.0
                # More samples from easy end
                cutoff = int(len(scored) * (1 - math.exp(-3 * progress)))
                epoch_samples = scored[:max(cutoff, batch_size)]

                for i in range(0, len(epoch_samples), batch_size):
                    batch_samples = epoch_samples[i:i + batch_size]
                    if not batch_samples:
                        continue
                    difficulties = [s.overall for s in batch_samples]
                    schedule.append(CurriculumBatch(
                        epoch=epoch,
                        samples=[s.sample_id for s in batch_samples],
                        avg_difficulty=sum(difficulties) / len(difficulties),
                        difficulty_range=(min(difficulties), max(difficulties)),
                    ))

        elif schedule_type == "sqrt":
            # Square root: slower progression
            for epoch in range(epochs):
                progress = (epoch / (epochs - 1)) if epochs > 1 else 1.0
                cutoff = int(len(scored) * math.sqrt(progress))
                epoch_samples = scored[:max(cutoff, batch_size)]

                for i in range(0, len(epoch_samples), batch_size):
                    batch_samples = epoch_samples[i:i + batch_size]
                    if not batch_samples:
                        continue
                    difficulties = [s.overall for s in batch_samples]
                    schedule.append(CurriculumBatch(
                        epoch=epoch,
                        samples=[s.sample_id for s in batch_samples],
                        avg_difficulty=sum(difficulties) / len(difficulties),
                        difficulty_range=(min(difficulties), max(difficulties)),
                    ))

        elif schedule_type == "step":
            # Step function: discrete difficulty levels
            num_levels = min(epochs, 5)
            level_size = len(scored) // num_levels
            for epoch in range(epochs):
                level = min(epoch, num_levels - 1)
                start_idx = level * level_size
                end_idx = (level + 1) * level_size if level < num_levels - 1 else len(scored)
                epoch_samples = scored[start_idx:end_idx]

                for i in range(0, len(epoch_samples), batch_size):
                    batch_samples = epoch_samples[i:i + batch_size]
                    if not batch_samples:
                        continue
                    difficulties = [s.overall for s in batch_samples]
                    schedule.append(CurriculumBatch(
                        epoch=epoch,
                        samples=[s.sample_id for s in batch_samples],
                        avg_difficulty=sum(difficulties) / len(difficulties),
                        difficulty_range=(min(difficulties), max(difficulties)),
                    ))

        else:
            raise ValueError(f"Unknown schedule_type: {schedule_type}")

        return schedule

    def get_epoch_batches(self, schedule: list[CurriculumBatch], epoch: int) -> list[CurriculumBatch]:
        """Get all batches for a specific epoch."""
        return [b for b in schedule if b.epoch == epoch]


def create_curriculum(
    samples: dict[str, str],
    epochs: int,
    batch_size: int | None = None,
    schedule_type: str = "linear",
    encoder_name: str = "cl100k_base",
    reference_corpus: list[str] | None = None,
    perplexity_model: Callable[[str], float] | None = None,
    signals: list[DifficultySignal] | None = None,
) -> list[CurriculumBatch]:
    """
    Convenience function for creating curriculum schedule.

    Args:
        samples: Dict mapping sample_id -> text
        epochs: Number of epochs
        batch_size: Samples per batch
        schedule_type: "linear", "exponential", "sqrt", "step"
        encoder_name: Tiktoken encoder
        reference_corpus: Corpus for rarity
        perplexity_model: Model for perplexity
        signals: Difficulty signals

    Returns:
        List of CurriculumBatch
    """
    scheduler = CurriculumScheduler(
        encoder_name=encoder_name,
        reference_corpus=reference_corpus,
        perplexity_model=perplexity_model,
    )
    return scheduler.schedule(samples, epochs, batch_size, signals, schedule_type)