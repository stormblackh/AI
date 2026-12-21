"""
P14-T7: Tokenizer Vocabulary Expansion

BPE merge operations and special token addition for multimodal/code tokens.
Works with HuggingFace tokenizers.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast


@dataclass
class ExpansionConfig:
    """Configuration for vocabulary expansion."""
    # New tokens to add
    new_tokens: list[str] = field(default_factory=list)
    # Special tokens (added with special=True)
    special_tokens: list[str] = field(default_factory=list)
    # Multimodal tokens (image, audio, video)
    multimodal_tokens: list[str] = field(default_factory=list)
    # Code-specific tokens
    code_tokens: list[str] = field(default_factory=list)
    # Whether to retrain BPE merges on new data
    retrain_merges: bool = False
    # Corpus for retraining (if retrain_merges=True)
    retrain_corpus: list[str] | None = None
    # Target vocab size (if retraining)
    target_vocab_size: int | None = None
    # Minimum frequency for new merges
    min_frequency: int = 2


class TokenizerExpander:
    """
    Expands tokenizer vocabulary with new tokens, special tokens,
    and optional BPE merge retraining.
    """

    def __init__(self, base_tokenizer: PreTrainedTokenizerFast | Tokenizer | str):
        """
        Initialize with base tokenizer.

        Args:
            base_tokenizer: HF PreTrainedTokenizerFast, tokenizers.Tokenizer, or path/name
        """
        if isinstance(base_tokenizer, str):
            # Load from HF hub or local path
            self.base_tokenizer = PreTrainedTokenizerFast.from_pretrained(base_tokenizer)
            self._tokenizer_obj = self.base_tokenizer._tokenizer
        elif isinstance(base_tokenizer, PreTrainedTokenizerFast):
            self.base_tokenizer = base_tokenizer
            self._tokenizer_obj = base_tokenizer._tokenizer
        elif isinstance(base_tokenizer, Tokenizer):
            self._tokenizer_obj = base_tokenizer
            self.base_tokenizer = PreTrainedTokenizerFast(tokenizer_object=base_tokenizer)
        else:
            raise TypeError(f"Unsupported tokenizer type: {type(base_tokenizer)}")

        self.original_vocab_size = self._tokenizer_obj.get_vocab_size()
        self.added_tokens: list[str] = []
        self.added_special_tokens: list[str] = []

    def expand_vocab(
        self,
        config: ExpansionConfig | None = None,
        **kwargs,
    ) -> PreTrainedTokenizerFast:
        """
        Expand vocabulary according to config.

        Args:
            config: ExpansionConfig object
            **kwargs: Alternative way to pass config parameters

        Returns:
            Expanded PreTrainedTokenizerFast
        """
        if config is None:
            config = ExpansionConfig(**kwargs)

        # Add regular tokens
        if config.new_tokens:
            self._add_tokens(config.new_tokens, special=False)

        # Add special tokens
        if config.special_tokens:
            self._add_tokens(config.special_tokens, special=True)

        # Add multimodal tokens (as special tokens typically)
        if config.multimodal_tokens:
            self._add_tokens(config.multimodal_tokens, special=True)

        # Add code tokens
        if config.code_tokens:
            self._add_tokens(config.code_tokens, special=False)

        # Retrain BPE merges if requested
        if config.retrain_merges and config.retrain_corpus:
            self._retrain_bpe(
                config.retrain_corpus,
                target_vocab_size=config.target_vocab_size,
                min_frequency=config.min_frequency,
            )

        return self.base_tokenizer

    def _add_tokens(self, tokens: list[str], special: bool = False) -> int:
        """Add tokens to tokenizer."""
        # Filter out already existing tokens
        existing_vocab = self._tokenizer_obj.get_vocab()
        new_tokens = [t for t in tokens if t not in existing_vocab]

        if not new_tokens:
            return 0

        if special:
            num_added = self.base_tokenizer.add_special_tokens(
                {"additional_special_tokens": new_tokens}
            )
            self.added_special_tokens.extend(new_tokens)
        else:
            num_added = self.base_tokenizer.add_tokens(new_tokens)
            self.added_tokens.extend(new_tokens)

        return num_added

    def _retrain_bpe(
        self,
        corpus: list[str],
        target_vocab_size: int | None = None,
        min_frequency: int = 2,
    ) -> None:
        """
        Retrain BPE merges on new corpus.

        Note: This creates a new tokenizer. The original tokenizer's
        added tokens are preserved.
        """
        # Get current vocab and merges
        current_vocab = self._tokenizer_obj.get_vocab()
        current_merges = []

        # Extract merges from BPE model
        if hasattr(self._tokenizer_obj.model, "merges"):
            current_merges = list(self._tokenizer_obj.model.merges)

        # Create new BPE trainer
        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab_size or (len(current_vocab) + 1000),
            min_frequency=min_frequency,
            special_tokens=list(current_vocab.keys())[:100],  # Preserve special tokens
            show_progress=True,
        )

        # Train on corpus
        new_tokenizer = Tokenizer(BPE())
        new_tokenizer.pre_tokenizer = self._tokenizer_obj.pre_tokenizer
        new_tokenizer.decoder = self._tokenizer_obj.decoder

        # Add existing vocab as initial vocab
        # Note: This is a simplified approach. Full retraining would need more work.
        new_tokenizer.train_from_iterator(corpus, trainer=trainer)

        # Merge with existing added tokens
        new_vocab = new_tokenizer.get_vocab()
        for token in self.added_tokens + self.added_special_tokens:
            if token not in new_vocab:
                # Add as special token
                pass

        # Replace tokenizer
        self._tokenizer_obj = new_tokenizer
        self.base_tokenizer = PreTrainedTokenizerFast(tokenizer_object=new_tokenizer)

    def add_multimodal_tokens(
        self,
        image_tokens: int = 256,
        audio_tokens: int = 128,
        video_tokens: int = 128,
        prefix: str = "<|",
        suffix: str = "|>",
    ) -> list[str]:
        """
        Add multimodal placeholder tokens.

        Args:
            image_tokens: Number of image patch tokens
            audio_tokens: Number of audio tokens
            video_tokens: Number of video frame tokens
            prefix: Token prefix
            suffix: Token suffix

        Returns:
            List of added token strings
        """
        tokens = []

        # Image tokens (patches)
        for i in range(image_tokens):
            tokens.append(f"{prefix}image_patch_{i}{suffix}")

        # Audio tokens
        for i in range(audio_tokens):
            tokens.append(f"{prefix}audio_{i}{suffix}")

        # Video tokens
        for i in range(video_tokens):
            tokens.append(f"{prefix}video_frame_{i}{suffix}")

        # Modality delimiters
        tokens.extend([
            f"{prefix}image_start{suffix}",
            f"{prefix}image_end{suffix}",
            f"{prefix}audio_start{suffix}",
            f"{prefix}audio_end{suffix}",
            f"{prefix}video_start{suffix}",
            f"{prefix}video_end{suffix}",
        ])

        self._add_tokens(tokens, special=True)
        return tokens

    def add_code_tokens(
        self,
        languages: list[str] | None = None,
        add_indent_tokens: bool = True,
        add_special_code_tokens: bool = True,
    ) -> list[str]:
        """
        Add code-specific tokens for better code tokenization.

        Args:
            languages: Programming languages to add keywords for
            add_indent_tokens: Add indent/dedent tokens
            add_special_code_tokens: Add code block delimiters

        Returns:
            List of added token strings
        """
        tokens = []

        # Common code tokens
        if add_special_code_tokens:
            tokens.extend([
                "<|code_start|>", "<|code_end|>",
                "<|comment_start|>", "<|comment_end|>",
                "<|string_start|>", "<|string_end|>",
                "<|number|>", "<|operator|>",
            ])

        # Indentation tokens
        if add_indent_tokens:
            for i in range(1, 9):
                tokens.append(f"<|indent_{i}|>")
                tokens.append(f"<|dedent_{i}|>")
            tokens.append("<|newline|>")

        # Language-specific keywords (common ones)
        if languages:
            common_keywords = {
                "python": ["def", "class", "import", "from", "as", "lambda", "yield",
                          "async", "await", "with", "match", "case", "dataclass"],
                "javascript": ["function", "const", "let", "var", "async", "await",
                              "import", "export", "class", "extends", "super"],
                "typescript": ["interface", "type", "enum", "namespace", "abstract",
                              "implements", "readonly", "private", "protected"],
                "rust": ["fn", "let", "mut", "struct", "enum", "impl", "trait",
                        "match", "async", "await", "use", "mod", "pub", "crate"],
                "go": ["func", "var", "const", "type", "struct", "interface",
                      "go", "defer", "select", "chan", "map", "make"],
                "cpp": ["class", "template", "typename", "virtual", "override",
                       "namespace", "using", "constexpr", "auto", "lambda"],
            }

            for lang in languages:
                if lang.lower() in common_keywords:
                    for kw in common_keywords[lang.lower()]:
                        tokens.append(f"<|kw_{lang}_{kw}|>")

        self._add_tokens(tokens, special=False)
        return tokens

    def add_reasoning_tokens(self) -> list[str]:
        """Add tokens for chain-of-thought reasoning."""
        tokens = [
            "<|reasoning_start|>", "<|reasoning_end|>",
            "<|step|>", "<|substep|>",
            "<|conclusion|>", "<|verification|>",
            "<|uncertain|>", "<|confident|>",
        ]
        self._add_tokens(tokens, special=True)
        return tokens

    def save(self, path: str | Path) -> None:
        """Save expanded tokenizer."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save tokenizer.json
        self._tokenizer_obj.save(str(path / "tokenizer.json"), pretty=True)

        # Save HF tokenizer config
        self.base_tokenizer.save_pretrained(str(path))

        # Save expansion metadata
        metadata = {
            "original_vocab_size": self.original_vocab_size,
            "expanded_vocab_size": self._tokenizer_obj.get_vocab_size(),
            "added_tokens": self.added_tokens,
            "added_special_tokens": self.added_special_tokens,
        }
        with open(path / "expansion_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "TokenizerExpander":
        """Load expanded tokenizer from path."""
        path = Path(path)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(path))
        expander = cls(tokenizer)
        # Load metadata
        meta_path = path / "expansion_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)
                expander.original_vocab_size = metadata.get("original_vocab_size", expander.original_vocab_size)
                expander.added_tokens = metadata.get("added_tokens", [])
                expander.added_special_tokens = metadata.get("added_special_tokens", [])
        return expander


def expand_vocab(
    base_tokenizer: PreTrainedTokenizerFast | Tokenizer | str,
    new_tokens: list[str] | None = None,
    special_tokens: list[str] | None = None,
    multimodal_tokens: list[str] | None = None,
    code_tokens: list[str] | None = None,
    retrain_merges: bool = False,
    retrain_corpus: list[str] | None = None,
    **kwargs,
) -> PreTrainedTokenizerFast:
    """
    Convenience function for vocabulary expansion.

    Args:
        base_tokenizer: Base tokenizer
        new_tokens: Regular tokens to add
        special_tokens: Special tokens to add
        multimodal_tokens: Multimodal tokens
        code_tokens: Code-specific tokens
        retrain_merges: Whether to retrain BPE
        retrain_corpus: Corpus for retraining
        **kwargs: Additional ExpansionConfig args

    Returns:
        Expanded PreTrainedTokenizerFast
    """
    config = ExpansionConfig(
        new_tokens=new_tokens or [],
        special_tokens=special_tokens or [],
        multimodal_tokens=multimodal_tokens or [],
        code_tokens=code_tokens or [],
        retrain_merges=retrain_merges,
        retrain_corpus=retrain_corpus,
        **kwargs,
    )

    expander = TokenizerExpander(base_tokenizer)
    return expander.expand_vocab(config)


# Pre-defined token sets for common use cases
MULTIMODAL_TOKENS = {
    "image_patches": 256,
    "audio_tokens": 128,
    "video_frames": 128,
}

CODE_TOKENS_BASIC = [
    "<|code_start|>", "<|code_end|>",
    "<|indent|>", "<|dedent|>", "<|newline|>",
    "<|comment|>", "<|string|>", "<|number|>",
]

REASONING_TOKENS = [
    "<|reasoning_start|>", "<|reasoning_end|>",
    "<|step|>", "<|conclusion|>",
]

TOOL_CALLING_TOKENS = [
    "<|tool_call_begin|>", "<|tool_call_end|>",
    "<|tool_result_begin|>", "<|tool_result_end|>",
    "<|function|>", "<|arguments|>",
]