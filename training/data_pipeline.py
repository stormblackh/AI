"""
Data Pipeline Module - Phase 7 Task 2
Preprocessing, tokenization, packing, sharding (HF datasets, tokenizers).
"""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


class PackingStrategy(Enum):
    """Sequence packing strategies."""
    NONE = "none"                    # No packing, pad to max_length
    GREEDY = "greedy"                # Greedy bin packing
    FIRST_FIT_DECREASING = "ffd"     # First-fit decreasing
    BEST_FIT = "best_fit"            # Best fit
    DYNAMIC = "dynamic"              # Dynamic based on length distribution


class DatasetFormat(Enum):
    """Supported dataset formats."""
    JSONL = "jsonl"
    JSON = "json"
    CSV = "csv"
    PARQUET = "parquet"
    ARROW = "arrow"
    HF_DATASET = "hf_dataset"
    TEXT = "text"


class SplitStrategy(Enum):
    """Train/eval split strategies."""
    RANDOM = "random"
    STRATIFIED = "stratified"
    TEMPORAL = "temporal"
    BY_SOURCE = "by_source"
    NO_SPLIT = "no_split"


@dataclass
class TokenizerConfig:
    """Tokenizer configuration."""
    tokenizer_name_or_path: str
    max_length: int = 4096
    padding: str = "max_length"  # max_length, longest, do_not_pad
    truncation: bool = True
    add_special_tokens: bool = True
    chat_template: Optional[str] = None
    use_fast: bool = True
    padding_side: str = "right"
    trust_remote_code: bool = True


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration."""
    # Text cleaning
    remove_html: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    normalize_whitespace: bool = True
    normalize_unicode: bool = True
    lowercase: bool = False

    # Filtering
    min_length: int = 10
    max_length: Optional[int] = None
    min_char_diversity: float = 0.0
    language_filter: Optional[str] = None  # e.g., "en"

    # Deduplication
    deduplicate: bool = True
    dedup_method: str = "exact"  # exact, minhash, semantic
    dedup_threshold: float = 0.9

    # Quality filters
    quality_filters: list[str] = field(default_factory=list)
    pii_detection: bool = False


@dataclass
class PackingConfig:
    """Packing configuration."""
    strategy: PackingStrategy = PackingStrategy.GREEDY
    max_length: int = 4096
    pad_token_id: int = 0
    allow_cross_document: bool = False
    respect_document_boundaries: bool = True


@dataclass
class ShardingConfig:
    """Sharding configuration."""
    num_shards: int = 1
    shard_size: Optional[int] = None  # If set, overrides num_shards
    shuffle_shards: bool = True
    seed: int = 42


@dataclass
class DataPipelineConfig:
    """Complete data pipeline configuration."""
    # Input
    input_path: str
    format: DatasetFormat = DatasetFormat.JSONL
    text_column: str = "text"
    label_column: Optional[str] = None

    # Components
    tokenizer: TokenizerConfig = field(default_factory=lambda: TokenizerConfig(tokenizer_name_or_path="gpt2"))
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    packing: PackingConfig = field(default_factory=PackingConfig)
    sharding: ShardingConfig = field(default_factory=ShardingConfig)

    # Splitting
    split_strategy: SplitStrategy = SplitStrategy.RANDOM
    train_split: float = 0.9
    eval_split: float = 0.1
    test_split: float = 0.0
    stratify_column: Optional[str] = None

    # Processing
    num_proc: int = 4
    batch_size: int = 1000
    cache_dir: Optional[str] = None
    streaming: bool = False

    # Output
    output_dir: str = "./processed_data"
    save_format: DatasetFormat = DatasetFormat.ARROW

    # Callbacks
    on_example: Optional[Callable[[dict], dict]] = None
    on_batch: Optional[Callable[[dict], dict]] = None


class BaseProcessor(ABC):
    """Abstract base processor."""

    @abstractmethod
    def process(self, example: dict) -> dict:
        pass

    @abstractmethod
    def process_batch(self, batch: dict) -> dict:
        pass


class TextCleaner(BaseProcessor):
    """Text cleaning processor."""

    def __init__(self, config: PreprocessingConfig):
        self.config = config
        import re
        self._html_pattern = re.compile(r'<[^>]+>')
        self._url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self._email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self._whitespace_pattern = re.compile(r'\s+')

    def process(self, example: dict) -> dict:
        text = example.get("text", "")
        text = self._clean(text)
        return {**example, "text": text}

    def process_batch(self, batch: dict) -> dict:
        texts = batch.get("text", [])
        cleaned = [self._clean(t) for t in texts]
        return {**batch, "text": cleaned}

    def _clean(self, text: str) -> str:
        if not isinstance(text, str):
            return str(text)

        if self.config.remove_html:
            text = self._html_pattern.sub('', text)
        if self.config.remove_urls:
            text = self._url_pattern.sub('', text)
        if self.config.remove_emails:
            text = self._email_pattern.sub('', text)
        if self.config.normalize_whitespace:
            text = self._whitespace_pattern.sub(' ', text)
        if self.config.normalize_unicode:
            import unicodedata
            text = unicodedata.normalize('NFKC', text)
        if self.config.lowercase:
            text = text.lower()

        return text.strip()


class QualityFilter(BaseProcessor):
    """Quality filtering processor."""

    def __init__(self, config: PreprocessingConfig):
        self.config = config

    def process(self, example: dict) -> dict:
        text = example.get("text", "")
        if self._passes_filters(text):
            return example
        return {"_filter_out": True}

    def process_batch(self, batch: dict) -> dict:
        texts = batch.get("text", [])
        mask = [self._passes_filters(t) for t in texts]
        return {k: [v[i] for i, m in enumerate(mask) if m] for k, v in batch.items()}

    def _passes_filters(self, text: str) -> bool:
        if not isinstance(text, str):
            return False

        # Length filter
        if len(text) < self.config.min_length:
            return False
        if self.config.max_length and len(text) > self.config.max_length:
            return False

        # Character diversity
        if self.config.min_char_diversity > 0:
            unique_chars = len(set(text))
            diversity = unique_chars / max(len(text), 1)
            if diversity < self.config.min_char_diversity:
                return False

        # Language filter (placeholder)
        if self.config.language_filter:
            # Would use fasttext or similar
            pass

        return True


class Deduplicator(BaseProcessor):
    """Deduplication processor."""

    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self._seen_hashes: set = set()
        self._minhashes: list = []

    def process(self, example: dict) -> dict:
        text = example.get("text", "")
        if self._is_duplicate(text):
            return {"_filter_out": True}
        return example

    def process_batch(self, batch: dict) -> dict:
        texts = batch.get("text", [])
        mask = [not self._is_duplicate(t) for t in texts]
        return {k: [v[i] for i, m in enumerate(mask) if m] for k, v in batch.items()}

    def _is_duplicate(self, text: str) -> bool:
        if not self.config.deduplicate:
            return False

        if self.config.dedup_method == "exact":
            text_hash = hash(text)
            if text_hash in self._seen_hashes:
                return True
            self._seen_hashes.add(text_hash)
            return False

        # MinHash placeholder
        return False


class TokenizerWrapper:
    """Wrapper for HuggingFace tokenizer with chat template support."""

    def __init__(self, config: TokenizerConfig):
        self.config = config
        self._tokenizer = None
        self._load_tokenizer()

    def _load_tokenizer(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise RuntimeError("transformers not installed")

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.tokenizer_name_or_path,
            use_fast=self.config.use_fast,
            trust_remote_code=self.config.trust_remote_code,
            padding_side=self.config.padding_side,
        )

        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        if self.config.chat_template:
            self._tokenizer.chat_template = self.config.chat_template

    def tokenize(self, text: str) -> dict[str, list[int]]:
        return self._tokenizer(
            text,
            max_length=self.config.max_length,
            padding=self.config.padding,
            truncation=self.config.truncation,
            add_special_tokens=self.config.add_special_tokens,
            return_tensors=None,
        )

    def tokenize_batch(self, texts: list[str]) -> dict[str, list[list[int]]]:
        return self._tokenizer(
            texts,
            max_length=self.config.max_length,
            padding=self.config.padding,
            truncation=self.config.truncation,
            add_special_tokens=self.config.add_special_tokens,
            return_tensors=None,
        )

    def apply_chat_template(self, messages: list[dict]) -> str:
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.vocab_size

    @property
    def pad_token_id(self) -> int:
        return self._tokenizer.pad_token_id

    @property
    def eos_token_id(self) -> int:
        return self._tokenizer.eos_token_id


class SequencePacker:
    """Pack multiple sequences into fixed-length blocks."""

    def __init__(self, config: PackingConfig):
        self.config = config

    def pack(self, tokenized_examples: list[dict[str, list[int]]]) -> list[dict[str, list[int]]]:
        """Pack tokenized sequences."""
        if self.config.strategy == PackingStrategy.NONE:
            return self._pad_sequences(tokenized_examples)
        elif self.config.strategy == PackingStrategy.GREEDY:
            return self._greedy_pack(tokenized_examples)
        elif self.config.strategy == PackingStrategy.FIRST_FIT_DECREASING:
            return self._ffd_pack(tokenized_examples)
        elif self.config.strategy == PackingStrategy.BEST_FIT:
            return self._best_fit_pack(tokenized_examples)
        else:
            return self._greedy_pack(tokenized_examples)

    def _pad_sequences(self, examples: list[dict]) -> list[dict]:
        """Pad all sequences to max_length."""
        padded = []
        for ex in examples:
            new_ex = {}
            for k, v in ex.items():
                if len(v) < self.config.max_length:
                    pad_len = self.config.max_length - len(v)
                    if k == "input_ids":
                        new_ex[k] = v + [self.config.pad_token_id] * pad_len
                    elif k == "attention_mask":
                        new_ex[k] = v + [0] * pad_len
                    elif k == "labels":
                        new_ex[k] = v + [-100] * pad_len
                    else:
                        new_ex[k] = v + [0] * pad_len
                else:
                    new_ex[k] = v[:self.config.max_length]
            padded.append(new_ex)
        return padded

    def _greedy_pack(self, examples: list[dict]) -> list[dict]:
        """Greedy bin packing."""
        # Sort by length descending
        sorted_ex = sorted(examples, key=lambda x: len(x.get("input_ids", [])), reverse=True)

        bins = []
        for ex in sorted_ex:
            seq_len = len(ex.get("input_ids", []))
            placed = False

            for bin_ex in bins:
                bin_len = len(bin_ex.get("input_ids", []))
                if bin_len + seq_len <= self.config.max_length:
                    # Merge
                    for k in ex:
                        if k in bin_ex:
                            bin_ex[k].extend(ex[k])
                    placed = True
                    break

            if not placed:
                bins.append(ex.copy())

        return self._pad_sequences(bins)

    def _ffd_pack(self, examples: list[dict]) -> list[dict]:
        """First-fit decreasing packing."""
        return self._greedy_pack(examples)  # Same as greedy for now

    def _best_fit_pack(self, examples: list[dict]) -> list[dict]:
        """Best fit packing."""
        sorted_ex = sorted(examples, key=lambda x: len(x.get("input_ids", [])), reverse=True)

        bins = []
        for ex in sorted_ex:
            seq_len = len(ex.get("input_ids", []))
            best_bin_idx = -1
            best_remaining = self.config.max_length + 1

            for i, bin_ex in enumerate(bins):
                bin_len = len(bin_ex.get("input_ids", []))
                remaining = self.config.max_length - bin_len
                if seq_len <= remaining and remaining < best_remaining:
                    best_remaining = remaining
                    best_bin_idx = i

            if best_bin_idx >= 0:
                for k in ex:
                    if k in bins[best_bin_idx]:
                        bins[best_bin_idx][k].extend(ex[k])
            else:
                bins.append(ex.copy())

        return self._pad_sequences(bins)


class DataSharder:
    """Shard dataset into multiple files."""

    def __init__(self, config: ShardingConfig):
        self.config = config

    def shard(self, dataset, output_dir: Path) -> list[Path]:
        """Shard dataset and save to files."""
        output_dir.mkdir(parents=True, exist_ok=True)

        if hasattr(dataset, 'num_rows'):
            total_size = dataset.num_rows
        else:
            total_size = len(dataset)

        if self.config.shard_size:
            num_shards = (total_size + self.config.shard_size - 1) // self.config.shard_size
        else:
            num_shards = self.config.num_shards

        shard_paths = []
        shard_size = (total_size + num_shards - 1) // num_shards

        indices = list(range(total_size))
        if self.config.shuffle_shards:
            random.Random(self.config.seed).shuffle(indices)

        for i in range(num_shards):
            start = i * shard_size
            end = min(start + shard_size, total_size)
            shard_indices = indices[start:end]

            shard = dataset.select(shard_indices)
            shard_path = output_dir / f"shard_{i:05d}.arrow"
            shard.save_to_disk(str(shard_path))
            shard_paths.append(shard_path)

        return shard_paths


class DataPipeline:
    """Main data processing pipeline."""

    def __init__(self, config: DataPipelineConfig):
        self.config = config
        self.tokenizer = TokenizerWrapper(config.tokenizer)
        self.cleaner = TextCleaner(config.preprocessing)
        self.quality_filter = QualityFilter(config.preprocessing)
        self.deduplicator = Deduplicator(config.preprocessing)
        self.packer = SequencePacker(config.packing)
        self.sharder = DataSharder(config.sharding)

        self._statistics = {}

    def prepare_dataset(self, input_path: Optional[str] = None) -> Any:
        """Prepare dataset from input path."""
        path = input_path or self.config.input_path

        # Load dataset
        dataset = self._load_dataset(path)

        # Apply preprocessing
        dataset = self._preprocess(dataset)

        # Tokenize
        dataset = self._tokenize(dataset)

        # Pack sequences
        dataset = self._pack(dataset)

        # Split
        splits = self._split(dataset)

        # Shard
        if self.config.sharding.num_shards > 1:
            splits = self._shard_splits(splits)

        return splits

    def _load_dataset(self, path: str):
        """Load dataset from various formats."""
        try:
            from datasets import load_dataset, Dataset
        except ImportError:
            raise RuntimeError("datasets not installed. Install with: pip install datasets")

        fmt = self.config.format

        if fmt == DatasetFormat.JSONL:
            return load_dataset("json", data_files=path, split="train")
        elif fmt == DatasetFormat.JSON:
            return load_dataset("json", data_files=path, split="train")
        elif fmt == DatasetFormat.CSV:
            return load_dataset("csv", data_files=path, split="train")
        elif fmt == DatasetFormat.PARQUET:
            return load_dataset("parquet", data_files=path, split="train")
        elif fmt == DatasetFormat.ARROW:
            return Dataset.load_from_disk(path)
        elif fmt == DatasetFormat.HF_DATASET:
            return load_dataset(path, split="train")
        elif fmt == DatasetFormat.TEXT:
            return load_dataset("text", data_files=path, split="train")
        else:
            raise ValueError(f"Unsupported format: {fmt}")

    def _preprocess(self, dataset):
        """Apply preprocessing steps."""
        # Clean text
        dataset = dataset.map(
            self.cleaner.process_batch,
            batched=True,
            batch_size=self.config.batch_size,
            num_proc=self.config.num_proc,
            desc="Cleaning text",
        )

        # Quality filter
        dataset = dataset.map(
            self.quality_filter.process_batch,
            batched=True,
            batch_size=self.config.batch_size,
            num_proc=self.config.num_proc,
            desc="Quality filtering",
        )
        dataset = dataset.filter(lambda x: not x.get("_filter_out", False))

        # Deduplicate
        if self.config.preprocessing.deduplicate:
            dataset = dataset.map(
                self.deduplicator.process_batch,
                batched=True,
                batch_size=self.config.batch_size,
                num_proc=self.config.num_proc,
                desc="Deduplicating",
            )
            dataset = dataset.filter(lambda x: not x.get("_filter_out", False))

        # Custom callback
        if self.config.on_example:
            dataset = dataset.map(
                self.config.on_example,
                num_proc=self.config.num_proc,
            )

        return dataset

    def _tokenize(self, dataset):
        """Tokenize dataset."""
        def tokenize_fn(examples):
            texts = examples[self.config.text_column]
            tokenized = self.tokenizer.tokenize_batch(texts)

            # Add labels for causal LM
            tokenized["labels"] = tokenized["input_ids"].copy()

            return tokenized

        dataset = dataset.map(
            tokenize_fn,
            batched=True,
            batch_size=self.config.batch_size,
            num_proc=self.config.num_proc,
            remove_columns=dataset.column_names,
            desc="Tokenizing",
        )

        return dataset

    def _pack(self, dataset):
        """Pack sequences."""
        if self.config.packing.strategy == PackingStrategy.NONE:
            return dataset

        # Collect all tokenized sequences
        all_examples = []
        for ex in dataset:
            all_examples.append({
                "input_ids": ex["input_ids"],
                "attention_mask": ex["attention_mask"],
                "labels": ex["labels"],
            })

        # Pack
        packed = self.packer.pack(all_examples)

        # Convert back to dataset
        try:
            from datasets import Dataset
        except ImportError:
            raise RuntimeError("datasets not installed")

        return Dataset.from_list(packed)

    def _split(self, dataset):
        """Split dataset into train/eval/test."""
        strategy = self.config.split_strategy

        if strategy == SplitStrategy.NO_SPLIT:
            return {"train": dataset}

        if strategy == SplitStrategy.RANDOM:
            splits = dataset.train_test_split(
                test_size=self.config.eval_split + self.config.test_split,
                seed=self.config.seed,
            )
            train = splits["train"]

            if self.config.test_split > 0:
                eval_test = splits["test"].train_test_split(
                    test_size=self.config.test_split / (self.config.eval_split + self.config.test_split),
                    seed=self.config.seed,
                )
                return {
                    "train": train,
                    "eval": eval_test["train"],
                    "test": eval_test["test"],
                }
            else:
                return {
                    "train": train,
                    "eval": splits["test"],
                }

        elif strategy == SplitStrategy.STRATIFIED:
            if not self.config.stratify_column:
                raise ValueError("stratify_column required for stratified split")
            # Placeholder for stratified split
            return self._split(dataset)  # Fallback to random

        return {"train": dataset}

    def _shard_splits(self, splits: dict) -> dict:
        """Shard each split."""
        output_dir = Path(self.config.output_dir)
        sharded = {}

        for split_name, dataset in splits.items():
            split_dir = output_dir / split_name
            shard_paths = self.sharder.shard(dataset, split_dir)
            sharded[split_name] = shard_paths

        return sharded

    def get_statistics(self) -> dict:
        """Get pipeline statistics."""
        return self._statistics

    def save_config(self, path: str):
        """Save pipeline configuration."""
        import yaml
        with open(path, 'w') as f:
            yaml.dump(self.config.__dict__, f, default_flow_style=False)


def create_data_pipeline(config: DataPipelineConfig) -> DataPipeline:
    """Factory function to create a DataPipeline."""
    return DataPipeline(config)


# Common dataset templates
DATASET_TEMPLATES = {
    "alpaca": {
        "format": "jsonl",
        "text_column": "text",
        "template": "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}",
    },
    "sharegpt": {
        "format": "jsonl",
        "text_column": "conversations",
        "template": "chatml",
    },
    "openai": {
        "format": "jsonl",
        "text_column": "messages",
        "template": "openai",
    },
    "completion": {
        "format": "jsonl",
        "text_column": "prompt",
        "label_column": "completion",
    },
}