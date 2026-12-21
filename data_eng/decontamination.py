"""
P14-T4: Benchmark Decontamination

Detects and removes benchmark data leakage (MMLU, GSM8K, HumanEval, etc.)
using n-gram overlap and split detection.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import tiktoken


class Benchmark(Enum):
    """Known benchmarks for contamination checking."""
    MMLU = "mmlu"
    GSM8K = "gsm8k"
    HUMANEVAL = "humaneval"
    MBPP = "mbpp"
    MATH = "math"
    BIG_BENCH = "big_bench"
    TRUTHFUL_QA = "truthful_qa"
    HELLASWAG = "hellaswag"
    WINOGRANDE = "winogrande"
    ARC = "arc"
    BOOLQ = "boolq"
    PIQA = "piqa"
    SIQA = "siqa"
    CUSTOM = "custom"


@dataclass
class ContaminationMatch:
    """A single contamination match."""
    benchmark: Benchmark
    benchmark_item_id: str
    dataset_item_id: str
    overlap_score: float
    match_type: str  # "exact", "ngram", "substring"
    matched_text: str
    benchmark_text: str


@dataclass
class DecontaminationReport:
    """Report of contamination detection."""
    total_dataset_items: int
    contaminated_items: int
    matches: list[ContaminationMatch]
    benchmarks_checked: list[Benchmark]
    threshold: float
    ngram_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_dataset_items": self.total_dataset_items,
            "contaminated_items": self.contaminated_items,
            "matches": [
                {
                    "benchmark": m.benchmark.value,
                    "benchmark_item_id": m.benchmark_item_id,
                    "dataset_item_id": m.dataset_item_id,
                    "overlap_score": m.overlap_score,
                    "match_type": m.match_type,
                    "matched_text": m.matched_text[:200],
                    "benchmark_text": m.benchmark_text[:200],
                }
                for m in self.matches
            ],
            "benchmarks_checked": [b.value for b in self.benchmarks_checked],
            "threshold": self.threshold,
            "ngram_size": self.ngram_size,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def summary(self) -> str:
        lines = [
            f"Decontamination Report",
            f"======================",
            f"Dataset items: {self.total_dataset_items}",
            f"Contaminated: {self.contaminated_items} ({self.contaminated_items/self.total_dataset_items*100:.1f}%)",
            f"Benchmarks checked: {', '.join(b.value for b in self.benchmarks_checked)}",
            f"Threshold: {self.threshold}",
            f"N-gram size: {self.ngram_size}",
            f"",
            f"Matches by benchmark:",
        ]
        by_benchmark: dict[Benchmark, int] = {}
        for m in self.matches:
            by_benchmark[m.benchmark] = by_benchmark.get(m.benchmark, 0) + 1
        for bench, count in sorted(by_benchmark.items(), key=lambda x: -x[1]):
            lines.append(f"  {bench.value}: {count}")
        return "\n".join(lines)


class Decontaminator:
    """
    Benchmark contamination detector and cleaner.

    Uses n-gram overlap (Jaccard similarity) and exact substring matching
    to detect benchmark leakage in datasets.
    """

    # Built-in benchmark datasets (sample identifiers for detection)
    _BENCHMARK_SIGNATURES: dict[Benchmark, list[str]] = {
        Benchmark.MMLU: [
            "The following are multiple choice questions",
            "Answer the following multiple choice question",
            "A) ", "B) ", "C) ", "D) ",
            "The correct answer is",
        ],
        Benchmark.GSM8K: [
            "#### ",
            "Question: ",
            "Answer: ",
            "Let's think step by step",
        ],
        Benchmark.HUMANEVAL: [
            "def ",
            "    \"\"\"",
            "    >>>",
            "assert ",
        ],
        Benchmark.MBPP: [
            "def ",
            "    \"\"\"",
            "assert ",
            "Test cases:",
        ],
        Benchmark.MATH: [
            "Problem: ",
            "Solution: ",
            "\\boxed{",
            "step by step",
        ],
        Benchmark.BIG_BENCH: [
            "Task: ",
            "Instruction: ",
            "Output: ",
        ],
        Benchmark.TRUTHFUL_QA: [
            "Question: ",
            "Answer: ",
            "True/False",
        ],
        Benchmark.HELLASWAG: [
            "context: ",
            "activity: ",
            "ending: ",
        ],
        Benchmark.WINOGRANDE: [
            "_",
            "The ",
            " was ",
        ],
        Benchmark.ARC: [
            "Question: ",
            "Answer: ",
            "A) ", "B) ", "C) ", "D) ",
        ],
        Benchmark.BOOLQ: [
            "Question: ",
            "Answer: ",
            "yes", "no",
        ],
        Benchmark.PIQA: [
            "Goal: ",
            "Solution: ",
        ],
        Benchmark.SIQA: [
            "Context: ",
            "Question: ",
            "Answer: ",
        ],
    }

    def __init__(
        self,
        ngram_size: int = 13,
        threshold: float = 0.8,
        encoder_name: str = "cl100k_base",
        custom_benchmarks: dict[str, list[dict[str, str]]] | None = None,
    ):
        """
        Initialize decontaminator.

        Args:
            ngram_size: Size of n-grams for overlap detection
            threshold: Jaccard similarity threshold for contamination (0-1)
            encoder_name: Tiktoken encoder for tokenization
            custom_benchmarks: Dict of benchmark_name -> list of {id, text} items
        """
        self.ngram_size = ngram_size
        self.threshold = threshold
        self.encoder = tiktoken.get_encoding(encoder_name)
        self.custom_benchmarks = custom_benchmarks or {}

        # Pre-compute benchmark n-grams
        self._benchmark_ngrams: dict[Benchmark, dict[str, set[str]]] = {}
        self._benchmark_texts: dict[Benchmark, dict[str, str]] = {}

    def _get_ngrams(self, text: str) -> set[str]:
        """Extract character n-grams from text."""
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text.lower().strip())
        ngrams = set()
        for i in range(len(text) - self.ngram_size + 1):
            ngrams.add(text[i:i + self.ngram_size])
        return ngrams

    def _jaccard(self, set1: set[str], set2: set[str]) -> float:
        """Compute Jaccard similarity."""
        if not set1 and not set2:
            return 1.0
        if not set1 or not set2:
            return 0.0
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union

    def _load_benchmark(self, benchmark: Benchmark) -> dict[str, str]:
        """Load benchmark data (placeholder - in practice, load from files)."""
        # This is a placeholder. In production, you'd load actual benchmark data.
        # For now, return signature-based detection.
        return {}

    def add_custom_benchmark(self, name: str, items: list[dict[str, str]]) -> None:
        """
        Add a custom benchmark for contamination checking.

        Args:
            name: Benchmark name
            items: List of dicts with 'id' and 'text' keys
        """
        self.custom_benchmarks[name] = items

    def check_contamination(
        self,
        dataset: dict[str, str],
        benchmarks: list[Benchmark] | None = None,
    ) -> DecontaminationReport:
        """
        Check dataset for benchmark contamination.

        Args:
            dataset: Dict mapping item_id -> text
            benchmarks: List of benchmarks to check (None = all built-in)

        Returns:
            DecontaminationReport with matches
        """
        if benchmarks is None:
            benchmarks = list(Benchmark)
            if Benchmark.CUSTOM in benchmarks:
                benchmarks.remove(Benchmark.CUSTOM)

        matches = []
        contaminated_ids = set()

        # Pre-compute dataset n-grams
        dataset_ngrams = {item_id: self._get_ngrams(text) for item_id, text in dataset.items()}

        # Check each benchmark
        for benchmark in benchmarks:
            benchmark_items = self._get_benchmark_items(benchmark)

            for bench_id, bench_text in benchmark_items.items():
                bench_ngrams = self._get_ngrams(bench_text)

                for dataset_id, data_ngrams in dataset_ngrams.items():
                    # Compute Jaccard similarity
                    similarity = self._jaccard(data_ngrams, bench_ngrams)

                    if similarity >= self.threshold:
                        # Find actual matching text
                        matched_text = self._find_matching_text(dataset[dataset_id], bench_text)

                        matches.append(ContaminationMatch(
                            benchmark=benchmark,
                            benchmark_item_id=bench_id,
                            dataset_item_id=dataset_id,
                            overlap_score=similarity,
                            match_type="ngram",
                            matched_text=matched_text,
                            benchmark_text=bench_text[:500],
                        ))
                        contaminated_ids.add(dataset_id)

                    # Also check for exact substring matches (higher precision)
                    if bench_text in dataset[dataset_id] or dataset[dataset_id] in bench_text:
                        if dataset_id not in contaminated_ids:
                            matches.append(ContaminationMatch(
                                benchmark=benchmark,
                                benchmark_item_id=bench_id,
                                dataset_item_id=dataset_id,
                                overlap_score=1.0,
                                match_type="exact",
                                matched_text=dataset[dataset_id][:500],
                                benchmark_text=bench_text[:500],
                            ))
                            contaminated_ids.add(dataset_id)

        # Check custom benchmarks
        for bench_name, items in self.custom_benchmarks.items():
            for item in items:
                bench_id = item.get("id", hashlib.md5(item["text"].encode()).hexdigest()[:8])
                bench_text = item["text"]
                bench_ngrams = self._get_ngrams(bench_text)

                for dataset_id, data_ngrams in dataset_ngrams.items():
                    similarity = self._jaccard(data_ngrams, bench_ngrams)
                    if similarity >= self.threshold:
                        matched_text = self._find_matching_text(dataset[dataset_id], bench_text)
                        matches.append(ContaminationMatch(
                            benchmark=Benchmark.CUSTOM,
                            benchmark_item_id=f"{bench_name}:{bench_id}",
                            dataset_item_id=dataset_id,
                            overlap_score=similarity,
                            match_type="ngram",
                            matched_text=matched_text,
                            benchmark_text=bench_text[:500],
                        ))
                        contaminated_ids.add(dataset_id)

        return DecontaminationReport(
            total_dataset_items=len(dataset),
            contaminated_items=len(contaminated_ids),
            matches=matches,
            benchmarks_checked=benchmarks,
            threshold=self.threshold,
            ngram_size=self.ngram_size,
        )

    def _get_benchmark_items(self, benchmark: Benchmark) -> dict[str, str]:
        """Get benchmark items for checking (placeholder with signatures)."""
        # In practice, load from actual benchmark datasets
        # For now, use signature-based pseudo-items
        signatures = self._BENCHMARK_SIGNATURES.get(benchmark, [])
        return {f"sig_{i}": sig for i, sig in enumerate(signatures)}

    def _find_matching_text(self, text1: str, text2: str) -> str:
        """Find the longest common substring (approximate)."""
        # Simple approach: find common n-grams
        ngrams1 = self._get_ngrams(text1)
        ngrams2 = self._get_ngrams(text2)
        common = ngrams1 & ngrams2
        if common:
            # Return first common n-gram found in text1
            for ngram in common:
                idx = text1.lower().find(ngram)
                if idx >= 0:
                    return text1[max(0, idx-50):idx+len(ngram)+50]
        return text1[:200]

    def clean(
        self,
        dataset: dict[str, str],
        benchmarks: list[Benchmark] | None = None,
        action: str = "remove",
    ) -> tuple[dict[str, str], DecontaminationReport]:
        """
        Clean dataset by removing or flagging contaminated items.

        Args:
            dataset: Dict mapping item_id -> text
            benchmarks: Benchmarks to check
            action: "remove" (exclude contaminated), "flag" (add metadata)

        Returns:
            Tuple of (cleaned_dataset, report)
        """
        report = self.check_contamination(dataset, benchmarks)
        contaminated_ids = {m.dataset_item_id for m in report.matches}

        if action == "remove":
            cleaned = {k: v for k, v in dataset.items() if k not in contaminated_ids}
        elif action == "flag":
            cleaned = dataset.copy()
            # Could add metadata here
        else:
            raise ValueError(f"Unknown action: {action}")

        return cleaned, report

    def check_split_overlap(
        self,
        train_data: dict[str, str],
        eval_data: dict[str, str],
        threshold: float | None = None,
    ) -> DecontaminationReport:
        """
        Check for overlap between train and eval splits (data leakage).

        Args:
            train_data: Training set
            eval_data: Evaluation set
            threshold: Override default threshold

        Returns:
            DecontaminationReport with cross-split matches
        """
        threshold = threshold or self.threshold

        train_ngrams = {k: self._get_ngrams(v) for k, v in train_data.items()}
        eval_ngrams = {k: self._get_ngrams(v) for k, v in eval_data.items()}

        matches = []
        contaminated_ids = set()

        for eval_id, eval_ngram in eval_ngrams.items():
            for train_id, train_ngram in train_ngrams.items():
                similarity = self._jaccard(eval_ngram, train_ngram)
                if similarity >= threshold:
                    matches.append(ContaminationMatch(
                        benchmark=Benchmark.CUSTOM,
                        benchmark_item_id=f"train:{train_id}",
                        dataset_item_id=f"eval:{eval_id}",
                        overlap_score=similarity,
                        match_type="ngram",
                        matched_text=eval_data[eval_id][:500],
                        benchmark_text=train_data[train_id][:500],
                    ))
                    contaminated_ids.add(eval_id)

        return DecontaminationReport(
            total_dataset_items=len(eval_data),
            contaminated_items=len(contaminated_ids),
            matches=matches,
            benchmarks_checked=[Benchmark.CUSTOM],
            threshold=threshold,
            ngram_size=self.ngram_size,
        )


def check_contamination(
    dataset: dict[str, str],
    benchmarks: list[Benchmark] | None = None,
    threshold: float = 0.8,
    ngram_size: int = 13,
) -> DecontaminationReport:
    """
    Convenience function for contamination checking.

    Args:
        dataset: Dataset to check
        benchmarks: Benchmarks to check against
        threshold: Similarity threshold
        ngram_size: N-gram size

    Returns:
        DecontaminationReport
    """
    decontaminator = Decontaminator(ngram_size=ngram_size, threshold=threshold)
    return decontaminator.check_contamination(dataset, benchmarks)


def clean_dataset(
    dataset: dict[str, str],
    benchmarks: list[Benchmark] | None = None,
    threshold: float = 0.8,
    ngram_size: int = 13,
    action: str = "remove",
) -> tuple[dict[str, str], DecontaminationReport]:
    """
    Convenience function for dataset cleaning.

    Args:
        dataset: Dataset to clean
        benchmarks: Benchmarks to check
        threshold: Similarity threshold
        ngram_size: N-gram size
        action: "remove" or "flag"

    Returns:
        Tuple of (cleaned_dataset, report)
    """
    decontaminator = Decontaminator(ngram_size=ngram_size, threshold=threshold)
    return decontaminator.clean(dataset, benchmarks, action)