"""
P14-T3: MinHash/LSH Deduplication

Near-duplicate detection for datasets and context using MinHash + LSH (datasketch).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from datasketch import MinHash, MinHashLSH


@dataclass
class DuplicatePair:
    """Represents a pair of near-duplicate documents."""
    doc_id_1: str
    doc_id_2: str
    similarity: float
    method: str = "minhash_lsh"

    def __lt__(self, other: DuplicatePair) -> bool:
        return self.similarity > other.similarity  # Sort descending


@dataclass
class DeduplicationReport:
    """Report of deduplication results."""
    total_documents: int
    duplicate_pairs: list[DuplicatePair]
    unique_documents: int
    removed_count: int
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_documents": self.total_documents,
            "duplicate_pairs": [
                {"doc_id_1": p.doc_id_1, "doc_id_2": p.doc_id_2, "similarity": p.similarity}
                for p in self.duplicate_pairs
            ],
            "unique_documents": self.unique_documents,
            "removed_count": self.removed_count,
            "threshold": self.threshold,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class Deduplicator:
    """
    MinHash + LSH based near-duplicate detection.

    Uses datasketch for efficient similarity search.
    Supports both character n-grams and word n-grams.
    """

    def __init__(
        self,
        num_perm: int = 128,
        ngram_size: int = 5,
        use_word_ngrams: bool = False,
        threshold: float = 0.8,
        lsh_params: dict[str, Any] | None = None,
    ):
        """
        Initialize deduplicator.

        Args:
            num_perm: Number of permutations for MinHash (higher = more accurate, slower)
            ngram_size: Size of n-grams (char or word)
            use_word_ngrams: If True, use word n-grams; else char n-grams
            threshold: Jaccard similarity threshold for duplicates (0-1)
            lsh_params: Additional LSH parameters (e.g., {"weights": (0.5, 0.5)})
        """
        self.num_perm = num_perm
        self.ngram_size = ngram_size
        self.use_word_ngrams = use_word_ngrams
        self.threshold = threshold

        # LSH index
        self._lsh = MinHashLSH(
            threshold=threshold,
            num_perm=num_perm,
            **(lsh_params or {}),
        )

        # Storage
        self._documents: dict[str, str] = {}  # doc_id -> text
        self._minhashes: dict[str, MinHash] = {}  # doc_id -> MinHash
        self._metadata: dict[str, dict] = {}  # doc_id -> metadata

    def _get_ngrams(self, text: str) -> set[str]:
        """Extract n-grams from text."""
        # Normalize: lowercase, remove extra whitespace
        text = re.sub(r"\s+", " ", text.lower().strip())

        if self.use_word_ngrams:
            words = text.split()
            ngrams = set()
            for i in range(len(words) - self.ngram_size + 1):
                ngrams.add(" ".join(words[i:i + self.ngram_size]))
            return ngrams
        else:
            # Character n-grams
            ngrams = set()
            for i in range(len(text) - self.ngram_size + 1):
                ngrams.add(text[i:i + self.ngram_size])
            return ngrams

    def _compute_minhash(self, text: str) -> MinHash:
        """Compute MinHash for text."""
        minhash = MinHash(num_perm=self.num_perm)
        ngrams = self._get_ngrams(text)
        for ngram in ngrams:
            # Hash ngram to 64-bit integer
            h = hashlib.md5(ngram.encode()).digest()
            # Use first 8 bytes as 64-bit int
            minhash.update(h[:8])
        return minhash

    def add(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        """
        Add a document to the deduplicator.

        Args:
            doc_id: Unique document identifier
            text: Document text content
            metadata: Optional metadata dict
        """
        if doc_id in self._documents:
            raise ValueError(f"Document {doc_id} already exists")

        self._documents[doc_id] = text
        self._metadata[doc_id] = metadata or {}

        # Compute and store MinHash
        minhash = self._compute_minhash(text)
        self._minhashes[doc_id] = minhash

        # Add to LSH index
        self._lsh.insert(doc_id, minhash)

    def add_batch(self, documents: dict[str, str], metadata: dict[str, dict] | None = None) -> None:
        """
        Add multiple documents at once.

        Args:
            documents: Dict mapping doc_id -> text
            metadata: Optional dict mapping doc_id -> metadata
        """
        metadata = metadata or {}
        for doc_id, text in documents.items():
            self.add(doc_id, text, metadata.get(doc_id))

    def find_duplicates(self, threshold: float | None = None) -> list[DuplicatePair]:
        """
        Find all near-duplicate pairs above threshold.

        Args:
            threshold: Override default threshold

        Returns:
            List of DuplicatePair sorted by similarity (descending)
        """
        threshold = threshold or self.threshold
        pairs = []

        for doc_id, minhash in self._minhashes.items():
            # Query LSH for similar documents
            similar = self._lsh.query(minhash)
            for other_id in similar:
                if other_id == doc_id:
                    continue
                # Ensure consistent ordering
                id1, id2 = sorted([doc_id, other_id])
                # Compute actual Jaccard similarity
                similarity = minhash.jaccard(self._minhashes[other_id])
                if similarity >= threshold:
                    pairs.append(DuplicatePair(id1, id2, similarity))

        # Deduplicate pairs (each pair appears twice)
        seen = set()
        unique_pairs = []
        for pair in pairs:
            key = (pair.doc_id_1, pair.doc_id_2)
            if key not in seen:
                seen.add(key)
                unique_pairs.append(pair)

        return sorted(unique_pairs)

    def find_duplicates_for(self, doc_id: str, threshold: float | None = None) -> list[DuplicatePair]:
        """
        Find duplicates for a specific document.

        Args:
            doc_id: Document to find duplicates for
            threshold: Override default threshold

        Returns:
            List of DuplicatePair
        """
        if doc_id not in self._minhashes:
            return []

        threshold = threshold or self.threshold
        minhash = self._minhashes[doc_id]
        similar = self._lsh.query(minhash)

        pairs = []
        for other_id in similar:
            if other_id == doc_id:
                continue
            similarity = minhash.jaccard(self._minhashes[other_id])
            if similarity >= threshold:
                id1, id2 = sorted([doc_id, other_id])
                pairs.append(DuplicatePair(id1, id2, similarity))

        return sorted(pairs)

    def remove_duplicates(
        self,
        threshold: float | None = None,
        keep_strategy: str = "first",
    ) -> DeduplicationReport:
        """
        Remove near-duplicate documents.

        Args:
            threshold: Override default threshold
            keep_strategy: "first" (keep first seen), "longest" (keep longest),
                          "shortest" (keep shortest), "random"

        Returns:
            DeduplicationReport with statistics
        """
        threshold = threshold or self.threshold
        pairs = self.find_duplicates(threshold)

        # Build duplicate groups
        from collections import defaultdict
        groups = defaultdict(set)
        for pair in pairs:
            groups[pair.doc_id_1].add(pair.doc_id_2)
            groups[pair.doc_id_2].add(pair.doc_id_1)

        # Find connected components (duplicate clusters)
        visited = set()
        clusters = []

        for doc_id in groups:
            if doc_id in visited:
                continue
            cluster = set()
            stack = [doc_id]
            while stack:
                current = stack.pop()
                if current in visited:
                    continue
                visited.add(current)
                cluster.add(current)
                stack.extend(groups[current] - visited)
            clusters.append(cluster)

        # Decide which to keep in each cluster
        to_remove = set()
        for cluster in clusters:
            docs = list(cluster)
            if keep_strategy == "first":
                # Keep the one added first (first in insertion order)
                keep = min(docs, key=lambda d: list(self._documents.keys()).index(d))
            elif keep_strategy == "longest":
                keep = max(docs, key=lambda d: len(self._documents[d]))
            elif keep_strategy == "shortest":
                keep = min(docs, key=lambda d: len(self._documents[d]))
            elif keep_strategy == "random":
                import random
                keep = random.choice(docs)
            else:
                raise ValueError(f"Unknown keep_strategy: {keep_strategy}")

            for doc_id in docs:
                if doc_id != keep:
                    to_remove.add(doc_id)

        # Remove from storage
        for doc_id in to_remove:
            del self._documents[doc_id]
            del self._minhashes[doc_id]
            del self._metadata[doc_id]
            # Note: LSH doesn't support removal easily, so we rebuild if needed

        # Rebuild LSH if we removed items
        if to_remove:
            self._rebuild_lsh()

        report = DeduplicationReport(
            total_documents=len(self._documents) + len(to_remove),
            duplicate_pairs=pairs,
            unique_documents=len(self._documents),
            removed_count=len(to_remove),
            threshold=threshold,
        )

        return report

    def _rebuild_lsh(self) -> None:
        """Rebuild LSH index from current documents."""
        self._lsh = MinHashLSH(
            threshold=self.threshold,
            num_perm=self.num_perm,
        )
        for doc_id, minhash in self._minhashes.items():
            self._lsh.insert(doc_id, minhash)

    def get_document(self, doc_id: str) -> str | None:
        """Get document text by ID."""
        return self._documents.get(doc_id)

    def get_all_documents(self) -> dict[str, str]:
        """Get all remaining documents."""
        return self._documents.copy()

    def clear(self) -> None:
        """Clear all documents."""
        self._documents.clear()
        self._minhashes.clear()
        self._metadata.clear()
        self._lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)

    def __len__(self) -> int:
        return len(self._documents)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._documents


def deduplicate(
    documents: dict[str, str],
    threshold: float = 0.8,
    num_perm: int = 128,
    ngram_size: int = 5,
    use_word_ngrams: bool = False,
    keep_strategy: str = "first",
) -> tuple[dict[str, str], DeduplicationReport]:
    """
    Convenience function for one-shot deduplication.

    Args:
        documents: Dict mapping doc_id -> text
        threshold: Jaccard similarity threshold
        num_perm: MinHash permutations
        ngram_size: N-gram size
        use_word_ngrams: Use word n-grams instead of char
        keep_strategy: Which duplicate to keep

    Returns:
        Tuple of (deduplicated_documents, report)
    """
    deduplicator = Deduplicator(
        num_perm=num_perm,
        ngram_size=ngram_size,
        use_word_ngrams=use_word_ngrams,
        threshold=threshold,
    )
    deduplicator.add_batch(documents)
    report = deduplicator.remove_duplicates(threshold=threshold, keep_strategy=keep_strategy)
    return deduplicator.get_all_documents(), report