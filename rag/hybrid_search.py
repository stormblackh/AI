"""
P4-T1: Hybrid Search - Dense + Sparse Fusion with Reciprocal Rank Fusion (RRF)

Combines dense embeddings (sentence-transformers: BGE/ColBERT) with sparse BM25
using RRF for robust retrieval across semantic and keyword matching.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchConfig:
    """Configuration for HybridSearch."""

    # Dense embedding model
    dense_model_name: str = "BAAI/bge-base-en-v1.5"  # or "colbert-ir/colbertv2.0"
    dense_device: str = "cpu"  # "cuda", "mps", "cpu"
    dense_batch_size: int = 32
    dense_normalize: bool = True

    # Sparse BM25
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # RRF fusion
    rrf_k: int = 60  # RRF constant (typical: 60)
    rrf_weight_dense: float = 1.0
    rrf_weight_sparse: float = 1.0

    # Index persistence
    index_path: str | None = None

    # Search defaults
    default_top_k: int = 10
    default_dense_top_k: int = 50
    default_sparse_top_k: int = 50


@dataclass
class SearchResult:
    """Unified search result."""

    doc_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    rank: int = 0


class HybridSearch:
    """
    Hybrid search combining dense embeddings and sparse BM25 with RRF fusion.

    Usage:
        config = HybridSearchConfig(dense_model_name="BAAI/bge-base-en-v1.5")
        search = HybridSearch(config)
        search.index(documents)  # documents: list[dict] with 'id', 'content', 'metadata'
        results = search.search("query", top_k=10)
    """

    def __init__(self, config: HybridSearchConfig | None = None):
        self.config = config or HybridSearchConfig()
        self._dense_model: SentenceTransformer | None = None
        self._bm25: BM25Okapi | None = None
        self._documents: list[dict[str, Any]] = []
        self._doc_ids: list[str] = []
        self._dense_embeddings: np.ndarray | None = None
        self._tokenized_corpus: list[list[str]] = []

    @property
    def dense_model(self) -> SentenceTransformer:
        """Lazy load dense model."""
        if self._dense_model is None:
            logger.info(f"Loading dense model: {self.config.dense_model_name}")
            self._dense_model = SentenceTransformer(
                self.config.dense_model_name, device=self.config.dense_device
            )
        return self._dense_model

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenization for BM25."""
        return text.lower().split()

    def index(self, documents: list[dict[str, Any]]) -> None:
        """
        Index documents for hybrid search.

        Args:
            documents: List of dicts with keys:
                - 'id': unique document identifier
                - 'content': text content to index
                - 'metadata': optional dict of metadata
        """
        if not documents:
            logger.warning("No documents provided for indexing")
            return

        logger.info(f"Indexing {len(documents)} documents...")

        # Store documents
        self._documents = documents
        self._doc_ids = [doc["id"] for doc in documents]
        contents = [doc["content"] for doc in documents]

        # Build sparse index (BM25)
        logger.info("Building BM25 index...")
        self._tokenized_corpus = [self._tokenize(content) for content in contents]
        self._bm25 = BM25Okapi(
            self._tokenized_corpus, k1=self.config.bm25_k1, b=self.config.bm25_b
        )

        # Build dense index
        logger.info("Building dense embeddings...")
        self._dense_embeddings = self.dense_model.encode(
            contents,
            batch_size=self.config.dense_batch_size,
            normalize_embeddings=self.config.dense_normalize,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        # Persist if path configured
        if self.config.index_path:
            self.save_index(self.config.index_path)

        logger.info("Indexing complete")

    def _dense_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Search using dense embeddings."""
        if self._dense_embeddings is None:
            return []

        query_embedding = self.dense_model.encode(
            [query],
            normalize_embeddings=self.config.dense_normalize,
            convert_to_numpy=True,
        )[0]

        # Cosine similarity (embeddings are normalized)
        scores = np.dot(self._dense_embeddings, query_embedding)
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def _sparse_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Search using BM25."""
        if self._bm25 is None:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def _rrf_fusion(
        self,
        dense_results: list[tuple[int, float]],
        sparse_results: list[tuple[int, float]],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """
        Reciprocal Rank Fusion (RRF) to combine dense and sparse results.

        RRF score = sum(weight / (k + rank)) for each result list
        """
        fused_scores: dict[int, float] = {}

        # Process dense results
        for rank, (doc_idx, _) in enumerate(dense_results):
            score = self.config.rrf_weight_dense / (self.config.rrf_k + rank + 1)
            fused_scores[doc_idx] = fused_scores.get(doc_idx, 0.0) + score

        # Process sparse results
        for rank, (doc_idx, _) in enumerate(sparse_results):
            score = self.config.rrf_weight_sparse / (self.config.rrf_k + rank + 1)
            fused_scores[doc_idx] = fused_scores.get(doc_idx, 0.0) + score

        # Sort by fused score
        sorted_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]

    def search(
        self,
        query: str,
        top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
    ) -> list[SearchResult]:
        """
        Hybrid search with RRF fusion.

        Args:
            query: Search query string
            top_k: Final number of results to return
            dense_top_k: Number of dense results to retrieve for fusion
            sparse_top_k: Number of sparse results to retrieve for fusion

        Returns:
            List of SearchResult objects sorted by fused score
        """
        top_k = top_k or self.config.default_top_k
        dense_top_k = dense_top_k or self.config.default_dense_top_k
        sparse_top_k = sparse_top_k or self.config.default_sparse_top_k

        if not self._documents:
            logger.warning("No documents indexed")
            return []

        # Retrieve from both indices
        dense_results = self._dense_search(query, dense_top_k)
        sparse_results = self._sparse_search(query, sparse_top_k)

        # Fuse with RRF
        fused_results = self._rrf_fusion(dense_results, sparse_results, top_k)

        # Build result objects
        results = []
        dense_scores = {idx: score for idx, score in dense_results}
        sparse_scores = {idx: score for idx, score in sparse_results}

        for rank, (doc_idx, fused_score) in enumerate(fused_results):
            doc = self._documents[doc_idx]
            results.append(
                SearchResult(
                    doc_id=doc["id"],
                    content=doc["content"],
                    metadata=doc.get("metadata", {}),
                    dense_score=dense_scores.get(doc_idx, 0.0),
                    sparse_score=sparse_scores.get(doc_idx, 0.0),
                    fused_score=fused_score,
                    rank=rank + 1,
                )
            )

        return results

    def save_index(self, path: str | Path) -> None:
        """Save index to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        index_data = {
            "documents": self._documents,
            "doc_ids": self._doc_ids,
            "tokenized_corpus": self._tokenized_corpus,
            "dense_embeddings": self._dense_embeddings,
            "config": self.config,
        }

        with open(path, "wb") as f:
            pickle.dump(index_data, f)

        logger.info(f"Index saved to {path}")

    @classmethod
    def load_index(cls, path: str | Path) -> HybridSearch:
        """Load index from disk."""
        with open(path, "rb") as f:
            index_data = pickle.load(f)

        config = index_data["config"]
        search = cls(config)

        search._documents = index_data["documents"]
        search._doc_ids = index_data["doc_ids"]
        search._tokenized_corpus = index_data["tokenized_corpus"]
        search._dense_embeddings = index_data["dense_embeddings"]

        # Rebuild BM25 from tokenized corpus
        search._bm25 = BM25Okapi(
            search._tokenized_corpus, k1=config.bm25_k1, b=config.bm25_b
        )

        logger.info(f"Index loaded from {path}")
        return search

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Retrieve a document by ID."""
        for doc in self._documents:
            if doc["id"] == doc_id:
                return doc
        return None

    def __len__(self) -> int:
        return len(self._documents)