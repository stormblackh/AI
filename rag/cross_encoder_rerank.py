"""
P4-T2: Cross-Encoder Reranking

Supports multiple reranking models:
- BGE-Reranker (BAAI/bge-reranker-base/v2)
- Cohere Rerank (via API)
- ColBERT (via FlagEmbedding)
- Custom sentence-transformers cross-encoders

Features batch inference for throughput optimization.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class RerankModelType(Enum):
    """Supported reranker model types."""

    BGE_RERANKER = "bge_reranker"
    COHERE_RERANK = "cohere_rerank"
    COLBERT = "colbert"
    SENTENCE_TRANSFORMER_CE = "sentence_transformer_ce"


@dataclass
class RerankConfig:
    """Configuration for CrossEncoderRerank."""

    # Model selection
    model_type: RerankModelType = RerankModelType.BGE_RERANKER
    model_name: str = "BAAI/bge-reranker-base"  # or "BAAI/bge-reranker-v2-m3"
    model_device: str = "cpu"  # "cuda", "mps", "cpu"

    # Cohere specific
    cohere_api_key: str | None = None
    cohere_model: str = "rerank-english-v3.0"

    # ColBERT specific
    colbert_model_name: str = "colbert-ir/colbertv2.0"

    # Inference settings
    batch_size: int = 32
    max_length: int = 512
    normalize_scores: bool = True

    # Rerank behavior
    default_top_k: int = 10
    return_documents: bool = True


@dataclass
class RerankResult:
    """Reranked result with score."""

    doc_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    rank: int = 0
    original_rank: int = 0


class CrossEncoderRerank:
    """
    Cross-encoder reranker supporting multiple backends.

    Usage:
        config = RerankConfig(model_type=RerankModelType.BGE_RERANKER)
        reranker = CrossEncoderRerank(config)
        results = reranker.rerank(query, candidates, top_k=5)
    """

    def __init__(self, config: RerankConfig | None = None):
        self.config = config or RerankConfig()
        self._model: Any = None
        self._cohere_client: Any = None
        self._initialized = False

    def _initialize(self) -> None:
        """Lazy initialize the reranker model."""
        if self._initialized:
            return

        if self.config.model_type == RerankModelType.BGE_RERANKER:
            self._init_bge_reranker()
        elif self.config.model_type == RerankModelType.COHERE_RERANK:
            self._init_cohere()
        elif self.config.model_type == RerankModelType.COLBERT:
            self._init_colbert()
        elif self.config.model_type == RerankModelType.SENTENCE_TRANSFORMER_CE:
            self._init_sentence_transformer_ce()

        self._initialized = True

    def _init_bge_reranker(self) -> None:
        """Initialize BGE-Reranker via FlagEmbedding."""
        try:
            from FlagEmbedding import FlagReranker

            logger.info(f"Loading BGE-Reranker: {self.config.model_name}")
            self._model = FlagReranker(
                self.config.model_name,
                use_fp16=True,
                device=self.config.model_device,
            )
        except ImportError:
            logger.warning("FlagEmbedding not installed, falling back to sentence-transformers")
            self._init_sentence_transformer_ce()

    def _init_cohere(self) -> None:
        """Initialize Cohere Rerank client."""
        try:
            import cohere

            api_key = self.config.cohere_api_key or os.getenv("COHERE_API_KEY")
            if not api_key:
                raise ValueError("Cohere API key not provided")

            self._cohere_client = cohere.Client(api_key)
            logger.info(f"Cohere Rerank initialized with model: {self.config.cohere_model}")
        except ImportError:
            raise ImportError("cohere package not installed. Install with: pip install cohere")

    def _init_colbert(self) -> None:
        """Initialize ColBERT via FlagEmbedding."""
        try:
            from FlagEmbedding import FlagColBERT

            logger.info(f"Loading ColBERT: {self.config.colbert_model_name}")
            self._model = FlagColBERT(
                self.config.colbert_model_name,
                use_fp16=True,
                device=self.config.model_device,
            )
        except ImportError:
            raise ImportError("FlagEmbedding not installed. Install with: pip install FlagEmbedding")

    def _init_sentence_transformer_ce(self) -> None:
        """Initialize sentence-transformers cross-encoder."""
        try:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading CrossEncoder: {self.config.model_name}")
            self._model = CrossEncoder(
                self.config.model_name,
                device=self.config.model_device,
                max_length=self.config.max_length,
            )
        except ImportError:
            raise ImportError("sentence-transformers not installed")

    def _prepare_pairs(self, query: str, candidates: list[dict[str, Any]]) -> list[list[str]]:
        """Prepare query-document pairs for cross-encoder."""
        return [[query, cand.get("content", "")] for cand in candidates]

    def _rerank_bge(self, query: str, candidates: list[dict[str, Any]]) -> np.ndarray:
        """Rerank using BGE-Reranker."""
        pairs = self._prepare_pairs(query, candidates)
        scores = self._model.compute_score(pairs, batch_size=self.config.batch_size)
        return np.array(scores, dtype=np.float32)

    def _rerank_cohere(self, query: str, candidates: list[dict[str, Any]]) -> np.ndarray:
        """Rerank using Cohere Rerank API."""
        documents = [cand.get("content", "") for cand in candidates]

        response = self._cohere_client.rerank(
            model=self.config.cohere_model,
            query=query,
            documents=documents,
            top_n=len(candidates),
            return_documents=False,
        )

        # Cohere returns results sorted by relevance, we need to map back to original order
        scores = np.zeros(len(candidates), dtype=np.float32)
        for result in response.results:
            scores[result.index] = result.relevance_score

        return scores

    def _rerank_colbert(self, query: str, candidates: list[dict[str, Any]]) -> np.ndarray:
        """Rerank using ColBERT."""
        documents = [cand.get("content", "") for cand in candidates]
        scores = self._model.score(
            [query] * len(documents),
            documents,
            batch_size=self.config.batch_size,
        )
        return np.array(scores, dtype=np.float32)

    def _rerank_sentence_transformer(self, query: str, candidates: list[dict[str, Any]]) -> np.ndarray:
        """Rerank using sentence-transformers CrossEncoder."""
        pairs = self._prepare_pairs(query, candidates)
        scores = self._model.predict(
            pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return scores.astype(np.float32)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[RerankResult]:
        """
        Rerank candidates using cross-encoder.

        Args:
            query: Search query
            candidates: List of candidate documents with 'id', 'content', 'metadata', 'rank'
            top_k: Number of top results to return

        Returns:
            List of RerankResult sorted by rerank score (descending)
        """
        if not candidates:
            return []

        self._initialize()
        top_k = top_k or self.config.default_top_k

        logger.debug(f"Reranking {len(candidates)} candidates with {self.config.model_type.value}")

        # Get rerank scores based on model type
        if self.config.model_type == RerankModelType.BGE_RERANKER:
            scores = self._rerank_bge(query, candidates)
        elif self.config.model_type == RerankModelType.COHERE_RERANK:
            scores = self._rerank_cohere(query, candidates)
        elif self.config.model_type == RerankModelType.COLBERT:
            scores = self._rerank_colbert(query, candidates)
        elif self.config.model_type == RerankModelType.SENTENCE_TRANSFORMER_CE:
            scores = self._rerank_sentence_transformer(query, candidates)
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")

        # Normalize scores if requested
        if self.config.normalize_scores and len(scores) > 1:
            min_score, max_score = scores.min(), scores.max()
            if max_score > min_score:
                scores = (scores - min_score) / (max_score - min_score)

        # Create results with scores
        results = []
        for i, (cand, score) in enumerate(zip(candidates, scores)):
            results.append(
                RerankResult(
                    doc_id=cand.get("id", f"doc_{i}"),
                    content=cand.get("content", ""),
                    metadata=cand.get("metadata", {}),
                    score=float(score),
                    rank=0,  # Will be set after sorting
                    original_rank=cand.get("rank", i),
                )
            )

        # Sort by score descending
        results.sort(key=lambda x: x.score, reverse=True)

        # Assign new ranks
        for rank, result in enumerate(results):
            result.rank = rank + 1

        return results[:top_k]

    def rerank_batch(
        self,
        queries: list[str],
        candidates_list: list[list[dict[str, Any]]],
        top_k: int | None = None,
    ) -> list[list[RerankResult]]:
        """
        Batch rerank multiple queries.

        Args:
            queries: List of queries
            candidates_list: List of candidate lists for each query
            top_k: Number of top results per query

        Returns:
            List of reranked results for each query
        """
        return [self.rerank(q, c, top_k) for q, c in zip(queries, candidates_list)]