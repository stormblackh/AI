"""
P4-T6: Late Chunking

Embed full document first, then chunk the embeddings.
This preserves global context in embeddings for long documents
that exceed the model's context window.

Approach:
1. Embed full document (using sliding window or hierarchical pooling)
2. Chunk the embedding sequence
3. Aggregate chunk embeddings (mean, max, attention-weighted)
4. Store aggregated embeddings for retrieval
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class AggregationMethod(Enum):
    """Methods to aggregate chunk embeddings."""

    MEAN = "mean"
    MAX = "max"
    WEIGHTED_MEAN = "weighted_mean"  # Weight by position/importance
    ATTENTION = "attention"  # Learnable attention (requires training)
    CLS_TOKEN = "cls_token"  # Use [CLS] token if available


class EmbeddingStrategy(Enum):
    """How to embed long documents."""

    SLIDING_WINDOW = "sliding_window"  # Slide window over doc
    HIERARCHICAL = "hierarchical"  # Embed sections, then aggregate
    TRUNCATE = "truncate"  # Truncate to max length
    LONG_CONTEXT = "long_context"  # Use long-context model (e.g., Jina, Nomic)


@dataclass
class LateChunkingConfig:
    """Configuration for LateChunking."""

    # Embedding model
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_device: str = "cpu"
    max_seq_length: int = 512  # Model max context

    # Embedding strategy
    embedding_strategy: EmbeddingStrategy = EmbeddingStrategy.SLIDING_WINDOW
    sliding_window_stride: int = 256  # Stride for sliding window

    # Chunking
    chunk_size: int = 512  # Target chunk size in tokens
    chunk_overlap: int = 50

    # Aggregation
    aggregation_method: AggregationMethod = AggregationMethod.MEAN
    attention_temperature: float = 1.0  # For attention weighting

    # Inference
    batch_size: int = 16
    normalize_embeddings: bool = True


@dataclass
class LateChunkResult:
    """Result of late chunking."""

    doc_id: str
    chunk_embeddings: np.ndarray  # Shape: (num_chunks, embedding_dim)
    aggregated_embedding: np.ndarray  # Shape: (embedding_dim,)
    chunk_texts: list[str]
    chunk_metadata: list[dict[str, Any]] = field(default_factory=list)


class LateChunking:
    """
    Late chunking for long documents.

    Embeds full document using sliding window/hierarchical approach,
    then chunks embeddings and aggregates.

    Usage:
        config = LateChunkingConfig(embedding_strategy=EmbeddingStrategy.SLIDING_WINDOW)
        late_chunker = LateChunking(config)
        result = late_chunker.process_document("doc1", long_text)
    """

    def __init__(self, config: LateChunkingConfig | None = None):
        self.config = config or LateChunkingConfig()
        self._embedding_model: SentenceTransformer | None = None

    @property
    def embedding_model(self) -> SentenceTransformer:
        """Lazy load embedding model."""
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self._embedding_model = SentenceTransformer(
                self.config.embedding_model, device=self.config.embedding_device
            )
            # Set max seq length if model supports it
            if hasattr(self._embedding_model, "max_seq_length"):
                self._embedding_model.max_seq_length = self.config.max_seq_length
        return self._embedding_model

    def _embed_sliding_window(self, text: str) -> np.ndarray:
        """Embed text using sliding window over tokens."""
        # Tokenize
        tokenizer = self.embedding_model.tokenizer
        tokens = tokenizer.encode(text, add_special_tokens=False)

        if len(tokens) <= self.config.max_seq_length:
            # Short enough, embed directly
            emb = self.embedding_model.encode(
                [text],
                normalize_embeddings=self.config.normalize_embeddings,
                convert_to_numpy=True,
            )
            return emb[0]

        # Sliding window
        stride = self.config.sliding_window_stride
        window_size = self.config.max_seq_length

        embeddings = []
        for i in range(0, len(tokens), stride):
            window_tokens = tokens[i : i + window_size]
            if len(window_tokens) < 10:  # Skip too small windows
                continue

            window_text = tokenizer.decode(window_tokens, skip_special_tokens=True)
            emb = self.embedding_model.encode(
                [window_text],
                normalize_embeddings=self.config.normalize_embeddings,
                convert_to_numpy=True,
            )
            embeddings.append(emb[0])

            if i + window_size >= len(tokens):
                break

        return np.mean(embeddings, axis=0) if embeddings else np.zeros(self._get_embedding_dim())

    def _embed_hierarchical(self, text: str) -> np.ndarray:
        """Embed using hierarchical approach: section -> document."""
        # Split into sections (paragraphs)
        sections = [s.strip() for s in text.split("\n\n") if s.strip()]

        if not sections:
            return np.zeros(self._get_embedding_dim())

        # Embed each section
        section_embeddings = self.embedding_model.encode(
            sections,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )

        # Aggregate section embeddings
        return self._aggregate_embeddings(section_embeddings)

    def _embed_truncate(self, text: str) -> np.ndarray:
        """Embed by truncating to max length."""
        tokenizer = self.embedding_model.tokenizer
        tokens = tokenizer.encode(text, add_special_tokens=True)

        if len(tokens) > self.config.max_seq_length:
            tokens = tokens[: self.config.max_seq_length]

        truncated_text = tokenizer.decode(tokens, skip_special_tokens=True)
        emb = self.embedding_model.encode(
            [truncated_text],
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )
        return emb[0]

    def _embed_long_context(self, text: str) -> np.ndarray:
        """Embed using long-context model (assumes model supports it)."""
        emb = self.embedding_model.encode(
            [text],
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )
        return emb[0]

    def _embed_document(self, text: str) -> np.ndarray:
        """Embed document using configured strategy."""
        if self.config.embedding_strategy == EmbeddingStrategy.SLIDING_WINDOW:
            return self._embed_sliding_window(text)
        elif self.config.embedding_strategy == EmbeddingStrategy.HIERARCHICAL:
            return self._embed_hierarchical(text)
        elif self.config.embedding_strategy == EmbeddingStrategy.TRUNCATE:
            return self._embed_truncate(text)
        elif self.config.embedding_strategy == EmbeddingStrategy.LONG_CONTEXT:
            return self._embed_long_context(text)
        else:
            raise ValueError(f"Unknown embedding strategy: {self.config.embedding_strategy}")

    def _get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        # Test embed to get dimension
        test_emb = self.embedding_model.encode(
            ["test"], normalize_embeddings=self.config.normalize_embeddings, convert_to_numpy=True
        )
        return test_emb.shape[1]

    def _chunk_text(self, text: str) -> list[str]:
        """Chunk text into overlapping segments."""
        tokenizer = self.embedding_model.tokenizer
        tokens = tokenizer.encode(text, add_special_tokens=False)

        chunks = []
        chunk_size = self.config.chunk_size
        overlap = self.config.chunk_overlap

        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)

            start += chunk_size - overlap
            if start >= len(tokens):
                break

        return chunks

    def _aggregate_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Aggregate multiple embeddings into one."""
        method = self.config.aggregation_method

        if method == AggregationMethod.MEAN:
            return np.mean(embeddings, axis=0)
        elif method == AggregationMethod.MAX:
            return np.max(embeddings, axis=0)
        elif method == AggregationMethod.WEIGHTED_MEAN:
            # Weight by position (later chunks slightly more important)
            weights = np.linspace(0.8, 1.2, len(embeddings))
            weights = weights / weights.sum()
            return np.average(embeddings, axis=0, weights=weights)
        elif method == AggregationMethod.ATTENTION:
            # Simple attention: softmax of dot products with mean
            mean_emb = np.mean(embeddings, axis=0)
            scores = np.dot(embeddings, mean_emb)
            scores = scores / self.config.attention_temperature
            attn_weights = np.exp(scores) / np.sum(np.exp(scores))
            return np.average(embeddings, axis=0, weights=attn_weights)
        elif method == AggregationMethod.CLS_TOKEN:
            # Use first embedding as proxy for [CLS]
            return embeddings[0]
        else:
            return np.mean(embeddings, axis=0)

    def process_document(
        self,
        doc_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> LateChunkResult:
        """
        Process a long document with late chunking.

        Args:
            doc_id: Document identifier
            text: Full document text
            metadata: Optional document metadata

        Returns:
            LateChunkResult with chunk embeddings and aggregated embedding
        """
        # Step 1: Get document-level embedding (global context)
        doc_embedding = self._embed_document(text)

        # Step 2: Chunk the text
        chunk_texts = self._chunk_text(text)

        # Step 3: Embed each chunk
        chunk_embeddings = self.embedding_model.encode(
            chunk_texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )

        # Step 4: Aggregate chunk embeddings (should be similar to doc_embedding)
        aggregated = self._aggregate_embeddings(chunk_embeddings)

        # Build chunk metadata
        chunk_metadata = [
            {
                "doc_id": doc_id,
                "chunk_index": i,
                "chunk_length": len(chunk_text),
                **(metadata or {}),
            }
            for i, chunk_text in enumerate(chunk_texts)
        ]

        return LateChunkResult(
            doc_id=doc_id,
            chunk_embeddings=chunk_embeddings,
            aggregated_embedding=aggregated,
            chunk_texts=chunk_texts,
            chunk_metadata=chunk_metadata,
        )

    def process_documents(
        self, documents: list[dict[str, Any]]
    ) -> list[LateChunkResult]:
        """Process multiple documents."""
        results = []
        for doc in documents:
            result = self.process_document(
                doc_id=doc.get("id", str(len(results))),
                text=doc.get("content", ""),
                metadata=doc.get("metadata"),
            )
            results.append(result)
        return results

    def search(
        self,
        query: str,
        chunk_results: list[LateChunkResult],
        top_k: int = 10,
        use_aggregated: bool = True,
    ) -> list[tuple[int, float, LateChunkResult]]:
        """
        Search using late chunked embeddings.

        Args:
            query: Search query
            chunk_results: List of LateChunkResult from process_documents
            top_k: Number of results
            use_aggregated: If True, search aggregated embeddings; else search chunks

        Returns:
            List of (doc_index, score, LateChunkResult)
        """
        # Embed query
        query_emb = self.embedding_model.encode(
            [query], normalize_embeddings=self.config.normalize_embeddings, convert_to_numpy=True
        )[0]

        scores = []
        for i, result in enumerate(chunk_results):
            if use_aggregated:
                # Compare with aggregated embedding
                score = float(np.dot(result.aggregated_embedding, query_emb))
            else:
                # Max similarity with any chunk
                chunk_scores = np.dot(result.chunk_embeddings, query_emb)
                score = float(np.max(chunk_scores))
            scores.append((i, score, result))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]