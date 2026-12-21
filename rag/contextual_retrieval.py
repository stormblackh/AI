"""
P4-T9: Contextual Retrieval - Contextual Embeddings

Implements Anthropic-style contextual embeddings where each chunk is embedded
with its surrounding document context, improving retrieval precision.

Approach:
1. For each chunk, prepend/append document-level context
2. Embed the contextualized chunk
3. Store both chunk embedding and context for retrieval
4. At query time, embed query with same context pattern
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class ContextPosition(Enum):
    """Where to place context relative to chunk."""

    PREFIX = "prefix"  # Context before chunk
    SUFFIX = "suffix"  # Context after chunk
    BOTH = "both"  # Context before and after
    SURROUND = "surround"  # Full document context


class ContextSource(Enum):
    """Source of contextual information."""

    DOCUMENT_SUMMARY = "document_summary"  # LLM-generated summary
    DOCUMENT_TITLE = "document_title"  # Document title/heading
    PREVIOUS_CHUNKS = "previous_chunks"  # Previous N chunks
    NEXT_CHUNKS = "next_chunks"  # Next N chunks
    FULL_DOCUMENT = "full_document"  # Entire document (truncated)
    CUSTOM = "custom"  # User-provided context


@dataclass
class ContextualConfig:
    """Configuration for ContextualRetrieval."""

    # Embedding model
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_device: str = "cpu"
    normalize_embeddings: bool = True
    batch_size: int = 32

    # Context settings
    context_position: ContextPosition = ContextPosition.PREFIX
    context_sources: list[ContextSource] = field(
        default_factory=lambda: [
            ContextSource.DOCUMENT_SUMMARY,
            ContextSource.PREVIOUS_CHUNKS,
        ]
    )
    max_context_length: int = 500  # Max context characters
    num_previous_chunks: int = 1
    num_next_chunks: int = 1

    # Summarization (for document summary context)
    summarizer_model: str | None = None  # LLM for generating summaries
    summarizer_prompt: str | None = None

    # Retrieval
    default_top_k: int = 10


@dataclass
class ContextualChunk:
    """Chunk with contextual embedding."""

    id: str
    doc_id: str
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    # Context
    context: str = ""
    contextualized_content: str = ""

    # Embeddings
    embedding: np.ndarray | None = None
    context_embedding: np.ndarray | None = None  # Embedding of context only

    # For retrieval
    score: float = 0.0
    rank: int = 0


@dataclass
class ContextualDocument:
    """Document with contextual chunks."""

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunks: list[ContextualChunk] = field(default_factory=list)
    summary: str = ""


class ContextualRetrieval:
    """
    Contextual retrieval with document-aware embeddings.

    Usage:
        config = ContextualConfig(context_sources=[ContextSource.DOCUMENT_SUMMARY, ContextSource.PREVIOUS_CHUNKS])
        retriever = ContextualRetrieval(config)
        retriever.add_documents(documents)
        results = retriever.search("query", top_k=5)
    """

    def __init__(self, config: ContextualConfig | None = None):
        self.config = config or ContextualConfig()
        self._embedding_model: SentenceTransformer | None = None
        self._summarizer: Any = None
        self._documents: dict[str, ContextualDocument] = {}
        self._all_chunks: list[ContextualChunk] = []
        self._chunk_embeddings: np.ndarray | None = None

    @property
    def embedding_model(self) -> SentenceTransformer:
        """Lazy load embedding model."""
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self._embedding_model = SentenceTransformer(
                self.config.embedding_model, device=self.config.embedding_device
            )
        return self._embedding_model

    def _get_summarizer(self) -> Any:
        """Get or create summarizer."""
        if self._summarizer is not None:
            return self._summarizer

        if self.config.summarizer_model:
            # Would initialize LLM here (OpenAI, Anthropic, etc.)
            # Placeholder for now
            logger.warning("Summarizer model configured but not implemented")
        return None

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """
        Add documents and create contextual chunks.

        Args:
            documents: List of dicts with 'content', 'metadata', optional 'id'
        """
        logger.info(f"Adding {len(documents)} documents with contextual embeddings...")

        new_chunks = []

        for doc_data in documents:
            content = doc_data.get("content", "")
            metadata = doc_data.get("metadata", {})
            doc_id = doc_data.get("id", str(uuid.uuid4()))

            # Create document object
            doc = ContextualDocument(
                id=doc_id,
                content=content,
                metadata=metadata,
            )

            # Generate document summary if needed
            if ContextSource.DOCUMENT_SUMMARY in self.config.context_sources:
                doc.summary = self._generate_summary(content)

            # Chunk document
            chunks = self._chunk_document(doc)

            # Build context for each chunk
            for i, chunk in enumerate(chunks):
                chunk.context = self._build_context(doc, chunks, i)
                chunk.contextualized_content = self._contextualize(chunk)

            # Embed chunks
            self._embed_chunks(chunks)

            doc.chunks = chunks
            self._documents[doc_id] = doc
            new_chunks.extend(chunks)

        # Update global chunk list and embeddings
        self._all_chunks.extend(new_chunks)
        self._rebuild_embeddings()

        logger.info(f"Added {len(new_chunks)} contextual chunks")

    def _generate_summary(self, content: str) -> str:
        """Generate document summary (placeholder - would use LLM)."""
        # In production, use LLM to generate summary
        # For now, use first 500 chars as pseudo-summary
        return content[:500] + ("..." if len(content) > 500 else "")

    def _chunk_document(self, doc: ContextualDocument) -> list[ContextualChunk]:
        """Split document into chunks."""
        # Simple chunking by paragraphs/sections
        # Could use ASTChunker for code, or more sophisticated chunking
        paragraphs = [p.strip() for p in doc.content.split("\n\n") if p.strip()]

        chunks = []
        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            if len(current_chunk) + len(para) > 1000 and current_chunk:  # Max chunk size
                chunks.append(
                    ContextualChunk(
                        id=f"{doc.id}_chunk_{chunk_index}",
                        doc_id=doc.id,
                        content=current_chunk.strip(),
                        chunk_index=chunk_index,
                        metadata=doc.metadata.copy(),
                    )
                )
                chunk_index += 1
                current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para

        if current_chunk:
            chunks.append(
                ContextualChunk(
                    id=f"{doc.id}_chunk_{chunk_index}",
                    doc_id=doc.id,
                    content=current_chunk.strip(),
                    chunk_index=chunk_index,
                    metadata=doc.metadata.copy(),
                )
            )

        return chunks

    def _build_context(
        self, doc: ContextualDocument, chunks: list[ContextualChunk], chunk_index: int
    ) -> str:
        """Build context for a chunk from various sources."""
        context_parts = []

        for source in self.config.context_sources:
            if source == ContextSource.DOCUMENT_SUMMARY and doc.summary:
                context_parts.append(f"Document summary: {doc.summary[: self.config.max_context_length]}")

            elif source == ContextSource.DOCUMENT_TITLE:
                title = doc.metadata.get("title", doc.metadata.get("source", "Unknown"))
                context_parts.append(f"Document: {title}")

            elif source == ContextSource.PREVIOUS_CHUNKS:
                start = max(0, chunk_index - self.config.num_previous_chunks)
                for i in range(start, chunk_index):
                    context_parts.append(f"Previous: {chunks[i].content[:200]}")

            elif source == ContextSource.NEXT_CHUNKS:
                end = min(len(chunks), chunk_index + 1 + self.config.num_next_chunks)
                for i in range(chunk_index + 1, end):
                    context_parts.append(f"Next: {chunks[i].content[:200]}")

            elif source == ContextSource.FULL_DOCUMENT:
                context_parts.append(f"Full document: {doc.content[: self.config.max_context_length]}")

            elif source == ContextSource.CUSTOM:
                custom = doc.metadata.get("custom_context", "")
                if custom:
                    context_parts.append(custom[: self.config.max_context_length])

        return "\n".join(context_parts)

    def _contextualize(self, chunk: ContextualChunk) -> str:
        """Combine chunk with context based on position."""
        pos = self.config.context_position

        if pos == ContextPosition.PREFIX:
            return f"{chunk.context}\n\n{chunk.content}" if chunk.context else chunk.content
        elif pos == ContextPosition.SUFFIX:
            return f"{chunk.content}\n\n{chunk.context}" if chunk.context else chunk.content
        elif pos == ContextPosition.BOTH:
            # Split context in half
            ctx = chunk.context
            half = len(ctx) // 2
            return f"{ctx[:half]}\n\n{chunk.content}\n\n{ctx[half:]}"
        elif pos == ContextPosition.SURROUND:
            return f"Context: {chunk.context}\n\nChunk: {chunk.content}"
        else:
            return chunk.content

    def _embed_chunks(self, chunks: list[ContextualChunk]) -> None:
        """Generate embeddings for contextualized chunks."""
        if not chunks:
            return

        texts = [c.contextualized_content for c in chunks]

        embeddings = self.embedding_model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )

        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb

        # Also embed context only (for potential separate use)
        context_texts = [c.context for c in chunks if c.context]
        if context_texts:
            context_embeddings = self.embedding_model.encode(
                context_texts,
                batch_size=self.config.batch_size,
                normalize_embeddings=self.config.normalize_embeddings,
                convert_to_numpy=True,
            )
            ctx_idx = 0
            for chunk in chunks:
                if chunk.context:
                    chunk.context_embedding = context_embeddings[ctx_idx]
                    ctx_idx += 1

    def _rebuild_embeddings(self) -> None:
        """Rebuild global embeddings matrix."""
        if not self._all_chunks:
            self._chunk_embeddings = None
            return

        embeddings = []
        for chunk in self._all_chunks:
            if chunk.embedding is not None:
                embeddings.append(chunk.embedding)
            else:
                # Should not happen
                emb = self.embedding_model.encode(
                    [chunk.contextualized_content],
                    normalize_embeddings=self.config.normalize_embeddings,
                    convert_to_numpy=True,
                )[0]
                chunk.embedding = emb
                embeddings.append(emb)

        self._chunk_embeddings = np.vstack(embeddings)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[ContextualChunk]:
        """
        Search with contextual embeddings.

        Args:
            query: Search query
            top_k: Number of results
            filter_metadata: Optional metadata filter

        Returns:
            List of ContextualChunk sorted by relevance
        """
        top_k = top_k or self.config.default_top_k

        if not self._all_chunks or self._chunk_embeddings is None:
            logger.warning("No documents indexed")
            return []

        # Contextualize query (same pattern as chunks)
        query_context = self._contextualize_query(query)
        query_emb = self.embedding_model.encode(
            [query_context],
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )[0]

        # Compute similarities
        scores = np.dot(self._chunk_embeddings, query_emb)

        # Apply metadata filter if provided
        if filter_metadata:
            mask = np.ones(len(self._all_chunks), dtype=bool)
            for i, chunk in enumerate(self._all_chunks):
                for key, value in filter_metadata.items():
                    if chunk.metadata.get(key) != value:
                        mask[i] = False
                        break
            scores = np.where(mask, scores, -1.0)

        # Get top-k
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for rank, idx in enumerate(top_indices):
            chunk = self._all_chunks[idx]
            chunk.score = float(scores[idx])
            chunk.rank = rank + 1
            results.append(chunk)

        return results

    def _contextualize_query(self, query: str) -> str:
        """Apply same contextualization to query."""
        # For query, we don't have document context, so use a generic prefix
        # In practice, could use query expansion or HyDE here
        return f"Query: {query}"

    def get_document(self, doc_id: str) -> ContextualDocument | None:
        """Get document by ID."""
        return self._documents.get(doc_id)

    def get_chunks_for_document(self, doc_id: str) -> list[ContextualChunk]:
        """Get all chunks for a document."""
        doc = self._documents.get(doc_id)
        return doc.chunks if doc else []

    def __len__(self) -> int:
        return len(self._all_chunks)