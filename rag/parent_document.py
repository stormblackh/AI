"""
P4-T5: Parent-Document Retriever (Small-to-Big)

Implements the parent-document retrieval pattern:
1. Split documents into small chunks (children) for embedding
2. Retrieve relevant child chunks
3. Expand to parent documents for context

This allows precise retrieval with large context for generation.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@dataclass
class ParentDocumentConfig:
    """Configuration for ParentDocumentRetriever."""

    # Child chunk settings
    child_chunk_size: int = 400  # tokens/characters
    child_chunk_overlap: int = 50
    child_embedding_model: str = "BAAI/bge-base-en-v1.5"
    child_embedding_device: str = "cpu"

    # Parent document settings
    parent_chunk_size: int = 2000  # Larger context for generation
    parent_chunk_overlap: int = 200

    # Retrieval settings
    child_top_k: int = 20  # Retrieve more children
    parent_top_k: int = 5  # Return fewer parents
    min_children_per_parent: int = 1  # Min children to trigger parent return

    # Embedding settings
    normalize_embeddings: bool = True
    batch_size: int = 32

    # Storage
    store_parent_embeddings: bool = False  # Only store child embeddings


@dataclass
class ParentDocument:
    """Parent document with child chunks."""

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    children: list["ChildChunk"] = field(default_factory=list)

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())


@dataclass
class ChildChunk:
    """Child chunk belonging to a parent."""

    id: str
    parent_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None
    start_idx: int = 0
    end_idx: int = 0


@dataclass
class RetrievalResult:
    """Retrieval result with parent expansion."""

    parent_doc: ParentDocument
    matched_children: list[ChildChunk]
    child_scores: list[float]
    parent_score: float
    rank: int = 0


class ParentDocumentRetriever:
    """
    Parent-Document retriever implementing small-to-big retrieval.

    Usage:
        config = ParentDocumentConfig(child_chunk_size=400, parent_chunk_size=2000)
        retriever = ParentDocumentRetriever(config)
        retriever.add_documents(documents)  # List of dicts with 'content', 'metadata'
        results = retriever.retrieve("query", top_k=5)
    """

    def __init__(self, config: ParentDocumentConfig | None = None):
        self.config = config or ParentDocumentConfig()
        self._embedding_model: SentenceTransformer | None = None
        self._parent_docs: dict[str, ParentDocument] = {}
        self._child_chunks: list[ChildChunk] = []
        self._child_embeddings: np.ndarray | None = None
        self._child_to_parent: dict[str, str] = {}  # child_id -> parent_id

    @property
    def embedding_model(self) -> SentenceTransformer:
        """Lazy load embedding model."""
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.config.child_embedding_model}")
            self._embedding_model = SentenceTransformer(
                self.config.child_embedding_model, device=self.config.child_embedding_device
            )
        return self._embedding_model

    def _split_into_children(self, content: str, parent_id: str) -> list[ChildChunk]:
        """Split parent content into child chunks."""
        chunks = []
        chunk_size = self.config.child_chunk_size
        overlap = self.config.child_chunk_overlap

        # Simple character-based splitting (can be improved with token-based)
        start = 0
        chunk_index = 0

        while start < len(content):
            end = min(start + chunk_size, len(content))

            # Try to break at sentence boundary
            if end < len(content):
                # Look for sentence end within last 100 chars
                search_start = max(start, end - 100)
                for i in range(end - 1, search_start - 1, -1):
                    if content[i] in ".!?\n":
                        end = i + 1
                        break

            chunk_content = content[start:end].strip()
            if chunk_content:
                chunk = ChildChunk(
                    id=f"{parent_id}_child_{chunk_index}",
                    parent_id=parent_id,
                    content=chunk_content,
                    start_idx=start,
                    end_idx=end,
                )
                chunks.append(chunk)
                chunk_index += 1

            start = end - overlap
            if start >= len(content):
                break

        return chunks

    def _split_into_parents(self, content: str) -> list[str]:
        """Split large document into parent chunks."""
        chunks = []
        chunk_size = self.config.parent_chunk_size
        overlap = self.config.parent_chunk_overlap

        start = 0
        while start < len(content):
            end = min(start + chunk_size, len(content))

            # Try to break at paragraph boundary
            if end < len(content):
                search_start = max(start, end - 200)
                for i in range(end - 1, search_start - 1, -1):
                    if content[i : i + 2] == "\n\n":
                        end = i + 2
                        break

            chunk_content = content[start:end].strip()
            if chunk_content:
                chunks.append(chunk_content)

            start = end - overlap
            if start >= len(content):
                break

        return chunks

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """
        Add documents to the retriever.

        Args:
            documents: List of dicts with 'content' (str) and 'metadata' (dict)
        """
        logger.info(f"Adding {len(documents)} documents...")

        new_parents: list[ParentDocument] = []
        new_children: list[ChildChunk] = []

        for doc in documents:
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})

            # Split into parent chunks if large
            parent_contents = self._split_into_parents(content)

            for i, parent_content in enumerate(parent_contents):
                parent_id = metadata.get("id", str(uuid.uuid4()))
                if len(parent_contents) > 1:
                    parent_id = f"{parent_id}_part{i}"

                parent = ParentDocument(
                    id=parent_id,
                    content=parent_content,
                    metadata={**metadata, "parent_part": i, "total_parts": len(parent_contents)},
                )

                # Split parent into children
                children = self._split_into_children(parent_content, parent_id)
                parent.children = children

                new_parents.append(parent)
                new_children.extend(children)

        # Embed all new children
        if new_children:
            child_contents = [c.content for c in new_children]
            embeddings = self.embedding_model.encode(
                child_contents,
                batch_size=self.config.batch_size,
                normalize_embeddings=self.config.normalize_embeddings,
                show_progress_bar=True,
                convert_to_numpy=True,
            )

            for child, emb in zip(new_children, embeddings):
                child.embedding = emb

        # Store
        for parent in new_parents:
            self._parent_docs[parent.id] = parent
            for child in parent.children:
                self._child_chunks.append(child)
                self._child_to_parent[child.id] = parent.id

        # Rebuild embedding matrix
        self._rebuild_embeddings()

        logger.info(f"Added {len(new_parents)} parent docs, {len(new_children)} child chunks")

    def _rebuild_embeddings(self) -> None:
        """Rebuild child embeddings matrix."""
        if not self._child_chunks:
            self._child_embeddings = None
            return

        embeddings = []
        for child in self._child_chunks:
            if child.embedding is not None:
                embeddings.append(child.embedding)
            else:
                # Should not happen, but handle gracefully
                emb = self.embedding_model.encode(
                    [child.content], normalize_embeddings=self.config.normalize_embeddings
                )[0]
                child.embedding = emb
                embeddings.append(emb)

        self._child_embeddings = np.vstack(embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        child_top_k: int | None = None,
        parent_top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve parent documents via child chunk search.

        Args:
            query: Search query
            top_k: Final number of parent documents to return
            child_top_k: Number of child chunks to retrieve
            parent_top_k: Number of parent documents to return

        Returns:
            List of RetrievalResult with parent documents and matched children
        """
        top_k = top_k or self.config.parent_top_k
        child_top_k = child_top_k or self.config.child_top_k
        parent_top_k = parent_top_k or self.config.parent_top_k

        if not self._child_chunks or self._child_embeddings is None:
            logger.warning("No documents indexed")
            return []

        # Embed query
        query_embedding = self.embedding_model.encode(
            [query], normalize_embeddings=self.config.normalize_embeddings, convert_to_numpy=True
        )[0]

        # Search child chunks
        scores = np.dot(self._child_embeddings, query_embedding)
        top_child_indices = np.argpartition(scores, -child_top_k)[-child_top_k:]
        top_child_indices = top_child_indices[np.argsort(scores[top_child_indices])[::-1]]

        # Group by parent
        parent_children: dict[str, list[tuple[ChildChunk, float]]] = {}

        for idx in top_child_indices:
            child = self._child_chunks[idx]
            parent_id = self._child_to_parent[child.id]
            score = float(scores[idx])

            if parent_id not in parent_children:
                parent_children[parent_id] = []
            parent_children[parent_id].append((child, score))

        # Filter parents with minimum children
        filtered_parents = {
            pid: children
            for pid, children in parent_children.items()
            if len(children) >= self.config.min_children_per_parent
        }

        # Score parents (max or mean of child scores)
        parent_scores = []
        for parent_id, children in filtered_parents.items():
            child_scores = [s for _, s in children]
            # Use max score as parent score (can be mean, weighted, etc.)
            parent_score = max(child_scores)
            parent_scores.append((parent_id, parent_score, children))

        # Sort by parent score
        parent_scores.sort(key=lambda x: x[1], reverse=True)

        # Build results
        results = []
        for rank, (parent_id, parent_score, children) in enumerate(parent_scores[:parent_top_k]):
            parent_doc = self._parent_docs[parent_id]
            matched_children = [c for c, _ in children]
            child_scores = [s for _, s in children]

            results.append(
                RetrievalResult(
                    parent_doc=parent_doc,
                    matched_children=matched_children,
                    child_scores=child_scores,
                    parent_score=parent_score,
                    rank=rank + 1,
                )
            )

        return results

    def get_parent(self, parent_id: str) -> ParentDocument | None:
        """Get parent document by ID."""
        return self._parent_docs.get(parent_id)

    def get_children(self, parent_id: str) -> list[ChildChunk]:
        """Get all children of a parent."""
        parent = self._parent_docs.get(parent_id)
        return parent.children if parent else []

    def __len__(self) -> int:
        return len(self._parent_docs)