"""
P23-T7: Ephemeral In-Memory Vector Index for RAG Systems.

Implements zero-disk, TTL-based in-memory vector indices using:
- FAISS (Facebook AI Similarity Search) - IVF, HNSW, Flat
- HNSWlib - Hierarchical Navigable Small World graphs
- Automatic eviction of expired entries
- Thread-safe operations
- No persistence - data lost on restart (by design)
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Optional FAISS import
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not available. Install with: pip install faiss-cpu or faiss-gpu")

# Optional HNSWlib import
try:
    import hnswlib
    HNSWLIB_AVAILABLE = True
except ImportError:
    HNSWLIB_AVAILABLE = False
    logger.warning("HNSWlib not available. Install with: pip install hnswlib")


class IndexBackend(str, Enum):
    """Vector index backend options."""
    FAISS_FLAT = "faiss_flat"           # Exact search, brute force
    FAISS_IVF = "faiss_ivf"             # Inverted file index
    FAISS_HNSW = "faiss_hnsw"           # HNSW in FAISS
    HNSWLIB = "hnswlib"                 # Native HNSWlib
    NUMPY_BRUTE = "numpy_brute"         # Pure NumPy (fallback)


class DistanceMetric(str, Enum):
    """Distance metrics for similarity search."""
    L2 = "l2"                           # Euclidean distance
    IP = "ip"                           # Inner product (cosine for normalized)
    COSINE = "cosine"                   # Cosine distance


@dataclass
class IndexConfig:
    """Configuration for ephemeral index."""
    backend: IndexBackend = IndexBackend.FAISS_HNSW
    dimension: int = 768
    metric: DistanceMetric = DistanceMetric.COSINE
    max_vectors: int = 100000
    default_ttl_seconds: float = 3600  # 1 hour
    
    # FAISS specific
    nlist: int = 100                    # IVF clusters
    nprobe: int = 10                    # IVF search probes
    hnsw_m: int = 32                    # HNSW M parameter
    hnsw_ef_construction: int = 200     # HNSW efConstruction
    hnsw_ef_search: int = 128           # HNSW efSearch
    
    # HNSWlib specific
    hnswlib_ef_construction: int = 200
    hnswlib_ef_search: int = 128
    hnswlib_max_elements: int | None = None
    
    # Eviction
    eviction_interval_seconds: float = 60  # Check for expired every 60s
    max_eviction_batch: int = 1000
    
    # Threading
    thread_safe: bool = True


@dataclass
class VectorEntry:
    """Single vector entry with metadata and TTL."""
    id: str
    vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    access_count: int = 0
    last_accessed: float = field(default_factory=time.time)
    
    def is_expired(self, now: float | None = None) -> bool:
        """Check if entry has expired."""
        if self.expires_at is None:
            return False
        return (now or time.time()) >= self.expires_at
    
    def touch(self) -> None:
        """Update access statistics."""
        self.access_count += 1
        self.last_accessed = time.time()


@dataclass
class SearchResult:
    """Search result entry."""
    id: str
    score: float
    vector: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0


@dataclass
class IndexStats:
    """Index statistics."""
    total_vectors: int
    active_vectors: int
    expired_vectors: int
    memory_usage_mb: float
    backend: str
    dimension: int
    uptime_seconds: float
    total_searches: int
    total_inserts: int
    total_evictions: int


class EphemeralIndex:
    """
    Zero-Disk In-Memory Vector Index with TTL Eviction.
    
    Features:
    - Multiple backend support (FAISS, HNSWlib, NumPy)
    - Automatic TTL-based eviction
    - Thread-safe operations
    - No persistence - secure by design
    - Configurable distance metrics
    - Real-time statistics
    
    Use cases:
    - Session-based RAG (per-user, per-conversation)
    - Temporary document caching
    - Real-time streaming embeddings
    - Secure/ephemeral workloads
    
    Example:
        index = EphemeralIndex(
            dimension=768,
            backend=IndexBackend.FAISS_HNSW,
            default_ttl_seconds=1800,  # 30 min
        )
        
        # Add vectors with TTL
        index.add(vectors, metadatas, ttl_seconds=300)
        
        # Search
        results = index.search(query_vector, k=10)
        
        # Manual eviction
        index.evict_expired()
    """
    
    def __init__(self, config: IndexConfig | None = None, **kwargs):
        """
        Initialize ephemeral index.
        
        Args:
            config: IndexConfig object
            **kwargs: Override config parameters
        """
        if config is None:
            config = IndexConfig(**kwargs)
        else:
            # Apply kwargs overrides
            for k, v in kwargs.items():
                if hasattr(config, k):
                    setattr(config, k, v)
        
        self.config = config
        self._lock = threading.RLock() if config.thread_safe else None
        
        # Storage
        self._entries: dict[str, VectorEntry] = {}
        self._id_to_idx: dict[str, int] = {}
        self._idx_to_id: list[str] = []
        
        # Index backend
        self._index: Any = None
        self._index_built = False
        self._pending_rebuild = False
        
        # Statistics
        self._created_at = time.time()
        self._total_searches = 0
        self._total_inserts = 0
        self._total_evictions = 0
        
        # Eviction thread
        self._eviction_thread: threading.Thread | None = None
        self._stop_eviction = threading.Event()
        
        # Initialize backend
        self._init_backend()
        
        # Start eviction loop
        if config.eviction_interval_seconds > 0:
            self._start_eviction_loop()
        
        logger.info(f"EphemeralIndex initialized: backend={config.backend.value}, "
                    f"dim={config.dimension}, max_vectors={config.max_vectors}")
    
    def _init_backend(self) -> None:
        """Initialize the vector index backend."""
        dim = self.config.dimension
        metric = self.config.metric
        
        if self.config.backend == IndexBackend.FAISS_FLAT:
            if not FAISS_AVAILABLE:
                raise RuntimeError("FAISS not available")
            if metric == DistanceMetric.L2:
                self._index = faiss.IndexFlatL2(dim)
            elif metric == DistanceMetric.IP:
                self._index = faiss.IndexFlatIP(dim)
            else:  # COSINE - use IP with normalized vectors
                self._index = faiss.IndexFlatIP(dim)
        
        elif self.config.backend == IndexBackend.FAISS_IVF:
            if not FAISS_AVAILABLE:
                raise RuntimeError("FAISS not available")
            quantizer = faiss.IndexFlatL2(dim) if metric == DistanceMetric.L2 else faiss.IndexFlatIP(dim)
            self._index = faiss.IndexIVFFlat(quantizer, dim, self.config.nlist)
            self._index.nprobe = self.config.nprobe
        
        elif self.config.backend == IndexBackend.FAISS_HNSW:
            if not FAISS_AVAILABLE:
                raise RuntimeError("FAISS not available")
            self._index = faiss.IndexHNSWFlat(dim, self.config.hnsw_m)
            self._index.hnsw.efConstruction = self.config.hnsw_ef_construction
            self._index.hnsw.efSearch = self.config.hnsw_ef_search
        
        elif self.config.backend == IndexBackend.HNSWLIB:
            if not HNSWLIB_AVAILABLE:
                raise RuntimeError("HNSWlib not available")
            space = "l2" if metric == DistanceMetric.L2 else "ip"
            max_elements = self.config.hnswlib_max_elements or self.config.max_vectors
            self._index = hnswlib.Index(space=space, dim=dim)
            self._index.init_index(
                max_elements=max_elements,
                ef_construction=self.config.hnswlib_ef_construction,
                M=self.config.hnsw_m,
            )
            self._index.set_ef(self.config.hnswlib_ef_search)
        
        elif self.config.backend == IndexBackend.NUMPY_BRUTE:
            self._index = None  # Use brute force
        
        else:
            raise ValueError(f"Unknown backend: {self.config.backend}")
        
        logger.debug(f"Initialized backend: {self.config.backend.value}")
    
    def _lock_acquire(self) -> None:
        if self._lock:
            self._lock.acquire()
    
    def _lock_release(self) -> None:
        if self._lock:
            self._lock.release()
    
    def _rebuild_index(self) -> None:
        """Rebuild index from current entries."""
        if not self._entries:
            return
        
        # Collect active vectors
        active_entries = [
            (eid, entry) for eid, entry in self._entries.items()
            if not entry.is_expired()
        ]
        
        if not active_entries:
            self._index_built = False
            return
        
        vectors = np.stack([entry.vector for _, entry in active_entries]).astype(np.float32)
        
        # Normalize for cosine/IP
        if self.config.metric in (DistanceMetric.IP, DistanceMetric.COSINE):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (norms + 1e-10)
        
        # Rebuild based on backend
        if self.config.backend in (IndexBackend.FAISS_FLAT, IndexBackend.FAISS_IVF,
                                    IndexBackend.FAISS_HNSW):
            if hasattr(self._index, 'reset'):
                self._index.reset()
            self._index.add(vectors)
            
            # Train IVF if needed
            if self.config.backend == IndexBackend.FAISS_IVF and not self._index.is_trained:
                self._index.train(vectors)
        
        elif self.config.backend == IndexBackend.HNSWLIB:
            # HNSWlib doesn't support removal, recreate
            self._init_backend()
            self._index.add_items(vectors, list(range(len(vectors))))
        
        # Update mappings
        self._id_to_idx = {eid: i for i, (eid, _) in enumerate(active_entries)}
        self._idx_to_id = [eid for eid, _ in active_entries]
        self._index_built = True
        self._pending_rebuild = False
        
        logger.debug(f"Rebuilt index with {len(active_entries)} vectors")
    
    def _maybe_rebuild(self) -> None:
        """Rebuild index if needed."""
        if self._pending_rebuild:
            self._rebuild_index()
    
    def add(
        self,
        vectors: np.ndarray | list[np.ndarray],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
        ttl_seconds: float | None = None,
    ) -> list[str]:
        """
        Add vectors to index.
        
        Args:
            vectors: Array of shape (n, d) or list of vectors
            metadatas: Optional metadata per vector
            ids: Optional custom IDs (auto-generated if not provided)
            ttl_seconds: TTL in seconds (None = use default, 0 = no expiry)
            
        Returns:
            List of assigned IDs
        """
        self._lock_acquire()
        try:
            # Prepare vectors
            if isinstance(vectors, list):
                vectors = np.stack(vectors)
            
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            
            n, d = vectors.shape
            if d != self.config.dimension:
                raise ValueError(f"Vector dimension {d} != index dimension {self.config.dimension}")
            
            if n > self.config.max_vectors - len(self._entries):
                raise ValueError(f"Would exceed max_vectors ({self.config.max_vectors})")
            
            # Generate IDs
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in range(n)]
            elif len(ids) != n:
                raise ValueError("ids length must match vectors count")
            
            # Prepare metadata
            if metadatas is None:
                metadatas = [{} for _ in range(n)]
            elif len(metadatas) != n:
                raise ValueError("metadatas length must match vectors count")
            
            # Calculate expiry
            now = time.time()
            if ttl_seconds is None:
                ttl_seconds = self.config.default_ttl_seconds
            
            expires_at = now + ttl_seconds if ttl_seconds > 0 else None
            
            # Create entries
            for i in range(n):
                entry = VectorEntry(
                    id=ids[i],
                    vector=vectors[i].astype(np.float32),
                    metadata=metadatas[i],
                    created_at=now,
                    expires_at=expires_at,
                )
                self._entries[ids[i]] = entry
            
            self._total_inserts += n
            self._pending_rebuild = True
            self._maybe_rebuild()
            
            return ids
            
        finally:
            self._lock_release()
    
    def search(
        self,
        query: np.ndarray | list[float],
        k: int = 10,
        filter_metadata: dict[str, Any] | None = None,
        return_vectors: bool = False,
    ) -> list[SearchResult]:
        """
        Search for similar vectors.
        
        Args:
            query: Query vector of shape (d,) or (1, d)
            k: Number of results to return
            filter_metadata: Optional metadata filter (exact match)
            return_vectors: Whether to include vectors in results
            
        Returns:
            List of SearchResult objects
        """
        self._lock_acquire()
        try:
            self._maybe_rebuild()
            
            if not self._index_built or not self._idx_to_id:
                return []
            
            # Prepare query
            if isinstance(query, list):
                query = np.array(query, dtype=np.float32)
            
            if query.ndim == 1:
                query = query.reshape(1, -1)
            
            # Normalize for cosine/IP
            if self.config.metric in (DistanceMetric.IP, DistanceMetric.COSINE):
                norm = np.linalg.norm(query)
                if norm > 0:
                    query = query / norm
            
            # Search
            k = min(k, len(self._idx_to_id))
            
            if self.config.backend in (IndexBackend.FAISS_FLAT, IndexBackend.FAISS_IVF,
                                        IndexBackend.FAISS_HNSW):
                distances, indices = self._index.search(query.astype(np.float32), k)
                distances = distances[0]
                indices = indices[0]
            
            elif self.config.backend == IndexBackend.HNSWLIB:
                indices, distances = self._index.knn_query(query.astype(np.float32), k=k)
                indices = indices[0]
                distances = distances[0]
            
            else:  # NUMPY_BRUTE
                # Brute force search
                vectors = np.stack([self._entries[eid].vector for eid in self._idx_to_id])
                if self.config.metric == DistanceMetric.L2:
                    distances = np.linalg.norm(vectors - query, axis=1)
                else:
                    # Cosine/IP
                    vectors_norm = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10)
                    query_norm = query / (np.linalg.norm(query) + 1e-10)
                    distances = 1 - (vectors_norm @ query_norm.T).flatten()
                
                indices = np.argsort(distances)[:k]
                distances = distances[indices]
            
            # Build results
            results = []
            for rank, (idx, dist) in enumerate(zip(indices, distances)):
                if idx == -1 or idx >= len(self._idx_to_id):
                    continue
                
                eid = self._idx_to_id[idx]
                entry = self._entries.get(eid)
                
                if entry is None or entry.is_expired():
                    continue
                
                # Apply metadata filter
                if filter_metadata:
                    match = all(
                        entry.metadata.get(k) == v
                        for k, v in filter_metadata.items()
                    )
                    if not match:
                        continue
                
                entry.touch()
                
                # Convert distance to similarity score
                if self.config.metric == DistanceMetric.L2:
                    score = 1.0 / (1.0 + dist)
                else:
                    score = 1.0 - dist  # For cosine/IP, higher = more similar
                
                result = SearchResult(
                    id=eid,
                    score=float(score),
                    vector=entry.vector.copy() if return_vectors else None,
                    metadata=entry.metadata.copy(),
                    rank=rank,
                )
                results.append(result)
            
            self._total_searches += 1
            return results
            
        finally:
            self._lock_release()
    
    def get(self, id: str) -> VectorEntry | None:
        """Get entry by ID."""
        self._lock_acquire()
        try:
            entry = self._entries.get(id)
            if entry and not entry.is_expired():
                entry.touch()
                return entry
            return None
        finally:
            self._lock_release()
    
    def delete(self, id: str) -> bool:
        """Delete entry by ID."""
        self._lock_acquire()
        try:
            if id in self._entries:
                del self._entries[id]
                self._pending_rebuild = True
                self._maybe_rebuild()
                return True
            return False
        finally:
            self._lock_release()
    
    def update_metadata(self, id: str, metadata: dict[str, Any]) -> bool:
        """Update entry metadata."""
        self._lock_acquire()
        try:
            entry = self._entries.get(id)
            if entry and not entry.is_expired():
                entry.metadata.update(metadata)
                return True
            return False
        finally:
            self._lock_release()
    
    def extend_ttl(self, id: str, additional_seconds: float) -> bool:
        """Extend TTL for an entry."""
        self._lock_acquire()
        try:
            entry = self._entries.get(id)
            if entry and not entry.is_expired():
                if entry.expires_at is None:
                    entry.expires_at = time.time() + additional_seconds
                else:
                    entry.expires_at += additional_seconds
                return True
            return False
        finally:
            self._lock_release()
    
    def evict_expired(self) -> int:
        """
        Manually evict expired entries.
        
        Returns:
            Number of evicted entries
        """
        self._lock_acquire()
        try:
            now = time.time()
            expired_ids = [
                eid for eid, entry in self._entries.items()
                if entry.is_expired(now)
            ]
            
            # Limit batch size
            if len(expired_ids) > self.config.max_eviction_batch:
                expired_ids = expired_ids[:self.config.max_eviction_batch]
            
            for eid in expired_ids:
                del self._entries[eid]
            
            if expired_ids:
                self._pending_rebuild = True
                self._maybe_rebuild()
                self._total_evictions += len(expired_ids)
                logger.debug(f"Evicted {len(expired_ids)} expired entries")
            
            return len(expired_ids)
            
        finally:
            self._lock_release()
    
    def clear(self) -> int:
        """Clear all entries."""
        self._lock_acquire()
        try:
            count = len(self._entries)
            self._entries.clear()
            self._id_to_idx.clear()
            self._idx_to_id.clear()
            self._pending_rebuild = True
            self._maybe_rebuild()
            return count
        finally:
            self._lock_release()
    
    def get_stats(self) -> IndexStats:
        """Get index statistics."""
        self._lock_acquire()
        try:
            now = time.time()
            active = sum(1 for e in self._entries.values() if not e.is_expired(now))
            expired = len(self._entries) - active
            
            # Estimate memory usage
            vec_size = self.config.dimension * 4  # float32 bytes
            meta_size = 200  # rough estimate per entry
            memory_mb = (len(self._entries) * (vec_size + meta_size)) / (1024 * 1024)
            
            return IndexStats(
                total_vectors=len(self._entries),
                active_vectors=active,
                expired_vectors=expired,
                memory_usage_mb=memory_mb,
                backend=self.config.backend.value,
                dimension=self.config.dimension,
                uptime_seconds=now - self._created_at,
                total_searches=self._total_searches,
                total_inserts=self._total_inserts,
                total_evictions=self._total_evictions,
            )
        finally:
            self._lock_release()
    
    def _start_eviction_loop(self) -> None:
        """Start background eviction thread."""
        def eviction_loop():
            while not self._stop_eviction.is_set():
                self._stop_eviction.wait(self.config.eviction_interval_seconds)
                if not self._stop_eviction.is_set():
                    try:
                        self.evict_expired()
                    except Exception as e:
                        logger.error(f"Eviction loop error: {e}")
        
        self._eviction_thread = threading.Thread(target=eviction_loop, daemon=True)
        self._eviction_thread.start()
        logger.debug("Started eviction loop")
    
    def stop_eviction_loop(self) -> None:
        """Stop background eviction thread."""
        self._stop_eviction.set()
        if self._eviction_thread:
            self._eviction_thread.join(timeout=5)
            logger.debug("Stopped eviction loop")
    
    def __len__(self) -> int:
        """Return number of active entries."""
        return sum(1 for e in self._entries.values() if not e.is_expired())
    
    def __contains__(self, id: str) -> bool:
        """Check if ID exists and is not expired."""
        entry = self._entries.get(id)
        return entry is not None and not entry.is_expired()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_eviction_loop()
        return False
    
    def __del__(self):
        self.stop_eviction_loop()


# Convenience function
def create_index(
    dimension: int = 768,
    backend: IndexBackend = IndexBackend.FAISS_HNSW,
    ttl_seconds: float = 3600,
    max_vectors: int = 100000,
) -> EphemeralIndex:
    """Quick index creation with common defaults."""
    return EphemeralIndex(
        dimension=dimension,
        backend=backend,
        default_ttl_seconds=ttl_seconds,
        max_vectors=max_vectors,
    )


# Context manager for session-based index
class SessionIndex:
    """Context manager for session-scoped ephemeral index."""
    
    def __init__(self, session_id: str, **index_kwargs):
        self.session_id = session_id
        self.index = create_index(**index_kwargs)
    
    def __enter__(self) -> EphemeralIndex:
        return self.index
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.index.stop_eviction_loop()
        return False
