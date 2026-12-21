"""
P35-T2: Semantic Cache
GPTCache/Redis backend, embed query, cosine similarity > 0.95 → return cached, TTL, LRU eviction
Integration: P8-T6
"""

import hashlib
import json
import time
import threading
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
import numpy as np

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False


@dataclass
class CacheEntry:
    query: str
    query_hash: str
    embedding: List[float]
    response: Any
    timestamp: float
    ttl: int
    hit_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class EmbeddingProvider(ABC):
    """Abstract base for embedding providers."""
    
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        pass


class SentenceTransformerEmbedding(EmbeddingProvider):
    """SentenceTransformer-based embedding provider."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if not EMBEDDINGS_AVAILABLE:
            raise ImportError("sentence-transformers not installed. Run: pip install sentence-transformers")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
    
    def embed(self, text: str) -> List[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


class HashEmbedding(EmbeddingProvider):
    """Fallback hash-based embedding (deterministic, no ML deps)."""
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
    
    def embed(self, text: str) -> List[float]:
        # Create deterministic pseudo-embedding from hash
        hash_bytes = hashlib.sha256(text.encode()).digest()
        # Expand to dimension using multiple hash rounds
        result = []
        seed = hash_bytes
        for i in range((self.dimension + 31) // 32):
            seed = hashlib.sha256(seed + i.to_bytes(4, 'big')).digest()
            result.extend([b / 255.0 for b in seed])
        return result[:self.dimension]
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [self.embed(t) for t in texts]


class CacheBackend(ABC):
    """Abstract cache backend."""
    
    @abstractmethod
    def get(self, key: str) -> Optional[CacheEntry]:
        pass
    
    @abstractmethod
    def set(self, key: str, entry: CacheEntry) -> None:
        pass
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        pass
    
    @abstractmethod
    def keys(self, pattern: str) -> List[str]:
        pass
    
    @abstractmethod
    def clear(self) -> None:
        pass
    
    @abstractmethod
    def size(self) -> int:
        pass


class InMemoryCache(CacheBackend):
    """In-memory LRU cache backend."""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self._cache: Dict[str, CacheEntry] = {}
        self._access_order: List[str] = []
        self._lock = threading.RLock()
    
    def get(self, key: str) -> Optional[CacheEntry]:
        with self._lock:
            entry = self._cache.get(key)
            if entry:
                # Check TTL
                if time.time() - entry.timestamp > entry.ttl:
                    self._remove(key)
                    return None
                # Update access order (LRU)
                self._access_order.remove(key)
                self._access_order.append(key)
                entry.hit_count += 1
            return entry
    
    def set(self, key: str, entry: CacheEntry) -> None:
        with self._lock:
            if len(self._cache) >= self.max_size and key not in self._cache:
                # Evict LRU
                self._remove(self._access_order[0])
            self._cache[key] = entry
            if key in self._access_order:
                self._access_order.remove(key)
            self._access_order.append(key)
    
    def delete(self, key: str) -> bool:
        with self._lock:
            return self._remove(key)
    
    def _remove(self, key: str) -> bool:
        if key in self._cache:
            del self._cache[key]
            self._access_order.remove(key)
            return True
        return False
    
    def keys(self, pattern: str) -> List[str]:
        with self._lock:
            import fnmatch
            return [k for k in self._cache.keys() if fnmatch.fnmatch(k, pattern)]
    
    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
    
    def size(self) -> int:
        with self._lock:
            return len(self._cache)


class RedisCache(CacheBackend):
    """Redis-backed cache with TTL support."""
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        key_prefix: str = "semantic_cache:",
        max_connections: int = 10
    ):
        if not REDIS_AVAILABLE:
            raise ImportError("redis not installed. Run: pip install redis")
        
        self.key_prefix = key_prefix
        self._pool = redis.ConnectionPool(
            host=host, port=port, db=db, password=password,
            max_connections=max_connections, decode_responses=True
        )
        self._client = redis.Redis(connection_pool=self._pool)
    
    def _full_key(self, key: str) -> str:
        return f"{self.key_prefix}{key}"
    
    def get(self, key: str) -> Optional[CacheEntry]:
        data = self._client.get(self._full_key(key))
        if data:
            entry_dict = json.loads(data)
            entry = CacheEntry(**entry_dict)
            # Check TTL (Redis handles expiry, but double-check)
            if time.time() - entry.timestamp > entry.ttl:
                self.delete(key)
                return None
            entry.hit_count += 1
            self.set(key, entry)  # Update hit count
            return entry
        return None
    
    def set(self, key: str, entry: CacheEntry) -> None:
        full_key = self._full_key(key)
        data = json.dumps({
            "query": entry.query,
            "query_hash": entry.query_hash,
            "embedding": entry.embedding,
            "response": entry.response,
            "timestamp": entry.timestamp,
            "ttl": entry.ttl,
            "hit_count": entry.hit_count,
            "metadata": entry.metadata
        })
        # Set with TTL
        self._client.setex(full_key, entry.ttl, data)
    
    def delete(self, key: str) -> bool:
        return bool(self._client.delete(self._full_key(key)))
    
    def keys(self, pattern: str) -> List[str]:
        full_pattern = self._full_key(pattern)
        keys = self._client.keys(full_pattern)
        prefix_len = len(self.key_prefix)
        return [k[prefix_len:] for k in keys]
    
    def clear(self) -> None:
        keys = self._client.keys(self._full_key("*"))
        if keys:
            self._client.delete(*keys)
    
    def size(self) -> int:
        return len(self._client.keys(self._full_key("*")))
    
    def close(self):
        self._client.close()
        self._pool.disconnect()


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


class SemanticCache:
    """
    Semantic cache with embedding-based similarity matching.
    
    Features:
    - GPTCache/Redis backend support
    - Embed query, cosine similarity > 0.95 → return cached
    - TTL support
    - LRU eviction
    - Invalidation by pattern
    """
    
    def __init__(
        self,
        backend: Optional[CacheBackend] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        similarity_threshold: float = 0.95,
        default_ttl: int = 3600,
        max_entries: int = 10000,
        enable_stats: bool = True
    ):
        self.similarity_threshold = similarity_threshold
        self.default_ttl = default_ttl
        self.enable_stats = enable_stats
        self._stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0,
            "invalidations": 0,
            "evictions": 0
        }
        self._stats_lock = threading.Lock()
        
        # Backend
        if backend is None:
            self.backend = InMemoryCache(max_size=max_entries)
        else:
            self.backend = backend
        
        # Embedding provider
        if embedding_provider is None:
            try:
                self.embedding = SentenceTransformerEmbedding()
            except ImportError:
                self.embedding = HashEmbedding()
        else:
            self.embedding = embedding_provider
        
        # Pre-compute query hashes for exact matching
        self._query_hash_cache: Dict[str, str] = {}
    
    def _query_hash(self, query: str) -> str:
        """Get deterministic hash for query."""
        if query not in self._query_hash_cache:
            self._query_hash_cache[query] = hashlib.sha256(query.encode()).hexdigest()[:16]
        return self._query_hash_cache[query]
    
    def _make_key(self, query: str) -> str:
        """Create cache key from query hash."""
        return f"q:{self._query_hash(query)}"
    
    def get(self, query: str) -> Optional[Any]:
        """
        Get cached response for query using semantic similarity.
        
        Args:
            query: Input query string
            
        Returns:
            Cached response if similarity > threshold, else None
        """
        # Try exact match first
        exact_key = self._make_key(query)
        exact_entry = self.backend.get(exact_key)
        if exact_entry:
            self._record_hit()
            return exact_entry.response
        
        # Semantic similarity search
        query_embedding = self.embedding.embed(query)
        query_hash = self._query_hash(query)
        
        # Get all candidate keys (in practice, use vector index for scale)
        candidate_keys = self.backend.keys("q:*")
        
        best_match: Optional[CacheEntry] = None
        best_similarity = 0.0
        
        for key in candidate_keys:
            entry = self.backend.get(key)
            if entry is None:
                continue
            
            similarity = cosine_similarity(query_embedding, entry.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry
        
        if best_match and best_similarity >= self.similarity_threshold:
            self._record_hit()
            return best_match.response
        
        self._record_miss()
        return None
    
    def set(
        self,
        query: str,
        response: Any,
        ttl: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Cache a query-response pair.
        
        Args:
            query: Input query
            response: Response to cache
            ttl: Time to live in seconds (default: default_ttl)
            metadata: Optional metadata
        """
        query_hash = self._query_hash(query)
        key = f"q:{query_hash}"
        embedding = self.embedding.embed(query)
        
        entry = CacheEntry(
            query=query,
            query_hash=query_hash,
            embedding=embedding,
            response=response,
            timestamp=time.time(),
            ttl=ttl or self.default_ttl,
            metadata=metadata or {}
        )
        
        self.backend.set(key, entry)
        self._record_set()
    
    def invalidate(self, pattern: str) -> int:
        """
        Invalidate cache entries matching pattern.
        
        Args:
            pattern: Glob pattern (e.g., "q:*" or "q:abc*")
            
        Returns:
            Number of invalidated entries
        """
        keys = self.backend.keys(pattern)
        count = 0
        for key in keys:
            if self.backend.delete(key):
                count += 1
        
        with self._stats_lock:
            self._stats["invalidations"] += count
        return count
    
    def invalidate_exact(self, query: str) -> bool:
        """Invalidate exact query match."""
        key = self._make_key(query)
        result = self.backend.delete(key)
        if result:
            with self._stats_lock:
                self._stats["invalidations"] += 1
        return result
    
    def clear(self) -> None:
        """Clear all cache entries."""
        self.backend.clear()
        with self._stats_lock:
            self._stats = {
                "hits": 0,
                "misses": 0,
                "sets": 0,
                "invalidations": 0,
                "evictions": 0
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._stats_lock:
            stats = self._stats.copy()
        stats["size"] = self.backend.size()
        stats["hit_rate"] = (
            stats["hits"] / (stats["hits"] + stats["misses"])
            if (stats["hits"] + stats["misses"]) > 0 else 0.0
        )
        return stats
    
    def _record_hit(self):
        if self.enable_stats:
            with self._stats_lock:
                self._stats["hits"] += 1
    
    def _record_miss(self):
        if self.enable_stats:
            with self._stats_lock:
                self._stats["misses"] += 1
    
    def _record_set(self):
        if self.enable_stats:
            with self._stats_lock:
                self._stats["sets"] += 1
    
    def warm_up(self, queries: List[str], responses: List[Any]) -> int:
        """Pre-populate cache with query-response pairs."""
        count = 0
        for query, response in zip(queries, responses):
            self.set(query, response)
            count += 1
        return count


# Factory functions
def create_semantic_cache(
    backend_type: str = "memory",
    similarity_threshold: float = 0.95,
    default_ttl: int = 3600,
    **backend_kwargs
) -> SemanticCache:
    """
    Factory to create SemanticCache with specified backend.
    
    Args:
        backend_type: "memory" or "redis"
        similarity_threshold: Cosine similarity threshold
        default_ttl: Default TTL in seconds
        **backend_kwargs: Backend-specific args
        
    Returns:
        Configured SemanticCache instance
    """
    if backend_type == "redis":
        if not REDIS_AVAILABLE:
            raise ImportError("redis not available")
        backend = RedisCache(**backend_kwargs)
    elif backend_type == "memory":
        backend = InMemoryCache(max_size=backend_kwargs.get("max_size", 10000))
    else:
        raise ValueError(f"Unknown backend: {backend_type}")
    
    return SemanticCache(
        backend=backend,
        similarity_threshold=similarity_threshold,
        default_ttl=default_ttl
    )


if __name__ == "__main__":
    # Demo
    cache = create_semantic_cache("memory", similarity_threshold=0.9)
    
    # Set some entries
    cache.set("What is the capital of France?", "Paris is the capital of France.")
    cache.set("How do I make coffee?", "Brew ground coffee with hot water.")
    cache.set("What is Python?", "Python is a programming language.")
    
    # Test exact match
    print("Exact match:", cache.get("What is the capital of France?"))
    
    # Test semantic similarity
    print("Similar query:", cache.get("What's the capital city of France?"))
    print("Different query:", cache.get("What is the weather today?"))
    
    # Stats
    print("Stats:", cache.get_stats())
    
    # Invalidate
    cache.invalidate("q:*")
    print("After clear:", cache.get_stats())