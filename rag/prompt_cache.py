"""
P4-T12: Prompt Caching with Redis Backend

Implements prefix caching (vLLM style) for LLM prompts:
- Cache key: hash of prompt prefix
- Redis backend with TTL
- Cache hit/miss statistics
- Automatic cache warming
- Invalidation strategies
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import time
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class PromptCacheConfig:
    """Configuration for PromptCache."""

    # Redis connection
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str | None = None
    redis_ssl: bool = False
    redis_key_prefix: str = "prompt_cache:"

    # Cache behavior
    default_ttl: int = 3600  # 1 hour
    max_prefix_length: int = 4096  # Max prefix length to cache
    min_prefix_length: int = 64  # Min prefix length to cache

    # Prefix matching
    enable_prefix_matching: bool = True
    prefix_match_threshold: float = 0.9  # Similarity threshold for prefix match

    # Serialization
    serializer: str = "pickle"  # pickle, json, msgpack

    # Statistics
    enable_stats: bool = True
    stats_ttl: int = 86400  # 24 hours

    # Local fallback (when Redis unavailable)
    enable_local_fallback: bool = True
    local_max_size: int = 1000


@dataclass
class CacheEntry:
    """Cache entry with metadata."""

    key: str
    prefix: str
    response: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    accessed_at: float = field(default_factory=time.time)
    access_count: int = 0
    ttl: int = 3600

    # Prefix info
    prefix_hash: str = ""
    prefix_length: int = 0


@dataclass
class CacheStats:
    """Cache statistics."""

    hits: int = 0
    misses: int = 0
    prefix_hits: int = 0
    sets: int = 0
    deletes: int = 0
    errors: int = 0
    total_entries: int = 0
    memory_usage: int = 0  # bytes

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class PromptCache:
    """
    Prompt cache with Redis backend and prefix matching.

    Usage:
        config = PromptCacheConfig(redis_host="localhost", default_ttl=3600)
        cache = PromptCache(config)

        # Check cache
        cached = cache.get("user prompt prefix", "full prompt")
        if cached:
            return cached

        # Generate and cache
        response = llm.generate(prompt)
        cache.set("user prompt prefix", "full prompt", response)
    """

    def __init__(self, config: PromptCacheConfig | None = None):
        self.config = config or PromptCacheConfig()
        self._redis: Any = None
        self._local_cache: dict[str, CacheEntry] = {}
        self._stats = CacheStats()
        self._init_redis()

    def _init_redis(self) -> None:
        """Initialize Redis connection."""
        try:
            import redis

            self._redis = redis.Redis(
                host=self.config.redis_host,
                port=self.config.redis_port,
                db=self.config.redis_db,
                password=self.config.redis_password,
                ssl=self.config.redis_ssl,
                decode_responses=False,  # We handle serialization
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            # Test connection
            self._redis.ping()
            logger.info(f"Connected to Redis at {self.config.redis_host}:{self.config.redis_port}")
        except ImportError:
            logger.warning("redis-py not installed. Install with: pip install redis")
            self._redis = None
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}. Using local fallback.")
            self._redis = None

    def _serialize(self, entry: CacheEntry) -> bytes:
        """Serialize cache entry."""
        if self.config.serializer == "json":
            import json
            return json.dumps({
                "key": entry.key,
                "prefix": entry.prefix,
                "response": entry.response,
                "metadata": entry.metadata,
                "created_at": entry.created_at,
                "accessed_at": entry.accessed_at,
                "access_count": entry.access_count,
                "ttl": entry.ttl,
                "prefix_hash": entry.prefix_hash,
                "prefix_length": entry.prefix_length,
            }).encode()
        elif self.config.serializer == "msgpack":
            import msgpack
            return msgpack.packb({
                "key": entry.key,
                "prefix": entry.prefix,
                "response": entry.response,
                "metadata": entry.metadata,
                "created_at": entry.created_at,
                "accessed_at": entry.accessed_at,
                "access_count": entry.access_count,
                "ttl": entry.ttl,
                "prefix_hash": entry.prefix_hash,
                "prefix_length": entry.prefix_length,
            })
        else:  # pickle
            return pickle.dumps(entry)

    def _deserialize(self, data: bytes) -> CacheEntry:
        """Deserialize cache entry."""
        if self.config.serializer == "json":
            import json
            obj = json.loads(data.decode())
            return CacheEntry(**obj)
        elif self.config.serializer == "msgpack":
            import msgpack
            obj = msgpack.unpackb(data, raw=False)
            return CacheEntry(**obj)
        else:  # pickle
            return pickle.loads(data)

    def _compute_key(self, prefix: str, full_prompt: str | None = None) -> str:
        """Compute cache key from prefix."""
        # Use prefix hash as key
        prefix_hash = hashlib.sha256(prefix.encode()).hexdigest()[:32]
        return f"{self.config.redis_key_prefix}{prefix_hash}"

    def _compute_prefix_hash(self, text: str) -> str:
        """Compute hash of text prefix."""
        return hashlib.sha256(text.encode()).hexdigest()

    def _find_prefix_match(self, prompt: str) -> CacheEntry | None:
        """Find cached entry with matching prefix."""
        if not self.config.enable_prefix_matching:
            return None

        prompt_hash = self._compute_prefix_hash(prompt)

        # Try Redis first
        if self._redis:
            try:
                # Scan for keys with similar prefix (simplified)
                # In production, use Redis modules like RediSearch for prefix matching
                pattern = f"{self.config.redis_key_prefix}*"
                for key in self._redis.scan_iter(match=pattern, count=100):
                    data = self._redis.get(key)
                    if data:
                        entry = self._deserialize(data)
                        # Check if cached prefix is prefix of current prompt
                        if prompt.startswith(entry.prefix):
                            similarity = len(entry.prefix) / len(prompt)
                            if similarity >= self.config.prefix_match_threshold:
                                return entry
            except Exception as e:
                logger.debug(f"Redis prefix match failed: {e}")

        # Try local cache
        for entry in self._local_cache.values():
            if prompt.startswith(entry.prefix):
                similarity = len(entry.prefix) / len(prompt)
                if similarity >= self.config.prefix_match_threshold:
                    return entry

        return None

    def get(self, prefix: str, full_prompt: str | None = None) -> str | None:
        """
        Get cached response for prompt prefix.

        Args:
            prompt: The prompt prefix to look up
            full_prompt: Optional full prompt for prefix matching

        Returns:
            Cached response or None if not found
        """
        # Try exact match first
        key = self._compute_key(prefix)
        entry = self._get_entry(key)

        if entry:
            self._update_stats(hit=True)
            return entry.response

        # Try prefix match on full prompt
        if full_prompt and full_prompt != prefix:
            entry = self._find_prefix_match(full_prompt)
            if entry:
                self._update_stats(hit=True, prefix_hit=True)
                return entry.response

        self._update_stats(hit=False)
        return None

    def _get_entry(self, key: str) -> CacheEntry | None:
        """Get entry from Redis or local cache."""
        # Try Redis
        if self._redis:
            try:
                data = self._redis.get(key)
                if data:
                    entry = self._deserialize(data)
                    # Check TTL
                    if time.time() - entry.created_at < entry.ttl:
                        entry.accessed_at = time.time()
                        entry.access_count += 1
                        # Update in Redis
                        self._redis.setex(key, entry.ttl, self._serialize(entry))
                        return entry
                    else:
                        # Expired
                        self._redis.delete(key)
            except Exception as e:
                logger.debug(f"Redis get failed: {e}")

        # Try local cache
        if key in self._local_cache:
            entry = self._local_cache[key]
            if time.time() - entry.created_at < entry.ttl:
                entry.accessed_at = time.time()
                entry.access_count += 1
                return entry
            else:
                del self._local_cache[key]

        return None

    def set(
        self,
        prefix: str,
        full_prompt: str,
        response: str,
        metadata: dict[str, Any] | None = None,
        ttl: int | None = None,
    ) -> bool:
        """
        Cache a response for a prompt prefix.

        Args:
            prefix: The prompt prefix to cache
            full_prompt: The full prompt (for prefix matching)
            response: The LLM response to cache
            metadata: Optional metadata
            ttl: Optional TTL override

        Returns:
            True if cached successfully
        """
        # Validate prefix length
        if len(prefix) < self.config.min_prefix_length:
            logger.debug(f"Prefix too short: {len(prefix)} < {self.config.min_prefix_length}")
            return False

        if len(prefix) > self.config.max_prefix_length:
            prefix = prefix[: self.config.max_prefix_length]

        ttl = ttl or self.config.default_ttl
        prefix_hash = self._compute_prefix_hash(full_prompt or prefix)
        key = self._compute_key(prefix)

        entry = CacheEntry(
            key=key,
            prefix=prefix,
            response=response,
            metadata=metadata or {},
            ttl=ttl,
            prefix_hash=prefix_hash,
            prefix_length=len(prefix),
        )

        # Store in Redis
        if self._redis:
            try:
                self._redis.setex(key, ttl, self._serialize(entry))
                self._update_stats(sets=1)
                return True
            except Exception as e:
                logger.debug(f"Redis set failed: {e}")

        # Fallback to local cache
        if self.config.enable_local_fallback:
            # Evict if needed
            if len(self._local_cache) >= self.config.local_max_size:
                self._evict_local()

            self._local_cache[key] = entry
            self._update_stats(sets=1)
            return True

        return False

    def delete(self, prefix: str) -> bool:
        """Delete cached entry for prefix."""
        key = self._compute_key(prefix)
        deleted = False

        if self._redis:
            try:
                if self._redis.delete(key):
                    deleted = True
            except Exception as e:
                logger.debug(f"Redis delete failed: {e}")

        if key in self._local_cache:
            del self._local_cache[key]
            deleted = True

        if deleted:
            self._update_stats(deletes=1)

        return deleted

    def invalidate_prefix(self, prefix_pattern: str) -> int:
        """Invalidate all entries matching prefix pattern."""
        count = 0
        pattern = f"{self.config.redis_key_prefix}{prefix_pattern}*"

        if self._redis:
            try:
                for key in self._redis.scan_iter(match=pattern, count=100):
                    self._redis.delete(key)
                    count += 1
            except Exception as e:
                logger.debug(f"Redis invalidate failed: {e}")

        # Local cache
        keys_to_delete = [k for k in self._local_cache if k.startswith(f"{self.config.redis_key_prefix}{prefix_pattern}")]
        for key in keys_to_delete:
            del self._local_cache[key]
            count += 1

        return count

    def clear(self) -> int:
        """Clear all cache entries."""
        count = 0
        pattern = f"{self.config.redis_key_prefix}*"

        if self._redis:
            try:
                for key in self._redis.scan_iter(match=pattern, count=100):
                    self._redis.delete(key)
                    count += 1
            except Exception as e:
                logger.debug(f"Redis clear failed: {e}")

        count += len(self._local_cache)
        self._local_cache.clear()

        return count

    def _evict_local(self) -> None:
        """Evict least recently used entries from local cache."""
        if not self._local_cache:
            return

        # Sort by access time and count
        sorted_entries = sorted(
            self._local_cache.items(),
            key=lambda x: (x[1].accessed_at, x[1].access_count)
        )

        # Remove oldest 20%
        remove_count = max(1, len(sorted_entries) // 5)
        for key, _ in sorted_entries[:remove_count]:
            del self._local_cache[key]

    def _update_stats(
        self, hit: bool = False, prefix_hit: bool = False, sets: int = 0, deletes: int = 0, errors: int = 0
    ) -> None:
        """Update cache statistics."""
        if not self.config.enable_stats:
            return

        if hit:
            self._stats.hits += 1
        else:
            self._stats.misses += 1

        if prefix_hit:
            self._stats.prefix_hits += 1

        self._stats.sets += sets
        self._stats.deletes += deletes
        self._stats.errors += errors

        # Update total entries (approximate)
        if self._redis:
            try:
                self._stats.total_entries = self._redis.dbsize()
            except Exception:
                pass
        else:
            self._stats.total_entries = len(self._local_cache)

    def get_stats(self) -> CacheStats:
        """Get cache statistics."""
        return self._stats

    def get_stats_dict(self) -> dict[str, Any]:
        """Get cache statistics as dictionary."""
        return {
            "hits": self._stats.hits,
            "misses": self._stats.misses,
            "prefix_hits": self._stats.prefix_hits,
            "sets": self._stats.sets,
            "deletes": self._stats.deletes,
            "errors": self._stats.errors,
            "total_entries": self._stats.total_entries,
            "hit_rate": self._stats.hit_rate,
            "local_cache_size": len(self._local_cache),
            "redis_connected": self._redis is not None,
        }

    def warm_cache(self, prompts: list[tuple[str, str, str]]) -> int:
        """
        Warm cache with precomputed responses.

        Args:
            prompts: List of (prefix, full_prompt, response) tuples

        Returns:
            Number of entries cached
        """
        count = 0
        for prefix, full_prompt, response in prompts:
            if self.set(prefix, full_prompt, response):
                count += 1
        return count

    def close(self) -> None:
        """Close Redis connection."""
        if self._redis:
            try:
                self._redis.close()
            except Exception:
                pass
            self._redis = None