"""
Memory Decay & Deduplication - Time-decay (exponential), access-decay (LRU)
Deduplication: simhash, near-duplicate detection
Conflict resolution: source priority, recency, confidence
"""

import sqlite3
import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple, Set
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict
import numpy as np
import math

try:
    import simhash
    HAS_SIMHASH = True
except ImportError:
    HAS_SIMHASH = False
    simhash = None


@dataclass
class DecayConfig:
    """Configuration for memory decay parameters."""
    # Time decay (exponential)
    time_half_life_hours: float = 168.0  # 1 week half-life
    time_min_weight: float = 0.01  # Minimum weight after decay

    # Access decay (LRU-style)
    access_half_life: int = 10  # Half-life in access count
    access_min_weight: float = 0.1

    # Combined decay
    time_weight: float = 0.7
    access_weight: float = 0.3

    # Deduplication
    simhash_threshold: float = 0.85
    content_similarity_threshold: float = 0.9
    enable_simhash: bool = True

    # Conflict resolution
    source_priority: Dict[str, int] = field(default_factory=lambda: {
        "system": 100,
        "user": 80,
        "learned": 60,
        "inferred": 40,
        "external": 20
    })
    recency_weight: float = 0.4
    confidence_weight: float = 0.4
    source_weight: float = 0.2


@dataclass
class MemoryItem:
    """A generic memory item that can be decayed and deduplicated."""
    id: str
    memory_type: str  # 'episodic', 'semantic', 'procedural'
    content: str
    content_hash: str  # For exact deduplication
    simhash: Optional[int] = None
    embedding: Optional[List[float]] = None
    timestamp: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    confidence: float = 1.0
    source: str = "user"
    metadata: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0  # Current decay weight (0-1)
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None  # ID of canonical item

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['embedding'] = self.embedding
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MemoryItem':
        return cls(**data)


class MemoryDecay:
    """
    Memory decay and deduplication system.
    Handles time-based decay, access-based decay, near-duplicate detection,
    and conflict resolution across memory types.
    """

    def __init__(
        self,
        db_path: str = "memory/decay.db",
        config: Optional[DecayConfig] = None
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config or DecayConfig()
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    simhash INTEGER,
                    embedding BLOB,
                    timestamp REAL NOT NULL,
                    last_accessed REAL NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    confidence REAL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'user',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    weight REAL DEFAULT 1.0,
                    is_duplicate INTEGER DEFAULT 0,
                    duplicate_of TEXT,
                    created_at REAL DEFAULT (strftime('%s', 'now'))
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_items_type ON memory_items(memory_type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_items_hash ON memory_items(content_hash)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_items_weight ON memory_items(weight)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_items_accessed ON memory_items(last_accessed)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_items_duplicate ON memory_items(is_duplicate, duplicate_of)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS decay_log (
                    id TEXT PRIMARY KEY,
                    item_id TEXT NOT NULL,
                    old_weight REAL NOT NULL,
                    new_weight REAL NOT NULL,
                    decay_type TEXT NOT NULL,  -- 'time', 'access', 'combined'
                    timestamp REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_decay_log_item ON decay_log(item_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_decay_log_time ON decay_log(timestamp)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS deduplication_log (
                    id TEXT PRIMARY KEY,
                    canonical_id TEXT NOT NULL,
                    duplicate_id TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    method TEXT NOT NULL,  -- 'exact', 'simhash', 'embedding'
                    resolved_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_dedup_canonical ON deduplication_log(canonical_id)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS conflict_resolution_log (
                    id TEXT PRIMARY KEY,
                    item_ids TEXT NOT NULL,  -- JSON array of conflicting item IDs
                    resolved_id TEXT NOT NULL,
                    resolution_method TEXT NOT NULL,
                    scores TEXT NOT NULL,  -- JSON object with scores
                    resolved_at REAL NOT NULL
                )
            """)

            conn.commit()

    def _compute_content_hash(self, content: str) -> str:
        """Compute hash for exact deduplication."""
        import hashlib
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def _compute_simhash(self, content: str) -> Optional[int]:
        """Compute simhash for near-duplicate detection."""
        if not self.config.enable_simhash or not HAS_SIMHASH:
            return None
        try:
            return simhash.Simhash(content).value
        except Exception:
            return None

    def _simhash_similarity(self, hash1: int, hash2: int) -> float:
        """Compute similarity from simhash values."""
        if hash1 is None or hash2 is None:
            return 0.0
        distance = bin(hash1 ^ hash2).count('1')
        return 1.0 - (distance / 64.0)

    def _embedding_similarity(self, emb1: List[float], emb2: List[float]) -> float:
        """Compute cosine similarity between embeddings."""
        if not emb1 or not emb2:
            return 0.0
        v1 = np.array(emb1, dtype=np.float32)
        v2 = np.array(emb2, dtype=np.float32)
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))

    def _serialize_embedding(self, embedding: List[float]) -> bytes:
        return np.array(embedding, dtype=np.float32).tobytes()

    def _deserialize_embedding(self, blob: bytes) -> List[float]:
        return np.frombuffer(blob, dtype=np.float32).tolist()

    def add_item(
        self,
        memory_type: str,
        content: str,
        confidence: float = 1.0,
        source: str = "user",
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
        check_duplicates: bool = True
    ) -> MemoryItem:
        """Add a memory item with automatic deduplication."""
        metadata = metadata or {}
        now = time.time()
        content_hash = self._compute_content_hash(content)
        simhash_val = self._compute_simhash(content)
        embedding_blob = self._serialize_embedding(embedding) if embedding else None

        # Check for exact duplicate
        if check_duplicates:
            existing = self._find_exact_duplicate(content_hash)
            if existing:
                # Update access on existing
                self.access_item(existing.id)
                existing.is_duplicate = True
                existing.duplicate_of = existing.id
                return existing

        # Check for near-duplicates
        if check_duplicates and self.config.enable_simhash:
            near_dup = self._find_near_duplicate(simhash_val, embedding)
            if near_dup:
                # Resolve conflict between new and existing
                resolved = self._resolve_conflict(
                    MemoryItem(
                        id=str(uuid.uuid4()),
                        memory_type=memory_type,
                        content=content,
                        content_hash=content_hash,
                        simhash=simhash_val,
                        embedding=embedding,
                        timestamp=now,
                        last_accessed=now,
                        confidence=confidence,
                        source=source,
                        metadata=metadata
                    ),
                    near_dup
                )
                return resolved

        item = MemoryItem(
            id=str(uuid.uuid4()),
            memory_type=memory_type,
            content=content,
            content_hash=content_hash,
            simhash=simhash_val,
            embedding=embedding,
            timestamp=now,
            last_accessed=now,
            confidence=confidence,
            source=source,
            metadata=metadata
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO memory_items (id, memory_type, content, content_hash, simhash,
                                        embedding, timestamp, last_accessed, access_count,
                                        confidence, source, metadata, weight)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item.id, item.memory_type, item.content, item.content_hash, item.simhash,
                embedding_blob, item.timestamp, item.last_accessed, item.access_count,
                item.confidence, item.source, json.dumps(item.metadata), item.weight
            ))
            conn.commit()

        return item

    def _find_exact_duplicate(self, content_hash: str) -> Optional[MemoryItem]:
        """Find exact duplicate by content hash."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM memory_items WHERE content_hash = ? AND is_duplicate = 0",
                (content_hash,)
            )
            row = cursor.fetchone()
            if row:
                return self._row_to_item(row)
        return None

    def _find_near_duplicate(
        self,
        simhash_val: Optional[int],
        embedding: Optional[List[float]]
    ) -> Optional[MemoryItem]:
        """Find near-duplicate using simhash or embedding similarity."""
        if simhash_val is None and embedding is None:
            return None

        with sqlite3.connect(self.db_path) as conn:
            # First try simhash
            if simhash_val is not None:
                cursor = conn.execute(
                    "SELECT * FROM memory_items WHERE simhash IS NOT NULL AND is_duplicate = 0"
                )
                for row in cursor.fetchall():
                    item = self._row_to_item(row)
                    if item.simhash:
                        sim = self._simhash_similarity(simhash_val, item.simhash)
                        if sim >= self.config.simhash_threshold:
                            return item

            # Then try embedding similarity
            if embedding is not None:
                cursor = conn.execute(
                    "SELECT * FROM memory_items WHERE embedding IS NOT NULL AND is_duplicate = 0"
                )
                for row in cursor.fetchall():
                    item = self._row_to_item(row)
                    if item.embedding:
                        sim = self._embedding_similarity(embedding, item.embedding)
                        if sim >= self.config.content_similarity_threshold:
                            return item

        return None

    def _resolve_conflict(self, new_item: MemoryItem, existing_item: MemoryItem) -> MemoryItem:
        """Resolve conflict between new and existing item using priority rules."""
        # Score both items
        new_score = self._compute_item_score(new_item)
        existing_score = self._compute_item_score(existing_item)

        # Log conflict resolution
        resolution_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO conflict_resolution_log (id, item_ids, resolved_id,
                                                   resolution_method, scores, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                resolution_id,
                json.dumps([new_item.id, existing_item.id]),
                existing_item.id if existing_score >= new_score else new_item.id,
                "priority_based",
                json.dumps({"new": new_score, "existing": existing_score}),
                time.time()
            ))
            conn.commit()

        if existing_score >= new_score:
            # Keep existing, mark new as duplicate
            self._log_deduplication(existing_item.id, new_item.id,
                                  self._compute_similarity(new_item, existing_item))
            new_item.is_duplicate = True
            new_item.duplicate_of = existing_item.id
            new_item.weight = 0.0
            # Update existing item's metadata with new info
            self._merge_metadata(existing_item, new_item)
            return existing_item
        else:
            # Replace existing with new
            self._log_deduplication(new_item.id, existing_item.id,
                                  self._compute_similarity(new_item, existing_item))
            existing_item.is_duplicate = True
            existing_item.duplicate_of = new_item.id
            existing_item.weight = 0.0
            # Add new item
            self._store_item(new_item)
            return new_item

    def _compute_item_score(self, item: MemoryItem) -> float:
        """Compute priority score for conflict resolution."""
        # Source priority
        source_score = self.config.source_priority.get(item.source, 0) / 100.0

        # Recency score (exponential decay)
        age_hours = (time.time() - item.timestamp) / 3600
        recency_score = math.exp(-age_hours / self.config.time_half_life_hours)

        # Confidence score
        confidence_score = item.confidence

        # Weighted combination
        return (
            self.config.source_weight * source_score +
            self.config.recency_weight * recency_score +
            self.config.confidence_weight * confidence_score
        )

    def _compute_similarity(self, item1: MemoryItem, item2: MemoryItem) -> float:
        """Compute similarity between two items."""
        if item1.content_hash == item2.content_hash:
            return 1.0
        if item1.simhash and item2.simhash:
            return self._simhash_similarity(item1.simhash, item2.simhash)
        if item1.embedding and item2.embedding:
            return self._embedding_similarity(item1.embedding, item2.embedding)
        return 0.0

    def _merge_metadata(self, target: MemoryItem, source: MemoryItem):
        """Merge metadata from source into target."""
        # Merge metadata dicts
        for key, value in source.metadata.items():
            if key not in target.metadata:
                target.metadata[key] = value
            elif isinstance(target.metadata[key], list) and isinstance(value, list):
                target.metadata[key].extend(value)

        # Update confidence (max)
        target.confidence = max(target.confidence, source.confidence)

        # Update last_accessed
        target.last_accessed = max(target.last_accessed, source.last_accessed)

        # Update in database
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE memory_items SET
                    metadata = ?, confidence = ?, last_accessed = ?
                WHERE id = ?
            """, (json.dumps(target.metadata), target.confidence, target.last_accessed, target.id))
            conn.commit()

    def _log_deduplication(self, canonical_id: str, duplicate_id: str, similarity: float):
        """Log a deduplication event."""
        log_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO deduplication_log (id, canonical_id, duplicate_id,
                                             similarity, method, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (log_id, canonical_id, duplicate_id, similarity, "auto", time.time()))
            conn.commit()

    def _store_item(self, item: MemoryItem):
        """Store item in database."""
        embedding_blob = self._serialize_embedding(item.embedding) if item.embedding else None
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO memory_items (id, memory_type, content, content_hash, simhash,
                                        embedding, timestamp, last_accessed, access_count,
                                        confidence, source, metadata, weight)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item.id, item.memory_type, item.content, item.content_hash, item.simhash,
                embedding_blob, item.timestamp, item.last_accessed, item.access_count,
                item.confidence, item.source, json.dumps(item.metadata), item.weight
            ))
            conn.commit()

    def access_item(self, item_id: str) -> bool:
        """Record access to an item (updates LRU)."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT access_count FROM memory_items WHERE id = ?", (item_id,)
            )
            row = cursor.fetchone()
            if not row:
                return False

            new_count = row[0] + 1
            now = time.time()
            conn.execute("""
                UPDATE memory_items SET
                    access_count = ?, last_accessed = ?
                WHERE id = ?
            """, (new_count, now, item_id))
            conn.commit()
        return True

    def get_item(self, item_id: str) -> Optional[MemoryItem]:
        """Get item by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM memory_items WHERE id = ?", (item_id,))
            row = cursor.fetchone()
            if row:
                return self._row_to_item(row)
        return None

    def apply_time_decay(self, hours_elapsed: Optional[float] = None) -> int:
        """
        Apply time-based exponential decay to all items.
        Returns number of items updated.
        """
        now = time.time()
        if hours_elapsed is None:
            # Get last decay time from log
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("""
                    SELECT MAX(timestamp) FROM decay_log WHERE decay_type = 'time'
                """)
                row = cursor.fetchone()
                last_decay = row[0] if row[0] else now
            hours_elapsed = (now - last_decay) / 3600

        if hours_elapsed <= 0:
            return 0

        # Decay factor per hour
        decay_factor = 0.5 ** (1.0 / self.config.time_half_life_hours)
        total_decay = decay_factor ** hours_elapsed

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT id, weight FROM memory_items
                WHERE is_duplicate = 0 AND weight > ?
            """, (self.config.time_min_weight,))

            updated = 0
            for row in cursor.fetchall():
                item_id, old_weight = row
                new_weight = max(old_weight * total_decay, self.config.time_min_weight)
                if abs(new_weight - old_weight) > 1e-6:
                    conn.execute("""
                        UPDATE memory_items SET weight = ? WHERE id = ?
                    """, (new_weight, item_id))

                    # Log decay
                    log_id = str(uuid.uuid4())
                    conn.execute("""
                        INSERT INTO decay_log (id, item_id, old_weight, new_weight,
                                             decay_type, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (log_id, item_id, old_weight, new_weight, 'time', now))
                    updated += 1

            conn.commit()

        return updated

    def apply_access_decay(self) -> int:
        """
        Apply access-based decay (LRU-style).
        Items with low access count get reduced weight.
        Returns number of items updated.
        """
        now = time.time()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT id, weight, access_count FROM memory_items
                WHERE is_duplicate = 0 AND weight > ?
            """, (self.config.access_min_weight,))

            updated = 0
            for row in cursor.fetchall():
                item_id, old_weight, access_count = row

                # Access decay: weight decreases as access count increases beyond half-life
                if access_count > self.config.access_half_life:
                    excess = access_count - self.config.access_half_life
                    decay_factor = 0.5 ** (excess / self.config.access_half_life)
                    new_weight = max(old_weight * decay_factor, self.config.access_min_weight)
                else:
                    new_weight = old_weight

                if abs(new_weight - old_weight) > 1e-6:
                    conn.execute("""
                        UPDATE memory_items SET weight = ? WHERE id = ?
                    """, (new_weight, item_id))

                    log_id = str(uuid.uuid4())
                    conn.execute("""
                        INSERT INTO decay_log (id, item_id, old_weight, new_weight,
                                             decay_type, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (log_id, item_id, old_weight, new_weight, 'access', now))
                    updated += 1

            conn.commit()

        return updated

    def apply_combined_decay(self, hours_elapsed: Optional[float] = None) -> int:
        """Apply both time and access decay."""
        time_updated = self.apply_time_decay(hours_elapsed)
        access_updated = self.apply_access_decay()

        # Recompute combined weight
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT id, weight FROM memory_items WHERE is_duplicate = 0
            """)
            now = time.time()
            for row in cursor.fetchall():
                item_id, current_weight = row
                # The weight already incorporates both decays from separate passes
                # Log combined decay
                log_id = str(uuid.uuid4())
                conn.execute("""
                    INSERT INTO decay_log (id, item_id, old_weight, new_weight,
                                         decay_type, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (log_id, item_id, current_weight, current_weight, 'combined', now))
            conn.commit()

        return time_updated + access_updated

    def get_items_by_weight(
        self,
        memory_type: Optional[str] = None,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        limit: int = 100
    ) -> List[MemoryItem]:
        """Get items filtered by weight range."""
        conditions = ["weight >= ?", "weight <= ?", "is_duplicate = 0"]
        params = [min_weight, max_weight]

        if memory_type:
            conditions.append("memory_type = ?")
            params.append(memory_type)

        where_clause = " AND ".join(conditions)
        query = f"""
            SELECT * FROM memory_items
            WHERE {where_clause}
            ORDER BY weight DESC
            LIMIT ?
        """
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, params)
            return [self._row_to_item(row) for row in cursor.fetchall()]

    def get_low_weight_items(
        self,
        threshold: float = 0.1,
        memory_type: Optional[str] = None
    ) -> List[MemoryItem]:
        """Get items with weight below threshold (candidates for removal)."""
        return self.get_items_by_weight(memory_type, 0.0, threshold, 1000)

    def prune_low_weight_items(
        self,
        threshold: float = 0.01,
        memory_type: Optional[str] = None,
        dry_run: bool = True
    ) -> List[str]:
        """Remove items with very low weight."""
        items = self.get_low_weight_items(threshold, memory_type)
        item_ids = [item.id for item in items]

        if not dry_run and item_ids:
            placeholders = ','.join('?' * len(item_ids))
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(f"""
                    DELETE FROM memory_items WHERE id IN ({placeholders})
                """, item_ids)
                conn.commit()

        return item_ids

    def deduplicate_all(
        self,
        memory_type: Optional[str] = None,
        threshold: Optional[float] = None
    ) -> int:
        """Run deduplication across all items."""
        threshold = threshold or self.config.simhash_threshold
        merged = 0

        with sqlite3.connect(self.db_path) as conn:
            sql = "SELECT * FROM memory_items WHERE is_duplicate = 0"
            params = []
            if memory_type:
                sql += " AND memory_type = ?"
                params.append(memory_type)

            cursor = conn.execute(sql, params)
            items = [self._row_to_item(row) for row in cursor.fetchall()]

        # Compare all pairs
        for i, item1 in enumerate(items):
            if item1.is_duplicate:
                continue
            for item2 in items[i+1:]:
                if item2.is_duplicate:
                    continue

                sim = self._compute_similarity(item1, item2)
                if sim >= threshold:
                    # Resolve conflict
                    resolved = self._resolve_conflict(item1, item2)
                    if resolved.id == item2.id:
                        # item1 was merged into item2
                        item1.is_duplicate = True
                        item1.duplicate_of = item2.id
                    else:
                        item2.is_duplicate = True
                        item2.duplicate_of = item1.id
                    merged += 1

        return merged

    def get_decay_stats(self) -> Dict[str, Any]:
        """Get decay system statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT
                    COUNT(*) as total,
                    COUNT(CASE WHEN is_duplicate = 1 THEN 1 END) as duplicates,
                    AVG(weight) as avg_weight,
                    MIN(weight) as min_weight,
                    MAX(weight) as max_weight
                FROM memory_items
            """)
            row = cursor.fetchone()

            cursor = conn.execute("""
                SELECT memory_type, COUNT(*), AVG(weight)
                FROM memory_items GROUP BY memory_type
            """)
            type_stats = {
                row[0]: {"count": row[1], "avg_weight": row[2]}
                for row in cursor.fetchall()
            }

            cursor = conn.execute("SELECT COUNT(*) FROM decay_log")
            decay_log_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM deduplication_log")
            dedup_log_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM conflict_resolution_log")
            conflict_log_count = cursor.fetchone()[0]

        return {
            "total_items": row[0],
            "duplicate_items": row[1],
            "unique_items": row[0] - row[1],
            "avg_weight": row[2],
            "min_weight": row[3],
            "max_weight": row[4],
            "by_type": type_stats,
            "decay_log_entries": decay_log_count,
            "deduplication_log_entries": dedup_log_count,
            "conflict_resolution_log_entries": conflict_log_count
        }

    def get_decay_history(
        self,
        item_id: Optional[str] = None,
        decay_type: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Get decay log history."""
        conditions = []
        params = []

        if item_id:
            conditions.append("item_id = ?")
            params.append(item_id)
        if decay_type:
            conditions.append("decay_type = ?")
            params.append(decay_type)

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"""
            SELECT item_id, old_weight, new_weight, decay_type, timestamp
            FROM decay_log {where_clause}
            ORDER BY timestamp DESC LIMIT ?
        """
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, params)
            return [
                {
                    "item_id": row[0],
                    "old_weight": row[1],
                    "new_weight": row[2],
                    "decay_type": row[3],
                    "timestamp": datetime.fromtimestamp(row[4]).isoformat()
                }
                for row in cursor.fetchall()
            ]

    def _row_to_item(self, row) -> MemoryItem:
        embedding = None
        if row[5]:  # embedding blob
            embedding = self._deserialize_embedding(row[5])
        return MemoryItem(
            id=row[0],
            memory_type=row[1],
            content=row[2],
            content_hash=row[3],
            simhash=row[4],
            embedding=embedding,
            timestamp=row[6],
            last_accessed=row[7],
            access_count=row[8],
            confidence=row[9],
            source=row[10],
            metadata=json.loads(row[11]),
            weight=row[12],
            is_duplicate=bool(row[13]),
            duplicate_of=row[14]
        )

    def close(self):
        pass