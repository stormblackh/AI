"""
Episodic Memory - Interaction history with timestamped events, conversations, decisions.
Storage: vector (embeddings) + SQL (metadata, timestamps)
Query: semantic search, temporal range, session-based
Auto-summarization for long conversations
"""

import sqlite3
import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    SentenceTransformer = None


@dataclass
class EpisodicEvent:
    """A single episodic memory event."""
    id: str
    timestamp: float
    session_id: str
    event_type: str  # 'conversation', 'decision', 'action', 'observation'
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    summary: Optional[str] = None
    importance: float = 1.0  # 0.0 to 1.0
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['embedding'] = self.embedding
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EpisodicEvent':
        return cls(**data)


class EpisodicMemory:
    """
    Episodic memory system for storing and retrieving interaction history.
    Uses SQLite for metadata and vector embeddings for semantic search.
    """

    def __init__(
        self,
        db_path: str = "memory/episodic.db",
        embedding_model: str = "all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        auto_summarize_threshold: int = 50,
        summary_model: str = "all-MiniLM-L6-v2"
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        self.auto_summarize_threshold = auto_summarize_threshold

        # Initialize embedding model
        self.embedder = None
        if HAS_SENTENCE_TRANSFORMERS:
            self.embedder = SentenceTransformer(embedding_model)
            self.embedding_dim = self.embedder.get_sentence_embedding_dimension()

        self._init_db()

    def _init_db(self):
        """Initialize SQLite database with required tables."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB,
                    summary TEXT,
                    importance REAL DEFAULT 1.0,
                    tags TEXT NOT NULL DEFAULT '[]',
                    created_at REAL DEFAULT (strftime('%s', 'now'))
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_importance ON events(importance)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    event_count INTEGER DEFAULT 0,
                    summary TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS summaries (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    summary TEXT NOT NULL,
                    event_ids TEXT NOT NULL,
                    created_at REAL DEFAULT (strftime('%s', 'now'))
                )
            """)
            conn.commit()

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for text."""
        if self.embedder is None:
            return None
        emb = self.embedder.encode(text, convert_to_numpy=True)
        return emb.tolist()

    def _serialize_embedding(self, embedding: List[float]) -> bytes:
        """Serialize embedding to bytes for storage."""
        return np.array(embedding, dtype=np.float32).tobytes()

    def _deserialize_embedding(self, blob: bytes) -> List[float]:
        """Deserialize embedding from bytes."""
        return np.frombuffer(blob, dtype=np.float32).tolist()

    def add_event(
        self,
        session_id: str,
        event_type: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        importance: float = 1.0,
        tags: Optional[List[str]] = None,
        timestamp: Optional[float] = None
    ) -> EpisodicEvent:
        """Add a new episodic event."""
        event_id = str(uuid.uuid4())
        ts = timestamp or time.time()
        metadata = metadata or {}
        tags = tags or []

        embedding = self._get_embedding(content)
        embedding_blob = self._serialize_embedding(embedding) if embedding else None

        event = EpisodicEvent(
            id=event_id,
            timestamp=ts,
            session_id=session_id,
            event_type=event_type,
            content=content,
            metadata=metadata,
            embedding=embedding,
            importance=importance,
            tags=tags
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO events (id, timestamp, session_id, event_type, content,
                                  metadata, embedding, importance, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                event_id, ts, session_id, event_type, content,
                json.dumps(metadata), embedding_blob, importance, json.dumps(tags)
            ))

            # Update session
            conn.execute("""
                INSERT INTO sessions (session_id, started_at, event_count)
                VALUES (?, ?, 1)
                ON CONFLICT(session_id) DO UPDATE SET
                    event_count = event_count + 1,
                    ended_at = ?
            """, (session_id, ts, ts))

            conn.commit()

        # Check if auto-summarization needed
        self._maybe_auto_summarize(session_id)

        return event

    def _maybe_auto_summarize(self, session_id: str):
        """Auto-summarize if session has many events."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT event_count FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            row = cursor.fetchone()
            if row and row[0] >= self.auto_summarize_threshold:
                self.summarize_session(session_id)

    def get_event(self, event_id: str) -> Optional[EpisodicEvent]:
        """Retrieve a single event by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM events WHERE id = ?", (event_id,)
            )
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_event(row)

    def query_events(
        self,
        session_id: Optional[str] = None,
        event_type: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        tags: Optional[List[str]] = None,
        min_importance: float = 0.0,
        limit: int = 100,
        offset: int = 0
    ) -> List[EpisodicEvent]:
        """Query events with filters."""
        conditions = ["importance >= ?"]
        params = [min_importance]

        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if start_time:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            conditions.append("timestamp <= ?")
            params.append(end_time)
        if tags:
            # Simple tag matching - any tag in list
            tag_conditions = " OR ".join(["tags LIKE ?"] * len(tags))
            conditions.append(f"({tag_conditions})")
            params.extend([f"%{tag}%" for tag in tags])

        where_clause = " AND ".join(conditions)
        query = f"""
            SELECT * FROM events
            WHERE {where_clause}
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, params)
            return [self._row_to_event(row) for row in cursor.fetchall()]

    def semantic_search(
        self,
        query: str,
        session_id: Optional[str] = None,
        top_k: int = 10,
        min_similarity: float = 0.5
    ) -> List[Tuple[EpisodicEvent, float]]:
        """Semantic search using vector embeddings."""
        if self.embedder is None:
            return []

        query_emb = self._get_embedding(query)
        if not query_emb:
            return []

        query_vec = np.array(query_emb, dtype=np.float32)

        with sqlite3.connect(self.db_path) as conn:
            sql = "SELECT * FROM events WHERE embedding IS NOT NULL"
            params = []
            if session_id:
                sql += " AND session_id = ?"
                params.append(session_id)

            cursor = conn.execute(sql, params)
            results = []
            for row in cursor.fetchall():
                event = self._row_to_event(row)
                if event.embedding:
                    event_vec = np.array(event.embedding, dtype=np.float32)
                    # Cosine similarity
                    sim = np.dot(query_vec, event_vec) / (
                        np.linalg.norm(query_vec) * np.linalg.norm(event_vec) + 1e-8
                    )
                    if sim >= min_similarity:
                        results.append((event, float(sim)))

            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]

    def hybrid_search(
        self,
        query: str,
        session_id: Optional[str] = None,
        event_type: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        top_k: int = 10,
        semantic_weight: float = 0.7,
        temporal_weight: float = 0.3
    ) -> List[Tuple[EpisodicEvent, float]]:
        """Hybrid search combining semantic similarity and temporal relevance."""
        semantic_results = self.semantic_search(query, session_id, top_k * 2)
        if not semantic_results:
            return []

        now = time.time()
        scored = []
        for event, sem_score in semantic_results:
            # Temporal decay: more recent = higher score
            age_hours = (now - event.timestamp) / 3600
            temp_score = np.exp(-age_hours / 168)  # Half-life ~1 week

            # Event type boost
            type_boost = 1.0
            if event_type and event.event_type == event_type:
                type_boost = 1.2

            final_score = (
                semantic_weight * sem_score +
                temporal_weight * temp_score
            ) * type_boost

            scored.append((event, final_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def summarize_session(self, session_id: str) -> Optional[str]:
        """Generate summary for a session using auto-summarization."""
        events = self.query_events(session_id=session_id, limit=1000)
        if not events:
            return None

        # Group events by time windows
        content_parts = []
        for event in reversed(events):  # Chronological order
            content_parts.append(f"[{event.event_type}] {event.content}")

        full_content = "\n".join(content_parts)

        # Simple extractive summary: pick important events
        important_events = [e for e in events if e.importance > 0.7]
        if not important_events:
            important_events = events[-20:]  # Last 20 events

        summary_lines = []
        for event in important_events[-10:]:
            summary_lines.append(f"- {event.content[:200]}")

        summary = f"Session {session_id[:8]} summary ({len(events)} events):\n" + "\n".join(summary_lines)

        # Store summary
        summary_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO summaries (id, session_id, start_time, end_time, summary, event_ids)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                summary_id, session_id,
                events[0].timestamp, events[-1].timestamp,
                summary, json.dumps([e.id for e in events])
            ))
            conn.execute("""
                UPDATE sessions SET summary = ? WHERE session_id = ?
            """, (summary, session_id))
            conn.commit()

        return summary

    def get_session_summary(self, session_id: str) -> Optional[str]:
        """Get existing session summary."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT summary FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            row = cursor.fetchone()
            return row[0] if row else None

    def get_recent_events(
        self,
        hours: float = 24,
        session_id: Optional[str] = None,
        limit: int = 50
    ) -> List[EpisodicEvent]:
        """Get recent events within time window."""
        start_time = time.time() - (hours * 3600)
        return self.query_events(
            session_id=session_id,
            start_time=start_time,
            limit=limit
        )

    def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """Get statistics for a session."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT
                    COUNT(*) as total_events,
                    MIN(timestamp) as first_event,
                    MAX(timestamp) as last_event,
                    AVG(importance) as avg_importance,
                    COUNT(DISTINCT event_type) as event_types
                FROM events WHERE session_id = ?
            """, (session_id,))
            row = cursor.fetchone()

            cursor = conn.execute("""
                SELECT event_type, COUNT(*) FROM events
                WHERE session_id = ? GROUP BY event_type
            """, (session_id,))
            type_counts = dict(cursor.fetchall())

        if not row or row[0] == 0:
            return {"session_id": session_id, "total_events": 0}

        return {
            "session_id": session_id,
            "total_events": row[0],
            "first_event": datetime.fromtimestamp(row[1]).isoformat() if row[1] else None,
            "last_event": datetime.fromtimestamp(row[2]).isoformat() if row[2] else None,
            "avg_importance": row[3],
            "event_types": row[4],
            "type_counts": type_counts
        }

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List all sessions with basic info."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT session_id, started_at, ended_at, event_count, summary
                FROM sessions ORDER BY started_at DESC LIMIT ?
            """, (limit,))
            return [
                {
                    "session_id": row[0],
                    "started_at": datetime.fromtimestamp(row[1]).isoformat(),
                    "ended_at": datetime.fromtimestamp(row[2]).isoformat() if row[2] else None,
                    "event_count": row[3],
                    "summary": row[4]
                }
                for row in cursor.fetchall()
            ]

    def delete_session(self, session_id: str) -> bool:
        """Delete all events for a session."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM summaries WHERE session_id = ?", (session_id,))
            conn.commit()
            return cursor.rowcount > 0

    def _row_to_event(self, row) -> EpisodicEvent:
        """Convert database row to EpisodicEvent."""
        embedding = None
        if row[6]:  # embedding blob
            embedding = self._deserialize_embedding(row[6])
        return EpisodicEvent(
            id=row[0],
            timestamp=row[1],
            session_id=row[2],
            event_type=row[3],
            content=row[4],
            metadata=json.loads(row[5]),
            embedding=embedding,
            summary=row[7],
            importance=row[8],
            tags=json.loads(row[9])
        )

    def export_session(self, session_id: str, output_path: str):
        """Export session events to JSON file."""
        events = self.query_events(session_id=session_id, limit=10000)
        summary = self.get_session_summary(session_id)
        stats = self.get_session_stats(session_id)

        data = {
            "session_id": session_id,
            "stats": stats,
            "summary": summary,
            "events": [e.to_dict() for e in events]
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def close(self):
        """Close any open resources."""
        pass  # SQLite connections are per-operation