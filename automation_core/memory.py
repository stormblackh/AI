"""
Cross-Session Agent Memory Module

Provides persistent memory across sessions using SQLite + vector (Chroma/FAISS local).
Stores goals, plans, executions, outcomes, learned patterns.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sqlite3
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from enum import Enum

logger = logging.getLogger(__name__)


class MemoryType(Enum):
    """Type of memory entry."""
    GOAL = "goal"
    PLAN = "plan"
    EXECUTION = "execution"
    OUTCOME = "outcome"
    PATTERN = "pattern"
    SKILL_EFFECTIVENESS = "skill_effectiveness"
    CONTEXT = "context"
    DECISION = "decision"
    ERROR = "error"
    FEEDBACK = "feedback"


@dataclass
class MemoryEntry:
    """A single memory entry."""
    id: str
    memory_type: MemoryType
    content: Dict[str, Any]
    tags: List[str] = field(default_factory=list)
    project: str = "default"
    session_id: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = field(default=None, repr=False)
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["memory_type"] = self.memory_type.value
        data.pop("embedding", None)  # Don't serialize embedding
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryEntry":
        data = data.copy()
        data["memory_type"] = MemoryType(data["memory_type"])
        return cls(**data)


@dataclass
class ExecutionRecord:
    """Record of a goal execution."""
    goal: str
    plan_id: str
    steps: List[Dict[str, Any]]
    results: List[Dict[str, Any]]
    success: bool
    total_tokens: int
    total_cost: float
    duration_seconds: float
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LearnedPattern:
    """A learned pattern from past executions."""
    id: str
    pattern_type: str  # "success", "failure", "optimization", "anti-pattern"
    description: str
    context: Dict[str, Any]
    applicability: List[str]  # Task types this applies to
    confidence: float
    usage_count: int = 0
    success_rate: float = 0.0
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)


class VectorStore(ABC):
    """Abstract vector store interface."""
    
    @abstractmethod
    def add(self, id: str, embedding: List[float], metadata: Dict[str, Any]) -> None:
        pass
    
    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 10, filter: Optional[Dict] = None) -> List[Tuple[str, float, Dict]]:
        pass
    
    @abstractmethod
    def delete(self, id: str) -> bool:
        pass
    
    @abstractmethod
    def get(self, id: str) -> Optional[Tuple[List[float], Dict]]:
        pass
    
    @abstractmethod
    def persist(self) -> None:
        pass
    
    @abstractmethod
    def close(self) -> None:
        pass


class SQLiteVectorStore(VectorStore):
    """SQLite-based vector store with optional FAISS/Chroma backend."""
    
    def __init__(self, db_path: str, dimension: int = 384, use_faiss: bool = False):
        self.db_path = db_path
        self.dimension = dimension
        self.use_faiss = use_faiss
        self._conn: Optional[sqlite3.Connection] = None
        self._faiss_index = None
        self._id_to_idx: Dict[str, int] = {}
        self._idx_to_id: List[str] = []
        self._lock = threading.RLock()
        self._init_db()
        
        if use_faiss:
            self._init_faiss()
    
    def _init_db(self) -> None:
        """Initialize SQLite database."""
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS vectors (
                id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                metadata TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_vectors_created 
            ON vectors(created_at)
        """)
        self._conn.commit()
        
        # Load existing vectors for FAISS
        if self.use_faiss and self._faiss_index is not None:
            self._load_faiss_index()
    
    def _init_faiss(self) -> None:
        """Initialize FAISS index."""
        try:
            import faiss
            self._faiss_index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
            logger.info("FAISS index initialized")
        except ImportError:
            logger.warning("FAISS not available, falling back to SQLite search")
            self.use_faiss = False
    
    def _load_faiss_index(self) -> None:
        """Load vectors into FAISS index."""
        if not self.use_faiss or self._faiss_index is None:
            return
        
        import numpy as np
        cursor = self._conn.execute("SELECT id, embedding FROM vectors")
        vectors = []
        for row in cursor:
            id_, embedding_blob = row
            embedding = np.frombuffer(embedding_blob, dtype=np.float32)
            if len(embedding) == self.dimension:
                idx = len(self._idx_to_id)
                self._id_to_idx[id_] = idx
                self._idx_to_id.append(id_)
                vectors.append(embedding)
        
        if vectors:
            vectors_array = np.vstack(vectors).astype(np.float32)
            # Normalize for cosine similarity
            faiss.normalize_L2(vectors_array)
            self._faiss_index.add(vectors_array)
            logger.info(f"Loaded {len(vectors)} vectors into FAISS index")
    
    def add(self, id: str, embedding: List[float], metadata: Dict[str, Any]) -> None:
        with self._lock:
            import numpy as np
            embedding_array = np.array(embedding, dtype=np.float32)
            embedding_blob = embedding_array.tobytes()
            
            self._conn.execute(
                "INSERT OR REPLACE INTO vectors (id, embedding, metadata, created_at) VALUES (?, ?, ?, ?)",
                (id, embedding_blob, json.dumps(metadata), time.time())
            )
            self._conn.commit()
            
            if self.use_faiss and self._faiss_index is not None:
                # Normalize for cosine similarity
                faiss.normalize_L2(embedding_array.reshape(1, -1))
                
                if id in self._id_to_idx:
                    # Update existing - FAISS doesn't support update, rebuild
                    self._rebuild_faiss()
                else:
                    idx = len(self._idx_to_id)
                    self._id_to_idx[id] = idx
                    self._idx_to_id.append(id)
                    self._faiss_index.add(embedding_array.reshape(1, -1))
    
    def _rebuild_faiss(self) -> None:
        """Rebuild FAISS index from database."""
        if not self.use_faiss or self._faiss_index is None:
            return
        
        import faiss
        import numpy as np
        
        self._faiss_index = faiss.IndexFlatIP(self.dimension)
        self._id_to_idx.clear()
        self._idx_to_id.clear()
        self._load_faiss_index()
    
    def search(self, query_embedding: List[float], top_k: int = 10, filter: Optional[Dict] = None) -> List[Tuple[str, float, Dict]]:
        with self._lock:
            import numpy as np
            query_array = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
            
            if self.use_faiss and self._faiss_index is not None and self._faiss_index.ntotal > 0:
                # FAISS search
                faiss.normalize_L2(query_array)
                scores, indices = self._faiss_index.search(query_array, min(top_k * 2, self._faiss_index.ntotal))
                
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx < 0 or idx >= len(self._idx_to_id):
                        continue
                    id_ = self._idx_to_id[idx]
                    # Get metadata from SQLite
                    cursor = self._conn.execute("SELECT metadata FROM vectors WHERE id = ?", (id_,))
                    row = cursor.fetchone()
                    if row:
                        metadata = json.loads(row[0])
                        # Apply filter if provided
                        if filter and not self._match_filter(metadata, filter):
                            continue
                        results.append((id_, float(score), metadata))
                        if len(results) >= top_k:
                            break
                return results
            else:
                # Fallback to SQLite brute force
                return self._search_sqlite(query_embedding, top_k, filter)
    
    def _search_sqlite(self, query_embedding: List[float], top_k: int, filter: Optional[Dict]) -> List[Tuple[str, float, Dict]]:
        """Brute force search using SQLite."""
        import numpy as np
        query_array = np.array(query_embedding, dtype=np.float32)
        
        # Normalize query
        query_norm = np.linalg.norm(query_array)
        if query_norm > 0:
            query_array = query_array / query_norm
        
        cursor = self._conn.execute("SELECT id, embedding, metadata FROM vectors")
        results = []
        
        for id_, embedding_blob, metadata_json in cursor:
            metadata = json.loads(metadata_json)
            if filter and not self._match_filter(metadata, filter):
                continue
            
            embedding = np.frombuffer(embedding_blob, dtype=np.float32)
            if len(embedding) != self.dimension:
                continue
            
            # Cosine similarity
            emb_norm = np.linalg.norm(embedding)
            if emb_norm > 0:
                embedding = embedding / emb_norm
                score = float(np.dot(query_array, embedding))
                results.append((id_, score, metadata))
        
        results.sort(key=lambda x: -x[1])
        return results[:top_k]
    
    def _match_filter(self, metadata: Dict, filter: Dict) -> bool:
        """Check if metadata matches filter."""
        for key, value in filter.items():
            if key not in metadata:
                return False
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            elif metadata[key] != value:
                return False
        return True
    
    def delete(self, id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM vectors WHERE id = ?", (id,))
            self._conn.commit()
            
            if self.use_faiss and self._faiss_index is not None:
                if id in self._id_to_idx:
                    self._rebuild_faiss()
                    return True
            return cursor.rowcount > 0
    
    def get(self, id: str) -> Optional[Tuple[List[float], Dict]]:
        with self._lock:
            import numpy as np
            cursor = self._conn.execute("SELECT embedding, metadata FROM vectors WHERE id = ?", (id,))
            row = cursor.fetchone()
            if row:
                embedding_blob, metadata_json = row
                embedding = np.frombuffer(embedding_blob, dtype=np.float32).tolist()
                metadata = json.loads(metadata_json)
                return embedding, metadata
            return None
    
    def persist(self) -> None:
        with self._lock:
            self._conn.commit()
    
    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.commit()
                self._conn.close()
                self._conn = None


class AgentMemory:
    """
    Cross-session agent memory with SQLite + vector storage.
    
    Stores:
    - Goals, plans, executions, outcomes
    - Learned patterns and best practices
    - Skill effectiveness metrics
    - Context for continuity across sessions
    """
    
    def __init__(self, config: Optional[Any] = None):
        self.config = config
        
        # Paths
        if config and hasattr(config, 'memory'):
            self.db_path = os.path.expanduser(config.memory.db_path)
            self.vector_db_path = os.path.expanduser(config.memory.vector_db_path)
            self.vector_dimension = config.memory.vector_dimension
            self.max_entries = config.memory.max_entries
            self.summary_threshold = config.memory.summary_threshold
        else:
            self.db_path = os.path.expanduser("~/.config/kilo-swarm/memory.db")
            self.vector_db_path = os.path.expanduser("~/.config/kilo-swarm/vector_db")
            self.vector_dimension = 384
            self.max_entries = 10000
            self.summary_threshold = 50
        
        # Ensure directories exist
        db_parent = Path(self.db_path).parent
        vector_parent = Path(self.vector_db_path).parent
        logger.debug(f"Creating directories: {db_parent}, {vector_parent}")
        db_parent.mkdir(parents=True, exist_ok=True)
        vector_parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize stores
        self._init_sqlite()
        vector_db_file = os.path.join(self.vector_db_path, "vectors.db")
        self._vector_store = SQLiteVectorStore(
            vector_db_file,
            dimension=self.vector_dimension,
            use_faiss=True
        )
        
        # Embedding model (lazy loaded)
        self._embedding_model = None
        self._lock = threading.RLock()
        
        # Session tracking
        self.session_id = str(uuid.uuid4())[:8]
        self._current_context: Dict[str, Any] = {}
        
        # Pattern cache
        self._pattern_cache: Dict[str, LearnedPattern] = {}
        self._load_patterns()
        
        logger.info(f"AgentMemory initialized (session: {self.session_id})")
    
    def _init_sqlite(self) -> None:
        """Initialize SQLite database with tables."""
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        
        # Memory entries table
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_entries (
                id TEXT PRIMARY KEY,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT NOT NULL,
                project TEXT NOT NULL,
                session_id TEXT NOT NULL,
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL
            )
        """)
        
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_type 
            ON memory_entries(memory_type)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_project 
            ON memory_entries(project)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_session 
            ON memory_entries(session_id)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_timestamp 
            ON memory_entries(timestamp)
        """)
        
        # Execution records table
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS execution_records (
                id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                steps TEXT NOT NULL,
                results TEXT NOT NULL,
                success INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                total_cost REAL NOT NULL,
                duration_seconds REAL NOT NULL,
                error TEXT,
                metadata TEXT NOT NULL,
                timestamp REAL NOT NULL
            )
        """)
        
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_exec_goal 
            ON execution_records(goal)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_exec_success 
            ON execution_records(success)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_exec_timestamp 
            ON execution_records(timestamp)
        """)
        
        # Skill effectiveness table
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS skill_effectiveness (
                tool_name TEXT PRIMARY KEY,
                total_calls INTEGER NOT NULL DEFAULT 0,
                successful_calls INTEGER NOT NULL DEFAULT 0,
                failed_calls INTEGER NOT NULL DEFAULT 0,
                avg_tokens REAL NOT NULL DEFAULT 0,
                avg_cost REAL NOT NULL DEFAULT 0,
                avg_latency_ms REAL NOT NULL DEFAULT 0,
                last_updated REAL NOT NULL
            )
        """)
        
        # Patterns table
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS learned_patterns (
                id TEXT PRIMARY KEY,
                pattern_type TEXT NOT NULL,
                description TEXT NOT NULL,
                context TEXT NOT NULL,
                applicability TEXT NOT NULL,
                confidence REAL NOT NULL,
                usage_count INTEGER NOT NULL DEFAULT 0,
                success_rate REAL NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                last_used REAL NOT NULL
            )
        """)
        
        self._conn.commit()
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using local model."""
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                logger.warning("sentence-transformers not available, using random embeddings")
                import random
                return [random.random() for _ in range(self.vector_dimension)]
        
        embedding = self._embedding_model.encode(text)
        return embedding.tolist()
    
    def _load_patterns(self) -> None:
        """Load learned patterns from database."""
        cursor = self._conn.execute("SELECT * FROM learned_patterns")
        for row in cursor:
            pattern = LearnedPattern(
                id=row[0],
                pattern_type=row[1],
                description=row[2],
                context=json.loads(row[3]),
                applicability=json.loads(row[4]),
                confidence=row[5],
                usage_count=row[6],
                success_rate=row[7],
                created_at=row[8],
                last_used=row[9]
            )
            self._pattern_cache[pattern.id] = pattern
    
    # ==================== Core Memory Operations ====================
    
    def remember(
        self,
        goal: str,
        plan: Dict[str, Any],
        result: Dict[str, Any],
        success: bool,
        session_id: Optional[str] = None
    ) -> str:
        """
        Remember a complete goal execution.
        
        Args:
            goal: The goal that was pursued
            plan: The execution plan
            result: The execution result
            success: Whether execution succeeded
            session_id: Optional session ID (defaults to current)
        
        Returns:
            Memory entry ID
        """
        session_id = session_id or self.session_id
        entry_id = str(uuid.uuid4())
        
        # Create execution record
        execution = ExecutionRecord(
            goal=goal,
            plan_id=plan.get("id", ""),
            steps=plan.get("steps", []),
            results=result.get("step_results", []),
            success=success,
            total_tokens=result.get("total_tokens", 0),
            total_cost=result.get("total_cost", 0.0),
            duration_seconds=result.get("duration_seconds", 0.0),
            error=result.get("error"),
            metadata=result.get("metadata", {})
        )
        
        with self._lock:
            # Store execution record
            self._conn.execute("""
                INSERT INTO execution_records 
                (id, goal, plan_id, steps, results, success, total_tokens, 
                 total_cost, duration_seconds, error, metadata, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry_id, goal, execution.plan_id,
                json.dumps(execution.steps), json.dumps(execution.results),
                1 if success else 0, execution.total_tokens,
                execution.total_cost, execution.duration_seconds,
                execution.error, json.dumps(execution.metadata), time.time()
            ))
            
            # Store as memory entry
            self._store_memory_entry(
                entry_id=entry_id,
                memory_type=MemoryType.EXECUTION,
                content={
                    "goal": goal,
                    "plan": plan,
                    "result": result,
                    "success": success
                },
                tags=["execution", "goal"],
                project=self._current_context.get("project", "default"),
                session_id=session_id
            )
            
            self._conn.commit()
        
        # Generate embedding for semantic search
        embedding_text = f"Goal: {goal}\nPlan: {json.dumps(plan)}\nResult: {json.dumps(result)}"
        embedding = self._get_embedding(embedding_text)
        self._vector_store.add(entry_id, embedding, {
            "type": "execution",
            "goal": goal,
            "success": success,
            "session_id": session_id
        })
        
        # Learn patterns from this execution
        self._learn_from_execution(execution)
        
        # Auto-summarize if threshold reached
        self._maybe_summarize()
        
        return entry_id
    
    def _store_memory_entry(
        self,
        entry_id: str,
        memory_type: MemoryType,
        content: Dict[str, Any],
        tags: List[str],
        project: str,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Store a memory entry in SQLite."""
        self._conn.execute("""
            INSERT INTO memory_entries 
            (id, memory_type, content, tags, project, session_id, timestamp, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            entry_id, memory_type.value, json.dumps(content),
            json.dumps(tags), project, session_id, time.time(),
            json.dumps(metadata or {})
        ))
    
    def recall(self, similar_goal: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Recall past executions similar to a goal.
        
        Args:
            similar_goal: Goal to find similar executions for
            limit: Maximum results
        
        Returns:
            List of past executions with similarity scores
        """
        embedding = self._get_embedding(similar_goal)
        results = self._vector_store.search(embedding, top_k=limit, filter={"type": "execution"})
        
        executions = []
        for id_, score, metadata in results:
            cursor = self._conn.execute(
                "SELECT * FROM execution_records WHERE id = ?", (id_,)
            )
            row = cursor.fetchone()
            if row:
                executions.append({
                    "id": row[0],
                    "goal": row[1],
                    "plan_id": row[2],
                    "steps": json.loads(row[3]),
                    "results": json.loads(row[4]),
                    "success": bool(row[5]),
                    "total_tokens": row[6],
                    "total_cost": row[7],
                    "duration_seconds": row[8],
                    "error": row[9],
                    "metadata": json.loads(row[10]),
                    "timestamp": row[11],
                    "similarity_score": score
                })
        
        return executions
    
    def get_patterns(self, task_type: str) -> List[LearnedPattern]:
        """
        Get learned patterns applicable to a task type.
        
        Args:
            task_type: Type of task (e.g., "coding", "analysis", "deployment")
        
        Returns:
            List of applicable patterns sorted by confidence
        """
        applicable = []
        for pattern in self._pattern_cache.values():
            if task_type in pattern.applicability or "general" in pattern.applicability:
                applicable.append(pattern)
        
        applicable.sort(key=lambda p: -p.confidence)
        return applicable
    
    def update_skill_effectiveness(
        self,
        tool: str,
        success: bool,
        tokens: int = 0,
        cost: float = 0.0,
        latency_ms: float = 0.0
    ) -> None:
        """
        Update skill/tool effectiveness metrics.
        
        Args:
            tool: Tool name
            success: Whether the tool call succeeded
            tokens: Tokens used
            cost: Cost in USD
            latency_ms: Latency in milliseconds
        """
        with self._lock:
            # Get current stats
            cursor = self._conn.execute(
                "SELECT * FROM skill_effectiveness WHERE tool_name = ?", (tool,)
            )
            row = cursor.fetchone()
            
            if row:
                total_calls = row[1] + 1
                successful_calls = row[2] + (1 if success else 0)
                failed_calls = row[3] + (0 if success else 1)
                
                # Update running averages
                avg_tokens = (row[4] * row[1] + tokens) / total_calls
                avg_cost = (row[5] * row[1] + cost) / total_calls
                avg_latency = (row[6] * row[1] + latency_ms) / total_calls
                
                self._conn.execute("""
                    UPDATE skill_effectiveness SET
                        total_calls = ?,
                        successful_calls = ?,
                        failed_calls = ?,
                        avg_tokens = ?,
                        avg_cost = ?,
                        avg_latency_ms = ?,
                        last_updated = ?
                    WHERE tool_name = ?
                """, (total_calls, successful_calls, failed_calls,
                      avg_tokens, avg_cost, avg_latency, time.time(), tool))
            else:
                self._conn.execute("""
                    INSERT INTO skill_effectiveness 
                    (tool_name, total_calls, successful_calls, failed_calls,
                     avg_tokens, avg_cost, avg_latency_ms, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (tool, 1, 1 if success else 0, 0 if success else 1,
                      tokens, cost, latency_ms, time.time()))
            
            self._conn.commit()
    
    def get_skill_effectiveness(self, tool: str) -> Optional[Dict[str, Any]]:
        """Get effectiveness metrics for a tool."""
        cursor = self._conn.execute(
            "SELECT * FROM skill_effectiveness WHERE tool_name = ?", (tool,)
        )
        row = cursor.fetchone()
        if row:
            return {
                "tool": row[0],
                "total_calls": row[1],
                "successful_calls": row[2],
                "failed_calls": row[3],
                "success_rate": row[2] / row[1] if row[1] > 0 else 0,
                "avg_tokens": row[4],
                "avg_cost": row[5],
                "avg_latency_ms": row[6],
                "last_updated": row[7]
            }
        return None
    
    def get_all_skill_effectiveness(self) -> List[Dict[str, Any]]:
        """Get effectiveness metrics for all tools."""
        cursor = self._conn.execute("SELECT * FROM skill_effectiveness ORDER BY success_rate DESC")
        results = []
        for row in cursor:
            results.append({
                "tool": row[0],
                "total_calls": row[1],
                "successful_calls": row[2],
                "failed_calls": row[3],
                "success_rate": row[2] / row[1] if row[1] > 0 else 0,
                "avg_tokens": row[4],
                "avg_cost": row[5],
                "avg_latency_ms": row[6],
                "last_updated": row[7]
            })
        return results
    
    # ==================== Pattern Learning ====================
    
    def _learn_from_execution(self, execution: ExecutionRecord) -> None:
        """Learn patterns from an execution."""
        # Success patterns
        if execution.success:
            self._add_pattern(
                pattern_type="success",
                description=f"Successful execution for: {execution.goal[:100]}",
                context={
                    "goal": execution.goal,
                    "plan_steps": len(execution.steps),
                    "total_tokens": execution.total_tokens,
                    "total_cost": execution.total_cost
                },
                applicability=self._extract_task_types(execution.goal),
                confidence=0.8
            )
        
        # Failure patterns
        else:
            self._add_pattern(
                pattern_type="failure",
                description=f"Failed execution for: {execution.goal[:100]} - {execution.error}",
                context={
                    "goal": execution.goal,
                    "error": execution.error,
                    "failed_step": self._find_failed_step(execution)
                },
                applicability=self._extract_task_types(execution.goal),
                confidence=0.7
            )
        
        # Optimization patterns (if efficient)
        if execution.success and execution.duration_seconds < 60:
            self._add_pattern(
                pattern_type="optimization",
                description=f"Fast execution pattern for: {execution.goal[:100]}",
                context={
                    "goal": execution.goal,
                    "duration": execution.duration_seconds,
                    "steps": len(execution.steps)
                },
                applicability=self._extract_task_types(execution.goal),
                confidence=0.6
            )
    
    def _add_pattern(
        self,
        pattern_type: str,
        description: str,
        context: Dict[str, Any],
        applicability: List[str],
        confidence: float
    ) -> None:
        """Add or update a learned pattern."""
        # Check for similar existing pattern
        pattern_id = self._find_similar_pattern(pattern_type, description)
        
        if pattern_id and pattern_id in self._pattern_cache:
            pattern = self._pattern_cache[pattern_id]
            pattern.usage_count += 1
            pattern.last_used = time.time()
            # Update confidence based on usage
            pattern.confidence = min(0.95, pattern.confidence + 0.01)
        else:
            pattern_id = str(uuid.uuid4())
            pattern = LearnedPattern(
                id=pattern_id,
                pattern_type=pattern_type,
                description=description,
                context=context,
                applicability=applicability,
                confidence=confidence
            )
            self._pattern_cache[pattern_id] = pattern
        
        # Persist
        with self._lock:
            self._conn.execute("""
                INSERT OR REPLACE INTO learned_patterns
                (id, pattern_type, description, context, applicability,
                 confidence, usage_count, success_rate, created_at, last_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                pattern.id, pattern.pattern_type, pattern.description,
                json.dumps(pattern.context), json.dumps(pattern.applicability),
                pattern.confidence, pattern.usage_count, pattern.success_rate,
                pattern.created_at, pattern.last_used
            ))
            self._conn.commit()
    
    def _find_similar_pattern(self, pattern_type: str, description: str) -> Optional[str]:
        """Find similar existing pattern."""
        for pid, pattern in self._pattern_cache.items():
            if pattern.pattern_type == pattern_type:
                # Simple similarity check
                if self._text_similarity(pattern.description, description) > 0.7:
                    return pid
        return None
    
    def _text_similarity(self, a: str, b: str) -> float:
        """Simple text similarity (Jaccard on words)."""
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)
    
    def _extract_task_types(self, goal: str) -> List[str]:
        """Extract task types from goal description."""
        goal_lower = goal.lower()
        types = ["general"]
        
        keywords = {
            "coding": ["code", "implement", "function", "class", "api", "endpoint"],
            "analysis": ["analyze", "review", "audit", "inspect", "check"],
            "deployment": ["deploy", "release", "publish", "ci/cd", "pipeline"],
            "testing": ["test", "unit test", "integration test", "e2e"],
            "refactoring": ["refactor", "cleanup", "optimize", "improve"],
            "debugging": ["debug", "fix", "error", "bug", "issue"],
            "documentation": ["document", "readme", "comment", "docstring"],
            "security": ["security", "audit", "vulnerability", "auth", "permission"],
            "database": ["database", "sql", "query", "migration", "schema"],
            "frontend": ["ui", "frontend", "react", "vue", "component", "css"],
            "backend": ["backend", "server", "api", "service", "microservice"],
        }
        
        for task_type, kw_list in keywords.items():
            if any(kw in goal_lower for kw in kw_list):
                types.append(task_type)
        
        return types
    
    def _find_failed_step(self, execution: ExecutionRecord) -> Optional[Dict]:
        """Find the step that failed."""
        for i, result in enumerate(execution.results):
            if not result.get("success", True):
                return {
                    "step_index": i,
                    "step_id": execution.steps[i].get("id") if i < len(execution.steps) else None,
                    "error": result.get("error")
                }
        return None
    
    # ==================== Context Management ====================
    
    def set_context(self, key: str, value: Any) -> None:
        """Set a context value for current session."""
        self._current_context[key] = value
        
        # Persist context
        entry_id = str(uuid.uuid4())
        self._store_memory_entry(
            entry_id=entry_id,
            memory_type=MemoryType.CONTEXT,
            content={key: value},
            tags=["context", "session"],
            project=self._current_context.get("project", "default"),
            session_id=self.session_id
        )
        self._conn.commit()
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """Get a context value."""
        return self._current_context.get(key, default)
    
    def get_all_context(self) -> Dict[str, Any]:
        """Get all context for current session."""
        return self._current_context.copy()
    
    def load_session_context(self, session_id: str) -> Dict[str, Any]:
        """Load context from a previous session."""
        cursor = self._conn.execute(
            "SELECT content FROM memory_entries WHERE session_id = ? AND memory_type = ?",
            (session_id, MemoryType.CONTEXT.value)
        )
        context = {}
        for row in cursor:
            context.update(json.loads(row[0]))
        return context
    
    # ==================== Summarization ====================
    
    def _maybe_summarize(self) -> None:
        """Auto-summarize old memories if threshold reached."""
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM memory_entries WHERE memory_type = ?",
            (MemoryType.EXECUTION.value,)
        )
        count = cursor.fetchone()[0]
        
        if count > self.summary_threshold:
            self._create_summary()
    
    def _create_summary(self) -> None:
        """Create a summary of recent executions."""
        cursor = self._conn.execute("""
            SELECT goal, success, total_tokens, total_cost, duration_seconds
            FROM execution_records
            ORDER BY timestamp DESC
            LIMIT ?
        """, (self.summary_threshold,))
        
        executions = cursor.fetchall()
        if not executions:
            return
        
        total = len(executions)
        successful = sum(1 for e in executions if e[1])
        avg_tokens = sum(e[2] for e in executions) / total
        avg_cost = sum(e[3] for e in executions) / total
        avg_duration = sum(e[4] for e in executions) / total
        
        summary = {
            "period": f"Last {total} executions",
            "success_rate": successful / total,
            "avg_tokens": avg_tokens,
            "avg_cost": avg_cost,
            "avg_duration": avg_duration,
            "goals": [e[0] for e in executions]
        }
        
        entry_id = str(uuid.uuid4())
        self._store_memory_entry(
            entry_id=entry_id,
            memory_type=MemoryType.PATTERN,
            content=summary,
            tags=["summary", "auto-generated"],
            project=self._current_context.get("project", "default"),
            session_id=self.session_id
        )
        self._conn.commit()
        logger.info(f"Created execution summary: {successful}/{total} success rate")
    
    # ==================== Query Methods ====================
    
    def search_memory(
        self,
        query: str,
        memory_types: Optional[List[MemoryType]] = None,
        project: Optional[str] = None,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Search memory entries by text query."""
        embedding = self._get_embedding(query)
        
        filter_dict = {}
        if project:
            filter_dict["project"] = project
        
        results = self._vector_store.search(embedding, top_k=limit * 2, filter=filter_dict if filter_dict else None)
        
        entries = []
        for id_, score, metadata in results:
            cursor = self._conn.execute(
                "SELECT * FROM memory_entries WHERE id = ?", (id_,)
            )
            row = cursor.fetchone()
            if row:
                mem_type = MemoryType(row[1])
                if memory_types and mem_type not in memory_types:
                    continue
                entries.append({
                    "id": row[0],
                    "type": mem_type.value,
                    "content": json.loads(row[2]),
                    "tags": json.loads(row[3]),
                    "project": row[4],
                    "session_id": row[5],
                    "timestamp": row[6],
                    "metadata": json.loads(row[7]),
                    "similarity_score": score
                })
                if len(entries) >= limit:
                    break
        
        return entries
    
    def get_recent_executions(self, limit: int = 20, project: Optional[str] = None) -> List[Dict]:
        """Get recent execution records."""
        query = "SELECT * FROM execution_records"
        params = []
        
        if project:
            # Join with memory_entries to filter by project
            query = """
                SELECT e.* FROM execution_records e
                JOIN memory_entries m ON e.id = m.id
                WHERE m.project = ?
                ORDER BY e.timestamp DESC
                LIMIT ?
            """
            params = [project, limit]
        else:
            query += " ORDER BY timestamp DESC LIMIT ?"
            params = [limit]
        
        cursor = self._conn.execute(query, params)
        results = []
        for row in cursor:
            results.append({
                "id": row[0],
                "goal": row[1],
                "plan_id": row[2],
                "steps": json.loads(row[3]),
                "results": json.loads(row[4]),
                "success": bool(row[5]),
                "total_tokens": row[6],
                "total_cost": row[7],
                "duration_seconds": row[8],
                "error": row[9],
                "metadata": json.loads(row[10]),
                "timestamp": row[11]
            })
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        with self._lock:
            stats = {
                "session_id": self.session_id,
                "total_entries": 0,
                "by_type": {},
                "executions": 0,
                "successful_executions": 0,
                "patterns_learned": len(self._pattern_cache),
                "skills_tracked": 0
            }
            
            # Count by type
            cursor = self._conn.execute(
                "SELECT memory_type, COUNT(*) FROM memory_entries GROUP BY memory_type"
            )
            for row in cursor:
                stats["by_type"][row[0]] = row[1]
                stats["total_entries"] += row[1]
            
            # Execution stats
            cursor = self._conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) FROM execution_records"
            )
            row = cursor.fetchone()
            stats["executions"] = row[0]
            stats["successful_executions"] = row[1] or 0
            
            # Skill stats
            cursor = self._conn.execute("SELECT COUNT(*) FROM skill_effectiveness")
            stats["skills_tracked"] = cursor.fetchone()[0]
            
            return stats
    
    def export_memory(self, output_path: str) -> None:
        """Export all memory to JSON file."""
        with self._lock:
            data = {
                "exported_at": time.time(),
                "session_id": self.session_id,
                "memory_entries": [],
                "execution_records": [],
                "skill_effectiveness": [],
                "learned_patterns": []
            }
            
            cursor = self._conn.execute("SELECT * FROM memory_entries")
            for row in cursor:
                data["memory_entries"].append({
                    "id": row[0], "memory_type": row[1], "content": json.loads(row[2]),
                    "tags": json.loads(row[3]), "project": row[4], "session_id": row[5],
                    "timestamp": row[6], "metadata": json.loads(row[7])
                })
            
            cursor = self._conn.execute("SELECT * FROM execution_records")
            for row in cursor:
                data["execution_records"].append({
                    "id": row[0], "goal": row[1], "plan_id": row[2],
                    "steps": json.loads(row[3]), "results": json.loads(row[4]),
                    "success": bool(row[5]), "total_tokens": row[6],
                    "total_cost": row[7], "duration_seconds": row[8],
                    "error": row[9], "metadata": json.loads(row[10]),
                    "timestamp": row[11]
                })
            
            cursor = self._conn.execute("SELECT * FROM skill_effectiveness")
            for row in cursor:
                data["skill_effectiveness"].append({
                    "tool": row[0], "total_calls": row[1], "successful_calls": row[2],
                    "failed_calls": row[3], "avg_tokens": row[4], "avg_cost": row[5],
                    "avg_latency_ms": row[6], "last_updated": row[7]
                })
            
            for pattern in self._pattern_cache.values():
                data["learned_patterns"].append(asdict(pattern))
            
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            logger.info(f"Exported memory to {output_path}")
    
    def close(self) -> None:
        """Close memory stores."""
        self._vector_store.close()
        if self._conn:
            self._conn.commit()
            self._conn.close()
            self._conn = None
        logger.info("AgentMemory closed")


# Global memory instance
_default_memory: Optional[AgentMemory] = None


def get_memory(config: Optional[Any] = None) -> AgentMemory:
    """Get or create default agent memory."""
    global _default_memory
    if _default_memory is None:
        _default_memory = AgentMemory(config)
    return _default_memory


def reset_memory() -> None:
    """Reset default memory (for testing)."""
    global _default_memory
    if _default_memory:
        _default_memory.close()
    _default_memory = None


# CLI for memory management
def main():
    """CLI for memory management."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Agent Memory CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # stats command
    stats_parser = subparsers.add_parser('stats', help='Show memory stats')
    stats_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # recall command
    recall_parser = subparsers.add_parser('recall', help='Recall similar executions')
    recall_parser.add_argument('goal', help='Goal to search for')
    recall_parser.add_argument('--limit', type=int, default=10, help='Max results')
    recall_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # patterns command
    patterns_parser = subparsers.add_parser('patterns', help='Show learned patterns')
    patterns_parser.add_argument('--task-type', help='Filter by task type')
    patterns_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # skills command
    skills_parser = subparsers.add_parser('skills', help='Show skill effectiveness')
    skills_parser.add_argument('--tool', help='Specific tool')
    skills_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # search command
    search_parser = subparsers.add_parser('search', help='Search memory')
    search_parser.add_argument('query', help='Search query')
    search_parser.add_argument('--type', action='append', help='Memory types to search')
    search_parser.add_argument('--limit', type=int, default=20, help='Max results')
    search_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # export command
    export_parser = subparsers.add_parser('export', help='Export memory')
    export_parser.add_argument('output', help='Output file path')
    
    # recent command
    recent_parser = subparsers.add_parser('recent', help='Show recent executions')
    recent_parser.add_argument('--limit', type=int, default=20, help='Max results')
    recent_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    memory = get_memory()
    
    if args.command == 'stats':
        stats = memory.get_stats()
        if args.json:
            print(json.dumps(stats, indent=2))
        else:
            print(f"Session: {stats['session_id']}")
            print(f"Total entries: {stats['total_entries']}")
            print(f"By type: {stats['by_type']}")
            print(f"Executions: {stats['executions']} ({stats['successful_executions']} successful)")
            print(f"Patterns learned: {stats['patterns_learned']}")
            print(f"Skills tracked: {stats['skills_tracked']}")
    
    elif args.command == 'recall':
        results = memory.recall(args.goal, args.limit)
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        else:
            for r in results:
                status = "[OK]" if r["success"] else "[FAIL]"
                print(f"{status} {r['goal'][:80]} (similarity: {r['similarity_score']:.2f})")
                print(f"  Tokens: {r['total_tokens']}, Cost: ${r['total_cost']:.4f}, Duration: {r['duration_seconds']:.1f}s")
    
    elif args.command == 'patterns':
        patterns = memory.get_patterns(args.task_type or "general")
        if args.json:
            print(json.dumps([asdict(p) for p in patterns], indent=2, default=str))
        else:
            for p in patterns:
                print(f"[{p.pattern_type}] {p.description}")
                print(f"  Confidence: {p.confidence:.2f}, Used: {p.usage_count}x")
                print(f"  Applies to: {', '.join(p.applicability)}")
    
    elif args.command == 'skills':
        if args.tool:
            eff = memory.get_skill_effectiveness(args.tool)
            if eff:
                if args.json:
                    print(json.dumps(eff, indent=2))
                else:
                    print(f"Tool: {eff['tool']}")
                    print(f"  Calls: {eff['total_calls']} (Success: {eff['successful_calls']}, Failed: {eff['failed_calls']})")
                    print(f"  Success rate: {eff['success_rate']:.1%}")
                    print(f"  Avg tokens: {eff['avg_tokens']:.0f}, Avg cost: ${eff['avg_cost']:.4f}, Avg latency: {eff['avg_latency_ms']:.0f}ms")
            else:
                print(f"No data for tool: {args.tool}")
        else:
            skills = memory.get_all_skill_effectiveness()
            if args.json:
                print(json.dumps(skills, indent=2))
            else:
                for s in skills:
                    print(f"{s['tool']}: {s['success_rate']:.1%} success ({s['total_calls']} calls)")
    
    elif args.command == 'search':
        types = [MemoryType(t) for t in args.type] if args.type else None
        results = memory.search_memory(args.query, types, limit=args.limit)
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        else:
            for r in results:
                print(f"[{r['type']}] {r['content'].get('goal', str(r['content'])[:80])} (score: {r['similarity_score']:.2f})")
    
    elif args.command == 'export':
        memory.export_memory(args.output)
        print(f"Exported to {args.output}")
    
    elif args.command == 'recent':
        results = memory.get_recent_executions(args.limit)
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        else:
            for r in results:
                status = "[OK]" if r["success"] else "[FAIL]"
                print(f"{status} {r['goal'][:80]}")
                print(f"  Tokens: {r['total_tokens']}, Cost: ${r['total_cost']:.4f}, Duration: {r['duration_seconds']:.1f}s")


if __name__ == "__main__":
    main()