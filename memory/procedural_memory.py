"""
Procedural Memory - Learned skills: code patterns, tool sequences, workflows
Storage: embedding + execution trace
Retrieval: similarity to current context, success rate weighting
"""

import sqlite3
import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    SentenceTransformer = None


@dataclass
class Skill:
    """A learned procedural skill (code pattern, tool sequence, workflow)."""
    id: str
    name: str
    description: str
    skill_type: str  # 'code_pattern', 'tool_sequence', 'workflow', 'macro'
    steps: List[Dict[str, Any]] = field(default_factory=list)  # Ordered steps
    parameters: Dict[str, Any] = field(default_factory=dict)  # Parameter schema
    preconditions: List[str] = field(default_factory=list)  # Required context
    postconditions: List[str] = field(default_factory=list)  # Expected outcomes
    embedding: Optional[List[float]] = None
    success_rate: float = 0.0  # 0.0 to 1.0
    execution_count: int = 0
    total_reward: float = 0.0  # Cumulative reward
    avg_execution_time: float = 0.0
    tags: List[str] = field(default_factory=list)
    source: str = "learned"  # 'learned', 'taught', 'discovered'
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['embedding'] = self.embedding
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Skill':
        return cls(**data)

    def get_signature(self) -> str:
        """Get a signature string for this skill."""
        step_sigs = [f"{s.get('tool', s.get('action', 'unknown'))}" for s in self.steps]
        return f"{self.skill_type}:{'->'.join(step_sigs)}"


@dataclass
class ExecutionTrace:
    """Record of a skill execution."""
    id: str
    skill_id: str
    timestamp: float
    context: Dict[str, Any]  # Input context
    steps_executed: List[Dict[str, Any]]  # Actual steps taken
    outputs: List[Any] = field(default_factory=list)
    success: bool = True
    reward: float = 0.0
    execution_time: float = 0.0
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExecutionTrace':
        return cls(**data)


class ProceduralMemory:
    """
    Procedural memory system for learned skills and execution patterns.
    Stores skills with embeddings for similarity-based retrieval.
    Tracks execution traces for success rate weighting.
    """

    def __init__(
        self,
        db_path: str = "memory/procedural.db",
        embedding_model: str = "all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        min_success_rate: float = 0.3
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        self.min_success_rate = min_success_rate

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
                CREATE TABLE IF NOT EXISTS skills (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    skill_type TEXT NOT NULL,
                    steps TEXT NOT NULL DEFAULT '[]',
                    parameters TEXT NOT NULL DEFAULT '{}',
                    preconditions TEXT NOT NULL DEFAULT '[]',
                    postconditions TEXT NOT NULL DEFAULT '[]',
                    embedding BLOB,
                    success_rate REAL DEFAULT 0.0,
                    execution_count INTEGER DEFAULT 0,
                    total_reward REAL DEFAULT 0.0,
                    avg_execution_time REAL DEFAULT 0.0,
                    tags TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'learned',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_used REAL NOT NULL,
                    version INTEGER DEFAULT 1
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_skills_type ON skills(skill_type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_skills_success ON skills(success_rate)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_skills_tags ON skills(tags)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_skills_last_used ON skills(last_used)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS execution_traces (
                    id TEXT PRIMARY KEY,
                    skill_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    context TEXT NOT NULL DEFAULT '{}',
                    steps_executed TEXT NOT NULL DEFAULT '[]',
                    outputs TEXT NOT NULL DEFAULT '[]',
                    success INTEGER NOT NULL DEFAULT 1,
                    reward REAL DEFAULT 0.0,
                    execution_time REAL DEFAULT 0.0,
                    error TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (skill_id) REFERENCES skills(id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_skill ON execution_traces(skill_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_time ON execution_traces(timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_success ON execution_traces(success)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS skill_versions (
                    id TEXT PRIMARY KEY,
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    steps TEXT NOT NULL,
                    parameters TEXT NOT NULL,
                    success_rate REAL NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (skill_id) REFERENCES skills(id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_versions_skill ON skill_versions(skill_id)
            """)

            conn.commit()

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for text."""
        if self.embedder is None:
            return None
        emb = self.embedder.encode(text, convert_to_numpy=True)
        return emb.tolist()

    def _serialize_embedding(self, embedding: List[float]) -> bytes:
        return np.array(embedding, dtype=np.float32).tobytes()

    def _deserialize_embedding(self, blob: bytes) -> List[float]:
        return np.frombuffer(blob, dtype=np.float32).tolist()

    def _skill_to_text(self, skill: Skill) -> str:
        """Convert skill to text for embedding."""
        parts = [skill.name, skill.description, skill.skill_type]
        parts.extend([f"{s.get('tool', s.get('action', ''))}" for s in skill.steps])
        parts.extend(skill.tags)
        return " ".join(parts)

    def add_skill(
        self,
        name: str,
        description: str,
        skill_type: str,
        steps: List[Dict[str, Any]],
        parameters: Optional[Dict[str, Any]] = None,
        preconditions: Optional[List[str]] = None,
        postconditions: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        source: str = "learned"
    ) -> Skill:
        """Add a new skill."""
        skill_id = str(uuid.uuid4())
        now = time.time()
        parameters = parameters or {}
        preconditions = preconditions or []
        postconditions = postconditions or []
        tags = tags or []

        text_for_embedding = self._skill_to_text(Skill(
            id=skill_id, name=name, description=description,
            skill_type=skill_type, steps=steps, tags=tags
        ))
        embedding = self._get_embedding(text_for_embedding)
        embedding_blob = self._serialize_embedding(embedding) if embedding else None

        skill = Skill(
            id=skill_id,
            name=name,
            description=description,
            skill_type=skill_type,
            steps=steps,
            parameters=parameters,
            preconditions=preconditions,
            postconditions=postconditions,
            embedding=embedding,
            tags=tags,
            source=source,
            created_at=now,
            updated_at=now,
            last_used=now
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO skills (id, name, description, skill_type, steps, parameters,
                                  preconditions, postconditions, embedding, tags, source,
                                  created_at, updated_at, last_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                skill_id, name, description, skill_type,
                json.dumps(steps), json.dumps(parameters),
                json.dumps(preconditions), json.dumps(postconditions),
                embedding_blob, json.dumps(tags), source, now, now, now
            ))
            conn.commit()

        return skill

    def get_skill(self, skill_id: str) -> Optional[Skill]:
        """Get skill by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM skills WHERE id = ?", (skill_id,))
            row = cursor.fetchone()
            if row:
                return self._row_to_skill(row)
        return None

    def get_skill_by_name(self, name: str) -> Optional[Skill]:
        """Get skill by name."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM skills WHERE name = ?", (name,))
            row = cursor.fetchone()
            if row:
                return self._row_to_skill(row)
        return None

    def update_skill(
        self,
        skill_id: str,
        steps: Optional[List[Dict[str, Any]]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> Optional[Skill]:
        """Update a skill (creates new version)."""
        skill = self.get_skill(skill_id)
        if not skill:
            return None

        # Save current version
        self._save_version(skill)

        # Update fields
        if steps is not None:
            skill.steps = steps
        if parameters is not None:
            skill.parameters = parameters
        if description is not None:
            skill.description = description
        if tags is not None:
            skill.tags = tags

        skill.version += 1
        skill.updated_at = time.time()

        # Recompute embedding
        text_for_embedding = self._skill_to_text(skill)
        embedding = self._get_embedding(text_for_embedding)
        skill.embedding = embedding
        embedding_blob = self._serialize_embedding(embedding) if embedding else None

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE skills SET
                    steps = ?, parameters = ?, description = ?, tags = ?,
                    embedding = ?, version = ?, updated_at = ?
                WHERE id = ?
            """, (
                json.dumps(skill.steps), json.dumps(skill.parameters),
                skill.description, json.dumps(skill.tags),
                embedding_blob, skill.version, skill.updated_at, skill_id
            ))
            conn.commit()

        return skill

    def _save_version(self, skill: Skill):
        """Save current skill state as a version."""
        version_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO skill_versions (id, skill_id, version, steps, parameters,
                                          success_rate, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                version_id, skill.id, skill.version,
                json.dumps(skill.steps), json.dumps(skill.parameters),
                skill.success_rate, time.time()
            ))
            conn.commit()

    def record_execution(
        self,
        skill_id: str,
        context: Dict[str, Any],
        steps_executed: List[Dict[str, Any]],
        outputs: List[Any],
        success: bool,
        reward: float = 0.0,
        execution_time: float = 0.0,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ExecutionTrace:
        """Record a skill execution trace."""
        trace_id = str(uuid.uuid4())
        now = time.time()
        metadata = metadata or {}

        trace = ExecutionTrace(
            id=trace_id,
            skill_id=skill_id,
            timestamp=now,
            context=context,
            steps_executed=steps_executed,
            outputs=outputs,
            success=success,
            reward=reward,
            execution_time=execution_time,
            error=error,
            metadata=metadata
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO execution_traces (id, skill_id, timestamp, context,
                                            steps_executed, outputs, success, reward,
                                            execution_time, error, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trace_id, skill_id, now, json.dumps(context),
                json.dumps(steps_executed), json.dumps(outputs),
                1 if success else 0, reward, execution_time, error,
                json.dumps(metadata)
            ))

            # Update skill statistics
            skill = self.get_skill(skill_id)
            if skill:
                skill.execution_count += 1
                skill.total_reward += reward
                skill.last_used = now

                # Update success rate (exponential moving average)
                alpha = 0.1
                skill.success_rate = (1 - alpha) * skill.success_rate + alpha * (1.0 if success else 0.0)

                # Update avg execution time
                skill.avg_execution_time = (
                    (skill.avg_execution_time * (skill.execution_count - 1) + execution_time)
                    / skill.execution_count
                )

                conn.execute("""
                    UPDATE skills SET
                        execution_count = ?, total_reward = ?, success_rate = ?,
                        avg_execution_time = ?, last_used = ?
                    WHERE id = ?
                """, (
                    skill.execution_count, skill.total_reward, skill.success_rate,
                    skill.avg_execution_time, skill.last_used, skill_id
                ))

            conn.commit()

        return trace

    def get_execution_traces(
        self,
        skill_id: str,
        limit: int = 50,
        success_only: bool = False
    ) -> List[ExecutionTrace]:
        """Get execution traces for a skill."""
        with sqlite3.connect(self.db_path) as conn:
            sql = "SELECT * FROM execution_traces WHERE skill_id = ?"
            params = [skill_id]
            if success_only:
                sql += " AND success = 1"
            sql += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)

            cursor = conn.execute(sql, params)
            return [self._row_to_trace(row) for row in cursor.fetchall()]

    def query_skills(
        self,
        skill_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        min_success_rate: Optional[float] = None,
        min_executions: int = 0,
        limit: int = 50,
        offset: int = 0
    ) -> List[Skill]:
        """Query skills with filters."""
        conditions = []
        params = []

        if skill_type:
            conditions.append("skill_type = ?")
            params.append(skill_type)

        if tags:
            tag_conds = " OR ".join(["tags LIKE ?"] * len(tags))
            conditions.append(f"({tag_conds})")
            params.extend([f"%{tag}%" for tag in tags])

        min_sr = min_success_rate if min_success_rate is not None else self.min_success_rate
        conditions.append("success_rate >= ?")
        params.append(min_sr)

        conditions.append("execution_count >= ?")
        params.append(min_executions)

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"""
            SELECT * FROM skills
            {where_clause}
            ORDER BY success_rate DESC, execution_count DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, params)
            return [self._row_to_skill(row) for row in cursor.fetchall()]

    def semantic_search_skills(
        self,
        query: str,
        skill_type: Optional[str] = None,
        top_k: int = 10,
        min_similarity: float = 0.5
    ) -> List[Tuple[Skill, float]]:
        """Semantic search for skills using vector embeddings."""
        if self.embedder is None:
            return []

        query_emb = self._get_embedding(query)
        if not query_emb:
            return []

        query_vec = np.array(query_emb, dtype=np.float32)

        with sqlite3.connect(self.db_path) as conn:
            sql = "SELECT * FROM skills WHERE embedding IS NOT NULL"
            params = []
            if skill_type:
                sql += " AND skill_type = ?"
                params.append(skill_type)

            cursor = conn.execute(sql, params)
            results = []
            for row in cursor.fetchall():
                skill = self._row_to_skill(row)
                if skill.embedding:
                    skill_vec = np.array(skill.embedding, dtype=np.float32)
                    sim = np.dot(query_vec, skill_vec) / (
                        np.linalg.norm(query_vec) * np.linalg.norm(skill_vec) + 1e-8
                    )
                    if sim >= min_similarity:
                        results.append((skill, float(sim)))

            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]

    def retrieve_skills_for_context(
        self,
        context: Dict[str, Any],
        current_goal: str = "",
        available_tools: Optional[List[str]] = None,
        top_k: int = 5
    ) -> List[Tuple[Skill, float]]:
        """
        Retrieve skills relevant to current context and goal.
        Combines semantic similarity with success rate and applicability.
        """
        # Build query from context and goal
        query_parts = [current_goal]
        query_parts.extend(str(v) for v in context.values() if isinstance(v, str))
        query = " ".join(query_parts)

        # Semantic search
        semantic_results = self.semantic_search_skills(query, top_k=top_k * 3)
        if not semantic_results:
            return []

        # Score by relevance, success rate, and tool compatibility
        scored = []
        for skill, sem_score in semantic_results:
            # Success rate weight
            success_weight = skill.success_rate

            # Tool compatibility
            tool_compat = 1.0
            if available_tools:
                skill_tools = set()
                for step in skill.steps:
                    tool = step.get('tool') or step.get('action')
                    if tool:
                        skill_tools.add(tool.lower())
                available_lower = set(t.lower() for t in available_tools)
                if skill_tools:
                    tool_compat = len(skill_tools & available_lower) / len(skill_tools)

            # Recency boost
            age_hours = (time.time() - skill.last_used) / 3600
            recency_boost = np.exp(-age_hours / 168)  # Half-life ~1 week

            # Execution count confidence
            exec_confidence = min(1.0, skill.execution_count / 10.0)

            final_score = (
                0.4 * sem_score +
                0.3 * success_weight +
                0.15 * tool_compat +
                0.1 * recency_boost +
                0.05 * exec_confidence
            )

            scored.append((skill, final_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_skill_versions(self, skill_id: str) -> List[Dict[str, Any]]:
        """Get all versions of a skill."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT version, steps, parameters, success_rate, created_at
                FROM skill_versions WHERE skill_id = ? ORDER BY version
            """, (skill_id,))
            return [
                {
                    "version": row[0],
                    "steps": json.loads(row[1]),
                    "parameters": json.loads(row[2]),
                    "success_rate": row[3],
                    "created_at": datetime.fromtimestamp(row[4]).isoformat()
                }
                for row in cursor.fetchall()
            ]

    def revert_skill(self, skill_id: str, version: int) -> Optional[Skill]:
        """Revert skill to a previous version."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT steps, parameters FROM skill_versions
                WHERE skill_id = ? AND version = ?
            """, (skill_id, version))
            row = cursor.fetchone()
            if not row:
                return None

            steps = json.loads(row[0])
            parameters = json.loads(row[1])

            return self.update_skill(skill_id, steps=steps, parameters=parameters)

    def delete_skill(self, skill_id: str) -> bool:
        """Delete a skill and its traces."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM execution_traces WHERE skill_id = ?", (skill_id,))
            conn.execute("DELETE FROM skill_versions WHERE skill_id = ?", (skill_id,))
            cursor = conn.execute("DELETE FROM skills WHERE id = ?", (skill_id,))
            conn.commit()
            return cursor.rowcount > 0

    def get_stats(self) -> Dict[str, Any]:
        """Get procedural memory statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM skills")
            skill_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM execution_traces")
            trace_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT skill_type, COUNT(*) FROM skills GROUP BY skill_type")
            type_counts = dict(cursor.fetchall())

            cursor = conn.execute("""
                SELECT AVG(success_rate), AVG(execution_count), AVG(avg_execution_time)
                FROM skills WHERE execution_count > 0
            """)
            row = cursor.fetchone()
            avg_success = row[0] if row[0] else 0
            avg_executions = row[1] if row[1] else 0
            avg_time = row[2] if row[2] else 0

        return {
            "skill_count": skill_count,
            "execution_trace_count": trace_count,
            "skill_types": type_counts,
            "avg_success_rate": avg_success,
            "avg_executions_per_skill": avg_executions,
            "avg_execution_time": avg_time
        }

    def export_skills(self, output_path: str):
        """Export skills to JSON."""
        skills = self.query_skills(limit=10000)
        data = {
            "skills": [s.to_dict() for s in skills]
        }
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def _row_to_skill(self, row) -> Skill:
        embedding = None
        if row[8]:  # embedding blob
            embedding = self._deserialize_embedding(row[8])
        return Skill(
            id=row[0],
            name=row[1],
            description=row[2],
            skill_type=row[3],
            steps=json.loads(row[4]),
            parameters=json.loads(row[5]),
            preconditions=json.loads(row[6]),
            postconditions=json.loads(row[7]),
            embedding=embedding,
            success_rate=row[9],
            execution_count=row[10],
            total_reward=row[11],
            avg_execution_time=row[12],
            tags=json.loads(row[13]),
            source=row[14],
            created_at=row[15],
            updated_at=row[16],
            last_used=row[17],
            version=row[18]
        )

    def _row_to_trace(self, row) -> ExecutionTrace:
        return ExecutionTrace(
            id=row[0],
            skill_id=row[1],
            timestamp=row[2],
            context=json.loads(row[3]),
            steps_executed=json.loads(row[4]),
            outputs=json.loads(row[5]),
            success=bool(row[6]),
            reward=row[7],
            execution_time=row[8],
            error=row[9],
            metadata=json.loads(row[10])
        )

    def close(self):
        pass