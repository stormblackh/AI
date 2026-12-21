"""
Scratchpad - Cross-session state: checkpoints, working memory, task continuity
Persistent: JSONL + SQLite
Serialization: session state, variables, intermediate results
"""

import sqlite3
import json
import time
import uuid
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
import pickle


@dataclass
class Checkpoint:
    """A saved checkpoint of session state."""
    id: str
    session_id: str
    name: str
    description: str
    state: Dict[str, Any]  # Full session state snapshot
    variables: Dict[str, Any]  # Key variables at checkpoint
    step: int  # Step number in task
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_checkpoint_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Checkpoint':
        return cls(**data)


@dataclass
class WorkingMemoryEntry:
    """An entry in working memory (short-term, frequently accessed)."""
    key: str
    value: Any
    session_id: str
    scope: str = "global"  # 'global', 'task', 'step'
    ttl: Optional[float] = None  # Time to live in seconds
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Handle non-serializable values
        try:
            json.dumps(d['value'])
        except (TypeError, ValueError):
            d['value'] = {"_pickled": True, "_data": pickle.dumps(d['value']).hex()}
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WorkingMemoryEntry':
        value = data['value']
        if isinstance(value, dict) and value.get('_pickled'):
            value = pickle.loads(bytes.fromhex(value['_data']))
        data['value'] = value
        return cls(**data)


@dataclass
class TaskContext:
    """Context for a task, enabling continuity across sessions."""
    id: str
    session_id: str
    task_name: str
    task_description: str
    status: str = "active"  # 'active', 'paused', 'completed', 'failed'
    current_step: int = 0
    total_steps: int = 0
    state: Dict[str, Any] = field(default_factory=dict)
    variables: Dict[str, Any] = field(default_factory=dict)
    intermediate_results: List[Dict[str, Any]] = field(default_factory=list)
    checkpoints: List[str] = field(default_factory=list)  # Checkpoint IDs
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskContext':
        return cls(**data)


class Scratchpad:
    """
    Cross-session scratchpad for maintaining state, checkpoints, and working memory.
    Uses SQLite for structured data and JSONL for append-only logs.
    """

    def __init__(
        self,
        db_path: str = "memory/scratchpad.db",
        jsonl_path: str = "memory/scratchpad.jsonl",
        default_session_id: str = "default"
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = Path(jsonl_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_session_id = default_session_id
        self._lock = threading.RLock()
        self._init_db()
        self._init_jsonl()

    def _init_db(self):
        """Initialize SQLite database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    last_active REAL NOT NULL,
                    state TEXT NOT NULL DEFAULT '{}',
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    state TEXT NOT NULL,
                    variables TEXT NOT NULL DEFAULT '{}',
                    step INTEGER DEFAULT 0,
                    timestamp REAL NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    parent_checkpoint_id TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_checkpoints_session ON checkpoints(session_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_checkpoints_time ON checkpoints(timestamp)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS working_memory (
                    session_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    ttl REAL,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    tags TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (session_id, scope, key)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_wm_session ON working_memory(session_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_wm_scope ON working_memory(scope)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_wm_ttl ON working_memory(ttl)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_contexts (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    task_name TEXT NOT NULL,
                    task_description TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    current_step INTEGER DEFAULT 0,
                    total_steps INTEGER DEFAULT 0,
                    state TEXT NOT NULL DEFAULT '{}',
                    variables TEXT NOT NULL DEFAULT '{}',
                    intermediate_results TEXT NOT NULL DEFAULT '[]',
                    checkpoints TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    completed_at REAL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_tasks_session ON task_contexts(session_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_tasks_status ON task_contexts(status)
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_variables (
                    session_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (session_id, key)
                )
            """)

            conn.commit()

    def _init_jsonl(self):
        """Initialize JSONL log file."""
        if not self.jsonl_path.exists():
            self.jsonl_path.touch()

    def _log_jsonl(self, event_type: str, data: Dict[str, Any]):
        """Append event to JSONL log."""
        entry = {
            "timestamp": time.time(),
            "event_type": event_type,
            "data": data
        }
        with open(self.jsonl_path, 'a') as f:
            f.write(json.dumps(entry, default=str) + '\n')

    def _serialize_value(self, value: Any) -> str:
        """Serialize value for storage."""
        try:
            return json.dumps(value, default=str)
        except (TypeError, ValueError):
            return json.dumps({"_pickled": True, "_data": pickle.dumps(value).hex()})

    def _deserialize_value(self, value_str: str) -> Any:
        """Deserialize value from storage."""
        try:
            data = json.loads(value_str)
            if isinstance(data, dict) and data.get('_pickled'):
                return pickle.loads(bytes.fromhex(data['_data']))
            return data
        except (json.JSONDecodeError, ValueError):
            return value_str

    # Session management
    def create_session(self, session_id: Optional[str] = None, metadata: Optional[Dict] = None) -> str:
        """Create a new session."""
        session_id = session_id or str(uuid.uuid4())
        now = time.time()
        metadata = metadata or {}

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO sessions (session_id, created_at, last_active, state, metadata)
                VALUES (?, ?, ?, ?, ?)
            """, (session_id, now, now, '{}', json.dumps(metadata)))
            conn.commit()

        self._log_jsonl("session_created", {"session_id": session_id, "metadata": metadata})
        return session_id

    def get_session(self, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get session info."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT session_id, created_at, last_active, state, metadata FROM sessions WHERE session_id = ?",
                (session_id,)
            )
            row = cursor.fetchone()
            if row:
                return {
                    "session_id": row[0],
                    "created_at": row[1],
                    "last_active": row[2],
                    "state": json.loads(row[3]),
                    "metadata": json.loads(row[4])
                }
        return None

    def update_session_state(self, state: Dict[str, Any], session_id: Optional[str] = None):
        """Update session state."""
        session_id = session_id or self.default_session_id
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE sessions SET state = ?, last_active = ? WHERE session_id = ?
            """, (json.dumps(state), now, session_id))
            conn.commit()

    def update_session_activity(self, session_id: Optional[str] = None):
        """Update session last active timestamp."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE sessions SET last_active = ? WHERE session_id = ?",
                        (time.time(), session_id))
            conn.commit()

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List all sessions."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT session_id, created_at, last_active, state, metadata
                FROM sessions ORDER BY last_active DESC LIMIT ?
            """, (limit,))
            return [
                {
                    "session_id": row[0],
                    "created_at": row[1],
                    "last_active": row[2],
                    "state": json.loads(row[3]),
                    "metadata": json.loads(row[4])
                }
                for row in cursor.fetchall()
            ]

    # Checkpoint management
    def create_checkpoint(
        self,
        name: str,
        state: Dict[str, Any],
        variables: Optional[Dict[str, Any]] = None,
        step: int = 0,
        description: str = "",
        session_id: Optional[str] = None,
        parent_checkpoint_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Checkpoint:
        """Create a checkpoint of current state."""
        session_id = session_id or self.default_session_id
        checkpoint_id = str(uuid.uuid4())
        now = time.time()
        variables = variables or {}
        metadata = metadata or {}

        checkpoint = Checkpoint(
            id=checkpoint_id,
            session_id=session_id,
            name=name,
            description=description,
            state=state,
            variables=variables,
            step=step,
            timestamp=now,
            metadata=metadata,
            parent_checkpoint_id=parent_checkpoint_id
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO checkpoints (id, session_id, name, description, state, variables,
                                       step, timestamp, metadata, parent_checkpoint_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                checkpoint_id, session_id, name, description,
                json.dumps(state), json.dumps(variables), step, now,
                json.dumps(metadata), parent_checkpoint_id
            ))
            conn.commit()

        self._log_jsonl("checkpoint_created", checkpoint.to_dict())
        return checkpoint

    def get_checkpoint(self, checkpoint_id: str) -> Optional[Checkpoint]:
        """Get a checkpoint by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM checkpoints WHERE id = ?", (checkpoint_id,))
            row = cursor.fetchone()
            if row:
                return Checkpoint(
                    id=row[0],
                    session_id=row[1],
                    name=row[2],
                    description=row[3],
                    state=json.loads(row[4]),
                    variables=json.loads(row[5]),
                    step=row[6],
                    timestamp=row[7],
                    metadata=json.loads(row[8]),
                    parent_checkpoint_id=row[9]
                )
        return None

    def list_checkpoints(
        self,
        session_id: Optional[str] = None,
        limit: int = 50
    ) -> List[Checkpoint]:
        """List checkpoints for a session."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT * FROM checkpoints WHERE session_id = ?
                ORDER BY timestamp DESC LIMIT ?
            """, (session_id, limit))
            return [
                Checkpoint(
                    id=row[0],
                    session_id=row[1],
                    name=row[2],
                    description=row[3],
                    state=json.loads(row[4]),
                    variables=json.loads(row[5]),
                    step=row[6],
                    timestamp=row[7],
                    metadata=json.loads(row[8]),
                    parent_checkpoint_id=row[9]
                )
                for row in cursor.fetchall()
            ]

    def restore_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        """Restore state from a checkpoint."""
        checkpoint = self.get_checkpoint(checkpoint_id)
        if checkpoint:
            self._log_jsonl("checkpoint_restored", {"checkpoint_id": checkpoint_id})
            return {"state": checkpoint.state, "variables": checkpoint.variables}
        return None

    def delete_checkpoint(self, checkpoint_id: str) -> bool:
        """Delete a checkpoint."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM checkpoints WHERE id = ?", (checkpoint_id,))
            conn.commit()
            return cursor.rowcount > 0

    # Working memory
    def set_working_memory(
        self,
        key: str,
        value: Any,
        session_id: Optional[str] = None,
        scope: str = "global",
        ttl: Optional[float] = None,
        tags: Optional[List[str]] = None
    ):
        """Set a working memory entry."""
        session_id = session_id or self.default_session_id
        now = time.time()
        tags = tags or []
        value_str = self._serialize_value(value)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO working_memory
                (session_id, scope, key, value, ttl, created_at, last_accessed, access_count, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (session_id, scope, key, value_str, ttl, now, now, 0, json.dumps(tags)))
            conn.commit()

    def get_working_memory(
        self,
        key: str,
        session_id: Optional[str] = None,
        scope: str = "global"
    ) -> Any:
        """Get a working memory entry."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT value, ttl, created_at FROM working_memory
                WHERE session_id = ? AND scope = ? AND key = ?
            """, (session_id, scope, key))
            row = cursor.fetchone()
            if row:
                value_str, ttl, created_at = row
                # Check TTL
                if ttl and (time.time() - created_at) > ttl:
                    self.delete_working_memory(key, session_id, scope)
                    return None

                # Update access
                conn.execute("""
                    UPDATE working_memory SET last_accessed = ?, access_count = access_count + 1
                    WHERE session_id = ? AND scope = ? AND key = ?
                """, (time.time(), session_id, scope, key))
                conn.commit()

                return self._deserialize_value(value_str)
        return None

    def delete_working_memory(
        self,
        key: str,
        session_id: Optional[str] = None,
        scope: str = "global"
    ) -> bool:
        """Delete a working memory entry."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                DELETE FROM working_memory WHERE session_id = ? AND scope = ? AND key = ?
            """, (session_id, scope, key))
            conn.commit()
            return cursor.rowcount > 0

    def clear_working_memory(
        self,
        session_id: Optional[str] = None,
        scope: Optional[str] = None
    ):
        """Clear working memory for session/scope."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            if scope:
                conn.execute("DELETE FROM working_memory WHERE session_id = ? AND scope = ?",
                           (session_id, scope))
            else:
                conn.execute("DELETE FROM working_memory WHERE session_id = ?", (session_id,))
            conn.commit()

    def list_working_memory(
        self,
        session_id: Optional[str] = None,
        scope: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List working memory entries."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            if scope:
                cursor = conn.execute("""
                    SELECT key, value, ttl, created_at, last_accessed, access_count, tags
                    FROM working_memory WHERE session_id = ? AND scope = ?
                """, (session_id, scope))
            else:
                cursor = conn.execute("""
                    SELECT key, value, ttl, created_at, last_accessed, access_count, tags
                    FROM working_memory WHERE session_id = ?
                """, (session_id,))

            return [
                {
                    "key": row[0],
                    "value": self._deserialize_value(row[1]),
                    "ttl": row[2],
                    "created_at": row[3],
                    "last_accessed": row[4],
                    "access_count": row[5],
                    "tags": json.loads(row[6])
                }
                for row in cursor.fetchall()
            ]

    def cleanup_expired_working_memory(self) -> int:
        """Remove expired working memory entries."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                DELETE FROM working_memory WHERE ttl IS NOT NULL AND (created_at + ttl) < ?
            """, (now,))
            conn.commit()
            return cursor.rowcount

    # Session variables (persistent key-value)
    def set_variable(self, key: str, value: Any, session_id: Optional[str] = None):
        """Set a persistent session variable."""
        session_id = session_id or self.default_session_id
        value_str = self._serialize_value(value)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO session_variables (session_id, key, value, updated_at)
                VALUES (?, ?, ?, ?)
            """, (session_id, key, value_str, time.time()))
            conn.commit()

    def get_variable(self, key: str, session_id: Optional[str] = None, default: Any = None) -> Any:
        """Get a persistent session variable."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT value FROM session_variables WHERE session_id = ? AND key = ?
            """, (session_id, key))
            row = cursor.fetchone()
            if row:
                return self._deserialize_value(row[0])
        return default

    def delete_variable(self, key: str, session_id: Optional[str] = None) -> bool:
        """Delete a session variable."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                DELETE FROM session_variables WHERE session_id = ? AND key = ?
            """, (session_id, key))
            conn.commit()
            return cursor.rowcount > 0

    def list_variables(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """List all session variables."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT key, value FROM session_variables WHERE session_id = ?
            """, (session_id,))
            return {row[0]: self._deserialize_value(row[1]) for row in cursor.fetchall()}

    # Task context management
    def create_task(
        self,
        task_name: str,
        task_description: str,
        total_steps: int = 0,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> TaskContext:
        """Create a new task context."""
        session_id = session_id or self.default_session_id
        task_id = str(uuid.uuid4())
        now = time.time()
        metadata = metadata or {}

        task = TaskContext(
            id=task_id,
            session_id=session_id,
            task_name=task_name,
            task_description=task_description,
            total_steps=total_steps,
            created_at=now,
            updated_at=now,
            metadata=metadata
        )

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO task_contexts (id, session_id, task_name, task_description,
                                         status, current_step, total_steps, state, variables,
                                         intermediate_results, checkpoints, created_at,
                                         updated_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                task_id, session_id, task_name, task_description,
                task.status, task.current_step, task.total_steps,
                json.dumps(task.state), json.dumps(task.variables),
                json.dumps(task.intermediate_results), json.dumps(task.checkpoints),
                task.created_at, task.updated_at, json.dumps(metadata)
            ))
            conn.commit()

        self._log_jsonl("task_created", task.to_dict())
        return task

    def get_task(self, task_id: str) -> Optional[TaskContext]:
        """Get task context by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM task_contexts WHERE id = ?", (task_id,))
            row = cursor.fetchone()
            if row:
                return TaskContext(
                    id=row[0],
                    session_id=row[1],
                    task_name=row[2],
                    task_description=row[3],
                    status=row[4],
                    current_step=row[5],
                    total_steps=row[6],
                    state=json.loads(row[7]),
                    variables=json.loads(row[8]),
                    intermediate_results=json.loads(row[9]),
                    checkpoints=json.loads(row[10]),
                    created_at=row[11],
                    updated_at=row[12],
                    completed_at=row[13],
                    metadata=json.loads(row[14])
                )
        return None

    def get_active_task(self, session_id: Optional[str] = None) -> Optional[TaskContext]:
        """Get the currently active task for a session."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT * FROM task_contexts
                WHERE session_id = ? AND status = 'active'
                ORDER BY updated_at DESC LIMIT 1
            """, (session_id,))
            row = cursor.fetchone()
            if row:
                return TaskContext(
                    id=row[0],
                    session_id=row[1],
                    task_name=row[2],
                    task_description=row[3],
                    status=row[4],
                    current_step=row[5],
                    total_steps=row[6],
                    state=json.loads(row[7]),
                    variables=json.loads(row[8]),
                    intermediate_results=json.loads(row[9]),
                    checkpoints=json.loads(row[10]),
                    created_at=row[11],
                    updated_at=row[12],
                    completed_at=row[13],
                    metadata=json.loads(row[14])
                )
        return None

    def update_task(
        self,
        task_id: str,
        state: Optional[Dict[str, Any]] = None,
        variables: Optional[Dict[str, Any]] = None,
        current_step: Optional[int] = None,
        status: Optional[str] = None,
        intermediate_result: Optional[Dict[str, Any]] = None,
        checkpoint_id: Optional[str] = None
    ) -> Optional[TaskContext]:
        """Update task context."""
        task = self.get_task(task_id)
        if not task:
            return None

        now = time.time()
        if state is not None:
            task.state.update(state)
        if variables is not None:
            task.variables.update(variables)
        if current_step is not None:
            task.current_step = current_step
        if status is not None:
            task.status = status
            if status in ('completed', 'failed'):
                task.completed_at = now
        if intermediate_result is not None:
            task.intermediate_results.append({
                "step": task.current_step,
                "timestamp": now,
                **intermediate_result
            })
        if checkpoint_id is not None:
            task.checkpoints.append(checkpoint_id)

        task.updated_at = now

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE task_contexts SET
                    state = ?, variables = ?, current_step = ?, status = ?,
                    intermediate_results = ?, checkpoints = ?, updated_at = ?,
                    completed_at = ?
                WHERE id = ?
            """, (
                json.dumps(task.state), json.dumps(task.variables),
                task.current_step, task.status,
                json.dumps(task.intermediate_results), json.dumps(task.checkpoints),
                task.updated_at, task.completed_at, task_id
            ))
            conn.commit()

        self._log_jsonl("task_updated", task.to_dict())
        return task

    def add_intermediate_result(
        self,
        task_id: str,
        result: Dict[str, Any],
        step: Optional[int] = None
    ):
        """Add an intermediate result to a task."""
        task = self.get_task(task_id)
        if not task:
            return

        step_num = step if step is not None else task.current_step
        task.intermediate_results.append({
            "step": step_num,
            "timestamp": time.time(),
            **result
        })

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE task_contexts SET intermediate_results = ?, updated_at = ?
                WHERE id = ?
            """, (json.dumps(task.intermediate_results), time.time(), task_id))
            conn.commit()

    def list_tasks(
        self,
        session_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50
    ) -> List[TaskContext]:
        """List tasks for a session."""
        session_id = session_id or self.default_session_id
        with sqlite3.connect(self.db_path) as conn:
            sql = "SELECT * FROM task_contexts WHERE session_id = ?"
            params = [session_id]
            if status:
                sql += " AND status = ?"
                params.append(status)
            sql += " ORDER BY updated_at DESC LIMIT ?"
            params.append(limit)

            cursor = conn.execute(sql, params)
            return [
                TaskContext(
                    id=row[0],
                    session_id=row[1],
                    task_name=row[2],
                    task_description=row[3],
                    status=row[4],
                    current_step=row[5],
                    total_steps=row[6],
                    state=json.loads(row[7]),
                    variables=json.loads(row[8]),
                    intermediate_results=json.loads(row[9]),
                    checkpoints=json.loads(row[10]),
                    created_at=row[11],
                    updated_at=row[12],
                    completed_at=row[13],
                    metadata=json.loads(row[14])
                )
                for row in cursor.fetchall()
            ]

    def resume_task(self, task_id: str) -> Optional[TaskContext]:
        """Resume a paused task."""
        return self.update_task(task_id, status="active")

    def complete_task(self, task_id: str, final_result: Optional[Dict[str, Any]] = None) -> Optional[TaskContext]:
        """Mark task as completed."""
        updates = {"status": "completed"}
        if final_result:
            updates["intermediate_result"] = final_result
        return self.update_task(task_id, **updates)

    def fail_task(self, task_id: str, error: str) -> Optional[TaskContext]:
        """Mark task as failed."""
        return self.update_task(task_id, status="failed", intermediate_result={"error": error})

    # Export/Import
    def export_session(self, session_id: str, output_path: str):
        """Export full session data to JSON."""
        session = self.get_session(session_id)
        checkpoints = self.list_checkpoints(session_id)
        working_memory = self.list_working_memory(session_id)
        variables = self.list_variables(session_id)
        tasks = self.list_tasks(session_id)

        data = {
            "session": session,
            "checkpoints": [c.to_dict() for c in checkpoints],
            "working_memory": working_memory,
            "variables": variables,
            "tasks": [t.to_dict() for t in tasks]
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def import_session(self, input_path: str, new_session_id: Optional[str] = None) -> str:
        """Import session data from JSON."""
        with open(input_path) as f:
            data = json.load(f)

        session_id = new_session_id or str(uuid.uuid4())
        session_data = data.get("session", {})
        session_data["session_id"] = session_id

        self.create_session(session_id, session_data.get("metadata"))

        # Import checkpoints
        for cp_data in data.get("checkpoints", []):
            cp_data["session_id"] = session_id
            self.create_checkpoint(**cp_data)

        # Import working memory
        for wm in data.get("working_memory", []):
            self.set_working_memory(
                wm["key"], wm["value"], session_id,
                scope=wm.get("scope", "global"),
                ttl=wm.get("ttl"),
                tags=wm.get("tags", [])
            )

        # Import variables
        for key, value in data.get("variables", {}).items():
            self.set_variable(key, value, session_id)

        # Import tasks
        for task_data in data.get("tasks", []):
            task_data["session_id"] = session_id
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO task_contexts (id, session_id, task_name, task_description,
                                             status, current_step, total_steps, state, variables,
                                             intermediate_results, checkpoints, created_at,
                                             updated_at, completed_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    task_data["id"], task_data["session_id"],
                    task_data["task_name"], task_data["task_description"],
                    task_data["status"], task_data["current_step"],
                    task_data["total_steps"], json.dumps(task_data["state"]),
                    json.dumps(task_data["variables"]),
                    json.dumps(task_data["intermediate_results"]),
                    json.dumps(task_data["checkpoints"]),
                    task_data["created_at"], task_data["updated_at"],
                    task_data.get("completed_at"), json.dumps(task_data.get("metadata", {}))
                ))
                conn.commit()

        return session_id

    def get_stats(self) -> Dict[str, Any]:
        """Get scratchpad statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM sessions")
            session_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM checkpoints")
            checkpoint_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM working_memory")
            wm_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM task_contexts")
            task_count = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM session_variables")
            var_count = cursor.fetchone()[0]

        return {
            "sessions": session_count,
            "checkpoints": checkpoint_count,
            "working_memory_entries": wm_count,
            "tasks": task_count,
            "session_variables": var_count
        }

    def close(self):
        pass