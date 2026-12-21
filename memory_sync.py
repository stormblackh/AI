"""
Memory Sync: Cross-session persistence with conflict resolution.
Syncs memory on session start/end with last-write-wins + manual merge.
"""

import os
import json
import yaml
import hashlib
import time
import threading
import shutil
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Set, Tuple, Callable
from pathlib import Path
from enum import Enum
from collections import defaultdict
import fcntl


class SyncStrategy(Enum):
    LAST_WRITE_WINS = "last_write_wins"
    MANUAL_MERGE = "manual_merge"
    AUTO_MERGE = "auto_merge"
    KEEP_LOCAL = "keep_local"
    KEEP_REMOTE = "keep_remote"


class ConflictResolution(Enum):
    LOCAL_WINS = "local_wins"
    REMOTE_WINS = "remote_wins"
    MERGE = "merge"
    PROMPT = "prompt"
    SKIP = "skip"


@dataclass
class SyncMetadata:
    """Metadata for sync operations."""
    session_id: str
    project_root: str
    last_sync: float = 0
    last_sync_hash: str = ""
    pending_changes: List[str] = field(default_factory=list)
    conflict_count: int = 0
    sync_strategy: SyncStrategy = SyncStrategy.LAST_WRITE_WINS
    auto_sync: bool = True
    sync_interval: int = 300  # seconds


@dataclass
class ChangeRecord:
    """Records a change to a memory entry."""
    entry_key: str
    memory_type: str  # clinerules, agents, memory
    action: str  # created, updated, deleted
    old_content: Optional[str] = None
    new_content: Optional[str] = None
    old_version: int = 0
    new_version: int = 0
    timestamp: float = field(default_factory=time.time)
    session_id: str = ""
    checksum: str = ""
    
    def __post_init__(self):
        if not self.checksum:
            content = f"{self.entry_key}:{self.memory_type}:{self.action}:{self.new_content or ''}"
            self.checksum = hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class SyncConflict:
    """Represents a sync conflict."""
    entry_key: str
    memory_type: str
    local_version: int
    remote_version: int
    local_content: str
    remote_content: str
    local_checksum: str
    remote_checksum: str
    local_timestamp: float
    remote_timestamp: float
    resolution: Optional[ConflictResolution] = None
    resolved_content: Optional[str] = None
    resolved_at: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.resolution:
            data["resolution"] = self.resolution.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SyncConflict":
        data = data.copy()
        if "resolution" in data and data["resolution"]:
            data["resolution"] = ConflictResolution(data["resolution"])
        return cls(**data)


class FileLock:
    """File-based locking for concurrent access."""
    
    def __init__(self, lock_path: Path, timeout: float = 10.0):
        self.lock_path = lock_path
        self.timeout = timeout
        self.fd: Optional[int] = None
    
    def acquire(self) -> bool:
        """Acquire lock."""
        start = time.time()
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        
        while time.time() - start < self.timeout:
            try:
                self.fd = os.open(str(self.lock_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC)
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Write PID for debugging
                os.write(self.fd, str(os.getpid()).encode())
                return True
            except (BlockingIOError, OSError):
                if self.fd is not None:
                    os.close(self.fd)
                    self.fd = None
                time.sleep(0.1)
        
        return False
    
    def release(self):
        """Release lock."""
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
                os.close(self.fd)
            except:
                pass
            self.fd = None
        
        try:
            self.lock_path.unlink()
        except:
            pass
    
    def __enter__(self):
        if not self.acquire():
            raise TimeoutError(f"Could not acquire lock: {self.lock_path}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class MemorySync:
    """
    Cross-session memory synchronization.
    Handles conflict detection and resolution with multiple strategies.
    """
    
    def __init__(self, 
                 project_root: str,
                 session_id: Optional[str] = None,
                 sync_strategy: SyncStrategy = SyncStrategy.LAST_WRITE_WINS,
                 auto_sync: bool = True,
                 sync_interval: int = 300):
        self.project_root = Path(project_root).resolve()
        self.session_id = session_id or f"session_{hashlib.md5(str(time.time()).encode()).hexdigest()[:8]}"
        self.sync_strategy = sync_strategy
        self.auto_sync = auto_sync
        self.sync_interval = sync_interval
        
        # Paths
        self.sync_dir = self.project_root / ".memory_sync"
        self.sync_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.sync_dir / "sync_metadata.json"
        self.changes_file = self.sync_dir / "changes.jsonl"
        self.conflicts_file = self.sync_dir / "conflicts.json"
        self.lock_file = self.sync_dir / ".sync.lock"
        
        # State
        self.metadata = self._load_metadata()
        self.pending_changes: List[ChangeRecord] = []
        self.conflicts: List[SyncConflict] = []
        self._last_auto_sync = time.time()
        self._lock = threading.Lock()
        
        # Load existing changes and conflicts
        self._load_changes()
        self._load_conflicts()
    
    def _load_metadata(self) -> SyncMetadata:
        """Load sync metadata."""
        if self.metadata_file.exists():
            try:
                data = json.loads(self.metadata_file.read_text())
                return SyncMetadata(**data)
            except:
                pass
        
        return SyncMetadata(
            session_id=self.session_id,
            project_root=str(self.project_root),
            sync_strategy=self.sync_strategy,
            auto_sync=self.auto_sync,
            sync_interval=self.sync_interval
        )
    
    def _save_metadata(self):
        """Save sync metadata."""
        self.metadata.last_sync = time.time()
        self.metadata.session_id = self.session_id
        self.metadata.sync_strategy = self.sync_strategy
        self.metadata.auto_sync = self.auto_sync
        self.metadata.sync_interval = self.sync_interval
        self.metadata.pending_changes = [c.checksum for c in self.pending_changes]
        self.metadata.conflict_count = len(self.conflicts)
        
        with FileLock(self.lock_file):
            self.metadata_file.write_text(json.dumps(asdict(self.metadata), indent=2))
    
    def _load_changes(self):
        """Load pending changes."""
        if not self.changes_file.exists():
            return
        
        with open(self.changes_file, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    self.pending_changes.append(ChangeRecord(**data))
                except:
                    continue
    
    def _save_changes(self):
        """Save pending changes."""
        with FileLock(self.lock_file):
            with open(self.changes_file, "w") as f:
                for change in self.pending_changes:
                    f.write(json.dumps(asdict(change)) + "\n")
    
    def _load_conflicts(self):
        """Load unresolved conflicts."""
        if not self.conflicts_file.exists():
            return
        
        try:
            data = json.loads(self.conflicts_file.read_text())
            self.conflicts = [SyncConflict.from_dict(c) for c in data]
        except:
            self.conflicts = []
    
    def _save_conflicts(self):
        """Save conflicts."""
        with FileLock(self.lock_file):
            self.conflicts_file.write_text(
                json.dumps([c.to_dict() for c in self.conflicts], indent=2)
            )
    
    def record_change(self, 
                      entry_key: str,
                      memory_type: str,
                      action: str,
                      old_content: Optional[str] = None,
                      new_content: Optional[str] = None,
                      old_version: int = 0,
                      new_version: int = 0) -> ChangeRecord:
        """Record a local change."""
        change = ChangeRecord(
            entry_key=entry_key,
            memory_type=memory_type,
            action=action,
            old_content=old_content,
            new_content=new_content,
            old_version=old_version,
            new_version=new_version,
            session_id=self.session_id
        )
        
        with self._lock:
            self.pending_changes.append(change)
            self._save_changes()
        
        return change
    
    def compute_hash(self, content: str) -> str:
        """Compute hash of content."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def detect_conflicts(self, 
                        remote_changes: List[ChangeRecord]) -> List[SyncConflict]:
        """Detect conflicts between local and remote changes."""
        conflicts = []
        
        # Group local changes by key
        local_by_key = {}
        for change in self.pending_changes:
            key = f"{change.memory_type}:{change.entry_key}"
            if key not in local_by_key:
                local_by_key[key] = []
            local_by_key[key].append(change)
        
        # Group remote changes by key
        remote_by_key = {}
        for change in remote_changes:
            key = f"{change.memory_type}:{change.entry_key}"
            if key not in remote_by_key:
                remote_by_key[key] = []
            remote_by_key[key].append(change)
        
        # Find conflicts (same key modified both locally and remotely)
        all_keys = set(local_by_key.keys()) | set(remote_by_key.keys())
        
        for key in all_keys:
            local_changes = local_by_key.get(key, [])
            remote_changes_for_key = remote_by_key.get(key, [])
            
            if local_changes and remote_changes_for_key:
                # Both modified - potential conflict
                local_latest = max(local_changes, key=lambda c: c.timestamp)
                remote_latest = max(remote_changes_for_key, key=lambda c: c.timestamp)
                
                # Check if content actually differs
                if local_latest.new_content != remote_latest.new_content:
                    conflict = SyncConflict(
                        entry_key=local_latest.entry_key,
                        memory_type=local_latest.memory_type,
                        local_version=local_latest.new_version,
                        remote_version=remote_latest.new_version,
                        local_content=local_latest.new_content or "",
                        remote_content=remote_latest.new_content or "",
                        local_checksum=local_latest.checksum,
                        remote_checksum=remote_latest.checksum,
                        local_timestamp=local_latest.timestamp,
                        remote_timestamp=remote_latest.timestamp
                    )
                    conflicts.append(conflict)
        
        return conflicts
    
    def resolve_conflict(self, conflict: SyncConflict, 
                        resolution: ConflictResolution,
                        merged_content: Optional[str] = None) -> bool:
        """Resolve a conflict."""
        if resolution == ConflictResolution.LOCAL_WINS:
            conflict.resolved_content = conflict.local_content
        elif resolution == ConflictResolution.REMOTE_WINS:
            conflict.resolved_content = conflict.remote_content
        elif resolution == ConflictResolution.MERGE:
            if merged_content:
                conflict.resolved_content = merged_content
            else:
                # Simple merge: concatenate with separator
                conflict.resolved_content = (
                    f"<<<<<<< LOCAL\n{conflict.local_content}\n"
                    f"=======\n{conflict.remote_content}\n"
                    f">>>>>>> REMOTE"
                )
        elif resolution == ConflictResolution.SKIP:
            conflict.resolved_content = None
        else:
            return False
        
        conflict.resolution = resolution
        conflict.resolved_at = time.time()
        
        with self._lock:
            # Remove from conflicts list
            self.conflicts = [c for c in self.conflicts 
                            if not (c.entry_key == conflict.entry_key and 
                                   c.memory_type == conflict.memory_type)]
            self._save_conflicts()
        
        return True
    
    def auto_resolve_conflicts(self) -> int:
        """Auto-resolve conflicts based on strategy."""
        resolved = 0
        
        for conflict in self.conflicts[:]:  # Copy list since we modify it
            if self.sync_strategy == SyncStrategy.LAST_WRITE_WINS:
                # Use most recent timestamp
                if conflict.local_timestamp >= conflict.remote_timestamp:
                    self.resolve_conflict(conflict, ConflictResolution.LOCAL_WINS)
                else:
                    self.resolve_conflict(conflict, ConflictResolution.REMOTE_WINS)
                resolved += 1
            
            elif self.sync_strategy == SyncStrategy.KEEP_LOCAL:
                self.resolve_conflict(conflict, ConflictResolution.LOCAL_WINS)
                resolved += 1
            
            elif self.sync_strategy == SyncStrategy.KEEP_REMOTE:
                self.resolve_conflict(conflict, ConflictResolution.REMOTE_WINS)
                resolved += 1
            
            # MANUAL_MERGE and AUTO_MERGE require manual intervention
        
        return resolved
    
    def get_pending_changes(self) -> List[ChangeRecord]:
        """Get pending local changes."""
        with self._lock:
            return list(self.pending_changes)
    
    def get_conflicts(self) -> List[SyncConflict]:
        """Get unresolved conflicts."""
        with self._lock:
            return list(self.conflicts)
    
    def clear_pending_changes(self):
        """Clear pending changes after successful sync."""
        with self._lock:
            self.pending_changes.clear()
            self._save_changes()
    
    def should_auto_sync(self) -> bool:
        """Check if auto-sync should run."""
        if not self.auto_sync:
            return False
        return (time.time() - self._last_auto_sync) >= self.sync_interval
    
    def mark_synced(self):
        """Mark sync as complete."""
        self._last_auto_sync = time.time()
        self.metadata.last_sync = time.time()
        self.metadata.last_sync_hash = self.compute_hash(
            json.dumps([asdict(c) for c in self.pending_changes], sort_keys=True)
        )
        self._save_metadata()
    
    def get_sync_status(self) -> Dict[str, Any]:
        """Get sync status summary."""
        return {
            "session_id": self.session_id,
            "project_root": str(self.project_root),
            "last_sync": self.metadata.last_sync,
            "pending_changes": len(self.pending_changes),
            "unresolved_conflicts": len(self.conflicts),
            "sync_strategy": self.sync_strategy.value,
            "auto_sync": self.auto_sync,
            "next_auto_sync": self._last_auto_sync + self.sync_interval
        }


class SessionMemoryManager:
    """
    Manages memory for a session with automatic sync on start/end.
    """
    
    def __init__(self, 
                 memory_bank: 'MemoryBank',
                 sync: MemorySync,
                 auto_sync_on_start: bool = True,
                 auto_sync_on_end: bool = True):
        self.memory_bank = memory_bank
        self.sync = sync
        self.auto_sync_on_start = auto_sync_on_start
        self.auto_sync_on_end = auto_sync_on_end
        self._session_started = False
        self._local_snapshot: Dict[str, Any] = {}
    
    def start_session(self) -> Dict[str, Any]:
        """Start session - load latest memory and detect conflicts."""
        if self._session_started:
            return {"status": "already_started"}
        
        # Take snapshot of current state
        self._local_snapshot = self.memory_bank.get_project_context()
        
        # Check for remote changes (from other sessions)
        remote_changes = self._fetch_remote_changes()
        
        if remote_changes:
            # Detect conflicts
            conflicts = self.sync.detect_conflicts(remote_changes)
            
            if conflicts:
                self.sync.conflicts.extend(conflicts)
                self.sync._save_conflicts()
                
                # Auto-resolve if possible
                auto_resolved = self.sync.auto_resolve_conflicts()
                
                return {
                    "status": "conflicts_detected",
                    "conflicts": len(conflicts),
                    "auto_resolved": auto_resolved,
                    "requires_manual_resolution": len(self.sync.conflicts) > 0
                }
        
        self._session_started = True
        return {"status": "started", "snapshot": self._local_snapshot}
    
    def end_session(self) -> Dict[str, Any]:
        """End session - sync local changes."""
        if not self._session_started:
            return {"status": "not_started"}
        
        # Compute changes from snapshot
        current = self.memory_bank.get_project_context()
        changes = self._compute_changes(self._local_snapshot, current)
        
        # Record changes
        for change in changes:
            self.sync.record_change(**change)
        
        # Sync if there are changes or conflicts
        if changes or self.sync.conflicts:
            result = self._perform_sync()
            return {"status": "synced", "changes": len(changes), "result": result}
        
        self._session_started = False
        return {"status": "no_changes"}
    
    def _fetch_remote_changes(self) -> List[ChangeRecord]:
        """Fetch changes from other sessions (placeholder)."""
        # In a real implementation, this would read from a shared location
        # For now, return empty list
        return []
    
    def _compute_changes(self, old: Dict[str, Any], new: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Compute changes between two snapshots."""
        changes = []
        
        # Compare each collection
        for collection_name in ["rules", "agents", "memory"]:
            old_items = {item["key"]: item for item in old.get(collection_name, [])}
            new_items = {item["key"]: item for item in new.get(collection_name, [])}
            
            all_keys = set(old_items.keys()) | set(new_items.keys())
            
            for key in all_keys:
                if key not in old_items:
                    # Created
                    changes.append({
                        "entry_key": key,
                        "memory_type": collection_name,
                        "action": "created",
                        "new_content": new_items[key].get("content", ""),
                        "new_version": new_items[key].get("version", 1)
                    })
                elif key not in new_items:
                    # Deleted
                    changes.append({
                        "entry_key": key,
                        "memory_type": collection_name,
                        "action": "deleted",
                        "old_content": old_items[key].get("content", ""),
                        "old_version": old_items[key].get("version", 1)
                    })
                elif old_items[key].get("content") != new_items[key].get("content"):
                    # Updated
                    changes.append({
                        "entry_key": key,
                        "memory_type": collection_name,
                        "action": "updated",
                        "old_content": old_items[key].get("content", ""),
                        "new_content": new_items[key].get("content", ""),
                        "old_version": old_items[key].get("version", 1),
                        "new_version": new_items[key].get("version", 1)
                    })
        
        return changes
    
    def _perform_sync(self) -> Dict[str, Any]:
        """Perform the actual sync operation."""
        # Check for conflicts
        if self.sync.conflicts:
            unresolved = [c for c in self.sync.conflicts if c.resolution is None]
            if unresolved:
                return {
                    "success": False,
                    "error": f"{len(unresolved)} unresolved conflicts",
                    "conflicts": [c.to_dict() for c in unresolved]
                }
        
        # In a real implementation, this would push to shared storage
        # For now, just mark as synced
        self.sync.mark_synced()
        self.sync.clear_pending_changes()
        
        return {"success": True, "synced_at": time.time()}


def create_memory_sync(project_root: str, 
                       session_id: Optional[str] = None,
                       **kwargs) -> MemorySync:
    """Create a memory sync instance."""
    return MemorySync(project_root, session_id, **kwargs)


def create_session_manager(memory_bank: 'MemoryBank',
                          sync: MemorySync,
                          **kwargs) -> SessionMemoryManager:
    """Create a session memory manager."""
    return SessionMemoryManager(memory_bank, sync, **kwargs)


if __name__ == "__main__":
    # Demo
    print("Memory Sync Demo")
    print("="*60)
    
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create sync instance
        sync = create_memory_sync(tmpdir, "demo_session")
        
        print("\n1. Record Changes:")
        sync.record_change("rule1", "clinerules", "updated", 
                          old_content="old rule", new_content="new rule",
                          old_version=1, new_version=2)
        sync.record_change("agent1", "agents", "created",
                          new_content='{"name": "Agent1"}', new_version=1)
        sync.record_change("fact1", "memory", "deleted",
                          old_content="old fact", old_version=1)
        
        print(f"  Pending changes: {len(sync.get_pending_changes())}")
        
        # Simulate remote changes
        print("\n2. Simulate Remote Changes:")
        remote = [
            ChangeRecord("rule1", "clinerules", "updated",
                        old_content="old rule", new_content="remote rule",
                        old_version=1, new_version=2, session_id="other_session"),
            ChangeRecord("fact2", "memory", "created",
                        new_content="remote fact", new_version=1, session_id="other_session"),
        ]
        
        # Detect conflicts
        conflicts = sync.detect_conflicts(remote)
        print(f"  Conflicts detected: {len(conflicts)}")
        
        for c in conflicts:
            print(f"    {c.entry_key} ({c.memory_type}): local v{c.local_version} vs remote v{c.remote_version}")
        
        # Auto-resolve
        print("\n3. Auto-resolve (last_write_wins):")
        resolved = sync.auto_resolve_conflicts()
        print(f"  Resolved: {resolved}")
        print(f"  Remaining: {len(sync.get_conflicts())}")
        
        # Status
        print("\n4. Sync Status:")
        status = sync.get_sync_status()
        for k, v in status.items():
            print(f"  {k}: {v}")
        
        print("\nDemo complete!")