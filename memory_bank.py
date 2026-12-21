"""
Memory Bank: Persistent project state management.
Manages .clinerules, AGENTS.md, MEMORY.md with CRUD operations, search, and versioning.
"""

import os
import json
import yaml
import hashlib
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Set, Union
from pathlib import Path
from enum import Enum
from collections import OrderedDict
import frontmatter


class MemoryType(Enum):
    RULE = "rule"           # .clinerules - behavioral rules
    AGENT_CONFIG = "agent_config"  # AGENTS.md - agent configurations
    FACT = "fact"           # MEMORY.md - facts, decisions, patterns
    DECISION = "decision"   # Architectural decisions
    PATTERN = "pattern"     # Code patterns and conventions
    CONTEXT = "context"     # Session context
    PREFERENCE = "preference"  # User preferences


class MemoryScope(Enum):
    PROJECT = "project"     # Project-level (shared)
    USER = "user"           # User-level (personal)
    SESSION = "session"     # Session-level (temporary)
    GLOBAL = "global"       # Global (across projects)


@dataclass
class MemoryEntry:
    """Single memory entry."""
    entry_id: str
    memory_type: MemoryType
    scope: MemoryScope
    key: str
    content: str
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: int = 1
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    created_by: str = "system"
    checksum: str = ""
    
    def __post_init__(self):
        if not self.checksum:
            self.checksum = self._compute_checksum()
    
    def _compute_checksum(self) -> str:
        content = f"{self.memory_type.value}:{self.key}:{self.content}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["memory_type"] = self.memory_type.value
        data["scope"] = self.scope.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryEntry":
        data = data.copy()
        data["memory_type"] = MemoryType(data["memory_type"])
        data["scope"] = MemoryScope(data["scope"])
        return cls(**data)


@dataclass
class MemoryCollection:
    """Collection of memory entries (e.g., a .clinerules file)."""
    file_path: str
    memory_type: MemoryType
    entries: Dict[str, MemoryEntry] = field(default_factory=dict)  # key -> entry
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: int = 1
    
    def to_markdown(self) -> str:
        """Export as Markdown with frontmatter."""
        lines = []
        
        # Collection metadata
        meta = {
            "memory_type": self.memory_type.value,
            "version": self.version,
            "entry_count": len(self.entries),
            "updated_at": time.time()
        }
        lines.append("---\n" + yaml.dump(meta, default_flow_style=False) + "---\n")
        
        # Entries
        for entry in sorted(self.entries.values(), key=lambda e: e.key):
            entry_meta = {
                "entry_id": entry.entry_id,
                "scope": entry.scope.value,
                "tags": entry.tags,
                "version": entry.version,
                "created_at": entry.created_at,
                "updated_at": entry.updated_at,
                "created_by": entry.created_by,
                "checksum": entry.checksum
            }
            lines.append("---\n" + yaml.dump(entry_meta, default_flow_style=False) + "---\n" + entry.content + "\n")
        
        return "\n".join(lines)
    
    @classmethod
    def from_markdown(cls, content: str, file_path: str, 
                     memory_type: MemoryType) -> "MemoryCollection":
        """Parse from Markdown with frontmatter."""
        collection = cls(file_path=file_path, memory_type=memory_type)
        
        # Split by frontmatter delimiters
        parts = content.split("---\n")
        
        if len(parts) < 2:
            return collection
        
        # First part is collection metadata
        try:
            collection.metadata = yaml.safe_load(parts[1]) or {}
        except:
            pass
        
        # Remaining parts are entries (pairs of metadata + content)
        for i in range(2, len(parts), 2):
            if i + 1 >= len(parts):
                break
            
            try:
                meta = yaml.safe_load(parts[i]) or {}
                entry_content = parts[i + 1].strip()
                
                entry = MemoryEntry(
                    entry_id=meta.get("entry_id", ""),
                    memory_type=memory_type,
                    scope=MemoryScope(meta.get("scope", "project")),
                    key=meta.get("key", f"entry_{len(collection.entries)}"),
                    content=entry_content,
                    tags=meta.get("tags", []),
                    version=meta.get("version", 1),
                    created_at=meta.get("created_at", time.time()),
                    updated_at=meta.get("updated_at", time.time()),
                    created_by=meta.get("created_by", "system"),
                    checksum=meta.get("checksum", "")
                )
                
                collection.entries[entry.key] = entry
            except Exception:
                continue
        
        return collection


class ClinerulesManager:
    """Manages .clinerules file - behavioral rules for the AI."""
    
    DEFAULT_RULES = [
        ("always_read_first", "Always read files before editing them"),
        ("no_assumptions", "Don't assume code exists - verify first"),
        ("test_before_commit", "Run tests before committing"),
        ("atomic_commits", "Use atomic commits for all changes"),
        ("document_changes", "Update documentation with code changes"),
        ("security_first", "Never expose secrets or credentials"),
        ("minimal_changes", "Make minimal, focused changes"),
        ("validate_syntax", "Validate syntax after edits"),
    ]
    
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.rules_file = self.project_root / ".clinerules"
        self.collection = self._load()
    
    def _load(self) -> MemoryCollection:
        if self.rules_file.exists():
            content = self.rules_file.read_text()
            return MemoryCollection.from_markdown(
                content, str(self.rules_file), MemoryType.RULE
            )
        
        # Create default
        collection = MemoryCollection(
            file_path=str(self.rules_file),
            memory_type=MemoryType.RULE
        )
        
        for key, content in self.DEFAULT_RULES:
            entry = MemoryEntry(
                entry_id=hashlib.md5(key.encode()).hexdigest()[:8],
                memory_type=MemoryType.RULE,
                scope=MemoryScope.PROJECT,
                key=key,
                content=content,
                tags=["default", "behavioral"],
                created_by="system"
            )
            collection.entries[key] = entry
        
        self._save(collection)
        return collection
    
    def _save(self, collection: MemoryCollection):
        self.rules_file.write_text(collection.to_markdown())
    
    def get_rule(self, key: str) -> Optional[str]:
        """Get rule content by key."""
        entry = self.collection.entries.get(key)
        return entry.content if entry else None
    
    def set_rule(self, key: str, content: str, tags: Optional[List[str]] = None) -> MemoryEntry:
        """Set or update a rule."""
        if key in self.collection.entries:
            entry = self.collection.entries[key]
            entry.content = content
            entry.version += 1
            entry.updated_at = time.time()
            if tags:
                entry.tags = tags
        else:
            entry = MemoryEntry(
                entry_id=hashlib.md5(key.encode()).hexdigest()[:8],
                memory_type=MemoryType.RULE,
                scope=MemoryScope.PROJECT,
                key=key,
                content=content,
                tags=tags or ["custom"],
                created_by="user"
            )
            self.collection.entries[key] = entry
        
        self._save(self.collection)
        return entry
    
    def delete_rule(self, key: str) -> bool:
        """Delete a rule."""
        if key in self.collection.entries:
            del self.collection.entries[key]
            self._save(self.collection)
            return True
        return False
    
    def list_rules(self) -> List[Dict[str, Any]]:
        """List all rules."""
        return [
            {
                "key": entry.key,
                "content": entry.content,
                "tags": entry.tags,
                "version": entry.version,
                "updated_at": entry.updated_at
            }
            for entry in self.collection.entries.values()
        ]


class AgentsConfigManager:
    """Manages AGENTS.md - agent configurations and capabilities."""
    
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.agents_file = self.project_root / "AGENTS.md"
        self.collection = self._load()
    
    def _load(self) -> MemoryCollection:
        if self.agents_file.exists():
            content = self.agents_file.read_text()
            return MemoryCollection.from_markdown(
                content, str(self.agents_file), MemoryType.AGENT_CONFIG
            )
        
        # Create default structure
        collection = MemoryCollection(
            file_path=str(self.agents_file),
            memory_type=MemoryType.AGENT_CONFIG
        )
        
        default_agents = {
            "default": {
                "name": "Default Agent",
                "model": "auto",
                "tools": ["read", "write", "edit", "bash", "grep", "glob"],
                "permissions": "standard",
                "description": "General purpose agent"
            },
            "engineer": {
                "name": "Software Engineer",
                "model": "auto",
                "tools": ["read", "write", "edit", "bash", "grep", "glob", "test"],
                "permissions": "extended",
                "description": "Code implementation and bug fixes"
            },
            "reviewer": {
                "name": "Code Reviewer",
                "model": "auto",
                "tools": ["read", "grep", "glob"],
                "permissions": "read_only",
                "description": "Code review and quality checks"
            }
        }
        
        for key, config in default_agents.items():
            entry = MemoryEntry(
                entry_id=hashlib.md5(key.encode()).hexdigest()[:8],
                memory_type=MemoryType.AGENT_CONFIG,
                scope=MemoryScope.PROJECT,
                key=key,
                content=json.dumps(config, indent=2),
                tags=["agent", "config"],
                created_by="system"
            )
            collection.entries[key] = entry
        
        self._save(collection)
        return collection
    
    def _save(self, collection: MemoryCollection):
        self.agents_file.write_text(collection.to_markdown())
    
    def get_agent(self, key: str) -> Optional[Dict[str, Any]]:
        """Get agent configuration."""
        entry = self.collection.entries.get(key)
        if entry:
            try:
                return json.loads(entry.content)
            except:
                return None
        return None
    
    def set_agent(self, key: str, config: Dict[str, Any]) -> MemoryEntry:
        """Set or update agent configuration."""
        content = json.dumps(config, indent=2)
        
        if key in self.collection.entries:
            entry = self.collection.entries[key]
            entry.content = content
            entry.version += 1
            entry.updated_at = time.time()
        else:
            entry = MemoryEntry(
                entry_id=hashlib.md5(key.encode()).hexdigest()[:8],
                memory_type=MemoryType.AGENT_CONFIG,
                scope=MemoryScope.PROJECT,
                key=key,
                content=content,
                tags=["agent", "config"],
                created_by="user"
            )
            self.collection.entries[key] = entry
        
        self._save(self.collection)
        return entry
    
    def list_agents(self) -> List[Dict[str, Any]]:
        """List all agent configurations."""
        result = []
        for entry in self.collection.entries.values():
            try:
                config = json.loads(entry.content)
                config["_key"] = entry.key
                config["_version"] = entry.version
                result.append(config)
            except:
                pass
        return result


class MemoryManager:
    """Manages MEMORY.md - facts, decisions, patterns, and context."""
    
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.memory_file = self.project_root / "MEMORY.md"
        self.collection = self._load()
    
    def _load(self) -> MemoryCollection:
        if self.memory_file.exists():
            content = self.memory_file.read_text()
            return MemoryCollection.from_markdown(
                content, str(self.memory_file), MemoryType.FACT
            )
        
        collection = MemoryCollection(
            file_path=str(self.memory_file),
            memory_type=MemoryType.FACT
        )
        
        # Add default sections
        default_entries = {
            "project_overview": {
                "type": "fact",
                "content": "Project overview and purpose",
                "tags": ["overview"]
            },
            "architecture_decisions": {
                "type": "decision",
                "content": "Key architectural decisions and rationale",
                "tags": ["architecture", "decisions"]
            },
            "coding_patterns": {
                "type": "pattern",
                "content": "Established coding patterns and conventions",
                "tags": ["patterns", "conventions"]
            },
            "important_files": {
                "type": "fact",
                "content": "List of important files and their purposes",
                "tags": ["files", "reference"]
            },
            "known_issues": {
                "type": "fact",
                "content": "Known issues and workarounds",
                "tags": ["issues", "workarounds"]
            },
            "team_preferences": {
                "type": "preference",
                "content": "Team preferences and standards",
                "tags": ["preferences", "standards"]
            }
        }
        
        for key, data in default_entries.items():
            entry = MemoryEntry(
                entry_id=hashlib.md5(key.encode()).hexdigest()[:8],
                memory_type=MemoryType(data["type"]),
                scope=MemoryScope.PROJECT,
                key=key,
                content=data["content"],
                tags=data["tags"],
                created_by="system"
            )
            collection.entries[key] = entry
        
        self._save(collection)
        return collection
    
    def _save(self, collection: MemoryCollection):
        self.memory_file.write_text(collection.to_markdown())
    
    def add_fact(self, key: str, content: str, tags: Optional[List[str]] = None,
                 memory_type: MemoryType = MemoryType.FACT) -> MemoryEntry:
        """Add or update a fact/decision/pattern."""
        if key in self.collection.entries:
            entry = self.collection.entries[key]
            entry.content = content
            entry.memory_type = memory_type
            entry.version += 1
            entry.updated_at = time.time()
            if tags:
                entry.tags = tags
        else:
            entry = MemoryEntry(
                entry_id=hashlib.md5(key.encode()).hexdigest()[:8],
                memory_type=memory_type,
                scope=MemoryScope.PROJECT,
                key=key,
                content=content,
                tags=tags or [],
                created_by="user"
            )
            self.collection.entries[key] = entry
        
        self._save(self.collection)
        return entry
    
    def get_fact(self, key: str) -> Optional[str]:
        """Get fact content by key."""
        entry = self.collection.entries.get(key)
        return entry.content if entry else None
    
    def delete_fact(self, key: str) -> bool:
        """Delete a fact."""
        if key in self.collection.entries:
            del self.collection.entries[key]
            self._save(self.collection)
            return True
        return False
    
    def search(self, query: str, memory_types: Optional[List[MemoryType]] = None) -> List[Dict[str, Any]]:
        """Search memory entries."""
        query_lower = query.lower()
        results = []
        
        for entry in self.collection.entries.values():
            if memory_types and entry.memory_type not in memory_types:
                continue
            
            # Search in key, content, tags
            if (query_lower in entry.key.lower() or
                query_lower in entry.content.lower() or
                any(query_lower in tag.lower() for tag in entry.tags)):
                results.append({
                    "key": entry.key,
                    "type": entry.memory_type.value,
                    "content": entry.content,
                    "tags": entry.tags,
                    "version": entry.version,
                    "updated_at": entry.updated_at
                })
        
        # Sort by relevance (exact key match first, then content)
        results.sort(key=lambda r: (
            0 if query_lower == r["key"].lower() else 1,
            -r["updated_at"]
        ))
        
        return results
    
    def list_all(self, memory_types: Optional[List[MemoryType]] = None) -> List[Dict[str, Any]]:
        """List all memory entries."""
        result = []
        for entry in self.collection.entries.values():
            if memory_types and entry.memory_type not in memory_types:
                continue
            result.append({
                "key": entry.key,
                "type": entry.memory_type.value,
                "content": entry.content,
                "tags": entry.tags,
                "version": entry.version,
                "updated_at": entry.updated_at
            })
        return result


class MemoryBank:
    """
    Unified memory bank managing all persistent project state.
    Combines .clinerules, AGENTS.md, and MEMORY.md.
    """
    
    def __init__(self, project_root: str):
        self.project_root = Path(project_root).resolve()
        self.clinerules = ClinerulesManager(str(self.project_root))
        self.agents = AgentsConfigManager(str(self.project_root))
        self.memory = MemoryManager(str(self.project_root))
        self._lock = threading.Lock()
    
    def get_all_entries(self) -> List[MemoryEntry]:
        """Get all entries from all collections."""
        entries = []
        for collection in [self.clinerules.collection, self.agents.collection, self.memory.collection]:
            entries.extend(collection.entries.values())
        return entries
    
    def search_all(self, query: str) -> List[Dict[str, Any]]:
        """Search across all memory collections."""
        results = []
        
        # Search clinerules
        for entry in self.clinerules.collection.entries.values():
            if query.lower() in entry.key.lower() or query.lower() in entry.content.lower():
                results.append({
                    "source": ".clinerules",
                    "key": entry.key,
                    "type": entry.memory_type.value,
                    "content": entry.content,
                    "tags": entry.tags
                })
        
        # Search agents
        for entry in self.agents.collection.entries.values():
            if query.lower() in entry.key.lower() or query.lower() in entry.content.lower():
                results.append({
                    "source": "AGENTS.md",
                    "key": entry.key,
                    "type": entry.memory_type.value,
                    "content": entry.content,
                    "tags": entry.tags
                })
        
        # Search memory
        results.extend(self.memory.search(query))
        for r in results:
            if "source" not in r:
                r["source"] = "MEMORY.md"
        
        return results
    
    def get_project_context(self) -> Dict[str, Any]:
        """Get consolidated project context for AI."""
        return {
            "rules": self.clinerules.list_rules(),
            "agents": self.agents.list_agents(),
            "memory": self.memory.list_all(),
            "project_root": str(self.project_root)
        }
    
    def export_all(self, output_dir: Optional[str] = None) -> Dict[str, str]:
        """Export all memory files."""
        output_dir = Path(output_dir) if output_dir else self.project_root
        output_dir.mkdir(parents=True, exist_ok=True)
        
        exports = {}
        for name, collection in [
            ("clinerules", self.clinerules.collection),
            ("agents", self.agents.collection),
            ("memory", self.memory.collection)
        ]:
            file_path = output_dir / f"{name}.md"
            file_path.write_text(collection.to_markdown())
            exports[name] = str(file_path)
        
        return exports
    
    def import_all(self, input_dir: str):
        """Import memory files from directory."""
        input_path = Path(input_dir)
        
        for name, manager in [
            ("clinerules", self.clinerules),
            ("agents", self.agents),
            ("memory", self.memory)
        ]:
            file_path = input_path / f"{name}.md"
            if file_path.exists():
                content = file_path.read_text()
                collection = MemoryCollection.from_markdown(
                    content, str(file_path), 
                    MemoryType.RULE if name == "clinerules" else 
                    MemoryType.AGENT_CONFIG if name == "agents" else MemoryType.FACT
                )
                manager.collection = collection
                manager._save(collection)
    
    def version_snapshot(self, message: str = "") -> str:
        """Create a versioned snapshot of all memory."""
        snapshot_id = hashlib.md5(f"{time.time()}{message}".encode()).hexdigest()[:12]
        snapshot_dir = self.project_root / ".memory_snapshots" / snapshot_id
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        
        self.export_all(str(snapshot_dir))
        
        # Save metadata
        meta = {
            "snapshot_id": snapshot_id,
            "message": message,
            "timestamp": time.time(),
            "files": ["clinerules.md", "agents.md", "memory.md"]
        }
        (snapshot_dir / "snapshot.json").write_text(json.dumps(meta, indent=2))
        
        return snapshot_id
    
    def list_snapshots(self) -> List[Dict[str, Any]]:
        """List available snapshots."""
        snapshot_dir = self.project_root / ".memory_snapshots"
        if not snapshot_dir.exists():
            return []
        
        snapshots = []
        for snap_dir in sorted(snapshot_dir.iterdir(), reverse=True):
            if snap_dir.is_dir():
                meta_file = snap_dir / "snapshot.json"
                if meta_file.exists():
                    try:
                        meta = json.loads(meta_file.read_text())
                        snapshots.append(meta)
                    except:
                        pass
        
        return snapshots
    
    def restore_snapshot(self, snapshot_id: str) -> bool:
        """Restore from a snapshot."""
        snapshot_dir = self.project_root / ".memory_snapshots" / snapshot_id
        if not snapshot_dir.exists():
            return False
        
        self.import_all(str(snapshot_dir))
        return True


def create_memory_bank(project_root: str) -> MemoryBank:
    """Create a memory bank for a project."""
    return MemoryBank(project_root)


if __name__ == "__main__":
    # Demo
    print("Memory Bank Demo")
    print("="*60)
    
    # Create in temp directory
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        bank = create_memory_bank(tmpdir)
        
        # Test clinerules
        print("\n1. Clinerules:")
        bank.clinerules.set_rule("custom_rule", "Always use type hints", ["custom", "typing"])
        bank.clinerules.set_rule("no_print", "Use logging instead of print", ["style"])
        for rule in bank.clinerules.list_rules():
            print(f"  {rule['key']}: {rule['content']}")
        
        # Test agents
        print("\n2. Agent Configs:")
        bank.agents.set_agent("custom_agent", {
            "name": "Custom Agent",
            "model": "gpt-4",
            "tools": ["read", "write"],
            "description": "Specialized agent"
        })
        for agent in bank.agents.list_agents():
            print(f"  {agent['_key']}: {agent['name']}")
        
        # Test memory
        print("\n3. Memory:")
        bank.memory.add_fact("api_design", "Use RESTful APIs with JSON", ["api", "design"], MemoryType.PATTERN)
        bank.memory.add_fact("db_choice", "Use PostgreSQL for persistence", ["database"], MemoryType.DECISION)
        bank.memory.add_fact("auth_pattern", "JWT with refresh tokens", ["auth", "security"], MemoryType.PATTERN)
        
        results = bank.memory.search("api")
        for r in results:
            print(f"  {r['key']} ({r['type']}): {r['content'][:50]}...")
        
        # Test unified search
        print("\n4. Unified Search ('custom'):")
        results = bank.search_all("custom")
        for r in results:
            print(f"  [{r['source']}] {r['key']}: {r['content'][:50]}...")
        
        # Test snapshot
        print("\n5. Snapshot:")
        snap_id = bank.version_snapshot("Initial setup")
        print(f"  Created snapshot: {snap_id}")
        
        snapshots = bank.list_snapshots()
        for s in snapshots:
            print(f"  {s['snapshot_id']}: {s['message']} ({s['timestamp']})")
        
        # Export
        print("\n6. Export:")
        exports = bank.export_all()
        for name, path in exports.items():
            print(f"  {name}: {path}")
        
        print("\nDemo complete!")