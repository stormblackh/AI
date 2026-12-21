"""
Skill Registry System - Dynamic skill loading and management.

Provides:
- SkillRegistry: Main class for loading, registering, and managing skills
- Manifest schema validation (YAML/TOML)
- Dependency DAG with topological sort and cycle detection
- Hot-reload via watchdog on .kilo/skill/
- Version resolution with semver compatible ranges
"""

from __future__ import annotations

import os
import sys
import json
import time
import threading
import importlib.util
import importlib.machinery
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
from collections import defaultdict

try:
    import yaml
except ImportError:
    yaml = None

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
except ImportError:
    Observer = None
    FileSystemEventHandler = None

try:
    import jsonschema
except ImportError:
    jsonschema = None

try:
    from packaging.version import Version, InvalidVersion
    from packaging.specifiers import SpecifierSet, InvalidSpecifier
except ImportError:
    Version = None
    SpecifierSet = None


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class SkillManifest:
    """Skill manifest parsed from manifest.yaml/manifest.toml"""
    name: str
    version: str
    description: str
    deps: List[str] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)
    permissions: List[str] = field(default_factory=list)
    entry_point: str = "main.py"
    author: str = ""
    license: str = ""
    homepage: str = ""
    keywords: List[str] = field(default_factory=list)
    min_kilo_version: str = "0.1.0"
    python_requires: str = ">=3.10"
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SkillManifest':
        # Filter only known fields
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


@dataclass
class Skill:
    """Loaded skill with metadata and module reference"""
    manifest: SkillManifest
    path: Path
    module: Any = None
    loaded_at: datetime = field(default_factory=datetime.now)
    load_error: Optional[str] = None
    
    @property
    def is_loaded(self) -> bool:
        return self.module is not None and self.load_error is None
    
    @property
    def name(self) -> str:
        return self.manifest.name
    
    @property
    def version(self) -> str:
        return self.manifest.version


# ============================================================================
# Manifest Schema (JSON Schema)
# ============================================================================

MANIFEST_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["name", "version", "description"],
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z0-9-]+$"},
        "version": {"type": "string", "pattern": "^\\d+\\.\\d+\\.\\d+(-[a-zA-Z0-9.-]+)?(\\+[a-zA-Z0-9.-]+)?$"},
        "description": {"type": "string", "minLength": 1, "maxLength": 500},
        "deps": {
            "type": "array",
            "items": {"type": "string", "pattern": "^[a-z0-9-]+(?:[@^~><=!]=?.*)?$"}
        },
        "tools": {"type": "array", "items": {"type": "string"}},
        "permissions": {"type": "array", "items": {"type": "string"}},
        "entry_point": {"type": "string", "pattern": "^[a-zA-Z_][a-zA-Z0-9_./-]*\\.py$"},
        "author": {"type": "string"},
        "license": {"type": "string"},
        "homepage": {"type": "string", "format": "uri"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "min_kilo_version": {"type": "string"},
        "python_requires": {"type": "string"},
        "extra": {"type": "object"}
    },
    "additionalProperties": True
}


# ============================================================================
# Exceptions
# ============================================================================

class SkillRegistryError(Exception):
    """Base exception for skill registry errors"""
    pass


class ManifestValidationError(SkillRegistryError):
    """Manifest validation failed"""
    pass


class DependencyError(SkillRegistryError):
    """Dependency resolution error"""
    pass


class CycleDetectedError(DependencyError):
    """Circular dependency detected"""
    def __init__(self, cycle: List[str]):
        self.cycle = cycle
        super().__init__(f"Circular dependency detected: {' -> '.join(cycle)}")


class SkillNotFoundError(SkillRegistryError):
    """Skill not found in registry"""
    pass


class SkillLoadError(SkillRegistryError):
    """Failed to load skill module"""
    pass


class VersionConflictError(SkillRegistryError):
    """Version requirement not satisfied"""
    pass


# ============================================================================
# Version Resolution
# ============================================================================

def parse_version(version_str: str) -> Optional[Version]:
    """Parse version string, return Version or None if invalid"""
    if Version is None:
        return None
    try:
        return Version(version_str)
    except InvalidVersion:
        return None


def parse_specifier(spec_str: str) -> Optional[SpecifierSet]:
    """Parse version specifier, return SpecifierSet or None if invalid"""
    if SpecifierSet is None:
        return None
    try:
        return SpecifierSet(spec_str)
    except InvalidSpecifier:
        return None


def version_satisfies(version: str, specifier: str) -> bool:
    """Check if version satisfies specifier (e.g., '^1.2.0', '>=1.0.0,<2.0.0')"""
    if Version is None or SpecifierSet is None:
        # Fallback: simple string comparison
        return version == specifier or specifier in ('*', '')
    
    v = parse_version(version)
    spec = parse_specifier(specifier)
    if v is None or spec is None:
        return version == specifier
    return v in spec


def resolve_version_range(requirement: str, available_versions: List[str]) -> Optional[str]:
    """
    Resolve a version requirement against available versions.
    Returns the highest matching version or None.
    """
    # Parse requirement (e.g., "skill-name@^1.2.0")
    if '@' in requirement:
        name, spec = requirement.split('@', 1)
    else:
        name = requirement
        spec = '*'
    
    matching = [v for v in available_versions if version_satisfies(v, spec)]
    if not matching:
        return None
    
    # Return highest version
    if Version is not None:
        matching.sort(key=lambda x: parse_version(x) or Version('0.0.0'), reverse=True)
    else:
        matching.sort(reverse=True)
    return matching[0]


# ============================================================================
# Dependency Resolution
# ============================================================================

def topological_sort(skills: Dict[str, Skill], 
                     selected: Optional[Set[str]] = None) -> List[str]:
    """
    Topological sort of skills based on dependencies.
    Returns list of skill names in load order.
    Raises CycleDetectedError if cycle found.
    """
    # Build adjacency list
    graph = defaultdict(set)
    in_degree = defaultdict(int)
    all_nodes = set(skills.keys())
    
    if selected:
        all_nodes &= selected
    
    for name in all_nodes:
        skill = skills[name]
        for dep in skill.manifest.deps:
            dep_name = dep.split('@')[0] if '@' in dep else dep
            if dep_name in all_nodes:
                graph[dep_name].add(name)
                in_degree[name] += 1
            if dep_name not in in_degree:
                in_degree[dep_name] = 0
    
    # Kahn's algorithm
    queue = [n for n in all_nodes if in_degree[n] == 0]
    result = []
    
    while queue:
        node = queue.pop(0)
        result.append(node)
        for neighbor in graph[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    
    if len(result) != len(all_nodes):
        # Find cycle
        remaining = all_nodes - set(result)
        cycle = _find_cycle(graph, remaining)
        raise CycleDetectedError(cycle)
    
    return result


def _find_cycle(graph: Dict[str, Set[str]], nodes: Set[str]) -> List[str]:
    """Find a cycle in the graph using DFS"""
    visited = set()
    rec_stack = set()
    path = []
    
    def dfs(node: str) -> Optional[List[str]]:
        visited.add(node)
        rec_stack.add(node)
        path.append(node)
        
        for neighbor in graph.get(node, []):
            if neighbor not in nodes:
                continue
            if neighbor not in visited:
                result = dfs(neighbor)
                if result:
                    return result
            elif neighbor in rec_stack:
                # Found cycle
                idx = path.index(neighbor)
                return path[idx:] + [neighbor]
        
        rec_stack.remove(node)
        path.pop()
        return None
    
    for node in nodes:
        if node not in visited:
            cycle = dfs(node)
            if cycle:
                return cycle
    
    return list(nodes)[:1]  # Fallback


# ============================================================================
# Manifest Loading
# ============================================================================

def load_manifest(path: Path) -> SkillManifest:
    """Load manifest from YAML or TOML file"""
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    
    content = path.read_text(encoding='utf-8')
    
    if path.suffix in ('.yaml', '.yml'):
        if yaml is None:
            raise SkillRegistryError("PyYAML not installed. Run: pip install pyyaml")
        data = yaml.safe_load(content)
    elif path.suffix == '.toml':
        if tomllib is None:
            raise SkillRegistryError("tomllib/tomli not installed. Run: pip install tomli")
        data = tomllib.loads(content)
    else:
        raise SkillRegistryError(f"Unsupported manifest format: {path.suffix}")
    
    if not isinstance(data, dict):
        raise ManifestValidationError(f"Manifest must be a mapping, got {type(data)}")
    
    # Validate against schema
    if jsonschema is not None:
        try:
            jsonschema.validate(data, MANIFEST_SCHEMA)
        except jsonschema.ValidationError as e:
            raise ManifestValidationError(f"Manifest validation failed: {e.message}")
    
    return SkillManifest.from_dict(data)


# ============================================================================
# Skill Registry
# ============================================================================

class SkillRegistry:
    """
    Dynamic skill registry with hot-reload support.
    
    Features:
    - Load skills from .kilo/skill/ directory
    - Manifest parsing (YAML/TOML) with schema validation
    - Dependency DAG with topological sort and cycle detection
    - Version resolution with semver compatible ranges
    - Hot-reload via watchdog on skill directory
    - API: register, unregister, get_skill, list_skills, resolve_deps
    """
    
    def __init__(self, 
                 skill_dir: Union[str, Path] = ".kilo/skill",
                 template_dir: Union[str, Path] = ".kilo/skill_templates",
                 auto_load: bool = True,
                 hot_reload: bool = True):
        self.skill_dir = Path(skill_dir).resolve()
        self.template_dir = Path(template_dir).resolve()
        self.hot_reload = hot_reload
        
        self._skills: Dict[str, Skill] = {}
        self._manifests: Dict[str, SkillManifest] = {}
        self._lock = threading.RLock()
        self._observer: Optional[Observer] = None
        self._reload_callbacks: List[callable] = []
        
        if auto_load:
            self.load_all()
        
        if hot_reload:
            self._start_watcher()
    
    def _start_watcher(self) -> None:
        """Start file system watcher for hot-reload"""
        if Observer is None or FileSystemEventHandler is None:
            return  # watchdog not installed
        
        class SkillEventHandler(FileSystemEventHandler):
            def __init__(self, registry: 'SkillRegistry'):
                self.registry = registry
                self._last_reload = 0
            
            def on_modified(self, event):
                if event.is_directory:
                    return
                # Debounce rapid changes
                now = time.time()
                if now - self._last_reload < 1.0:
                    return
                self._last_reload = now
                
                if event.src_path.endswith(('manifest.yaml', 'manifest.yml', 'manifest.toml')):
                    self.registry._reload_skill_from_manifest(Path(event.src_path))
        
        self._observer = Observer()
        handler = SkillEventHandler(self)
        self._observer.schedule(handler, str(self.skill_dir), recursive=True)
        self._observer.start()
    
    def _stop_watcher(self) -> None:
        """Stop file system watcher"""
        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=2.0)
            self._observer = None
    
    def _reload_skill_from_manifest(self, manifest_path: Path) -> None:
        """Reload a single skill from its manifest file"""
        try:
            skill_name = manifest_path.parent.name
            with self._lock:
                if skill_name in self._skills:
                    self.unregister(skill_name)
                self.load_skill(skill_name)
            
            # Notify callbacks
            for callback in self._reload_callbacks:
                try:
                    callback(skill_name)
                except Exception:
                    pass  # Don't let callback errors break reload
        except Exception as e:
            # Log error but don't crash
            print(f"[SkillRegistry] Hot-reload failed for {manifest_path}: {e}", file=sys.stderr)
    
    def add_reload_callback(self, callback: callable) -> None:
        """Add callback to be called on skill reload"""
        self._reload_callbacks.append(callback)
    
    def remove_reload_callback(self, callback: callable) -> None:
        """Remove reload callback"""
        if callback in self._reload_callbacks:
            self._reload_callbacks.remove(callback)
    
    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------
    
    def load_all(self) -> Dict[str, Skill]:
        """Load all skills from skill directory"""
        if not self.skill_dir.exists():
            return {}
        
        loaded = {}
        for skill_path in sorted(self.skill_dir.iterdir()):
            if skill_path.is_dir() and not skill_path.name.startswith('.'):
                try:
                    skill = self.load_skill(skill_path.name)
                    loaded[skill.name] = skill
                except Exception as e:
                    print(f"[SkillRegistry] Failed to load skill {skill_path.name}: {e}", file=sys.stderr)
        
        return loaded
    
    def load_skill(self, name: str) -> Skill:
        """Load a single skill by name"""
        with self._lock:
            skill_path = self.skill_dir / name
            if not skill_path.exists():
                raise SkillNotFoundError(f"Skill directory not found: {skill_path}")
            
            # Find manifest
            manifest_path = None
            for ext in ('.yaml', '.yml', '.toml'):
                mp = skill_path / f"manifest{ext}"
                if mp.exists():
                    manifest_path = mp
                    break
            
            if manifest_path is None:
                # Try to infer from SKILL.md
                skill_md = skill_path / "SKILL.md"
                if skill_md.exists():
                    manifest = self._infer_manifest_from_skill_md(skill_md, name)
                else:
                    raise SkillNotFoundError(f"No manifest found for skill: {name}")
            else:
                manifest = load_manifest(manifest_path)
            
            # Validate dependencies exist
            self._validate_dependencies(manifest)
            
            # Load module
            entry_point = skill_path / manifest.entry_point
            module = None
            load_error = None
            
            if entry_point.exists():
                try:
                    module = self._load_module(entry_point, name)
                except Exception as e:
                    load_error = str(e)
            elif (skill_path / "main.py").exists():
                # Fallback to main.py
                try:
                    module = self._load_module(skill_path / "main.py", name)
                except Exception as e:
                    load_error = str(e)
            
            skill = Skill(
                manifest=manifest,
                path=skill_path,
                module=module,
                load_error=load_error
            )
            
            self._skills[name] = skill
            self._manifests[name] = manifest
            
            return skill
    
    def _infer_manifest_from_skill_md(self, skill_md: Path, name: str) -> SkillManifest:
        """Infer manifest from legacy SKILL.md format"""
        content = skill_md.read_text(encoding='utf-8')
        
        # Parse frontmatter
        name_val = name
        version = "1.0.0"
        description = ""
        
        if content.startswith('---'):
            parts = content.split('---', 2)
            if len(parts) >= 3:
                frontmatter = parts[1].strip()
                for line in frontmatter.split('\n'):
                    if ':' in line:
                        key, val = line.split(':', 1)
                        key = key.strip()
                        val = val.strip().strip('"\'')
                        if key == 'name':
                            name_val = val
                        elif key == 'version':
                            version = val
                        elif key == 'description':
                            description = val
        
        # Use first paragraph as description if not in frontmatter
        if not description:
            for line in content.split('\n'):
                line = line.strip()
                if line and not line.startswith('#') and not line.startswith('---'):
                    description = line[:500]
                    break
        
        return SkillManifest(
            name=name_val,
            version=version,
            description=description or f"Skill: {name}",
            entry_point="main.py"
        )
    
    def _validate_dependencies(self, manifest: SkillManifest) -> None:
        """Validate that all dependencies are available"""
        for dep in manifest.deps:
            dep_name = dep.split('@')[0] if '@' in dep else dep
            if dep_name not in self._manifests:
                # Check if it exists on disk but not loaded
                dep_path = self.skill_dir / dep_name
                if not dep_path.exists():
                    # Allow optional deps (marked with ?)
                    if not dep.endswith('?'):
                        raise DependencyError(f"Missing dependency: {dep_name} (required by {manifest.name})")
    
    def _load_module(self, entry_point: Path, skill_name: str) -> Any:
        """Load Python module from entry point"""
        # Add skill directory to sys.path temporarily
        skill_dir = entry_point.parent
        old_path = sys.path[:]
        sys.path.insert(0, str(skill_dir))
        
        try:
            spec = importlib.util.spec_from_file_location(skill_name, entry_point)
            if spec is None or spec.loader is None:
                raise SkillLoadError(f"Could not create module spec for {entry_point}")
            
            module = importlib.util.module_from_spec(spec)
            sys.modules[skill_name] = module
            spec.loader.exec_module(module)
            return module
        finally:
            sys.path[:] = old_path
    
    def register(self, skill: Skill) -> None:
        """Register a skill manually"""
        with self._lock:
            self._skills[skill.name] = skill
            self._manifests[skill.name] = skill.manifest
    
    def unregister(self, name: str) -> bool:
        """Unregister a skill"""
        with self._lock:
            if name in self._skills:
                # Remove from sys.modules
                if name in sys.modules:
                    del sys.modules[name]
                del self._skills[name]
                if name in self._manifests:
                    del self._manifests[name]
                return True
            return False
    
    def get_skill(self, name: str) -> Optional[Skill]:
        """Get a skill by name"""
        with self._lock:
            return self._skills.get(name)
    
    def get_manifest(self, name: str) -> Optional[SkillManifest]:
        """Get a skill manifest by name"""
        with self._lock:
            return self._manifests.get(name)
    
    def list_skills(self, loaded_only: bool = False) -> List[SkillManifest]:
        """List all registered skills"""
        with self._lock:
            skills = self._skills.values()
            if loaded_only:
                skills = [s for s in skills if s.is_loaded]
            return [s.manifest for s in skills]
    
    def list_skill_names(self, loaded_only: bool = False) -> List[str]:
        """List all skill names"""
        with self._lock:
            skills = self._skills.values()
            if loaded_only:
                skills = [s for s in skills if s.is_loaded]
            return [s.name for s in skills]
    
    def resolve_deps(self, skill_names: List[str]) -> List[str]:
        """
        Resolve dependencies for given skills and return load order.
        Returns topologically sorted list of skill names.
        """
        with self._lock:
            # Validate all skills exist
            for name in skill_names:
                if name not in self._skills:
                    raise SkillNotFoundError(f"Skill not found: {name}")
            
            return topological_sort(self._skills, set(skill_names))
    
    def check_version_compatibility(self, skill_name: str, requirement: str) -> bool:
        """Check if a skill satisfies a version requirement"""
        skill = self.get_skill(skill_name)
        if not skill:
            return False
        return version_satisfies(skill.version, requirement)
    
    def get_dependency_graph(self) -> Dict[str, List[str]]:
        """Get the dependency graph as adjacency list"""
        with self._lock:
            graph = {}
            for name, skill in self._skills.items():
                graph[name] = [dep.split('@')[0] for dep in skill.manifest.deps]
            return graph
    
    def validate_all(self) -> Dict[str, List[str]]:
        """Validate all skills and return errors by skill name"""
        errors = defaultdict(list)
        
        with self._lock:
            for name, skill in self._skills.items():
                # Check manifest
                try:
                    if jsonschema is not None:
                        jsonschema.validate(skill.manifest.to_dict(), MANIFEST_SCHEMA)
                except jsonschema.ValidationError as e:
                    errors[name].append(f"Manifest: {e.message}")
                
                # Check dependencies
                for dep in skill.manifest.deps:
                    dep_name = dep.split('@')[0]
                    if dep_name not in self._skills and not dep.endswith('?'):
                        errors[name].append(f"Missing dependency: {dep_name}")
                
                # Check entry point
                entry = skill.path / skill.manifest.entry_point
                if not entry.exists():
                    errors[name].append(f"Entry point not found: {entry}")
                
                # Check load error
                if skill.load_error:
                    errors[name].append(f"Load error: {skill.load_error}")
        
        return dict(errors)
    
    def reload(self, name: Optional[str] = None) -> Dict[str, Skill]:
        """Reload skills (all or specific)"""
        with self._lock:
            if name:
                if name in self._skills:
                    self.unregister(name)
                return {name: self.load_skill(name)}
            else:
                # Reload all
                old_skills = list(self._skills.keys())
                for n in old_skills:
                    self.unregister(n)
                return self.load_all()
    
    def shutdown(self) -> None:
        """Shutdown registry and stop watcher"""
        self._stop_watcher()
        with self._lock:
            for name in list(self._skills.keys()):
                self.unregister(name)
    
    def __enter__(self) -> 'SkillRegistry':
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()
    
    def __len__(self) -> int:
        return len(self._skills)
    
    def __contains__(self, name: str) -> bool:
        return name in self._skills
    
    def __iter__(self):
        return iter(self._skills.values())
    
    def __repr__(self) -> str:
        loaded = sum(1 for s in self._skills.values() if s.is_loaded)
        return f"SkillRegistry(skills={len(self._skills)}, loaded={loaded}, dir={self.skill_dir})"


# ============================================================================
# Convenience Functions
# ============================================================================

_default_registry: Optional[SkillRegistry] = None


def get_registry(skill_dir: Union[str, Path] = ".kilo/skill",
                 template_dir: Union[str, Path] = ".kilo/skill_templates",
                 auto_load: bool = True,
                 hot_reload: bool = True) -> SkillRegistry:
    """Get or create the default skill registry"""
    global _default_registry
    if _default_registry is None:
        _default_registry = SkillRegistry(
            skill_dir=skill_dir,
            template_dir=template_dir,
            auto_load=auto_load,
            hot_reload=hot_reload
        )
    return _default_registry


def shutdown_registry() -> None:
    """Shutdown the default registry"""
    global _default_registry
    if _default_registry:
        _default_registry.shutdown()
        _default_registry = None


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    """CLI for skill registry management"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Skill Registry CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # list command
    list_parser = subparsers.add_parser('list', help='List all skills')
    list_parser.add_argument('--loaded', action='store_true', help='Show only loaded skills')
    list_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # load command
    load_parser = subparsers.add_parser('load', help='Load a skill')
    load_parser.add_argument('name', help='Skill name')
    
    # unload command
    unload_parser = subparsers.add_parser('unload', help='Unload a skill')
    unload_parser.add_argument('name', help='Skill name')
    
    # validate command
    validate_parser = subparsers.add_parser('validate', help='Validate all skills')
    validate_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # deps command
    deps_parser = subparsers.add_parser('deps', help='Show dependency graph')
    deps_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # resolve command
    resolve_parser = subparsers.add_parser('resolve', help='Resolve load order for skills')
    resolve_parser.add_argument('skills', nargs='+', help='Skill names')
    resolve_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    registry = get_registry()
    
    if args.command == 'list':
        skills = registry.list_skills(loaded_only=args.loaded)
        if args.json:
            print(json.dumps([s.to_dict() for s in skills], indent=2))
        else:
            for s in skills:
                status = "✓" if registry.get_skill(s.name) and registry.get_skill(s.name).is_loaded else "✗"
                print(f"{status} {s.name}@{s.version} - {s.description}")
    
    elif args.command == 'load':
        skill = registry.load_skill(args.name)
        print(f"Loaded: {skill.name}@{skill.version}")
        if skill.load_error:
            print(f"  Load error: {skill.load_error}")
    
    elif args.command == 'unload':
        if registry.unregister(args.name):
            print(f"Unloaded: {args.name}")
        else:
            print(f"Not found: {args.name}")
    
    elif args.command == 'validate':
        errors = registry.validate_all()
        if args.json:
            print(json.dumps(errors, indent=2))
        else:
            if errors:
                for name, errs in errors.items():
                    print(f"{name}:")
                    for err in errs:
                        print(f"  ✗ {err}")
            else:
                print("All skills valid!")
    
    elif args.command == 'deps':
        graph = registry.get_dependency_graph()
        if args.json:
            print(json.dumps(graph, indent=2))
        else:
            for name, deps in graph.items():
                if deps:
                    print(f"{name} -> {', '.join(deps)}")
                else:
                    print(f"{name} (no deps)")
    
    elif args.command == 'resolve':
        try:
            order = registry.resolve_deps(args.skills)
            if args.json:
                print(json.dumps(order, indent=2))
            else:
                print("Load order:")
                for i, name in enumerate(order, 1):
                    print(f"  {i}. {name}")
        except CycleDetectedError as e:
            print(f"Cycle detected: {' -> '.join(e.cycle)}")
            sys.exit(1)
        except SkillNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)


if __name__ == '__main__':
    main()