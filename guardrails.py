"""
Guardrails: Scope lock, dependency verification, and atomic commit protocol.
Enforces file/path allowlist, version pinning, and all-or-nothing git commits.
"""

import os
import json
import yaml
import subprocess
import hashlib
import fnmatch
import threading
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Set, Tuple
from pathlib import Path
from enum import Enum
from datetime import datetime
import tempfile


class GuardrailAction(Enum):
    ALLOW = "allow"
    DENY = "deny"
    WARN = "warn"
    REQUIRE_APPROVAL = "require_approval"


class ViolationType(Enum):
    PATH_NOT_ALLOWED = "path_not_allowed"
    PATH_DENIED = "path_denied"
    DEPENDENCY_MISMATCH = "dependency_mismatch"
    UNPINNED_DEPENDENCY = "unpinned_dependency"
    VULNERABLE_DEPENDENCY = "vulnerable_dependency"
    COMMIT_FAILED = "commit_failed"
    PRE_COMMIT_FAILED = "pre_commit_failed"
    SCOPE_VIOLATION = "scope_violation"


@dataclass
class GuardrailViolation:
    """Represents a guardrail violation."""
    violation_type: ViolationType
    message: str
    file_path: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    severity: str = "error"  # error, warning, info
    action: GuardrailAction = GuardrailAction.DENY
    timestamp: float = field(default_factory=__import__('time').time)


@dataclass
class PathRule:
    """Path allow/deny rule."""
    pattern: str
    action: GuardrailAction = GuardrailAction.ALLOW
    description: str = ""
    applies_to: List[str] = field(default_factory=lambda: ["read", "write", "execute"])
    
    def matches(self, path: str) -> bool:
        return fnmatch.fnmatch(path, self.pattern) or fnmatch.fnmatch(os.path.basename(path), self.pattern)


@dataclass
class DependencySpec:
    """Dependency specification with version pinning."""
    name: str
    version: str  # Exact version (pinned)
    ecosystem: str = "pypi"  # pypi, npm, cargo, go, maven
    source: Optional[str] = None  # Repository URL
    hashes: List[str] = field(default_factory=list)  # Expected hashes
    transitive: bool = False  # Whether to check transitive deps
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DependencySpec":
        return cls(**data)


@dataclass
class AtomicCommit:
    """Represents an atomic commit operation."""
    commit_id: str
    message: str
    files: List[str] = field(default_factory=list)
    staged_files: List[str] = field(default_factory=list)
    pre_commit_hooks: List[str] = field(default_factory=list)
    status: str = "pending"  # pending, staged, committed, rolled_back, failed
    created_at: float = field(default_factory=__import__('time').time)
    committed_at: Optional[float] = None
    error: Optional[str] = None
    rollback_data: Optional[Dict[str, Any]] = None


class PathAllowlist:
    """Manages file/path allowlist and denylist."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.allow_rules: List[PathRule] = []
        self.deny_rules: List[PathRule] = []
        self._load_defaults()
        
        if config_path and Path(config_path).exists():
            self.load_config(config_path)
    
    def _load_defaults(self):
        """Load default deny rules for sensitive paths."""
        # Default deny patterns (security-sensitive)
        default_deny = [
            PathRule("**/.ssh/**", GuardrailAction.DENY, "SSH keys"),
            PathRule("**/.gnupg/**", GuardrailAction.DENY, "GPG keys"),
            PathRule("**/.aws/**", GuardrailAction.DENY, "AWS credentials"),
            PathRule("**/.docker/**", GuardrailAction.DENY, "Docker config"),
            PathRule("**/id_rsa*", GuardrailAction.DENY, "Private keys"),
            PathRule("**/id_ed25519*", GuardrailAction.DENY, "Private keys"),
            PathRule("**/*.pem", GuardrailAction.DENY, "Certificates"),
            PathRule("**/*.key", GuardrailAction.DENY, "Private keys"),
            PathRule("**/.env*", GuardrailAction.DENY, "Environment files"),
            PathRule("**/secrets/**", GuardrailAction.DENY, "Secrets directory"),
            PathRule("**/passwords/**", GuardrailAction.DENY, "Passwords"),
            PathRule("**/tokens/**", GuardrailAction.DENY, "API tokens"),
            PathRule("**/*.sqlite", GuardrailAction.WARN, "Database files"),
            PathRule("**/*.db", GuardrailAction.WARN, "Database files"),
            PathRule("/etc/**", GuardrailAction.DENY, "System config"),
            PathRule("/root/**", GuardrailAction.DENY, "Root home"),
            PathRule("/home/*/.ssh/**", GuardrailAction.DENY, "User SSH"),
        ]
        
        self.deny_rules.extend(default_deny)
        
        # Default allow patterns (project files)
        default_allow = [
            PathRule("**/*.py", GuardrailAction.ALLOW, "Python files"),
            PathRule("**/*.js", GuardrailAction.ALLOW, "JavaScript files"),
            PathRule("**/*.ts", GuardrailAction.ALLOW, "TypeScript files"),
            PathRule("**/*.json", GuardrailAction.ALLOW, "JSON files"),
            PathRule("**/*.yaml", GuardrailAction.ALLOW, "YAML files"),
            PathRule("**/*.yml", GuardrailAction.ALLOW, "YAML files"),
            PathRule("**/*.md", GuardrailAction.ALLOW, "Markdown files"),
            PathRule("**/*.txt", GuardrailAction.ALLOW, "Text files"),
            PathRule("**/*.toml", GuardrailAction.ALLOW, "TOML files"),
            PathRule("**/*.cfg", GuardrailAction.ALLOW, "Config files"),
            PathRule("**/*.ini", GuardrailAction.ALLOW, "INI files"),
            PathRule("**/requirements*.txt", GuardrailAction.ALLOW, "Requirements"),
            PathRule("**/package.json", GuardrailAction.ALLOW, "Package JSON"),
            PathRule("**/Cargo.toml", GuardrailAction.ALLOW, "Cargo manifest"),
            PathRule("**/go.mod", GuardrailAction.ALLOW, "Go modules"),
            PathRule("**/pom.xml", GuardrailAction.ALLOW, "Maven POM"),
            PathRule("**/Dockerfile*", GuardrailAction.ALLOW, "Dockerfiles"),
            PathRule("**/docker-compose*.yml", GuardrailAction.ALLOW, "Docker Compose"),
            PathRule("**/Makefile", GuardrailAction.ALLOW, "Makefiles"),
            PathRule("**/*.sh", GuardrailAction.ALLOW, "Shell scripts"),
            PathRule("**/*.ps1", GuardrailAction.ALLOW, "PowerShell scripts"),
        ]
        
        self.allow_rules.extend(default_allow)
    
    def load_config(self, config_path: str):
        """Load rules from YAML config."""
        with open(config_path, "r") as f:
            config = yaml.safe_load(f) or {}
        
        for rule_data in config.get("allow", []):
            self.allow_rules.append(PathRule(**rule_data))
        
        for rule_data in config.get("deny", []):
            self.deny_rules.append(PathRule(**rule_data))
    
    def save_config(self, config_path: str):
        """Save rules to YAML config."""
        config = {
            "allow": [asdict(r) for r in self.allow_rules],
            "deny": [asdict(r) for r in self.deny_rules]
        }
        
        # Convert enums to strings
        for rule in config["allow"] + config["deny"]:
            rule["action"] = rule["action"].value if isinstance(rule["action"], GuardrailAction) else rule["action"]
        
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
    
    def add_allow_rule(self, pattern: str, action: GuardrailAction = GuardrailAction.ALLOW, 
                       description: str = "", applies_to: Optional[List[str]] = None):
        """Add an allow rule."""
        self.allow_rules.append(PathRule(pattern, action, description, applies_to or ["read", "write", "execute"]))
    
    def add_deny_rule(self, pattern: str, action: GuardrailAction = GuardrailAction.DENY,
                      description: str = "", applies_to: Optional[List[str]] = None):
        """Add a deny rule."""
        self.deny_rules.append(PathRule(pattern, action, description, applies_to or ["read", "write", "execute"]))
    
    def check_path(self, path: str, operation: str = "read") -> Tuple[GuardrailAction, Optional[PathRule]]:
        """Check if path is allowed for operation."""
        # Normalize path
        path = os.path.normpath(path)
        
        # Check deny rules first (higher priority)
        for rule in self.deny_rules:
            if rule.matches(path) and operation in rule.applies_to:
                return rule.action, rule
        
        # Check allow rules
        for rule in self.allow_rules:
            if rule.matches(path) and operation in rule.applies_to:
                return rule.action, rule
        
        # Default: deny if no explicit allow
        return GuardrailAction.DENY, None
    
    def is_allowed(self, path: str, operation: str = "read") -> bool:
        """Check if path is allowed."""
        action, _ = self.check_path(path, operation)
        return action == GuardrailAction.ALLOW


class DependencyVerifier:
    """Verifies dependency versions and security."""
    
    def __init__(self, lockfile_path: Optional[str] = None):
        self.lockfile_path = lockfile_path
        self.pinned_deps: Dict[str, DependencySpec] = {}
        self.vulnerabilities: Dict[str, List[Dict]] = {}
    
    def load_pinned_dependencies(self, specs: List[DependencySpec]):
        """Load pinned dependency specifications."""
        for spec in specs:
            key = f"{spec.ecosystem}:{spec.name}"
            self.pinned_deps[key] = spec
    
    def load_from_lockfile(self, lockfile_path: str) -> List[DependencySpec]:
        """Load pinned deps from lockfile."""
        specs = []
        path = Path(lockfile_path)
        
        if not path.exists():
            return specs
        
        if path.name in ("requirements.txt", "requirements.lock"):
            specs = self._parse_pip_lockfile(path)
        elif path.name in ("package-lock.json", "yarn.lock", "pnpm-lock.yaml"):
            specs = self._parse_npm_lockfile(path)
        elif path.name == "Cargo.lock":
            specs = self._parse_cargo_lockfile(path)
        elif path.name == "go.sum":
            specs = self._parse_go_sum(path)
        
        self.load_pinned_dependencies(specs)
        return specs
    
    def _parse_pip_lockfile(self, path: Path) -> List[DependencySpec]:
        """Parse pip requirements/lockfile."""
        specs = []
        content = path.read_text()
        
        for line in content.split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            
            # Handle == pinned versions
            if "==" in line:
                name, version = line.split("==", 1)
                name = name.strip()
                version = version.strip().split()[0]  # Remove comments
                
                # Extract hash if present
                hashes = []
                if "--hash=" in line:
                    for part in line.split("--hash=")[1:]:
                        hashes.append(part.split()[0])
                
                specs.append(DependencySpec(
                    name=name,
                    version=version,
                    ecosystem="pypi",
                    hashes=hashes
                ))
        
        return specs
    
    def _parse_npm_lockfile(self, path: Path) -> List[DependencySpec]:
        """Parse npm/yarn/pnpm lockfile."""
        specs = []
        
        if path.suffix == ".json":
            data = json.loads(path.read_text())
            for name, info in data.get("packages", {}).items():
                if name and "version" in info:
                    specs.append(DependencySpec(
                        name=name.replace("node_modules/", ""),
                        version=info["version"],
                        ecosystem="npm",
                        hashes=[info.get("integrity", "")] if info.get("integrity") else []
                    ))
        elif path.suffix in (".yaml", ".yml"):
            # Yarn lockfile (simplified)
            content = path.read_text()
            # Basic parsing - real implementation would be more complex
            pass
        
        return specs
    
    def _parse_cargo_lockfile(self, path: Path) -> List[DependencySpec]:
        """Parse Cargo.lock."""
        specs = []
        # Simplified - real implementation would use cargo metadata
        return specs
    
    def _parse_go_sum(self, path: Path) -> List[DependencySpec]:
        """Parse go.sum."""
        specs = []
        # Simplified
        return specs
    
    def verify_dependencies(self, 
                           current_deps: Dict[str, str],
                           ecosystem: str = "pypi") -> List[GuardrailViolation]:
        """Verify current dependencies match pinned versions."""
        violations = []
        
        for name, version in current_deps.items():
            key = f"{ecosystem}:{name}"
            pinned = self.pinned_deps.get(key)
            
            if not pinned:
                violations.append(GuardrailViolation(
                    violation_type=ViolationType.UNPINNED_DEPENDENCY,
                    message=f"Dependency {name} is not pinned",
                    details={"dependency": name, "current_version": version, "ecosystem": ecosystem},
                    severity="warning",
                    action=GuardrailAction.WARN
                ))
                continue
            
            if pinned.version != version:
                violations.append(GuardrailViolation(
                    violation_type=ViolationType.DEPENDENCY_MISMATCH,
                    message=f"Dependency {name} version mismatch: expected {pinned.version}, got {version}",
                    details={"dependency": name, "expected": pinned.version, "actual": version},
                    severity="error",
                    action=GuardrailAction.DENY
                ))
        
        return violations
    
    def check_vulnerabilities(self, deps: List[DependencySpec]) -> List[GuardrailViolation]:
        """Check for known vulnerabilities (placeholder for real implementation)."""
        violations = []
        # Would integrate with OSV, GitHub Advisories, etc.
        return violations


class AtomicCommitManager:
    """Manages atomic git commits with all-or-nothing semantics."""
    
    def __init__(self, repo_path: str = ".", 
                 pre_commit_hooks: Optional[List[str]] = None):
        self.repo_path = Path(repo_path).resolve()
        self.pre_commit_hooks = pre_commit_hooks or ["ruff check", "ruff format --check", "mypy"]
        self.current_commit: Optional[AtomicCommit] = None
        self._lock = threading.Lock()
    
    def begin_commit(self, message: str, files: List[str]) -> AtomicCommit:
        """Begin an atomic commit transaction."""
        with self._lock:
            commit = AtomicCommit(
                commit_id=hashlib.md5(f"{message}{time.time()}".encode()).hexdigest()[:12],
                message=message,
                files=files
            )
            self.current_commit = commit
            return commit
    
    def stage_files(self, commit: AtomicCommit) -> bool:
        """Stage files for commit."""
        try:
            for file_path in commit.files:
                full_path = self.repo_path / file_path
                if full_path.exists():
                    subprocess.run(["git", "add", str(file_path)], 
                                 cwd=self.repo_path, check=True, capture_output=True)
                    commit.staged_files.append(file_path)
            return True
        except subprocess.CalledProcessError as e:
            commit.error = f"Failed to stage files: {e.stderr.decode()}"
            return False
    
    def run_pre_commit_hooks(self, commit: AtomicCommit) -> bool:
        """Run pre-commit hooks."""
        for hook in self.pre_commit_hooks:
            try:
                # Run hook on staged files
                cmd = hook.split()
                if commit.staged_files:
                    cmd.extend(commit.staged_files)
                
                result = subprocess.run(cmd, cwd=self.repo_path, 
                                      capture_output=True, text=True, timeout=60)
                
                if result.returncode != 0:
                    commit.error = f"Pre-commit hook failed: {hook}\n{result.stderr}"
                    return False
            except subprocess.TimeoutExpired:
                commit.error = f"Pre-commit hook timed out: {hook}"
                return False
            except Exception as e:
                commit.error = f"Pre-commit hook error: {hook} - {str(e)}"
                return False
        
        return True
    
    def commit(self, commit: AtomicCommit) -> bool:
        """Execute the atomic commit."""
        if not commit.staged_files:
            commit.error = "No files staged"
            return False
        
        # Run pre-commit hooks
        if not self.run_pre_commit_hooks(commit):
            return False
        
        try:
            # Create commit
            result = subprocess.run(
                ["git", "commit", "-m", commit.message],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                commit.error = f"Commit failed: {result.stderr}"
                return False
            
            commit.status = "committed"
            commit.committed_at = time.time()
            return True
            
        except subprocess.CalledProcessError as e:
            commit.error = f"Commit failed: {e.stderr}"
            return False
        except Exception as e:
            commit.error = f"Commit error: {str(e)}"
            return False
    
    def rollback(self, commit: AtomicCommit) -> bool:
        """Rollback the commit (reset staging area)."""
        try:
            # Reset staged files
            if commit.staged_files:
                subprocess.run(
                    ["git", "reset", "HEAD"] + commit.staged_files,
                    cwd=self.repo_path,
                    capture_output=True
                )
            
            # If commit was made, reset to previous
            if commit.status == "committed":
                subprocess.run(
                    ["git", "reset", "--hard", "HEAD~1"],
                    cwd=self.repo_path,
                    capture_output=True
                )
            
            commit.status = "rolled_back"
            return True
            
        except Exception as e:
            commit.error = f"Rollback failed: {str(e)}"
            return False
    
    def execute_atomic(self, message: str, files: List[str],
                      verify_fn: Optional[Callable] = None) -> AtomicCommit:
        """Execute a complete atomic commit with verification."""
        commit = self.begin_commit(message, files)
        
        try:
            # Stage files
            if not self.stage_files(commit):
                self.rollback(commit)
                return commit
            
            # Run custom verification if provided
            if verify_fn and not verify_fn(commit):
                self.rollback(commit)
                return commit
            
            # Commit
            if not self.commit(commit):
                self.rollback(commit)
                return commit
            
            return commit
            
        except Exception as e:
            commit.error = str(e)
            commit.status = "failed"
            self.rollback(commit)
            return commit


class Guardrails:
    """
    Main guardrails enforcement engine.
    Combines path allowlist, dependency verification, and atomic commits.
    """
    
    def __init__(self, 
                 config_path: Optional[str] = None,
                 repo_path: str = ".",
                 lockfile_path: Optional[str] = None):
        self.path_allowlist = PathAllowlist(config_path)
        self.dependency_verifier = DependencyVerifier(lockfile_path)
        self.atomic_commit = AtomicCommitManager(repo_path)
        self.violations: List[GuardrailViolation] = []
        self._lock = threading.Lock()
    
    def check_path_access(self, path: str, operation: str = "read") -> List[GuardrailViolation]:
        """Check if path access is allowed."""
        action, rule = self.path_allowlist.check_path(path, operation)
        
        violations = []
        if action == GuardrailAction.DENY:
            violations.append(GuardrailViolation(
                violation_type=ViolationType.PATH_DENIED,
                message=f"Access denied to {path}: {rule.description if rule else 'Not in allowlist'}",
                file_path=path,
                details={"operation": operation, "rule": rule.pattern if rule else "default_deny"},
                severity="error",
                action=GuardrailAction.DENY
            ))
        elif action == GuardrailAction.WARN:
            violations.append(GuardrailViolation(
                violation_type=ViolationType.PATH_NOT_ALLOWED,
                message=f"Warning: Access to {path} requires attention",
                file_path=path,
                details={"operation": operation, "rule": rule.pattern if rule else "default_warn"},
                severity="warning",
                action=GuardrailAction.WARN
            ))
        elif action == GuardrailAction.REQUIRE_APPROVAL:
            violations.append(GuardrailViolation(
                violation_type=ViolationType.PATH_NOT_ALLOWED,
                message=f"Access to {path} requires approval",
                file_path=path,
                details={"operation": operation, "rule": rule.pattern if rule else "default_approval"},
                severity="warning",
                action=GuardrailAction.REQUIRE_APPROVAL
            ))
        
        with self._lock:
            self.violations.extend(violations)
        
        return violations
    
    def verify_dependencies(self, current_deps: Dict[str, str],
                           ecosystem: str = "pypi") -> List[GuardrailViolation]:
        """Verify dependencies against pinned versions."""
        violations = self.dependency_verifier.verify_dependencies(current_deps, ecosystem)
        
        with self._lock:
            self.violations.extend(violations)
        
        return violations
    
    def load_pinned_dependencies(self, specs: List[DependencySpec]):
        """Load pinned dependency specifications."""
        self.dependency_verifier.load_pinned_dependencies(specs)
    
    def load_dependencies_from_lockfile(self, lockfile_path: str) -> List[DependencySpec]:
        """Load pinned dependencies from lockfile."""
        return self.dependency_verifier.load_from_lockfile(lockfile_path)
    
    def execute_atomic_commit(self, message: str, files: List[str],
                             verify_fn: Optional[Callable] = None) -> AtomicCommit:
        """Execute an atomic commit with all guardrails."""
        # Verify all files are allowed
        all_violations = []
        for file_path in files:
            all_violations.extend(self.check_path_access(file_path, "write"))
        
        # Check for blocking violations
        blocking = [v for v in all_violations if v.action == GuardrailAction.DENY]
        if blocking:
            commit = AtomicCommit(
                commit_id="blocked",
                message=message,
                files=files,
                status="failed",
                error="Guardrail violations prevent commit"
            )
            return commit
        
        # Execute atomic commit
        commit = self.atomic_commit.execute_atomic(message, files, verify_fn)
        return commit
    
    def get_violations(self, 
                       severity: Optional[str] = None,
                       since: Optional[float] = None) -> List[GuardrailViolation]:
        """Get recorded violations."""
        with self._lock:
            violations = list(self.violations)
        
        if severity:
            violations = [v for v in violations if v.severity == severity]
        
        if since:
            violations = [v for v in violations if v.timestamp >= since]
        
        return violations
    
    def clear_violations(self):
        """Clear violation history."""
        with self._lock:
            self.violations.clear()
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate guardrails status report."""
        with self._lock:
            violations = list(self.violations)
        
        by_type = defaultdict(int)
        by_severity = defaultdict(int)
        by_action = defaultdict(int)
        
        for v in violations:
            by_type[v.violation_type.value] += 1
            by_severity[v.severity] += 1
            by_action[v.action.value] += 1
        
        return {
            "total_violations": len(violations),
            "by_type": dict(by_type),
            "by_severity": dict(by_severity),
            "by_action": dict(by_action),
            "allowlist_rules": len(self.path_allowlist.allow_rules),
            "denylist_rules": len(self.path_allowlist.deny_rules),
            "pinned_dependencies": len(self.dependency_verifier.pinned_deps)
        }


def create_guardrails(config_path: Optional[str] = None,
                     repo_path: str = ".",
                     lockfile_path: Optional[str] = None) -> Guardrails:
    """Create guardrails with default configuration."""
    return Guardrails(config_path, repo_path, lockfile_path)


if __name__ == "__main__":
    # Demo
    print("Guardrails Demo")
    print("="*60)
    
    guardrails = create_guardrails()
    
    # Test path checking
    print("\n1. Path Access Checks:")
    test_paths = [
        ("src/main.py", "write"),
        ("config.yaml", "write"),
        ("/etc/passwd", "read"),
        (".env", "read"),
        ("README.md", "write"),
        ("secrets/api_key.txt", "write"),
    ]
    
    for path, op in test_paths:
        violations = guardrails.check_path_access(path, op)
        status = "ALLOWED" if not violations else violations[0].action.value.upper()
        print(f"  {op:6} {path:30} -> {status}")
    
    # Test dependency verification
    print("\n2. Dependency Verification:")
    guardrails.load_pinned_dependencies([
        DependencySpec("requests", "2.31.0", "pypi"),
        DependencySpec("numpy", "1.24.0", "pypi"),
        DependencySpec("pydantic", "2.5.0", "pypi"),
    ])
    
    current = {"requests": "2.31.0", "numpy": "1.23.0", "unknown": "1.0.0"}
    violations = guardrails.verify_dependencies(current)
    
    for v in violations:
        print(f"  {v.severity.upper()}: {v.message}")
    
    # Generate report
    print("\n3. Guardrails Report:")
    report = guardrails.generate_report()
    print(json.dumps(report, indent=2))