"""
P36-T4: Progressive Trust - Trust level escalation system

Levels:
- RO (Read-Only): read-only filesystem, no network
- Sandbox: bubblewrap with allowlist
- Supervised: HITL for each write
- Auto: full autonomy

Integration: P21 (endpoint protection), P24 (sandbox security), P2-T17 (HITL checkpoints)
"""

import os
import json
import subprocess
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Callable, Set
from pathlib import Path
from enum import Enum
from datetime import datetime
import logging

# Import shared TrustLevel from desktop_hud to avoid duplicate enum definitions
from .desktop_hud import TrustLevel

logger = logging.getLogger(__name__)


class EscalationReason(Enum):
    """Reasons for trust level changes"""
    USER_REQUEST = "user_request"
    TASK_REQUIREMENT = "task_requirement"
    POLICY_CHANGE = "policy_change"
    SECURITY_INCIDENT = "security_incident"
    AUTO_PROMOTION = "auto_promotion"
    MANUAL_DEMOTION = "manual_demotion"


@dataclass
class TrustPolicy:
    """Policy configuration for a trust level"""
    level: TrustLevel = TrustLevel.READ_ONLY
    # Filesystem permissions
    read_paths: List[str] = field(default_factory=lambda: ["/"])
    write_paths: List[str] = field(default_factory=list)
    denied_paths: List[str] = field(default_factory=lambda: [
        "/etc", "/sys", "/proc", "/boot", "/root",
        "/home/*/.ssh", "/home/*/.gnupg", "/home/*/.aws",
        "/var/lib", "/usr/bin", "/usr/sbin", "/bin", "/sbin",
    ])
    # Network permissions
    allow_network: bool = False
    allowed_domains: List[str] = field(default_factory=list)
    allowed_ports: List[int] = field(default_factory=list)
    # Execution permissions
    allow_exec: bool = False
    allowed_commands: List[str] = field(default_factory=list)
    # HITL requirements
    require_hitl_for_write: bool = False
    require_hitl_for_network: bool = False
    require_hitl_for_exec: bool = False
    # Resource limits
    max_memory_mb: int = 4096
    max_cpu_percent: float = 100.0
    max_processes: int = 50
    # Audit
    audit_all: bool = True


@dataclass
class AuditEntry:
    """Audit trail entry"""
    timestamp: float = field(default_factory=time.time)
    level: TrustLevel = TrustLevel.READ_ONLY
    action: str = ""
    resource: str = ""
    allowed: bool = True
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    session_id: str = ""
    user: str = ""


@dataclass
class ProgressiveTrustConfig:
    """Configuration for ProgressiveTrust"""
    default_level: TrustLevel = TrustLevel.READ_ONLY
    policies: Dict[TrustLevel, TrustPolicy] = field(default_factory=dict)
    auto_promote: bool = False
    promotion_threshold: int = 10  # Successful operations before auto-promote
    demotion_on_violation: bool = True
    audit_log_path: str = "~/.ai-swarm/trust_audit.jsonl"
    hitl_callback: Optional[Callable[[str, Dict], bool]] = None
    bubblewrap_path: str = "bwrap"
    allowlist_path: str = "~/.ai-swarm/allowlist.json"


class ProgressiveTrust:
    """
    Progressive Trust System.
    
    Manages trust levels with increasing privileges:
    - READ_ONLY: Read-only FS, no network
    - SANDBOX: Bubblewrap with allowlist
    - SUPERVISED: HITL for each write
    - AUTO: Full autonomy
    
    Integrates with:
    - P21: Endpoint protection (path allowlist, egress filter)
    - P24: Sandbox security (risk tiering, circuit breaker)
    - P2-T17: HITL checkpoints
    """
    
    def __init__(self, config: Optional[ProgressiveTrustConfig] = None):
        self.config = config or ProgressiveTrustConfig()
        self._level = self.config.default_level
        self._policies = self._default_policies()
        self._policies.update(self.config.policies)
        self._audit_log: List[AuditEntry] = []
        self._audit_path = Path(self.config.audit_log_path).expanduser()
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._session_id = f"session_{int(time.time())}_{os.getpid()}"
        self._operation_count = 0
        self._successful_operations = 0
        self._violations = 0
        self._allowlist: Dict[str, Any] = {}
        self._load_allowlist()
        self._load_audit_log()
        
        # Integration hooks
        self._risk_tiering = None
        self._hitl_checkpoints = None
        self._egress_filter = None
        
    def _default_policies(self) -> Dict[TrustLevel, TrustPolicy]:
        """Default policies for each trust level."""
        return {
            TrustLevel.READ_ONLY: TrustPolicy(
                level=TrustLevel.READ_ONLY,
                read_paths=["/"],
                write_paths=[],
                denied_paths=[
                    "/etc", "/sys", "/proc", "/boot", "/root",
                    "/home/*/.ssh", "/home/*/.gnupg", "/home/*/.aws",
                    "/var/lib", "/usr/bin", "/usr/sbin", "/bin", "/sbin",
                ],
                allow_network=False,
                allow_exec=False,
                require_hitl_for_write=True,
                require_hitl_for_network=True,
                require_hitl_for_exec=True,
                audit_all=True,
            ),
            TrustLevel.SANDBOX: TrustPolicy(
                level=TrustLevel.SANDBOX,
                read_paths=["/"],
                write_paths=["/tmp", "/var/tmp", "~/workspace", "~/projects"],
                denied_paths=[
                    "/etc", "/sys", "/proc", "/boot", "/root",
                    "/home/*/.ssh", "/home/*/.gnupg", "/home/*/.aws",
                    "/var/lib", "/usr/bin", "/usr/sbin", "/bin", "/sbin",
                ],
                allow_network=True,
                allowed_domains=["github.com", "gitlab.com", "pypi.org", "api.anthropic.com"],
                allowed_ports=[80, 443, 22, 9418],
                allow_exec=True,
                allowed_commands=["git", "python", "pip", "npm", "cargo", "go", "make", "cmake"],
                require_hitl_for_write=False,
                require_hitl_for_network=False,
                require_hitl_for_exec=False,
                audit_all=True,
            ),
            TrustLevel.SUPERVISED: TrustPolicy(
                level=TrustLevel.SUPERVISED,
                read_paths=["/"],
                write_paths=["/tmp", "/var/tmp", "~/workspace", "~/projects", "~/data"],
                denied_paths=[
                    "/etc", "/sys", "/proc", "/boot", "/root",
                    "/home/*/.ssh", "/home/*/.gnupg", "/home/*/.aws",
                    "/var/lib", "/usr/bin", "/usr/sbin", "/bin", "/sbin",
                ],
                allow_network=True,
                allowed_domains=["*"],
                allowed_ports=[80, 443, 22, 9418, 3306, 5432, 6379],
                allow_exec=True,
                allowed_commands=["*"],
                require_hitl_for_write=True,
                require_hitl_for_network=True,
                require_hitl_for_exec=False,
                audit_all=True,
            ),
            TrustLevel.AUTO: TrustPolicy(
                level=TrustLevel.AUTO,
                read_paths=["/"],
                write_paths=["/"],
                denied_paths=[
                    "/home/*/.ssh", "/home/*/.gnupg", "/home/*/.aws",
                ],
                allow_network=True,
                allowed_domains=["*"],
                allowed_ports=list(range(1, 65536)),
                allow_exec=True,
                allowed_commands=["*"],
                require_hitl_for_write=False,
                require_hitl_for_network=False,
                require_hitl_for_exec=False,
                audit_all=True,
            ),
        }
    
    def _load_allowlist(self) -> None:
        """Load allowlist from file."""
        allowlist_path = Path(self.config.allowlist_path).expanduser()
        if allowlist_path.exists():
            try:
                with open(allowlist_path) as f:
                    self._allowlist = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load allowlist: {e}")
    
    def _save_allowlist(self) -> None:
        """Save allowlist to file."""
        allowlist_path = Path(self.config.allowlist_path).expanduser()
        allowlist_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(allowlist_path, 'w') as f:
                json.dump(self._allowlist, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save allowlist: {e}")
    
    def _load_audit_log(self) -> None:
        """Load recent audit log entries."""
        if not self._audit_path.exists():
            return
        try:
            with open(self._audit_path) as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        self._audit_log.append(AuditEntry(**data))
            # Keep only last 10000 entries
            if len(self._audit_log) > 10000:
                self._audit_log = self._audit_log[-10000:]
        except Exception as e:
            logger.warning(f"Failed to load audit log: {e}")
    
    def _write_audit(self, entry: AuditEntry) -> None:
        """Write audit entry to log file."""
        try:
            data = asdict(entry)
            # Convert enum to string for JSON serialization
            data['level'] = entry.level.value if isinstance(entry.level, TrustLevel) else entry.level
            with open(self._audit_path, 'a') as f:
                f.write(json.dumps(data) + "\n")
        except Exception as e:
            logger.error(f"Failed to write audit log: {e}")
    
    def get_level(self) -> TrustLevel:
        """Get current trust level."""
        with self._lock:
            return self._level
    
    def get_policy(self, level: Optional[TrustLevel] = None) -> TrustPolicy:
        """Get policy for a trust level."""
        with self._lock:
            level = level or self._level
            return self._policies.get(level, self._default_policies()[level])
    
    def request_elevation(self, reason: str, target_level: Optional[TrustLevel] = None) -> bool:
        """
        Request trust level elevation.
        
        Args:
            reason: Reason for elevation request
            target_level: Target level (default: next level up)
            
        Returns:
            True if elevation granted
        """
        with self._lock:
            current = self._level
            levels = list(TrustLevel)
            current_idx = levels.index(current)
            
            if target_level is None:
                if current_idx >= len(levels) - 1:
                    logger.warning("Already at maximum trust level")
                    return False
                target_level = levels[current_idx + 1]
            
            target_idx = levels.index(target_level)
            if target_idx <= current_idx:
                logger.warning(f"Target level {target_level.value} not higher than current {current.value}")
                return False
            
            # Check if HITL approval needed
            if self.config.hitl_callback:
                approved = self.config.hitl_callback(
                    f"Trust elevation: {current.value} -> {target_level.value}",
                    {"reason": reason, "current": current.value, "target": target_level.value}
                )
                if not approved:
                    self._audit(AuditEntry(
                        level=current,
                        action="elevation_request",
                        resource=target_level.value,
                        allowed=False,
                        reason=f"HITL denied: {reason}",
                        session_id=self._session_id,
                        user=os.getenv("USER", "unknown"),
                    ))
                    return False
            
            # Apply elevation
            old_level = self._level
            self._level = target_level
            
            self._audit(AuditEntry(
                level=old_level,
                action="elevation",
                resource=target_level.value,
                allowed=True,
                reason=reason,
                session_id=self._session_id,
                user=os.getenv("USER", "unknown"),
            ))
            
            logger.info(f"Trust elevated: {old_level.value} -> {target_level.value} ({reason})")
            return True
    
    def downgrade(self, reason: str, target_level: Optional[TrustLevel] = None) -> None:
        """
        Downgrade trust level.
        
        Args:
            reason: Reason for downgrade
            target_level: Target level (default: READ_ONLY)
        """
        with self._lock:
            current = self._level
            target = target_level or TrustLevel.READ_ONLY
            levels = list(TrustLevel)
            
            if levels.index(target) >= levels.index(current):
                logger.warning(f"Target level {target.value} not lower than current {current.value}")
                return
            
            old_level = self._level
            self._level = target
            
            self._audit(AuditEntry(
                level=old_level,
                action="downgrade",
                resource=target.value,
                allowed=True,
                reason=reason,
                session_id=self._session_id,
                user=os.getenv("USER", "unknown"),
            ))
            
            logger.warning(f"Trust downgraded: {old_level.value} -> {target.value} ({reason})")
    
    def check_permission(
        self,
        action: str,  # read, write, execute, network
        resource: str,
        **context
    ) -> bool:
        """
        Check if an action is permitted at current trust level.
        
        Args:
            action: Action type (read, write, execute, network)
            resource: Resource path or URL
            **context: Additional context
            
        Returns:
            True if permitted
        """
        with self._lock:
            policy = self.get_policy()
            allowed = True
            reason = ""
            
            # Check filesystem permissions
            if action in ("read", "write"):
                allowed, reason = self._check_fs_permission(action, resource, policy)
            
            # Check network permissions
            elif action == "network":
                allowed, reason = self._check_network_permission(resource, policy)
            
            # Check execution permissions
            elif action == "execute":
                allowed, reason = self._check_exec_permission(resource, policy)
            
            # Check HITL requirements
            if allowed and self._requires_hitl(action, policy):
                if self.config.hitl_callback:
                    hitl_allowed = self.config.hitl_callback(
                        f"HITL required: {action} {resource}",
                        {"action": action, "resource": resource, "policy": policy.level.value, **context}
                    )
                    if not hitl_allowed:
                        allowed = False
                        reason = "HITL denied"
                else:
                    allowed = False
                    reason = "HITL required but no callback configured"
            
            # Record audit
            self._audit(AuditEntry(
                level=self._level,
                action=action,
                resource=resource,
                allowed=allowed,
                reason=reason,
                metadata=context,
                session_id=self._session_id,
                user=os.getenv("USER", "unknown"),
            ))
            
            # Track statistics
            self._operation_count += 1
            if allowed:
                self._successful_operations += 1
                self._check_auto_promote()
            else:
                self._violations += 1
                self._check_auto_demote()
            
            return allowed
    
    def _check_fs_permission(self, action: str, resource: str, policy: TrustPolicy) -> tuple[bool, str]:
        """Check filesystem permission."""
        resource_path = Path(resource).resolve()
        
        # Check denied paths first
        for denied in policy.denied_paths:
            denied_path = Path(denied).expanduser()
            if self._path_matches(resource_path, denied_path):
                return False, f"Path denied by policy: {denied}"
        
        if action == "read":
            for allowed in policy.read_paths:
                allowed_path = Path(allowed).expanduser()
                if self._path_matches(resource_path, allowed_path):
                    return True, ""
            return False, f"Read not allowed for {resource}"
        
        elif action == "write":
            for allowed in policy.write_paths:
                allowed_path = Path(allowed).expanduser()
                if self._path_matches(resource_path, allowed_path):
                    return True, ""
            return False, f"Write not allowed for {resource}"
        
        return False, f"Unknown action: {action}"
    
    def _check_network_permission(self, resource: str, policy: TrustPolicy) -> tuple[bool, str]:
        """Check network permission."""
        if not policy.allow_network:
            return False, "Network access not allowed at this trust level"
        
        # Parse URL
        from urllib.parse import urlparse
        try:
            parsed = urlparse(resource)
            domain = parsed.hostname or ""
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except Exception:
            return False, f"Invalid URL: {resource}"
        
        # Check domain allowlist
        if "*" not in policy.allowed_domains:
            domain_allowed = False
            for allowed in policy.allowed_domains:
                if allowed == domain or (allowed.startswith("*.") and domain.endswith(allowed[1:])):
                    domain_allowed = True
                    break
            if not domain_allowed:
                return False, f"Domain not allowed: {domain}"
        
        # Check port allowlist
        if policy.allowed_ports and port not in policy.allowed_ports:
            return False, f"Port not allowed: {port}"
        
        return True, ""
    
    def _check_exec_permission(self, resource: str, policy: TrustPolicy) -> tuple[bool, str]:
        """Check execution permission."""
        if not policy.allow_exec:
            return False, "Execution not allowed at this trust level"
        
        # Extract command name
        cmd = resource.split()[0] if resource else ""
        cmd_name = Path(cmd).name
        
        if "*" not in policy.allowed_commands:
            if cmd_name not in policy.allowed_commands:
                return False, f"Command not allowed: {cmd_name}"
        
        return True, ""
    
    def _requires_hitl(self, action: str, policy: TrustPolicy) -> bool:
        """Check if action requires HITL."""
        if action == "write" and policy.require_hitl_for_write:
            return True
        if action == "network" and policy.require_hitl_for_network:
            return True
        if action == "execute" and policy.require_hitl_for_exec:
            return True
        return False
    
    def _path_matches(self, path: Path, pattern: Path) -> bool:
        """Check if path matches pattern (supports * wildcards)."""
        pattern_str = str(pattern)
        if "*" not in pattern_str:
            try:
                path.relative_to(pattern)
                return True
            except ValueError:
                return False
        
        # Simple glob matching
        import fnmatch
        return fnmatch.fnmatch(str(path), pattern_str)
    
    def _check_auto_promote(self) -> None:
        """Check if auto-promotion criteria met."""
        if not self.config.auto_promote:
            return
        
        if self._successful_operations >= self.config.promotion_threshold:
            levels = list(TrustLevel)
            current_idx = levels.index(self._level)
            if current_idx < len(levels) - 1:
                next_level = levels[current_idx + 1]
                self._level = next_level
                self._successful_operations = 0
                
                self._audit(AuditEntry(
                    level=self._level,
                    action="auto_promotion",
                    resource=next_level.value,
                    allowed=True,
                    reason=f"Auto-promoted after {self.config.promotion_threshold} successful operations",
                    session_id=self._session_id,
                    user="system",
                ))
                logger.info(f"Auto-promoted to {next_level.value}")
    
    def _check_auto_demote(self) -> None:
        """Check if auto-demotion criteria met."""
        if not self.config.demotion_on_violation:
            return
        
        if self._violations >= 3:  # 3 violations trigger demotion
            levels = list(TrustLevel)
            current_idx = levels.index(self._level)
            if current_idx > 0:
                lower_level = levels[current_idx - 1]
                self._level = lower_level
                self._violations = 0
                
                self._audit(AuditEntry(
                    level=self._level,
                    action="auto_demotion",
                    resource=lower_level.value,
                    allowed=True,
                    reason="Auto-demoted after 3 violations",
                    session_id=self._session_id,
                    user="system",
                ))
                logger.warning(f"Auto-demoted to {lower_level.value}")
    
    def _audit(self, entry: AuditEntry) -> None:
        """Record audit entry."""
        self._audit_log.append(entry)
        self._write_audit(entry)
    
    def audit_trail(self, 
                   limit: Optional[int] = None,
                   level: Optional[TrustLevel] = None,
                   action: Optional[str] = None,
                   since: Optional[float] = None) -> List[AuditEntry]:
        """
        Get audit trail entries.
        
        Args:
            limit: Maximum entries to return
            level: Filter by trust level
            action: Filter by action
            since: Filter by timestamp (entries after this time)
            
        Returns:
            List of audit entries (newest first)
        """
        with self._lock:
            entries = self._audit_log.copy()
        
        # Apply filters
        if level:
            entries = [e for e in entries if e.level == level]
        if action:
            entries = [e for e in entries if e.action == action]
        if since:
            entries = [e for e in entries if e.timestamp >= since]
        
        # Sort newest first
        entries.sort(key=lambda e: e.timestamp, reverse=True)
        
        if limit:
            entries = entries[:limit]
        
        return entries
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get trust system statistics."""
        with self._lock:
            return {
                "current_level": self._level.value,
                "session_id": self._session_id,
                "total_operations": self._operation_count,
                "successful_operations": self._successful_operations,
                "violations": self._violations,
                "success_rate": (
                    self._successful_operations / self._operation_count 
                    if self._operation_count > 0 else 0
                ),
                "audit_entries": len(self._audit_log),
                "policies": {k.value: asdict(v) for k, v in self._policies.items()},
            }
    
    def set_policy(self, level: TrustLevel, policy: TrustPolicy) -> None:
        """Set custom policy for a trust level."""
        with self._lock:
            self._policies[level] = policy
            logger.info(f"Updated policy for {level.value}")
    
    def add_allowlist_entry(self, path: str, permissions: List[str]) -> None:
        """Add path to allowlist."""
        self._allowlist[path] = permissions
        self._save_allowlist()
    
    def remove_allowlist_entry(self, path: str) -> None:
        """Remove path from allowlist."""
        self._allowlist.pop(path, None)
        self._save_allowlist()
    
    def run_in_sandbox(self, command: List[str], **kwargs) -> subprocess.CompletedProcess:
        """
        Run command in bubblewrap sandbox (SANDBOX level only).
        
        Args:
            command: Command to run
            **kwargs: Additional subprocess args
            
        Returns:
            CompletedProcess result
        """
        if self._level != TrustLevel.SANDBOX:
            raise PermissionError(f"Sandbox execution only available at SANDBOX level, current: {self._level.value}")
        
        policy = self.get_policy()
        
        # Build bwrap command
        bwrap_cmd = [self.config.bubblewrap_path]
        
        # Read-only binds
        for path in policy.read_paths:
            expanded = Path(path).expanduser()
            if expanded.exists():
                bwrap_cmd.extend(["--ro-bind", str(expanded), str(expanded)])
        
        # Read-write binds
        for path in policy.write_paths:
            expanded = Path(path).expanduser()
            expanded.mkdir(parents=True, exist_ok=True)
            bwrap_cmd.extend(["--bind", str(expanded), str(expanded)])
        
        # Deny binds (overlay empty)
        for path in policy.denied_paths:
            expanded = Path(path).expanduser()
            if expanded.exists():
                bwrap_cmd.extend(["--bind", "/dev/null", str(expanded)])
        
        # Network
        if policy.allow_network:
            bwrap_cmd.append("--share-net")
        else:
            bwrap_cmd.append("--unshare-net")
        
        # Other namespaces
        bwrap_cmd.extend([
            "--unshare-user",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--proc", "/proc",
            "--dev", "/dev",
        ])
        
        # Resource limits
        bwrap_cmd.extend([
            "--rlimit-as", str(policy.max_memory_mb * 1024 * 1024),
        ])
        
        # Command
        bwrap_cmd.extend(["--", *command])
        
        logger.info(f"Running in sandbox: {' '.join(command)}")
        return subprocess.run(bwrap_cmd, **kwargs)
    
    def integrate_risk_tiering(self, risk_tiering) -> None:
        """Integrate with P24 risk_tiering system."""
        self._risk_tiering = risk_tiering
        logger.info("Integrated with risk_tiering (P24)")
    
    def integrate_hitl(self, hitl_checkpoints) -> None:
        """Integrate with P2-T17 HITL checkpoints."""
        self._hitl_checkpoints = hitl_checkpoints
        if not self.config.hitl_callback and hitl_checkpoints:
            self.config.hitl_callback = lambda msg, ctx: hitl_checkpoints.check_and_approve(
                operation=ctx.get("action", "unknown"),
                description=msg,
                risk_tier="confirm" if ctx.get("action") == "write" else "deny",
                parameters=ctx,
            )[1].action.value == "approve"
        logger.info("Integrated with HITL checkpoints (P2-T17)")
    
    def integrate_egress_filter(self, egress_filter) -> None:
        """Integrate with P21 egress_filter."""
        self._egress_filter = egress_filter
        logger.info("Integrated with egress_filter (P21)")
    
    def get_bubblewrap_args(self) -> List[str]:
        """Get bubblewrap arguments for current policy."""
        policy = self.get_policy()
        args = [self.config.bubblewrap_path]
        
        for path in policy.read_paths:
            expanded = Path(path).expanduser()
            if expanded.exists():
                args.extend(["--ro-bind", str(expanded), str(expanded)])
        
        for path in policy.write_paths:
            expanded = Path(path).expanduser()
            expanded.mkdir(parents=True, exist_ok=True)
            args.extend(["--bind", str(expanded), str(expanded)])
        
        if policy.allow_network:
            args.append("--share-net")
        else:
            args.append("--unshare-net")
        
        args.extend([
            "--unshare-user",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--proc", "/proc",
            "--dev", "/dev",
        ])
        
        return args


def create_progressive_trust(
    default_level: TrustLevel = TrustLevel.READ_ONLY,
    auto_promote: bool = False,
    audit_log: str = "~/.ai-swarm/trust_audit.jsonl",
    hitl_callback: Optional[Callable] = None,
) -> ProgressiveTrust:
    """Create and configure a ProgressiveTrust instance."""
    config = ProgressiveTrustConfig(
        default_level=default_level,
        auto_promote=auto_promote,
        audit_log_path=audit_log,
        hitl_callback=hitl_callback,
    )
    return ProgressiveTrust(config)


if __name__ == "__main__":
    # Demo
    def mock_hitl(message: str, context: Dict) -> bool:
        print(f"\n🔔 HITL Request: {message}")
        print(f"Context: {json.dumps(context, indent=2)}")
        response = input("Approve? (y/n): ").strip().lower()
        return response == 'y'
    
    trust = create_progressive_trust(
        default_level=TrustLevel.READ_ONLY,
        hitl_callback=mock_hitl,
    )
    
    print(f"Initial level: {trust.get_level().value}")
    
    # Try read (should work)
    print(f"\nRead /etc/passwd: {trust.check_permission('read', '/etc/passwd')}")
    
    # Try write (should fail at RO)
    print(f"Write /tmp/test: {trust.check_permission('write', '/tmp/test')}")
    
    # Request elevation
    print("\nRequesting elevation to SANDBOX...")
    if trust.request_elevation("Need to write to workspace"):
        print(f"New level: {trust.get_level().value}")
    
    # Try write again (should work in sandbox)
    print(f"Write /tmp/test: {trust.check_permission('write', '/tmp/test')}")
    
    # Show statistics
    print(f"\nStatistics: {json.dumps(trust.get_statistics(), indent=2)}")
    
    # Show audit trail
    print(f"\nAudit trail:")
    for entry in trust.audit_trail(limit=10):
        print(f"  {datetime.fromtimestamp(entry.timestamp)} [{entry.level.value}] {entry.action} {entry.resource} = {entry.allowed} ({entry.reason})")