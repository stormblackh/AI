"""
P24-T4: Risk Tiering System

Implements risk tiering for tool execution:
- read-only (auto) - no approval needed
- write (confirm) - requires confirmation
- delete/network (HITL + audit) - human-in-the-loop with audit trail
- escalation path for higher tiers
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
import logging

logger = logging.getLogger(__name__)


class RiskTier(Enum):
    """Risk tiers for tool actions"""
    AUTO = "auto"           # Read-only, no approval needed
    CONFIRM = "confirm"     # Write operations, requires confirmation
    HITL = "hitl"           # Delete/network, human-in-the-loop + audit
    BLOCKED = "blocked"     # Explicitly blocked actions


@dataclass
class EscalationStep:
    """Single step in escalation path"""
    tier: RiskTier
    description: str
    required_approvers: int = 1
    timeout_seconds: int = 300
    audit_required: bool = False


@dataclass
class RiskAssessment:
    """Result of risk assessment"""
    tier: RiskTier
    action: str
    resource: str
    requires_approval: bool
    escalation_path: List[EscalationStep]
    metadata: Dict = field(default_factory=dict)


class RiskTiering:
    """
    Risk tiering system for tool execution.
    
    Tiers:
    - AUTO: read-only operations (ls, cat, grep, etc.)
    - CONFIRM: write operations (write, edit, mkdir, etc.)
    - HITL: destructive/network operations (delete, rm, network calls, etc.)
    - BLOCKED: explicitly forbidden operations
    """
    
    # Default tier mappings for common actions
    DEFAULT_TIERS: Dict[str, RiskTier] = {
        # Read-only - AUTO
        "read": RiskTier.AUTO,
        "list": RiskTier.AUTO,
        "glob": RiskTier.AUTO,
        "grep": RiskTier.AUTO,
        "search": RiskTier.AUTO,
        "find": RiskTier.AUTO,
        "stat": RiskTier.AUTO,
        "cat": RiskTier.AUTO,
        "head": RiskTier.AUTO,
        "tail": RiskTier.AUTO,
        "diff": RiskTier.AUTO,
        "status": RiskTier.AUTO,
        "log": RiskTier.AUTO,
        "show": RiskTier.AUTO,
        "describe": RiskTier.AUTO,
        "inspect": RiskTier.AUTO,
        "query": RiskTier.AUTO,
        "select": RiskTier.AUTO,
        "fetch": RiskTier.AUTO,
        "download": RiskTier.AUTO,
        "get": RiskTier.AUTO,
        "list_dir": RiskTier.AUTO,
        "list_files": RiskTier.AUTO,
        
        # Write - CONFIRM
        "write": RiskTier.CONFIRM,
        "edit": RiskTier.CONFIRM,
        "create": RiskTier.CONFIRM,
        "mkdir": RiskTier.CONFIRM,
        "touch": RiskTier.CONFIRM,
        "append": RiskTier.CONFIRM,
        "update": RiskTier.CONFIRM,
        "modify": RiskTier.CONFIRM,
        "patch": RiskTier.CONFIRM,
        "replace": RiskTier.CONFIRM,
        "move": RiskTier.CONFIRM,
        "rename": RiskTier.CONFIRM,
        "copy": RiskTier.CONFIRM,
        "cp": RiskTier.CONFIRM,
        "mv": RiskTier.CONFIRM,
        "install": RiskTier.CONFIRM,
        "build": RiskTier.CONFIRM,
        "compile": RiskTier.CONFIRM,
        "deploy": RiskTier.CONFIRM,
        "push": RiskTier.CONFIRM,
        "commit": RiskTier.CONFIRM,
        "add": RiskTier.CONFIRM,
        "stage": RiskTier.CONFIRM,
        
        # Delete/Network - HITL
        "delete": RiskTier.HITL,
        "remove": RiskTier.HITL,
        "rm": RiskTier.HITL,
        "rmdir": RiskTier.HITL,
        "unlink": RiskTier.HITL,
        "drop": RiskTier.HITL,
        "truncate": RiskTier.HITL,
        "purge": RiskTier.HITL,
        "wipe": RiskTier.HITL,
        "format": RiskTier.HITL,
        "network": RiskTier.HITL,
        "http": RiskTier.HITL,
        "post": RiskTier.HITL,
        "put": RiskTier.HITL,
        "patch": RiskTier.HITL,
        "request": RiskTier.HITL,
        "call": RiskTier.HITL,
        "invoke": RiskTier.HITL,
        "execute": RiskTier.HITL,
        "run": RiskTier.HITL,
        "shell": RiskTier.HITL,
        "ssh": RiskTier.HITL,
        "rsync": RiskTier.HITL,
        "scp": RiskTier.HITL,
        "curl": RiskTier.HITL,
        "wget": RiskTier.HITL,
        
        # Explicitly blocked
        "sudo": RiskTier.BLOCKED,
        "su": RiskTier.BLOCKED,
        "chmod": RiskTier.BLOCKED,
        "chown": RiskTier.BLOCKED,
        "mount": RiskTier.BLOCKED,
        "umount": RiskTier.BLOCKED,
        "fdisk": RiskTier.BLOCKED,
        "mkfs": RiskTier.BLOCKED,
        "dd": RiskTier.BLOCKED,
        "shutdown": RiskTier.BLOCKED,
        "reboot": RiskTier.BLOCKED,
        "halt": RiskTier.BLOCKED,
        "poweroff": RiskTier.BLOCKED,
    }
    
    # Resource-based tier adjustments
    RESOURCE_TIER_ADJUSTMENTS: Dict[str, Dict[str, RiskTier]] = {
        # System paths get higher tier
        "/etc": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/sys": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/proc": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/boot": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/root": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/home": {"delete": RiskTier.HITL},
        "/var": {"delete": RiskTier.HITL},
        "/usr": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/bin": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/sbin": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/lib": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
        "/lib64": {"write": RiskTier.HITL, "delete": RiskTier.HITL},
    }
    
    def __init__(
        self,
        custom_tiers: Optional[Dict[str, RiskTier]] = None,
        custom_escalation: Optional[Dict[RiskTier, List[EscalationStep]]] = None,
        strict_mode: bool = True
    ):
        """
        Initialize RiskTiering.
        
        Args:
            custom_tiers: Custom action->tier mappings
            custom_escalation: Custom escalation paths per tier
            strict_mode: If True, unknown actions default to HITL; if False, default to CONFIRM
        """
        self.tiers = {**self.DEFAULT_TIERS, **(custom_tiers or {})}
        self.strict_mode = strict_mode
        self.escalation_paths = custom_escalation or self._default_escalation_paths()
        self._audit_log: List[RiskAssessment] = []
    
    def _default_escalation_paths(self) -> Dict[RiskTier, List[EscalationStep]]:
        """Default escalation paths for each tier"""
        return {
            RiskTier.AUTO: [
                EscalationStep(
                    tier=RiskTier.AUTO,
                    description="Auto-approved read-only operation",
                    required_approvers=0,
                    timeout_seconds=0,
                    audit_required=False
                )
            ],
            RiskTier.CONFIRM: [
                EscalationStep(
                    tier=RiskTier.CONFIRM,
                    description="Requires user confirmation",
                    required_approvers=1,
                    timeout_seconds=300,
                    audit_required=True
                ),
                EscalationStep(
                    tier=RiskTier.HITL,
                    description="Escalate to human-in-the-loop if unconfirmed",
                    required_approvers=1,
                    timeout_seconds=600,
                    audit_required=True
                )
            ],
            RiskTier.HITL: [
                EscalationStep(
                    tier=RiskTier.HITL,
                    description="Human-in-the-loop required with audit trail",
                    required_approvers=1,
                    timeout_seconds=600,
                    audit_required=True
                ),
                EscalationStep(
                    tier=RiskTier.BLOCKED,
                    description="Block if no approval within timeout",
                    required_approvers=0,
                    timeout_seconds=0,
                    audit_required=True
                )
            ],
            RiskTier.BLOCKED: [
                EscalationStep(
                    tier=RiskTier.BLOCKED,
                    description="Action blocked - requires admin override",
                    required_approvers=0,
                    timeout_seconds=0,
                    audit_required=True
                )
            ]
        }
    
    def tier(self, action: str, resource: str = "") -> RiskTier:
        """
        Determine risk tier for an action on a resource.
        
        Args:
            action: The action being performed (e.g., "read", "write", "delete")
            resource: The resource being acted upon (e.g., file path, URL)
            
        Returns:
            RiskTier for the action
        """
        action_lower = action.lower()
        
        # Check explicit tier mapping
        base_tier = self.tiers.get(action_lower)
        
        if base_tier is None:
            # Unknown action - strict mode defaults to HITL, lenient to CONFIRM
            base_tier = RiskTier.HITL if self.strict_mode else RiskTier.CONFIRM
            logger.warning(f"Unknown action '{action}', defaulting to {base_tier.value}")
        
        # Check resource-based adjustments
        if resource:
            for path_prefix, adjustments in self.RESOURCE_TIER_ADJUSTMENTS.items():
                if resource.startswith(path_prefix):
                    adjusted_tier = adjustments.get(action_lower)
                    if adjusted_tier and adjusted_tier.value > base_tier.value:
                        base_tier = adjusted_tier
                        logger.info(f"Elevated tier for {action} on {resource} to {base_tier.value}")
                    break
        
        return base_tier
    
    def requires_approval(self, action: str, resource: str = "") -> bool:
        """
        Check if an action requires approval.
        
        Args:
            action: The action being performed
            resource: The resource being acted upon
            
        Returns:
            True if approval is required
        """
        tier = self.tier(action, resource)
        return tier in (RiskTier.CONFIRM, RiskTier.HITL, RiskTier.BLOCKED)
    
    def get_escalation_path(self, tier: RiskTier) -> List[EscalationStep]:
        """
        Get escalation path for a risk tier.
        
        Args:
            tier: The risk tier
            
        Returns:
            List of escalation steps
        """
        return self.escalation_paths.get(tier, [])
    
    def assess(self, action: str, resource: str = "", metadata: Optional[Dict] = None) -> RiskAssessment:
        """
        Perform full risk assessment for an action.
        
        Args:
            action: The action being performed
            resource: The resource being acted upon
            metadata: Additional metadata for the assessment
            
        Returns:
            RiskAssessment with tier, approval requirement, and escalation path
        """
        tier = self.tier(action, resource)
        requires_approval = self.requires_approval(action, resource)
        escalation_path = self.get_escalation_path(tier)
        
        assessment = RiskAssessment(
            tier=tier,
            action=action,
            resource=resource,
            requires_approval=requires_approval,
            escalation_path=escalation_path,
            metadata=metadata or {}
        )
        
        self._audit_log.append(assessment)
        logger.info(f"Risk assessment: {action} on {resource} -> {tier.value} (approval: {requires_approval})")
        
        return assessment
    
    def get_audit_log(self, limit: Optional[int] = None) -> List[RiskAssessment]:
        """Get audit log of assessments"""
        if limit:
            return self._audit_log[-limit:]
        return self._audit_log.copy()
    
    def clear_audit_log(self) -> None:
        """Clear the audit log"""
        self._audit_log.clear()
    
    def add_custom_tier(self, action: str, tier: RiskTier) -> None:
        """Add or override a custom tier for an action"""
        self.tiers[action.lower()] = tier
        logger.info(f"Added custom tier: {action} -> {tier.value}")
    
    def add_resource_adjustment(self, path_prefix: str, adjustments: Dict[str, RiskTier]) -> None:
        """Add resource-based tier adjustment"""
        self.RESOURCE_TIER_ADJUSTMENTS[path_prefix] = adjustments
        logger.info(f"Added resource adjustment for {path_prefix}")
    
    def is_blocked(self, action: str, resource: str = "") -> bool:
        """Check if action is explicitly blocked"""
        return self.tier(action, resource) == RiskTier.BLOCKED
    
    def get_tier_description(self, tier: RiskTier) -> str:
        """Get human-readable description of a tier"""
        descriptions = {
            RiskTier.AUTO: "Auto-approved (read-only)",
            RiskTier.CONFIRM: "Requires confirmation (write)",
            RiskTier.HITL: "Human-in-the-loop required (delete/network)",
            RiskTier.BLOCKED: "Blocked (explicitly forbidden)"
        }
        return descriptions.get(tier, "Unknown")


# Convenience function for quick checks
def quick_tier(action: str, resource: str = "") -> RiskTier:
    """Quick tier check with default settings"""
    tiering = RiskTiering()
    return tiering.tier(action, resource)


def quick_requires_approval(action: str, resource: str = "") -> bool:
    """Quick approval check with default settings"""
    tiering = RiskTiering()
    return tiering.requires_approval(action, resource)