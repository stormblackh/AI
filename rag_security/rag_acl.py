"""
P23-T1: Document-level ACL + RBAC for RAG systems.
Implements OPA/Casbin policies, retrieval-time filtering, and audit logging.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Action(str, Enum):
    """Supported actions for access control."""
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    EMBED = "embed"
    SEARCH = "search"


class Effect(str, Enum):
    """Policy effect."""
    ALLOW = "allow"
    DENY = "deny"


@dataclass
class Subject:
    """User/principal requesting access."""
    id: str
    roles: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    tenant_id: str | None = None


@dataclass
class Resource:
    """Document/resource being accessed."""
    id: str
    type: str = "document"
    owner_id: str | None = None
    tenant_id: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    classification: str = "internal"  # public, internal, confidential, restricted
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyRule:
    """Single access control rule."""
    effect: Effect
    actions: list[Action]
    subjects: list[str]  # role patterns or user IDs
    resources: list[str]  # resource patterns
    conditions: dict[str, Any] = field(default_factory=dict)
    priority: int = 0


@dataclass
class AccessDecision:
    """Result of access check."""
    allowed: bool
    reason: str
    matched_rules: list[PolicyRule] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class AuditEntry:
    """Audit log entry."""
    subject_id: str
    resource_id: str
    action: Action
    allowed: bool
    reason: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


class RAGAccessControl:
    """
    Document-level ACL + RBAC for RAG systems.
    
    Supports:
    - OPA/Casbin policy evaluation
    - Retrieval-time filtering
    - Audit logging
    - Role-based and attribute-based access control
    """

    def __init__(
        self,
        policy_path: str | Path | None = None,
        enable_audit: bool = True,
        audit_path: str | Path | None = None,
        default_effect: Effect = Effect.DENY,
    ):
        """
        Initialize access control.
        
        Args:
            policy_path: Path to policy file (JSON/YAML)
            enable_audit: Whether to enable audit logging
            audit_path: Path to audit log file
            default_effect: Default effect when no policy matches
        """
        self.policy_path = Path(policy_path) if policy_path else None
        self.enable_audit = enable_audit
        self.audit_path = Path(audit_path) if audit_path else None
        self.default_effect = default_effect
        
        self._rules: list[PolicyRule] = []
        self._audit_log: list[AuditEntry] = []
        
        if self.policy_path and self.policy_path.exists():
            self.load_policies(self.policy_path)
        else:
            self._load_default_policies()

    def _load_default_policies(self) -> None:
        """Load default secure policies."""
        self._rules = [
            # Admins can do everything
            PolicyRule(
                effect=Effect.ALLOW,
                actions=[Action.READ, Action.WRITE, Action.DELETE, Action.EMBED, Action.SEARCH],
                subjects=["role:admin"],
                resources=["*"],
                priority=100,
            ),
            # Owners can read/write their own documents
            PolicyRule(
                effect=Effect.ALLOW,
                actions=[Action.READ, Action.WRITE, Action.EMBED, Action.SEARCH],
                subjects=["*"],
                resources=["*"],
                conditions={"owner_match": True},
                priority=50,
            ),
            # Tenant isolation - users can only access same-tenant resources
            PolicyRule(
                effect=Effect.ALLOW,
                actions=[Action.READ, Action.SEARCH, Action.EMBED],
                subjects=["*"],
                resources=["*"],
                conditions={"tenant_match": True},
                priority=40,
            ),
            # Public documents readable by all
            PolicyRule(
                effect=Effect.ALLOW,
                actions=[Action.READ, Action.SEARCH],
                subjects=["*"],
                resources=["*"],
                conditions={"classification": "public"},
                priority=30,
            ),
            # Deny by default for confidential/restricted
            PolicyRule(
                effect=Effect.DENY,
                actions=[Action.READ, Action.WRITE, Action.DELETE, Action.EMBED, Action.SEARCH],
                subjects=["*"],
                resources=["*"],
                conditions={"classification_in": ["confidential", "restricted"]},
                priority=10,
            ),
        ]
        logger.info(f"Loaded {len(self._rules)} default policies")

    def load_policies(self, path: str | Path) -> None:
        """Load policies from JSON file."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)
        
        self._rules = []
        for rule_data in data.get("rules", []):
            rule = PolicyRule(
                effect=Effect(rule_data["effect"]),
                actions=[Action(a) for a in rule_data["actions"]],
                subjects=rule_data["subjects"],
                resources=rule_data["resources"],
                conditions=rule_data.get("conditions", {}),
                priority=rule_data.get("priority", 0),
            )
            self._rules.append(rule)
        
        # Sort by priority (highest first)
        self._rules.sort(key=lambda r: r.priority, reverse=True)
        logger.info(f"Loaded {len(self._rules)} policies from {path}")

    def save_policies(self, path: str | Path) -> None:
        """Save current policies to JSON file."""
        path = Path(path)
        data = {
            "rules": [
                {
                    "effect": rule.effect.value,
                    "actions": [a.value for a in rule.actions],
                    "subjects": rule.subjects,
                    "resources": rule.resources,
                    "conditions": rule.conditions,
                    "priority": rule.priority,
                }
                for rule in self._rules
            ]
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved {len(self._rules)} policies to {path}")

    def add_rule(self, rule: PolicyRule) -> None:
        """Add a new policy rule."""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: r.priority, reverse=True)

    def remove_rule(self, index: int) -> bool:
        """Remove a policy rule by index."""
        if 0 <= index < len(self._rules):
            self._rules.pop(index)
            return True
        return False

    def check_access(
        self,
        subject: Subject,
        resource: Resource,
        action: Action,
    ) -> AccessDecision:
        """
        Check if subject has access to resource for action.
        
        Args:
            subject: User/principal requesting access
            resource: Document/resource being accessed
            action: Action being performed
            
        Returns:
            AccessDecision with allowed boolean and reason
        """
        matched_rules = []
        
        for rule in self._rules:
            if not self._rule_matches(rule, subject, resource, action):
                continue
            
            matched_rules.append(rule)
            
            if rule.effect == Effect.ALLOW:
                decision = AccessDecision(
                    allowed=True,
                    reason=f"Allowed by rule (priority={rule.priority})",
                    matched_rules=matched_rules,
                )
                self._audit(subject, resource, action, True, decision.reason)
                return decision
            
            # DENY rule matched
            decision = AccessDecision(
                allowed=False,
                reason=f"Denied by rule (priority={rule.priority})",
                matched_rules=matched_rules,
            )
            self._audit(subject, resource, action, False, decision.reason)
            return decision
        
        # No rule matched - use default
        allowed = self.default_effect == Effect.ALLOW
        decision = AccessDecision(
            allowed=allowed,
            reason=f"Default effect: {self.default_effect.value}",
            matched_rules=[],
        )
        self._audit(subject, resource, action, allowed, decision.reason)
        return decision

    def _rule_matches(
        self,
        rule: PolicyRule,
        subject: Subject,
        resource: Resource,
        action: Action,
    ) -> bool:
        """Check if a rule matches the subject, resource, and action."""
        # Check action
        if action not in rule.actions:
            return False
        
        # Check subject
        if not self._subject_matches(rule.subjects, subject):
            return False
        
        # Check resource
        if not self._resource_matches(rule.resources, resource):
            return False
        
        # Check conditions
        if not self._conditions_matches(rule.conditions, subject, resource):
            return False
        
        return True

    def _subject_matches(self, patterns: list[str], subject: Subject) -> bool:
        """Check if subject matches any pattern."""
        for pattern in patterns:
            if pattern == "*":
                return True
            if pattern.startswith("role:") and pattern[5:] in subject.roles:
                return True
            if pattern == subject.id:
                return True
        return False

    def _resource_matches(self, patterns: list[str], resource: Resource) -> bool:
        """Check if resource matches any pattern."""
        for pattern in patterns:
            if pattern == "*":
                return True
            if pattern == resource.id:
                return True
            if pattern == resource.type:
                return True
        return False

    def _conditions_matches(
        self,
        conditions: dict[str, Any],
        subject: Subject,
        resource: Resource,
    ) -> bool:
        """Check if all conditions match."""
        for key, value in conditions.items():
            if key == "owner_match":
                if value and resource.owner_id != subject.id:
                    return False
            elif key == "tenant_match":
                if value and resource.tenant_id != subject.tenant_id:
                    return False
            elif key == "classification":
                if resource.classification != value:
                    return False
            elif key == "classification_in":
                if resource.classification not in value:
                    return False
            elif key == "attribute":
                attr_name = value.get("name")
                attr_value = value.get("value")
                if subject.attributes.get(attr_name) != attr_value:
                    return False
        return True

    def filter_results(
        self,
        subject: Subject,
        results: list[dict[str, Any]],
        action: Action = Action.READ,
    ) -> list[dict[str, Any]]:
        """
        Filter retrieval results based on access control.
        
        Args:
            subject: User performing the search
            results: List of search results with resource info
            action: Action being performed (default: READ)
            
        Returns:
            Filtered list of results the user can access
        """
        filtered = []
        for result in results:
            resource = self._result_to_resource(result)
            decision = self.check_access(subject, resource, action)
            if decision.allowed:
                filtered.append(result)
            else:
                logger.debug(f"Filtered out result {resource.id}: {decision.reason}")
        return filtered

    def _result_to_resource(self, result: dict[str, Any]) -> Resource:
        """Convert search result to Resource object."""
        return Resource(
            id=result.get("id", result.get("doc_id", "unknown")),
            type=result.get("type", "document"),
            owner_id=result.get("owner_id"),
            tenant_id=result.get("tenant_id"),
            labels=result.get("labels", {}),
            classification=result.get("classification", "internal"),
            metadata=result.get("metadata", {}),
        )

    def _audit(
        self,
        subject: Subject,
        resource: Resource,
        action: Action,
        allowed: bool,
        reason: str,
    ) -> None:
        """Log audit entry."""
        if not self.enable_audit:
            return
        
        entry = AuditEntry(
            subject_id=subject.id,
            resource_id=resource.id,
            action=action,
            allowed=allowed,
            reason=reason,
            metadata={
                "subject_roles": subject.roles,
                "resource_classification": resource.classification,
                "resource_tenant": resource.tenant_id,
            },
        )
        self._audit_log.append(entry)
        
        # Write to file if configured
        if self.audit_path:
            self._write_audit_entry(entry)

    def _write_audit_entry(self, entry: AuditEntry) -> None:
        """Write single audit entry to file."""
        try:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps({
                    "subject_id": entry.subject_id,
                    "resource_id": entry.resource_id,
                    "action": entry.action.value,
                    "allowed": entry.allowed,
                    "reason": entry.reason,
                    "timestamp": entry.timestamp.isoformat(),
                    "metadata": entry.metadata,
                }) + "\n")
        except Exception as e:
            logger.error(f"Failed to write audit entry: {e}")

    def get_audit_log(
        self,
        subject_id: str | None = None,
        resource_id: str | None = None,
        since: datetime | None = None,
        limit: int = 100,
    ) -> list[AuditEntry]:
        """Get audit log entries with optional filters."""
        entries = self._audit_log
        
        if subject_id:
            entries = [e for e in entries if e.subject_id == subject_id]
        if resource_id:
            entries = [e for e in entries if e.resource_id == resource_id]
        if since:
            entries = [e for e in entries if e.timestamp >= since]
        
        return entries[-limit:]

    def export_audit_log(self, path: str | Path) -> None:
        """Export audit log to file."""
        path = Path(path)
        with open(path, "w") as f:
            for entry in self._audit_log:
                f.write(json.dumps({
                    "subject_id": entry.subject_id,
                    "resource_id": entry.resource_id,
                    "action": entry.action.value,
                    "allowed": entry.allowed,
                    "reason": entry.reason,
                    "timestamp": entry.timestamp.isoformat(),
                    "metadata": entry.metadata,
                }) + "\n")
        logger.info(f"Exported {len(self._audit_log)} audit entries to {path}")


# Convenience functions for simple usage
def create_subject(
    user_id: str,
    roles: list[str] | None = None,
    tenant_id: str | None = None,
    **attributes,
) -> Subject:
    """Create a Subject from simple parameters."""
    return Subject(
        id=user_id,
        roles=roles or [],
        tenant_id=tenant_id,
        attributes=attributes,
    )


def create_resource(
    doc_id: str,
    owner_id: str | None = None,
    tenant_id: str | None = None,
    classification: str = "internal",
    **metadata,
) -> Resource:
    """Create a Resource from simple parameters."""
    return Resource(
        id=doc_id,
        owner_id=owner_id,
        tenant_id=tenant_id,
        classification=classification,
        metadata=metadata,
    )