"""
Human-in-the-Loop (HITL) Checkpoints: Approval gates with risk tiers,
audit trails, and integration with plan_act_separator risk levels.
"""

import os
import json
import uuid
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Callable, Union
from pathlib import Path
from enum import Enum
from datetime import datetime
from abc import ABC, abstractmethod
import queue


class RiskTier(Enum):
    """Risk tier for operations."""
    AUTO = "auto"        # Low risk - auto-approve
    CONFIRM = "confirm"  # Medium risk - require confirmation
    DENY = "deny"        # High risk - deny by default, require explicit approval


class CheckpointStatus(Enum):
    """Status of a checkpoint."""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"
    ERROR = "error"


class ApprovalAction(Enum):
    """User approval action."""
    APPROVE = "approve"
    DENY = "deny"
    SKIP = "skip"
    MODIFY = "modify"


@dataclass
class CheckpointContext:
    """Context information for a checkpoint."""
    operation: str
    description: str
    risk_tier: RiskTier
    parameters: Dict[str, Any] = field(default_factory=dict)
    affected_files: List[str] = field(default_factory=list)
    estimated_impact: str = ""
    rollback_possible: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckpointDecision:
    """Decision made at a checkpoint."""
    action: ApprovalAction
    reason: str = ""
    modified_parameters: Optional[Dict[str, Any]] = None
    user_id: str = "unknown"
    timestamp: float = field(default_factory=time.time)


@dataclass
class CheckpointRecord:
    """Complete record of a checkpoint."""
    checkpoint_id: str
    session_id: str
    context: CheckpointContext
    status: CheckpointStatus
    decision: Optional[CheckpointDecision] = None
    created_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    timeout_seconds: float = 300.0  # 5 minutes default
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["context"] = asdict(self.context)
        data["context"]["risk_tier"] = self.context.risk_tier.value
        if self.decision:
            data["decision"] = asdict(self.decision)
            data["decision"]["action"] = self.decision.action.value
        data["status"] = self.status.value
        return data


class AuditLogger:
    """Logs checkpoint decisions to audit trail."""
    
    def __init__(self, log_file: str = "hitl_audit.jsonl"):
        self.log_file = Path(log_file)
        self._lock = threading.Lock()
    
    def log(self, record: CheckpointRecord):
        """Log a checkpoint record."""
        with self._lock:
            with open(self.log_file, "a") as f:
                f.write(json.dumps(record.to_dict()) + "\n")
    
    def log_decision(self, record: CheckpointRecord, decision: CheckpointDecision):
        """Log a decision."""
        record.decision = decision
        record.resolved_at = time.time()
        record.status = CheckpointStatus.APPROVED if decision.action == ApprovalAction.APPROVE else CheckpointStatus.DENIED
        self.log(record)
    
    def get_history(self, session_id: Optional[str] = None, 
                    limit: int = 100) -> List[CheckpointRecord]:
        """Get audit history."""
        records = []
        if not self.log_file.exists():
            return records
        
        with open(self.log_file, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                if session_id and data.get("session_id") != session_id:
                    continue
                
                record = CheckpointRecord(
                    checkpoint_id=data["checkpoint_id"],
                    session_id=data["session_id"],
                    context=CheckpointContext(**data["context"]),
                    status=CheckpointStatus(data["status"]),
                    created_at=data["created_at"],
                    resolved_at=data.get("resolved_at"),
                    timeout_seconds=data.get("timeout_seconds", 300.0)
                )
                if data.get("decision"):
                    record.decision = CheckpointDecision(**data["decision"])
                
                records.append(record)
                
                if len(records) >= limit:
                    break
        
        return list(reversed(records))


class ApprovalProvider(ABC):
    """Abstract base for approval providers (CLI, GUI, Web, etc.)."""
    
    @abstractmethod
    def request_approval(self, context: CheckpointContext, 
                         timeout: float) -> CheckpointDecision:
        """Request approval from user."""
        pass


class CLIApprovalProvider(ApprovalProvider):
    """CLI-based approval provider."""
    
    def __init__(self, auto_approve_low: bool = True, 
                 default_timeout: float = 300.0):
        self.auto_approve_low = auto_approve_low
        self.default_timeout = default_timeout
    
    def request_approval(self, context: CheckpointContext, 
                         timeout: float) -> CheckpointDecision:
        """Request approval via CLI."""
        
        # Auto-approve low risk if configured
        if context.risk_tier == RiskTier.AUTO and self.auto_approve_low:
            return CheckpointDecision(
                action=ApprovalAction.APPROVE,
                reason="Auto-approved (low risk)",
                user_id="auto"
            )
        
        # Print checkpoint info
        print("\n" + "="*60)
        print(f"⚠️  HITL CHECKPOINT REQUIRED")
        print("="*60)
        print(f"Operation: {context.operation}")
        print(f"Description: {context.description}")
        print(f"Risk Tier: {context.risk_tier.value.upper()}")
        if context.affected_files:
            print(f"Affected Files: {', '.join(context.affected_files)}")
        if context.estimated_impact:
            print(f"Estimated Impact: {context.estimated_impact}")
        print(f"Rollback Possible: {'Yes' if context.rollback_possible else 'No'}")
        print(f"Timeout: {timeout:.0f}s")
        print("-"*60)
        
        # Show parameters
        if context.parameters:
            print("Parameters:")
            for key, value in context.parameters.items():
                print(f"  {key}: {value}")
        
        # Get user input
        valid_actions = {
            "a": ApprovalAction.APPROVE,
            "approve": ApprovalAction.APPROVE,
            "y": ApprovalAction.APPROVE,
            "yes": ApprovalAction.APPROVE,
            "d": ApprovalAction.DENY,
            "deny": ApprovalAction.DENY,
            "n": ApprovalAction.DENY,
            "no": ApprovalAction.DENY,
            "s": ApprovalAction.SKIP,
            "skip": ApprovalAction.SKIP,
            "m": ApprovalAction.MODIFY,
            "modify": ApprovalAction.MODIFY,
        }
        
        if context.risk_tier == RiskTier.DENY:
            prompt = "Action [a]pprove/[d]eny/[s]kip/[m]odify (default: deny): "
            default_action = ApprovalAction.DENY
        else:
            prompt = "Action [a]pprove/[d]eny/[s]kip/[m]odify (default: approve): "
            default_action = ApprovalAction.APPROVE
        
        # Simple timeout handling (not perfect for CLI)
        import sys
        import select
        
        print(prompt, end="", flush=True)
        
        # Wait for input with timeout
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        
        if not ready:
            print("\nTimeout - using default action")
            action = default_action
            reason = f"Timeout after {timeout}s - defaulted to {default_action.value}"
        else:
            user_input = sys.stdin.readline().strip().lower()
            action = valid_actions.get(user_input, default_action)
            reason = input("Reason (optional): ").strip() or f"User {action.value}d"
        
        print(f"Decision: {action.value.upper()}")
        print("="*60 + "\n")
        
        return CheckpointDecision(
            action=action,
            reason=reason,
            user_id="cli_user"
        )


class MockApprovalProvider(ApprovalProvider):
    """Mock provider for testing (always approves)."""
    
    def __init__(self, default_action: ApprovalAction = ApprovalAction.APPROVE):
        self.default_action = default_action
    
    def request_approval(self, context: CheckpointContext, 
                         timeout: float) -> CheckpointDecision:
        return CheckpointDecision(
            action=self.default_action,
            reason="Mock approval",
            user_id="mock"
        )


class HITLCheckpoints:
    """
    Human-in-the-Loop checkpoint manager.
    Manages approval gates with risk tiers, timeouts, and audit trails.
    """
    
    def __init__(self, 
                 session_id: Optional[str] = None,
                 approval_provider: Optional[ApprovalProvider] = None,
                 audit_logger: Optional[AuditLogger] = None,
                 default_timeout: float = 300.0,
                 auto_approve_low: bool = True):
        self.session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"
        self.approval_provider = approval_provider or CLIApprovalProvider(auto_approve_low)
        self.audit_logger = audit_logger or AuditLogger()
        self.default_timeout = default_timeout
        self.auto_approve_low = auto_approve_low
        self._pending_checkpoints: Dict[str, CheckpointRecord] = {}
        self._lock = threading.Lock()
    
    def create_checkpoint(self, 
                          operation: str,
                          description: str,
                          risk_tier: Union[RiskTier, str],
                          parameters: Optional[Dict[str, Any]] = None,
                          affected_files: Optional[List[str]] = None,
                          estimated_impact: str = "",
                          rollback_possible: bool = True,
                          timeout: Optional[float] = None,
                          metadata: Optional[Dict[str, Any]] = None) -> CheckpointRecord:
        """Create a new checkpoint."""
        
        if isinstance(risk_tier, str):
            risk_tier = RiskTier(risk_tier)
        
        context = CheckpointContext(
            operation=operation,
            description=description,
            risk_tier=risk_tier,
            parameters=parameters or {},
            affected_files=affected_files or [],
            estimated_impact=estimated_impact,
            rollback_possible=rollback_possible,
            metadata=metadata or {}
        )
        
        checkpoint = CheckpointRecord(
            checkpoint_id=f"cp_{uuid.uuid4().hex[:12]}",
            session_id=self.session_id,
            context=context,
            status=CheckpointStatus.PENDING,
            timeout_seconds=timeout or self.default_timeout
        )
        
        with self._lock:
            self._pending_checkpoints[checkpoint.checkpoint_id] = checkpoint
        
        return checkpoint
    
    def request_approval(self, checkpoint: CheckpointRecord) -> CheckpointDecision:
        """Request approval for a checkpoint."""
        checkpoint.status = CheckpointStatus.PENDING
        
        # Request approval
        try:
            decision = self.approval_provider.request_approval(
                checkpoint.context, 
                checkpoint.timeout_seconds
            )
        except Exception as e:
            decision = CheckpointDecision(
                action=ApprovalAction.DENY,
                reason=f"Approval provider error: {str(e)}",
                user_id="system"
            )
        
        # Update checkpoint
        checkpoint.decision = decision
        checkpoint.resolved_at = time.time()
        
        if decision.action == ApprovalAction.APPROVE:
            checkpoint.status = CheckpointStatus.APPROVED
        elif decision.action == ApprovalAction.DENY:
            checkpoint.status = CheckpointStatus.DENIED
        elif decision.action == ApprovalAction.SKIP:
            checkpoint.status = CheckpointStatus.SKIPPED
        else:
            checkpoint.status = CheckpointStatus.APPROVED  # MODIFY treated as approve
        
        # Log to audit
        self.audit_logger.log_decision(checkpoint, decision)
        
        with self._lock:
            self._pending_checkpoints.pop(checkpoint.checkpoint_id, None)
        
        return decision
    
    def check_and_approve(self, 
                          operation: str,
                          description: str,
                          risk_tier: Union[RiskTier, str],
                          **kwargs) -> tuple[CheckpointRecord, CheckpointDecision]:
        """Create checkpoint and request approval in one call."""
        checkpoint = self.create_checkpoint(operation, description, risk_tier, **kwargs)
        decision = self.request_approval(checkpoint)
        return checkpoint, decision
    
    def auto_approve_if_low_risk(self, checkpoint: CheckpointRecord) -> bool:
        """Auto-approve if low risk and configured to do so."""
        if (self.auto_approve_low and 
            checkpoint.context.risk_tier == RiskTier.AUTO):
            decision = CheckpointDecision(
                action=ApprovalAction.APPROVE,
                reason="Auto-approved (low risk tier)",
                user_id="auto"
            )
            checkpoint.decision = decision
            checkpoint.resolved_at = time.time()
            checkpoint.status = CheckpointStatus.APPROVED
            self.audit_logger.log_decision(checkpoint, decision)
            return True
        return False
    
    def get_pending(self) -> List[CheckpointRecord]:
        """Get all pending checkpoints."""
        with self._lock:
            return list(self._pending_checkpoints.values())
    
    def get_history(self, limit: int = 100) -> List[CheckpointRecord]:
        """Get checkpoint history from audit log."""
        return self.audit_logger.get_history(self.session_id, limit)
    
    def wait_for_approval(self, checkpoint_id: str, 
                          poll_interval: float = 1.0) -> CheckpointDecision:
        """Wait for a checkpoint to be approved (for async providers)."""
        # This would be used with async approval providers
        # For now, just return the decision if already resolved
        with self._lock:
            checkpoint = self._pending_checkpoints.get(checkpoint_id)
        
        if checkpoint and checkpoint.decision:
            return checkpoint.decision
        
        # In a real implementation, this would wait for external approval
        raise NotImplementedError("Async approval waiting not implemented")


class PlanActRiskMapper:
    """Maps plan_act_separator risk levels to HITL risk tiers."""
    
    RISK_MAPPING = {
        "low": RiskTier.AUTO,
        "medium": RiskTier.CONFIRM,
        "high": RiskTier.DENY,
        "critical": RiskTier.DENY,
    }
    
    @classmethod
    def map_risk(cls, plan_act_risk: str) -> RiskTier:
        """Map plan_act risk level to HITL risk tier."""
        return cls.RISK_MAPPING.get(plan_act_risk.lower(), RiskTier.CONFIRM)
    
    @classmethod
    def get_operations_by_tier(cls) -> Dict[RiskTier, List[str]]:
        """Get example operations for each risk tier."""
        return {
            RiskTier.AUTO: [
                "read_file", "list_directory", "search_code", 
                "get_symbol_info", "run_tests", "lint_check"
            ],
            RiskTier.CONFIRM: [
                "edit_file", "create_file", "delete_file",
                "run_command", "install_package", "modify_config"
            ],
            RiskTier.DENY: [
                "delete_directory", "git_push", "git_force_push",
                "deploy_production", "run_migration", "modify_auth",
                "change_permissions", "execute_sql", "ssh_command"
            ]
        }


def create_checkpoint_for_operation(operation: str, 
                                    parameters: Dict[str, Any],
                                    hitl: HITLCheckpoints) -> tuple[CheckpointRecord, CheckpointDecision]:
    """Create appropriate checkpoint for an operation based on risk."""
    
    # Define operation risk mapping
    operation_risks = {
        # Low risk - auto
        "read_file": RiskTier.AUTO,
        "list_directory": RiskTier.AUTO,
        "search_code": RiskTier.AUTO,
        "get_symbol_info": RiskTier.AUTO,
        "run_tests": RiskTier.AUTO,
        "lint_check": RiskTier.AUTO,
        "generate_diff": RiskTier.AUTO,
        
        # Medium risk - confirm
        "edit_file": RiskTier.CONFIRM,
        "create_file": RiskTier.CONFIRM,
        "delete_file": RiskTier.CONFIRM,
        "run_command": RiskTier.CONFIRM,
        "install_package": RiskTier.CONFIRM,
        "modify_config": RiskTier.CONFIRM,
        "apply_diff": RiskTier.CONFIRM,
        "search_replace": RiskTier.CONFIRM,
        
        # High risk - deny
        "delete_directory": RiskTier.DENY,
        "git_push": RiskTier.DENY,
        "git_force_push": RiskTier.DENY,
        "deploy_production": RiskTier.DENY,
        "run_migration": RiskTier.DENY,
        "modify_auth": RiskTier.DENY,
        "change_permissions": RiskTier.DENY,
        "execute_sql": RiskTier.DENY,
        "ssh_command": RiskTier.DENY,
        "format_disk": RiskTier.DENY,
    }
    
    risk_tier = operation_risks.get(operation, RiskTier.CONFIRM)
    
    # Determine affected files
    affected_files = []
    for key in ["file_path", "path", "file", "directory", "target"]:
        if key in parameters and parameters[key]:
            affected_files.append(str(parameters[key]))
    
    # Estimate impact
    impact = ""
    if risk_tier == RiskTier.DENY:
        impact = "High - irreversible or system-wide changes"
    elif risk_tier == RiskTier.CONFIRM:
        impact = "Medium - modifies files or runs commands"
    else:
        impact = "Low - read-only or safe operations"
    
    return hitl.check_and_approve(
        operation=operation,
        description=f"Execute {operation} with parameters: {parameters}",
        risk_tier=risk_tier,
        parameters=parameters,
        affected_files=affected_files,
        estimated_impact=impact,
        rollback_possible=risk_tier != RiskTier.DENY
    )


if __name__ == "__main__":
    # Demo
    print("HITL Checkpoints Demo")
    print("="*60)
    
    # Create with mock provider for demo
    hitl = HITLCheckpoints(
        approval_provider=MockApprovalProvider(ApprovalAction.APPROVE),
        audit_logger=AuditLogger("demo_audit.jsonl")
    )
    
    # Test low risk (auto-approve)
    print("\n1. Low risk operation (read_file):")
    cp, decision = hitl.check_and_approve(
        operation="read_file",
        description="Read configuration file",
        risk_tier=RiskTier.AUTO,
        parameters={"file_path": "config.yaml"}
    )
    print(f"   Status: {cp.status.value}, Decision: {decision.action.value}")
    
    # Test medium risk
    print("\n2. Medium risk operation (edit_file):")
    cp, decision = hitl.check_and_approve(
        operation="edit_file",
        description="Modify source code",
        risk_tier=RiskTier.CONFIRM,
        parameters={"file_path": "main.py", "old_str": "foo", "new_str": "bar"}
    )
    print(f"   Status: {cp.status.value}, Decision: {decision.action.value}")
    
    # Test high risk
    print("\n3. High risk operation (deploy_production):")
    cp, decision = hitl.check_and_approve(
        operation="deploy_production",
        description="Deploy to production environment",
        risk_tier=RiskTier.DENY,
        parameters={"environment": "prod", "version": "1.0.0"}
    )
    print(f"   Status: {cp.status.value}, Decision: {decision.action.value}")
    
    # Show history
    print("\n4. Audit History:")
    for record in hitl.get_history():
        print(f"   {record.checkpoint_id}: {record.context.operation} - {record.status.value}")
    
    print("\nDemo complete. Audit log saved to demo_audit.jsonl")