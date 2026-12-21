"""
P18-T10: Confidence Escalation - Risk-tiered HITL

Uncertainty quantification -> auto/confirm/deny, audit trail
Integration: HITL (P2-T17)

API:
- evaluate(action, context) -> decision
- escalate(action, reason)
"""

from __future__ import annotations

import abc
import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from collections import defaultdict


class RiskTier(Enum):
    """Risk tiers for actions."""
    AUTO = "auto"        # Low risk - auto-approve
    CONFIRM = "confirm"  # Medium risk - require confirmation
    DENY = "deny"        # High risk - deny by default, require explicit approval


class DecisionType(Enum):
    """Decision types."""
    APPROVE = "approve"
    DENY = "deny"
    ESCALATE = "escalate"
    MODIFY = "modify"


@dataclass
class ActionContext:
    """Context for action evaluation."""
    action_id: str
    action_type: str
    description: str
    parameters: Dict[str, Any]
    estimated_impact: str = ""
    affected_resources: List[str] = field(default_factory=list)
    rollback_possible: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UncertaintyEstimate:
    """Uncertainty quantification for an action."""
    confidence: float  # 0-1, model confidence
    epistemic_uncertainty: float  # Model uncertainty
    aleatoric_uncertainty: float  # Data/noise uncertainty
    risk_factors: Dict[str, float] = field(default_factory=dict)
    overall_risk_score: float = 0.0  # 0-1, higher = riskier


@dataclass
class EscalationDecision:
    """Decision from confidence escalation."""
    decision: DecisionType
    risk_tier: RiskTier
    confidence: float
    reason: str
    conditions: List[str] = field(default_factory=list)  # Conditions for approval
    modified_parameters: Optional[Dict[str, Any]] = None
    requires_human: bool = False
    escalation_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EscalationRecord:
    """Audit trail record."""
    record_id: str
    action_context: ActionContext
    uncertainty: UncertaintyEstimate
    decision: EscalationDecision
    timestamp: float = field(default_factory=time.time)
    human_review: Optional[Dict[str, Any]] = None
    executed: bool = False
    execution_result: Optional[Dict[str, Any]] = None


class UncertaintyQuantifier(abc.ABC):
    """Abstract uncertainty quantifier."""

    @abc.abstractmethod
    async def quantify(self, context: ActionContext) -> UncertaintyEstimate:
        """Quantify uncertainty for an action."""
        pass


class HeuristicUncertaintyQuantifier(UncertaintyQuantifier):
    """Heuristic-based uncertainty quantification."""

    # Risk factors by action type
    ACTION_RISK = {
        "read_file": 0.1,
        "list_directory": 0.1,
        "search_code": 0.1,
        "edit_file": 0.4,
        "create_file": 0.3,
        "delete_file": 0.6,
        "run_command": 0.7,
        "install_package": 0.5,
        "git_push": 0.6,
        "git_force_push": 0.9,
        "deploy_production": 0.95,
        "run_migration": 0.8,
        "modify_auth": 0.9,
        "execute_sql": 0.8,
        "ssh_command": 0.85,
    }

    PARAMETER_RISK = {
        "production": 0.3,
        "prod": 0.3,
        "force": 0.2,
        "delete": 0.3,
        "drop": 0.4,
        "truncate": 0.4,
        "admin": 0.3,
        "root": 0.4,
    }

    async def quantify(self, context: ActionContext) -> UncertaintyEstimate:
        # Base risk from action type
        base_risk = self.ACTION_RISK.get(context.action_type, 0.5)

        # Parameter-based risk
        param_risk = 0.0
        param_str = json.dumps(context.parameters).lower()
        for param, risk in self.PARAMETER_RISK.items():
            if param in param_str:
                param_risk += risk

        # Impact risk
        impact_risk = 0.0
        if "high" in context.estimated_impact.lower():
            impact_risk = 0.3
        elif "medium" in context.estimated_impact.lower():
            impact_risk = 0.15

        # Rollback risk
        rollback_risk = 0.2 if not context.rollback_possible else 0.0

        # Resource count risk
        resource_risk = min(0.2, len(context.affected_resources) * 0.05)

        # Combine
        overall_risk = min(1.0, base_risk + param_risk + impact_risk + rollback_risk + resource_risk)

        # Confidence inversely related to risk
        confidence = 1.0 - overall_risk * 0.8

        # Uncertainty components
        epistemic = overall_risk * 0.6  # Model uncertainty
        aleatoric = overall_risk * 0.4  # Data uncertainty

        return UncertaintyEstimate(
            confidence=confidence,
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            risk_factors={
                "base_action": base_risk,
                "parameters": param_risk,
                "impact": impact_risk,
                "rollback": rollback_risk,
                "resources": resource_risk,
            },
            overall_risk_score=overall_risk,
        )


class LLMUncertaintyQuantifier(UncertaintyQuantifier):
    """LLM-based uncertainty quantification."""

    def __init__(self, llm_callable: Callable[[str], str]):
        self.llm_callable = llm_callable

    async def quantify(self, context: ActionContext) -> UncertaintyEstimate:
        prompt = f"""Quantify uncertainty for this action:

Action: {context.action_type}
Description: {context.description}
Parameters: {context.parameters}
Impact: {context.estimated_impact}
Rollback Possible: {context.rollback_possible}
Resources: {context.affected_resources}

Provide uncertainty estimate as JSON:
{{
  "confidence": 0.8,
  "epistemic_uncertainty": 0.2,
  "aleatoric_uncertainty": 0.1,
  "risk_factors": {{"factor_name": 0.5}},
  "overall_risk_score": 0.3
}}"""

        response = await asyncio.to_thread(self.llm_callable, prompt)
        import json
        try:
            data = json.loads(response)
            return UncertaintyEstimate(
                confidence=data.get("confidence", 0.5),
                epistemic_uncertainty=data.get("epistemic_uncertainty", 0.5),
                aleatoric_uncertainty=data.get("aleatoric_uncertainty", 0.5),
                risk_factors=data.get("risk_factors", {}),
                overall_risk_score=data.get("overall_risk_score", 0.5),
            )
        except Exception:
            return UncertaintyEstimate(
                confidence=0.5,
                epistemic_uncertainty=0.5,
                aleatoric_uncertainty=0.5,
                overall_risk_score=0.5,
            )


class ConfidenceEscalation:
    """
    Confidence-based escalation with risk-tiered HITL.
    
    Features:
    - Uncertainty quantification
    - Risk tier classification (AUTO/CONFIRM/DENY)
    - Automatic approval for low risk
    - Human confirmation for medium risk
    - Explicit approval required for high risk
    - Audit trail
    - Integration with HITL checkpoints (P2-T17)
    
    API:
    - evaluate(action, context) -> EscalationDecision
    - escalate(action, reason) -> EscalationRecord
    """

    def __init__(
        self,
        uncertainty_quantifier: Optional[UncertaintyQuantifier] = None,
        auto_approve_threshold: float = 0.8,  # Confidence above this -> AUTO
        confirm_threshold: float = 0.5,       # Confidence above this -> CONFIRM
        deny_threshold: float = 0.3,          # Confidence below this -> DENY
        hitl_checkpoints: Optional[Any] = None,  # HITLCheckpoints from hitl_checkpoints.py
        on_escalation: Optional[Callable[[EscalationRecord], Any]] = None,
        on_auto_approve: Optional[Callable[[EscalationRecord], Any]] = None,
    ):
        self.uncertainty_quantifier = uncertainty_quantifier or HeuristicUncertaintyQuantifier()
        self.auto_approve_threshold = auto_approve_threshold
        self.confirm_threshold = confirm_threshold
        self.deny_threshold = deny_threshold
        self.hitl_checkpoints = hitl_checkpoints
        self.on_escalation = on_escalation
        self.on_auto_approve = on_auto_approve

        self.records: List[EscalationRecord] = []
        self._lock = asyncio.Lock()

    async def evaluate(
        self,
        action: str,
        context: Dict[str, Any],
    ) -> EscalationDecision:
        """
        Evaluate an action and return escalation decision.
        
        Args:
            action: Action identifier
            context: Action context
            
        Returns:
            EscalationDecision with risk tier and recommendation
        """
        action_context = ActionContext(
            action_id=f"act_{uuid.uuid4().hex[:8]}",
            action_type=action,
            description=context.get("description", action),
            parameters=context.get("parameters", {}),
            estimated_impact=context.get("estimated_impact", ""),
            affected_resources=context.get("affected_resources", []),
            rollback_possible=context.get("rollback_possible", True),
            metadata=context.get("metadata", {}),
        )

        # Quantify uncertainty
        uncertainty = await self.uncertainty_quantifier.quantify(action_context)

        # Determine risk tier
        risk_tier = self._determine_risk_tier(uncertainty.confidence)

        # Make decision based on risk tier
        decision = self._make_decision(action_context, uncertainty, risk_tier)

        # Create audit record
        record = EscalationRecord(
            record_id=f"esc_{uuid.uuid4().hex[:12]}",
            action_context=action_context,
            uncertainty=uncertainty,
            decision=decision,
        )

        async with self._lock:
            self.records.append(record)

        # Handle auto-approve
        if decision.decision == DecisionType.APPROVE and not decision.requires_human:
            if self.on_auto_approve:
                if asyncio.iscoroutinefunction(self.on_auto_approve):
                    await self.on_auto_approve(record)
                else:
                    self.on_auto_approve(record)

        # Handle escalation
        if decision.requires_human:
            if self.on_escalation:
                if asyncio.iscoroutinefunction(self.on_escalation):
                    await self.on_escalation(record)
                else:
                    self.on_escalation(record)

        return decision

    def _determine_risk_tier(self, confidence: float) -> RiskTier:
        """Determine risk tier from confidence."""
        if confidence >= self.auto_approve_threshold:
            return RiskTier.AUTO
        elif confidence >= self.confirm_threshold:
            return RiskTier.CONFIRM
        else:
            return RiskTier.DENY

    def _make_decision(
        self,
        context: ActionContext,
        uncertainty: UncertaintyEstimate,
        risk_tier: RiskTier,
    ) -> EscalationDecision:
        """Make escalation decision based on risk tier."""

        if risk_tier == RiskTier.AUTO:
            return EscalationDecision(
                decision=DecisionType.APPROVE,
                risk_tier=risk_tier,
                confidence=uncertainty.confidence,
                reason=f"Low risk (confidence: {uncertainty.confidence:.2f}) - auto-approved",
                requires_human=False,
            )

        elif risk_tier == RiskTier.CONFIRM:
            return EscalationDecision(
                decision=DecisionType.APPROVE,  # Default to approve but require confirmation
                risk_tier=risk_tier,
                confidence=uncertainty.confidence,
                reason=f"Medium risk (confidence: {uncertainty.confidence:.2f}) - requires confirmation",
                conditions=["Human confirmation required"],
                requires_human=True,
                escalation_reason="Medium risk tier requires human confirmation",
            )

        else:  # DENY
            return EscalationDecision(
                decision=DecisionType.DENY,
                risk_tier=risk_tier,
                confidence=uncertainty.confidence,
                reason=f"High risk (confidence: {uncertainty.confidence:.2f}) - denied by default",
                conditions=["Explicit human approval required", "Risk assessment required"],
                requires_human=True,
                escalation_reason="High risk tier requires explicit human approval",
            )

    async def escalate(
        self,
        action: str,
        reason: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> EscalationRecord:
        """
        Manually escalate an action for human review.
        
        Args:
            action: Action identifier
            reason: Reason for escalation
            context: Additional context
            
        Returns:
            EscalationRecord
        """
        action_context = ActionContext(
            action_id=f"act_{uuid.uuid4().hex[:8]}",
            action_type=action,
            description=context.get("description", action) if context else action,
            parameters=context.get("parameters", {}) if context else {},
            estimated_impact=context.get("estimated_impact", "") if context else "",
            affected_resources=context.get("affected_resources", []) if context else [],
            rollback_possible=context.get("rollback_possible", True) if context else True,
            metadata=context.get("metadata", {}) if context else {},
        )

        uncertainty = await self.uncertainty_quantifier.quantify(action_context)

        decision = EscalationDecision(
            decision=DecisionType.ESCALATE,
            risk_tier=RiskTier.CONFIRM,
            confidence=uncertainty.confidence,
            reason=f"Manual escalation: {reason}",
            conditions=["Human review required"],
            requires_human=True,
            escalation_reason=reason,
        )

        record = EscalationRecord(
            record_id=f"esc_{uuid.uuid4().hex[:12]}",
            action_context=action_context,
            uncertainty=uncertainty,
            decision=decision,
        )

        async with self._lock:
            self.records.append(record)

        if self.on_escalation:
            if asyncio.iscoroutinefunction(self.on_escalation):
                await self.on_escalation(record)
            else:
                self.on_escalation(record)

        return record

    async def record_human_decision(
        self,
        record_id: str,
        decision: DecisionType,
        reviewer: str,
        notes: str = "",
        modified_params: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Record human decision on escalated action."""
        async with self._lock:
            for record in self.records:
                if record.record_id == record_id:
                    record.human_review = {
                        "decision": decision.value,
                        "reviewer": reviewer,
                        "notes": notes,
                        "timestamp": time.time(),
                        "modified_params": modified_params,
                    }
                    record.decision.decision = decision
                    if modified_params:
                        record.decision.modified_parameters = modified_params
                    return True
        return False

    async def record_execution(
        self,
        record_id: str,
        result: Dict[str, Any],
    ) -> bool:
        """Record execution result."""
        async with self._lock:
            for record in self.records:
                if record.record_id == record_id:
                    record.executed = True
                    record.execution_result = result
                    return True
        return False

    # -------------------------------------------------------------------------
    # Audit & Inspection
    # -------------------------------------------------------------------------

    def get_record(self, record_id: str) -> Optional[EscalationRecord]:
        """Get escalation record by ID."""
        for record in self.records:
            if record.record_id == record_id:
                return record
        return None

    def get_records(
        self,
        risk_tier: Optional[RiskTier] = None,
        decision: Optional[DecisionType] = None,
        requires_human: Optional[bool] = None,
        limit: int = 100,
    ) -> List[EscalationRecord]:
        """Get filtered escalation records."""
        filtered = self.records

        if risk_tier:
            filtered = [r for r in filtered if r.decision.risk_tier == risk_tier]
        if decision:
            filtered = [r for r in filtered if r.decision.decision == decision]
        if requires_human is not None:
            filtered = [r for r in filtered if r.decision.requires_human == requires_human]

        return filtered[-limit:]

    def get_audit_trail(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get audit trail as serializable dicts."""
        trail = []
        for record in self.records[-limit:]:
            trail.append({
                "record_id": record.record_id,
                "action": record.action_context.action_type,
                "description": record.action_context.description,
                "risk_tier": record.decision.risk_tier.value,
                "decision": record.decision.decision.value,
                "confidence": record.uncertainty.confidence,
                "risk_score": record.uncertainty.overall_risk_score,
                "requires_human": record.decision.requires_human,
                "timestamp": record.timestamp,
                "human_review": record.human_review,
                "executed": record.executed,
            })
        return trail

    def get_metrics(self) -> Dict[str, Any]:
        """Get escalation metrics."""
        if not self.records:
            return {"total": 0}

        by_tier = defaultdict(int)
        by_decision = defaultdict(int)
        human_required = 0
        auto_approved = 0

        for record in self.records:
            by_tier[record.decision.risk_tier.value] += 1
            by_decision[record.decision.decision.value] += 1
            if record.decision.requires_human:
                human_required += 1
            if record.decision.decision == DecisionType.APPROVE and not record.decision.requires_human:
                auto_approved += 1

        return {
            "total_evaluations": len(self.records),
            "by_risk_tier": dict(by_tier),
            "by_decision": dict(by_decision),
            "human_required": human_required,
            "auto_approved": auto_approved,
            "auto_approve_rate": auto_approved / len(self.records),
            "avg_confidence": sum(r.uncertainty.confidence for r in self.records) / len(self.records),
            "avg_risk_score": sum(r.uncertainty.overall_risk_score for r in self.records) / len(self.records),
        }


# -------------------------------------------------------------------------
# Integration with HITL (P2-T17)
# -------------------------------------------------------------------------

class HITLIntegration:
    """Integration with hitl_checkpoints.py"""

    def __init__(
        self,
        escalation: ConfidenceEscalation,
        hitl_checkpoints: Any,  # HITLCheckpoints
    ):
        self.escalation = escalation
        self.hitl = hitl_checkpoints

    async def evaluate_with_hitl(
        self,
        action: str,
        context: Dict[str, Any],
    ) -> EscalationDecision:
        """Evaluate with HITL checkpoint integration."""
        decision = await self.escalation.evaluate(action, context)

        if decision.requires_human and self.hitl:
            # Map risk tier to HITL risk tier
            from hitl_checkpoints import RiskTier as HITLRiskTier

            hitl_risk_map = {
                RiskTier.AUTO: HITLRiskTier.AUTO,
                RiskTier.CONFIRM: HITLRiskTier.CONFIRM,
                RiskTier.DENY: HITLRiskTier.DENY,
            }

            hitl_risk = hitl_risk_map.get(decision.risk_tier, HITLRiskTier.CONFIRM)

            # Create HITL checkpoint
            checkpoint, hitl_decision = self.hitl.check_and_approve(
                operation=action,
                description=context.get("description", action),
                risk_tier=hitl_risk,
                parameters=context.get("parameters", {}),
                affected_files=context.get("affected_resources", []),
                estimated_impact=context.get("estimated_impact", ""),
                rollback_possible=context.get("rollback_possible", True),
            )

            # Update decision based on HITL
            if hitl_decision.action.value == "deny":
                decision.decision = DecisionType.DENY
                decision.reason = f"HITL denied: {hitl_decision.reason}"
            elif hitl_decision.action.value == "modify":
                decision.decision = DecisionType.MODIFY
                decision.modified_parameters = hitl_decision.modified_parameters
                decision.reason = f"HITL modified: {hitl_decision.reason}"

            # Record human decision
            await self.escalation.record_human_decision(
                record_id=checkpoint.checkpoint_id,
                decision=DecisionType(hitl_decision.action.value),
                reviewer=hitl_decision.user_id,
                notes=hitl_decision.reason,
                modified_params=hitl_decision.modified_parameters,
            )

        return decision


# -------------------------------------------------------------------------
# Convenience Functions
# -------------------------------------------------------------------------

def create_confidence_escalation(
    llm_callable: Optional[Callable[[str], str]] = None,
    hitl_checkpoints: Optional[Any] = None,
    **kwargs,
) -> ConfidenceEscalation:
    """Create confidence escalation with optional LLM quantifier."""
    if llm_callable:
        quantifier = LLMUncertaintyQuantifier(llm_callable)
    else:
        quantifier = HeuristicUncertaintyQuantifier()

    return ConfidenceEscalation(
        uncertainty_quantifier=quantifier,
        hitl_checkpoints=hitl_checkpoints,
        **kwargs,
    )


if __name__ == "__main__":
    import asyncio

    async def demo():
        print("Confidence Escalation Demo")
        print("="*60)

        escalation = create_confidence_escalation()

        # Test low risk action
        print("\n1. Low risk action (read_file):")
        decision = await escalation.evaluate("read_file", {
            "description": "Read configuration file",
            "parameters": {"file_path": "config.yaml"},
            "estimated_impact": "Low - read only",
            "affected_resources": ["config.yaml"],
        })
        print(f"  Decision: {decision.decision.value}")
        print(f"  Risk Tier: {decision.risk_tier.value}")
        print(f"  Confidence: {decision.confidence:.2f}")
        print(f"  Requires Human: {decision.requires_human}")

        # Test medium risk action
        print("\n2. Medium risk action (edit_file):")
        decision = await escalation.evaluate("edit_file", {
            "description": "Modify source code",
            "parameters": {"file_path": "main.py", "old_str": "foo", "new_str": "bar"},
            "estimated_impact": "Medium - modifies file",
            "affected_resources": ["main.py"],
        })
        print(f"  Decision: {decision.decision.value}")
        print(f"  Risk Tier: {decision.risk_tier.value}")
        print(f"  Confidence: {decision.confidence:.2f}")
        print(f"  Requires Human: {decision.requires_human}")

        # Test high risk action
        print("\n3. High risk action (deploy_production):")
        decision = await escalation.evaluate("deploy_production", {
            "description": "Deploy to production",
            "parameters": {"environment": "prod", "version": "1.0.0", "force": True},
            "estimated_impact": "High - production deployment",
            "affected_resources": ["production"],
            "rollback_possible": False,
        })
        print(f"  Decision: {decision.decision.value}")
        print(f"  Risk Tier: {decision.risk_tier.value}")
        print(f"  Confidence: {decision.confidence:.2f}")
        print(f"  Requires Human: {decision.requires_human}")

        # Manual escalation
        print("\n4. Manual escalation:")
        record = await escalation.escalate(
            "delete_database",
            "Testing escalation flow",
            {"description": "Delete database", "parameters": {"db": "prod"}},
        )
        print(f"  Record ID: {record.record_id}")
        print(f"  Escalation Reason: {record.decision.escalation_reason}")

        # Metrics
        print(f"\nMetrics: {escalation.get_metrics()}")

    asyncio.run(demo())