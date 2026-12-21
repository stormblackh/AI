#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZDR Enforcement - Zero-Data-Retention enforcement layer for inference requests.

Features:
- Provider allowlist with ZDR compliance verification
- Audit headers injection on outbound requests
- Response auditing for compliance violations
- Integration with P15-T6 (zdr_routing)

API:
    check_provider(provider) -> bool
    enforce_headers(request) -> headers
    audit_response(response) -> findings

Dependencies: edge/zdr_routing.py (P15-T6), yaml, pydantic
"""

import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field

# Import from P15-T6
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "edge"))
from zdr_routing import (
    ZDRProviderConfig,
    ProviderCertification,
    DataClassification,
    ZDRContract,
    ContractVerifier,
    AuditEntry,
    AuditLogger,
    RoutingAction,
)

logger = logging.getLogger("zdr-enforcement")


# ==================== Models ====================

class EnforcementAction(str, Enum):
    """Enforcement action taken."""
    ALLOW = "allow"
    DENY = "deny"
    QUARANTINE = "quarantine"
    REDACT = "redact"
    REQUIRE_APPROVAL = "require_approval"


class AuditHeader(str, Enum):
    """Standard ZDR audit headers."""
    REQUEST_ID = "X-ZDR-Request-ID"
    PROVIDER = "X-ZDR-Provider"
    CLASSIFICATION = "X-ZDR-Classification"
    PII_DETECTED = "X-ZDR-PII-Detected"
    PII_TYPES = "X-ZDR-PII-Types"
    ROUTING_ACTION = "X-ZDR-Routing-Action"
    RULES_MATCHED = "X-ZDR-Rules-Matched"
    TIMESTAMP = "X-ZDR-Timestamp"
    CONTRACT_VERIFIED = "X-ZDR-Contract-Verified"
    RETENTION_POLICY = "X-ZDR-Retention-Policy"


@dataclass
class EnforcementFinding:
    """Single enforcement finding."""
    severity: str  # critical, high, medium, low, info
    category: str  # provider, header, retention, contract, pii
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


@dataclass
class EnforcementResult:
    """Result of enforcement check."""
    action: EnforcementAction
    allowed: bool
    provider: Optional[str] = None
    findings: List[EnforcementFinding] = field(default_factory=list)
    audit_headers: Dict[str, str] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    metadata: Dict[str, Any] = field(default_factory=dict)


class ZDREnforcementConfig(BaseModel):
    """ZDR Enforcement configuration."""
    # Provider allowlist
    allowed_providers: List[str] = Field(default_factory=list)
    blocked_providers: List[str] = Field(default_factory=list)
    
    # Contract requirements
    require_zdr_certification: bool = True
    required_certifications: List[ProviderCertification] = Field(
        default_factory=lambda: [ProviderCertification.ZDR, ProviderCertification.SOC2_TYPE2]
    )
    min_contract_verification_days: int = 365
    
    # Header enforcement
    inject_audit_headers: bool = True
    require_response_headers: bool = True
    response_header_timeout_ms: int = 5000
    
    # PII handling
    auto_strip_pii: bool = True
    quarantine_on_pii: bool = False
    pii_quarantine_dir: str = "quarantine/pii"
    
    # Retention enforcement
    enforce_zero_retention: bool = True
    allowed_retention_policies: List[str] = Field(default_factory=lambda: ["zero"])
    
    # Audit
    audit_all_requests: bool = True
    audit_log_dir: str = "logs"
    audit_retention_days: int = 90
    
    # Integration
    zdr_router_config: Optional[str] = None  # Path to P15-T6 config


# ==================== ZDR Enforcer ====================

class ZDREnforcer:
    """
    ZDR Enforcement layer for inference requests.
    
    Integrates with P15-T6 (zdr_routing) to enforce Zero-Data-Retention
    policies on all outbound LLM requests.
    """
    
    def __init__(
        self,
        config: Optional[ZDREnforcementConfig] = None,
        config_path: Optional[str] = None,
    ):
        self.config = config or ZDREnforcementConfig()
        
        if config_path and Path(config_path).exists():
            self.load_config(config_path)
        
        # Initialize P15-T6 components
        self.contract_verifier = ContractVerifier()
        self.audit_logger = AuditLogger(
            log_dir=self.config.audit_log_dir,
            retention_days=self.config.audit_retention_days,
        )
        
        # Load ZDR router config if provided
        self.zdr_router = None
        if self.config.zdr_router_config:
            self._load_zdr_router()
        
        # Quarantine directory
        self.quarantine_dir = Path(self.config.pii_quarantine_dir)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        
        # Provider cache
        self._provider_cache: Dict[str, Tuple[bool, str]] = {}
        self._cache_ttl = 300  # 5 minutes
    
    def _load_zdr_router(self):
        """Load ZDR router from P15-T6 config."""
        try:
            from zdr_routing import ZDRRouter
            self.zdr_router = ZDRRouter(
                providers_config=self.config.zdr_router_config,
            )
            logger.info("Loaded ZDR router from P15-T6 config")
        except Exception as e:
            logger.warning(f"Could not load ZDR router: {e}")
    
    def load_config(self, path: str):
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f) or {}
        
        # Convert enum strings
        if "required_certifications" in data:
            data["required_certifications"] = [
                ProviderCertification(c) for c in data["required_certifications"]
            ]
        
        self.config = ZDREnforcementConfig(**data)
        logger.info(f"Loaded ZDR enforcement config from {path}")
    
    def save_config(self, path: str):
        """Save configuration to YAML file."""
        data = self.config.model_dump()
        # Convert enums to strings
        data["required_certifications"] = [c.value for c in data["required_certifications"]]
        
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
    
    # ==================== Provider Checking ====================
    
    def check_provider(self, provider: str) -> bool:
        """
        Check if provider is ZDR-compliant and allowed.
        
        Args:
            provider: Provider name to check
            
        Returns:
            True if provider is allowed and ZDR-compliant
        """
        # Check cache
        cache_key = f"provider:{provider}"
        if cache_key in self._provider_cache:
            cached_result, cached_time = self._provider_cache[cache_key]
            if time.time() - cached_time < self._cache_ttl:
                return cached_result
        
        # Check explicit allowlist/blocklist
        if self.config.allowed_providers and provider not in self.config.allowed_providers:
            result = False
            reason = f"Provider {provider} not in allowlist"
        elif provider in self.config.blocked_providers:
            result = False
            reason = f"Provider {provider} is blocked"
        else:
            # Verify ZDR contract
            if self.zdr_router:
                provider_config = self.zdr_router.get_provider_info(provider)
                if provider_config:
                    verified, reason = self.zdr_router.verify_provider(provider)
                    result = verified
                else:
                    result = False
                    reason = f"Provider {provider} not configured in ZDR router"
            else:
                # Fallback: check contract verifier directly
                verified, reason = self.contract_verifier.verify_provider(provider)
                result = verified
        
        # Cache result
        self._provider_cache[cache_key] = (result, time.time())
        
        if not result:
            logger.warning(f"Provider check failed for {provider}: {reason}")
        
        return result
    
    def check_provider_detailed(self, provider: str) -> Tuple[bool, str, List[EnforcementFinding]]:
        """
        Detailed provider check with findings.
        
        Returns:
            (allowed, reason, findings)
        """
        findings = []
        
        # Allowlist check
        if self.config.allowed_providers and provider not in self.config.allowed_providers:
            findings.append(EnforcementFinding(
                severity="critical",
                category="provider",
                message=f"Provider {provider} not in allowlist",
                details={"provider": provider, "allowlist": self.config.allowed_providers}
            ))
            return False, "not_in_allowlist", findings
        
        # Blocklist check
        if provider in self.config.blocked_providers:
            findings.append(EnforcementFinding(
                severity="critical",
                category="provider",
                message=f"Provider {provider} is explicitly blocked",
                details={"provider": provider}
            ))
            return False, "blocked", findings
        
        # Contract verification
        if self.config.require_zdr_certification:
            if self.zdr_router:
                verified, reason = self.zdr_router.verify_provider(provider)
            else:
                verified, reason = self.contract_verifier.verify_provider(provider)
            
            if not verified:
                findings.append(EnforcementFinding(
                    severity="critical",
                    category="contract",
                    message=f"ZDR contract verification failed: {reason}",
                    details={"provider": provider, "reason": reason}
                ))
                return False, "contract_verification_failed", findings
            
            findings.append(EnforcementFinding(
                severity="info",
                category="contract",
                message="ZDR contract verified",
                details={"provider": provider, "reason": reason}
            ))
        
        # Certification check
        if self.zdr_router:
            provider_config = self.zdr_router.get_provider_info(provider)
            if provider_config:
                missing_certs = set(self.config.required_certifications) - set(provider_config.certifications)
                if missing_certs:
                    findings.append(EnforcementFinding(
                        severity="high",
                        category="certification",
                        message=f"Missing required certifications: {', '.join(c.value for c in missing_certs)}",
                        details={"provider": provider, "missing": [c.value for c in missing_certs]}
                    ))
                    return False, "missing_certifications", findings
        
        return True, "verified", findings
    
    # ==================== Header Enforcement ====================
    
    def enforce_headers(
        self,
        request: Dict[str, Any],
        provider: str,
        classification: DataClassification = DataClassification.INTERNAL,
        pii_detected: bool = False,
        pii_types: Optional[List[str]] = None,
        routing_action: RoutingAction = RoutingAction.ALLOW,
        rules_matched: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        Inject ZDR audit headers into outbound request.
        
        Args:
            request: Request dictionary (will be modified with headers)
            provider: Target provider name
            classification: Data classification
            pii_detected: Whether PII was detected
            pii_types: Types of PII detected
            routing_action: Routing action taken
            rules_matched: List of matched rule names
            
        Returns:
            Dictionary of injected headers
        """
        if not self.config.inject_audit_headers:
            return {}
        
        request_id = request.get("request_id", str(uuid.uuid4())[:8])
        timestamp = datetime.utcnow().isoformat() + "Z"
        
        # Get contract verification status
        contract_verified = "false"
        if self.zdr_router:
            verified, _ = self.zdr_router.verify_provider(provider)
            contract_verified = "true" if verified else "false"
        else:
            verified, _ = self.contract_verifier.verify_provider(provider)
            contract_verified = "true" if verified else "false"
        
        # Get retention policy
        retention_policy = "zero"
        if self.zdr_router:
            provider_config = self.zdr_router.get_provider_info(provider)
            if provider_config:
                # Would need contract info for actual retention policy
                pass
        
        headers = {
            AuditHeader.REQUEST_ID.value: request_id,
            AuditHeader.PROVIDER.value: provider,
            AuditHeader.CLASSIFICATION.value: classification.value,
            AuditHeader.PII_DETECTED.value: str(pii_detected).lower(),
            AuditHeader.PII_TYPES.value: ",".join(pii_types or []),
            AuditHeader.ROUTING_ACTION.value: routing_action.value,
            AuditHeader.RULES_MATCHED.value: ",".join(rules_matched or []),
            AuditHeader.TIMESTAMP.value: timestamp,
            AuditHeader.CONTRACT_VERIFIED.value: contract_verified,
            AuditHeader.RETENTION_POLICY.value: retention_policy,
        }
        
        # Inject into request
        if "headers" not in request:
            request["headers"] = {}
        request["headers"].update(headers)
        
        return headers
    
    def extract_audit_headers(self, response_headers: Dict[str, str]) -> Dict[str, str]:
        """Extract ZDR audit headers from response."""
        audit_headers = {}
        for header in AuditHeader:
            value = response_headers.get(header.value)
            if value:
                audit_headers[header.value] = value
        return audit_headers
    
    # ==================== Response Auditing ====================
    
    async def audit_response(
        self,
        response: Dict[str, Any],
        request: Dict[str, Any],
        provider: str,
        classification: DataClassification,
    ) -> List[EnforcementFinding]:
        """
        Audit response for ZDR compliance violations.
        
        Args:
            response: Response dictionary (with headers, body)
            request: Original request
            provider: Provider name
            classification: Data classification
            
        Returns:
            List of enforcement findings
        """
        findings = []
        
        response_headers = response.get("headers", {})
        response_body = response.get("body", "")
        
        # Check for retention policy header
        if self.config.enforce_zero_retention:
            retention_header = response_headers.get(AuditHeader.RETENTION_POLICY.value)
            if retention_header and retention_header not in self.config.allowed_retention_policies:
                findings.append(EnforcementFinding(
                    severity="critical",
                    category="retention",
                    message=f"Provider returned non-zero retention policy: {retention_header}",
                    details={
                        "provider": provider,
                        "retention_policy": retention_header,
                        "allowed_policies": self.config.allowed_retention_policies,
                    }
                ))
        
        # Check for contract verification header
        contract_verified = response_headers.get(AuditHeader.CONTRACT_VERIFIED.value)
        if contract_verified == "false":
            findings.append(EnforcementFinding(
                severity="high",
                category="contract",
                message="Provider indicates contract not verified in response",
                details={"provider": provider}
            ))
        
        # Check for PII leakage in response
        if self.config.auto_strip_pii and classification in [DataClassification.PII, DataClassification.CREDENTIALS]:
            # Import PII detector from zdr_routing
            from zdr_routing import PIIDetector
            pii_detector = PIIDetector()
            pii_findings = pii_detector.detect(str(response_body))
            
            if pii_findings:
                findings.append(EnforcementFinding(
                    severity="high",
                    category="pii",
                    message=f"PII detected in response from {provider}",
                    details={
                        "provider": provider,
                        "pii_types": list(pii_findings.keys()),
                        "classification": classification.value,
                    }
                ))
                
                if self.config.quarantine_on_pii:
                    await self._quarantine_response(response, request, provider, pii_findings)
        
        # Check for data persistence indicators
        persistence_indicators = [
            "stored", "saved", "persisted", "logged", "recorded",
            "database", "cache", "indexed", "training", "retrained"
        ]
        response_text = str(response_body).lower()
        for indicator in persistence_indicators:
            if indicator in response_text:
                findings.append(EnforcementFinding(
                    severity="medium",
                    category="retention",
                    message=f"Potential data persistence indicator in response: '{indicator}'",
                    details={"provider": provider, "indicator": indicator}
                ))
                break  # Only report once
        
        # Log audit entry
        await self._log_audit(
            request=request,
            response=response,
            provider=provider,
            classification=classification,
            findings=findings,
        )
        
        return findings
    
    async def _quarantine_response(
        self,
        response: Dict[str, Any],
        request: Dict[str, Any],
        provider: str,
        pii_findings: Dict[str, List[str]],
    ):
        """Quarantine response containing PII."""
        quarantine_file = self.quarantine_dir / f"response_{datetime.utcnow().isoformat()}_{provider}.json"
        
        quarantine_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "provider": provider,
            "request_id": request.get("request_id", "unknown"),
            "pii_findings": pii_findings,
            "response_headers": response.get("headers", {}),
            "response_body": str(response.get("body", ""))[:10000],  # Truncate
        }
        
        with open(quarantine_file, 'w') as f:
            json.dump(quarantine_data, f, indent=2)
        
        logger.warning(f"Quarantined response with PII to {quarantine_file}")
    
    async def _log_audit(
        self,
        request: Dict[str, Any],
        response: Dict[str, Any],
        provider: str,
        classification: DataClassification,
        findings: List[EnforcementFinding],
    ):
        """Log audit entry."""
        request_id = request.get("request_id", str(uuid.uuid4())[:8])
        
        audit_entry = AuditEntry(
            timestamp=datetime.utcnow().isoformat() + "Z",
            request_id=request_id,
            client_id=request.get("client_id"),
            provider=provider,
            model=request.get("model", "unknown"),
            data_classification=classification,
            routing_decision=RoutingAction.ALLOW if not any(f.severity == "critical" for f in findings) else RoutingAction.DENY,
            rules_matched=[],
            pii_detected=any(f.category == "pii" for f in findings),
            pii_types=[f.details.get("pii_types", []) for f in findings if f.category == "pii"],
            tokens_estimate=request.get("tokens_estimate", 0),
            latency_ms=response.get("latency_ms", 0),
            status="audited",
            error=None,
        )
        
        await self.audit_logger.log(audit_entry)
    
    # ==================== Full Enforcement Pipeline ====================
    
    async def enforce_request(
        self,
        request: Dict[str, Any],
        provider: str,
        classification: DataClassification = DataClassification.INTERNAL,
        pii_detected: bool = False,
        pii_types: Optional[List[str]] = None,
        routing_action: RoutingAction = RoutingAction.ALLOW,
        rules_matched: Optional[List[str]] = None,
    ) -> EnforcementResult:
        """
        Full enforcement pipeline for outbound request.
        
        Returns:
            EnforcementResult with action, findings, and audit headers
        """
        request_id = request.get("request_id", str(uuid.uuid4())[:8])
        findings = []
        
        # 1. Check provider
        provider_allowed, provider_reason, provider_findings = self.check_provider_detailed(provider)
        findings.extend(provider_findings)
        
        if not provider_allowed:
            return EnforcementResult(
                action=EnforcementAction.DENY,
                allowed=False,
                provider=provider,
                findings=findings,
                request_id=request_id,
                metadata={"reason": provider_reason},
            )
        
        # 2. Inject audit headers
        audit_headers = self.enforce_headers(
            request=request,
            provider=provider,
            classification=classification,
            pii_detected=pii_detected,
            pii_types=pii_types,
            routing_action=routing_action,
            rules_matched=rules_matched,
        )
        
        # 3. Check for quarantine conditions
        if self.config.quarantine_on_pii and pii_detected:
            findings.append(EnforcementFinding(
                severity="high",
                category="pii",
                message="PII detected - request will be quarantined",
                details={"pii_types": pii_types, "classification": classification.value}
            ))
            
            if routing_action != RoutingAction.LOCAL_ONLY:
                return EnforcementResult(
                    action=EnforcementAction.QUARANTINE,
                    allowed=False,
                    provider=provider,
                    findings=findings,
                    audit_headers=audit_headers,
                    request_id=request_id,
                )
        
        return EnforcementResult(
            action=EnforcementAction.ALLOW,
            allowed=True,
            provider=provider,
            findings=findings,
            audit_headers=audit_headers,
            request_id=request_id,
        )
    
    async def enforce_response(
        self,
        response: Dict[str, Any],
        request: Dict[str, Any],
        provider: str,
        classification: DataClassification,
    ) -> EnforcementResult:
        """
        Full enforcement pipeline for inbound response.
        """
        request_id = request.get("request_id", str(uuid.uuid4())[:8])
        findings = await self.audit_response(response, request, provider, classification)
        
        # Determine action based on findings
        critical_findings = [f for f in findings if f.severity == "critical"]
        high_findings = [f for f in findings if f.severity == "high"]
        
        if critical_findings:
            action = EnforcementAction.DENY
            allowed = False
        elif high_findings:
            action = EnforcementAction.QUARANTINE
            allowed = False
        else:
            action = EnforcementAction.ALLOW
            allowed = True
        
        return EnforcementResult(
            action=action,
            allowed=allowed,
            provider=provider,
            findings=findings,
            request_id=request_id,
        )
    
    # ==================== Utility ====================
    
    def get_allowed_providers(self) -> List[str]:
        """Get list of currently allowed providers."""
        if self.zdr_router:
            return self.zdr_router.list_verified_providers()
        return self.contract_verifier.list_verified_providers()
    
    def add_allowed_provider(self, provider: str):
        """Add provider to allowlist."""
        if provider not in self.config.allowed_providers:
            self.config.allowed_providers.append(provider)
            # Invalidate cache
            cache_key = f"provider:{provider}"
            self._provider_cache.pop(cache_key, None)
    
    def block_provider(self, provider: str):
        """Add provider to blocklist."""
        if provider not in self.config.blocked_providers:
            self.config.blocked_providers.append(provider)
            # Invalidate cache
            cache_key = f"provider:{provider}"
            self._provider_cache.pop(cache_key, None)
    
    async def get_audit_stats(self) -> Dict[str, Any]:
        """Get audit statistics."""
        return await self.audit_logger.get_stats()
    
    async def get_audit_log(
        self,
        since: Optional[float] = None,
        provider: Optional[str] = None,
        limit: int = 1000,
    ) -> List[AuditEntry]:
        """Get audit log entries."""
        return await self.audit_logger.get_entries(since=since, provider=provider, limit=limit)


# ==================== Default Config ====================

DEFAULT_CONFIG = """
allowed_providers:
  - ollama
  - local-llama
blocked_providers: []
require_zdr_certification: true
required_certifications:
  - zdr
  - soc2_type2
min_contract_verification_days: 365
inject_audit_headers: true
require_response_headers: true
response_header_timeout_ms: 5000
auto_strip_pii: true
quarantine_on_pii: false
pii_quarantine_dir: "quarantine/pii"
enforce_zero_retention: true
allowed_retention_policies:
  - zero
audit_all_requests: true
audit_log_dir: "logs"
audit_retention_days: 90
zdr_router_config: null
"""


def create_zdr_enforcer_from_defaults(config_path: Optional[str] = None) -> ZDREnforcer:
    """Create ZDR enforcer with default configuration."""
    if config_path and Path(config_path).exists():
        return ZDREnforcer(config_path=config_path)
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(DEFAULT_CONFIG)
        temp_path = f.name
    
    return ZDREnforcer(config_path=temp_path)


# ==================== CLI ====================

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="ZDR Enforcement CLI")
    parser.add_argument("--config", help="Path to config YAML")
    parser.add_argument("--check-provider", help="Check a specific provider")
    parser.add_argument("--list-providers", action="store_true", help="List allowed providers")
    parser.add_argument("--audit-stats", action="store_true", help="Show audit statistics")
    args = parser.parse_args()
    
    enforcer = create_zdr_enforcer_from_defaults(args.config)
    
    if args.check_provider:
        allowed, reason, findings = enforcer.check_provider_detailed(args.check_provider)
        print(f"Provider: {args.check_provider}")
        print(f"Allowed: {allowed}")
        print(f"Reason: {reason}")
        print(f"Findings: {len(findings)}")
        for f in findings:
            print(f"  [{f.severity.upper()}] {f.category}: {f.message}")
    
    if args.list_providers:
        providers = enforcer.get_allowed_providers()
        print(f"Allowed providers ({len(providers)}):")
        for p in providers:
            print(f"  - {p}")
    
    if args.audit_stats:
        stats = await enforcer.get_audit_stats()
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    asyncio.run(main())