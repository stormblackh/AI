#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZDR Router - Zero-Data-Retention enforcement for LLM requests.

Features:
- Provider allowlist: only ZDR-compliant providers
- Request auditing: log all requests/responses (no content persistence)
- Routing rules: sensitive data → local only, PII → strip before cloud
- Contract verification: check provider TOS, certifications
- Data classification and handling policies

API:
    route_request(request) -> allowed_provider
    audit_log() -> audit entries
"""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger("zdr-router")


# ==================== Data Models ====================

class DataClassification(str, Enum):
    """Data sensitivity classification."""
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"
    PII = "pii"
    PHI = "phi"  # Protected Health Information
    FINANCIAL = "financial"
    CREDENTIALS = "credentials"


class RoutingAction(str, Enum):
    """Routing decision."""
    ALLOW = "allow"
    DENY = "deny"
    LOCAL_ONLY = "local_only"
    STRIP_PII = "strip_pii"
    REQUIRE_APPROVAL = "require_approval"
    ANONYMIZE = "anonymize"


class ProviderCertification(str, Enum):
    """Provider compliance certifications."""
    SOC2_TYPE2 = "soc2_type2"
    ISO27001 = "iso27001"
    HIPAA = "hipaa"
    GDPR = "gdpr"
    CCPA = "ccpa"
    FEDRAMP = "fedramp"
    ZDR = "zdr"  # Zero-Data-Retention specific


class ZDRProviderConfig(BaseModel):
    """ZDR-compliant provider configuration."""
    name: str
    type: str  # openai, anthropic, google, etc.
    base_url: str
    certifications: List[ProviderCertification] = Field(default_factory=list)
    zdr_verified: bool = False
    zdr_verification_date: Optional[str] = None
    zdr_contract_url: Optional[str] = None
    data_regions: List[str] = Field(default_factory=list)  # e.g., ["us-east-1", "eu-west-1"]
    max_data_classification: DataClassification = DataClassification.INTERNAL
    requires_approval_for: List[DataClassification] = Field(default_factory=list)
    pii_handling: str = "strip"  # strip, anonymize, block, allow
    audit_retention_days: int = 90
    enabled: bool = True
    priority: int = 0


class RoutingRule(BaseModel):
    """Routing rule based on data classification and context."""
    name: str
    description: str = ""
    conditions: Dict[str, Any] = Field(default_factory=dict)
    # Conditions can include:
    # - data_classification: List[DataClassification]
    # - contains_pii: bool
    # - contains_phi: bool
    # - contains_credentials: bool
    # - client_id: List[str]
    # - model: List[str]
    # - request_size: int (max tokens)
    action: RoutingAction = RoutingAction.ALLOW
    allowed_providers: List[str] = Field(default_factory=list)  # Empty = all ZDR providers
    denied_providers: List[str] = Field(default_factory=list)
    pii_fields_to_strip: List[str] = Field(default_factory=list)
    anonymization_rules: Dict[str, str] = Field(default_factory=dict)
    priority: int = 0
    enabled: bool = True


class AuditEntry(BaseModel):
    """Audit log entry (no content persistence)."""
    timestamp: str
    request_id: str
    client_id: Optional[str]
    provider: str
    model: str
    data_classification: DataClassification
    routing_decision: RoutingAction
    rules_matched: List[str]
    pii_detected: bool
    pii_types: List[str]
    tokens_estimate: int
    latency_ms: float
    status: str  # routed, blocked, error
    error: Optional[str] = None
    # NOTE: No request/response content stored


class ZDRContract(BaseModel):
    """Provider ZDR contract verification."""
    provider: str
    verified: bool
    verification_date: Optional[str] = None
    contract_url: Optional[str] = None
    certifications: List[ProviderCertification] = Field(default_factory=list)
    tos_version: Optional[str] = None
    privacy_policy_url: Optional[str] = None
    data_processing_addendum: bool = False
    retention_policy: str = "zero"  # zero, minimal, standard
    notes: str = ""


# ==================== PII Detection ====================

class PIIDetector:
    """Detect PII and sensitive data in text."""
    
    # Regex patterns for common PII
    PATTERNS = {
        "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        "phone": r'\b(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})\b',
        "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
        "credit_card": r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
        "ip_address": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
        "api_key": r'\b(?:sk-|pk-|api_)[a-zA-Z0-9]{20,}\b',
        "jwt": r'\beyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\b',
        "aws_key": r'\bAKIA[0-9A-Z]{16}\b',
        "private_key": r'-----BEGIN (?:RSA |EC )?PRIVATE KEY-----',
        "password": r'(?i)(?:password|passwd|pwd)\s*[:=]\s*["\']?[^\s"\']+',
        "date_of_birth": r'\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b',
        "address": r'\b\d+\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b',
    }
    
    # PHI patterns (HIPAA)
    PHI_PATTERNS = {
        "medical_record_number": r'\b(?:MRN|MR#)\s*:?\s*\d{6,10}\b',
        "npi": r'\b\d{10}\b',  # National Provider Identifier
        "dean_number": r'\b[A-Z]{2}\d{7}\b',  # DEA number
    }
    
    def __init__(self, custom_patterns: Optional[Dict[str, str]] = None):
        self.patterns = {**self.PATTERNS}
        self.phi_patterns = {**self.PHI_PATTERNS}
        if custom_patterns:
            self.patterns.update(custom_patterns)
        
        # Compile regexes
        self._compiled = {k: re.compile(v, re.IGNORECASE) for k, v in self.patterns.items()}
        self._phi_compiled = {k: re.compile(v, re.IGNORECASE) for k, v in self.phi_patterns.items()}
    
    def detect(self, text: str) -> Dict[str, List[str]]:
        """Detect PII in text. Returns dict of type -> list of matches."""
        findings = defaultdict(list)
        
        # Check PII patterns
        for pii_type, pattern in self._compiled.items():
            matches = pattern.findall(text)
            if matches:
                # For groups, get the full match
                if isinstance(matches[0], tuple):
                    findings[pii_type] = ["".join(m) for m in matches]
                else:
                    findings[pii_type] = matches
        
        # Check PHI patterns
        for phi_type, pattern in self._phi_compiled.items():
            matches = pattern.findall(text)
            if matches:
                findings[f"phi_{phi_type}"] = matches if not isinstance(matches[0], tuple) else ["".join(m) for m in matches]
        
        return dict(findings)
    
    def has_pii(self, text: str) -> bool:
        """Quick check if text contains any PII."""
        for pattern in self._compiled.values():
            if pattern.search(text):
                return True
        for pattern in self._phi_compiled.values():
            if pattern.search(text):
                return True
        return False
    
    def get_pii_types(self, text: str) -> List[str]:
        """Get list of PII types found in text."""
        findings = self.detect(text)
        return list(findings.keys())
    
    def strip_pii(self, text: str, fields_to_strip: Optional[List[str]] = None) -> str:
        """Strip detected PII from text."""
        result = text
        findings = self.detect(text)
        
        for pii_type, matches in findings.items():
            if fields_to_strip and pii_type not in fields_to_strip:
                continue
            
            for match in matches:
                replacement = f"[{pii_type.upper()}_REDACTED]"
                result = result.replace(match, replacement)
        
        return result
    
    def anonymize(self, text: str, rules: Optional[Dict[str, str]] = None) -> str:
        """Anonymize PII using custom rules."""
        result = text
        findings = self.detect(text)
        
        default_rules = {
            "email": "[EMAIL]",
            "phone": "[PHONE]",
            "ssn": "[SSN]",
            "credit_card": "[CREDIT_CARD]",
            "api_key": "[API_KEY]",
            "jwt": "[JWT]",
            "aws_key": "[AWS_KEY]",
            "private_key": "[PRIVATE_KEY]",
            "password": "[PASSWORD]",
            "date_of_birth": "[DOB]",
            "address": "[ADDRESS]",
        }
        
        if rules:
            default_rules.update(rules)
        
        for pii_type, matches in findings.items():
            base_type = pii_type.replace("phi_", "")
            replacement = default_rules.get(base_type, f"[{pii_type.upper()}]")
            
            for match in matches:
                result = result.replace(match, replacement)
        
        return result


# ==================== Data Classifier ====================

class DataClassifier:
    """Classify data sensitivity based on content and context."""
    
    # Keywords for classification
    CLASSIFICATION_KEYWORDS = {
        DataClassification.PUBLIC: [
            "public", "open source", "published", "documentation", "readme",
        ],
        DataClassification.INTERNAL: [
            "internal", "team", "project", "meeting", "draft", "wip",
        ],
        DataClassification.CONFIDENTIAL: [
            "confidential", "secret", "private", "proprietary", "ndas",
            "trade secret", "intellectual property", "roadmap",
        ],
        DataClassification.RESTRICTED: [
            "restricted", "classified", "top secret", "eyes only",
        ],
        DataClassification.PII: [
            "personal", "identifiable", "customer data", "user data",
            "employee", "candidate", "applicant",
        ],
        DataClassification.PHI: [
            "patient", "medical", "health", "clinical", "diagnosis",
            "treatment", "prescription", "hospital", "doctor",
        ],
        DataClassification.FINANCIAL: [
            "financial", "banking", "transaction", "payment", "invoice",
            "salary", "compensation", "budget", "revenue", "profit",
        ],
        DataClassification.CREDENTIALS: [
            "credential", "secret", "key", "token", "password",
            "certificate", "private key",
        ],
    }
    
    def __init__(self, custom_keywords: Optional[Dict[DataClassification, List[str]]] = None):
        self.keywords = {**self.CLASSIFICATION_KEYWORDS}
        if custom_keywords:
            for cls, words in custom_keywords.items():
                self.keywords[cls] = self.keywords.get(cls, []) + words
    
    def classify(self, text: str, context: Optional[Dict[str, Any]] = None) -> DataClassification:
        """Classify text sensitivity. Returns highest classification found."""
        text_lower = text.lower()
        scores = defaultdict(int)
        
        # Keyword matching
        for classification, keywords in self.keywords.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    scores[classification] += 1
        
        # Context-based scoring
        if context:
            if context.get("source") == "database":
                scores[DataClassification.CONFIDENTIAL] += 2
            if context.get("source") == "customer_support":
                scores[DataClassification.PII] += 2
            if context.get("source") == "medical":
                scores[DataClassification.PHI] += 3
            if context.get("source") == "finance":
                scores[DataClassification.FINANCIAL] += 3
            if context.get("contains_credentials"):
                scores[DataClassification.CREDENTIALS] += 5
        
        # PII detection boost
        pii_detector = PIIDetector()
        if pii_detector.has_pii(text):
            scores[DataClassification.PII] += 3
            pii_types = pii_detector.get_pii_types(text)
            if any("phi_" in t for t in pii_types):
                scores[DataClassification.PHI] += 3
            if any(t in ["credit_card", "ssn", "api_key", "jwt", "private_key", "password"] for t in pii_types):
                scores[DataClassification.CREDENTIALS] += 3
            if "credit_card" in pii_types:
                scores[DataClassification.FINANCIAL] += 2
        
        # Return highest classification
        if not scores:
            return DataClassification.PUBLIC
        
        # Priority order
        priority = [
            DataClassification.CREDENTIALS,
            DataClassification.PHI,
            DataClassification.FINANCIAL,
            DataClassification.PII,
            DataClassification.RESTRICTED,
            DataClassification.CONFIDENTIAL,
            DataClassification.INTERNAL,
            DataClassification.PUBLIC,
        ]
        
        for cls in priority:
            if scores.get(cls, 0) > 0:
                return cls
        
        return DataClassification.PUBLIC


# ==================== Contract Verifier ====================

class ContractVerifier:
    """Verify provider ZDR contracts and certifications."""
    
    def __init__(self, contracts_path: Optional[str] = None):
        self.contracts: Dict[str, ZDRContract] = {}
        self._cache_ttl = 86400  # 24 hours
        self._last_check: Dict[str, float] = {}
        
        if contracts_path and Path(contracts_path).exists():
            self.load_contracts(contracts_path)
    
    def load_contracts(self, path: str):
        """Load contracts from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f) or {}
        
        for contract_data in data.get("contracts", []):
            contract = ZDRContract(**contract_data)
            self.contracts[contract.provider] = contract
    
    def save_contracts(self, path: str):
        """Save contracts to YAML file."""
        data = {"contracts": [c.model_dump() for c in self.contracts.values()]}
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
    
    def add_contract(self, contract: ZDRContract):
        """Add or update a contract."""
        self.contracts[contract.provider] = contract
    
    def verify_provider(self, provider_name: str) -> Tuple[bool, str]:
        """Verify provider has valid ZDR contract."""
        contract = self.contracts.get(provider_name)
        
        if not contract:
            return False, f"No ZDR contract found for {provider_name}"
        
        if not contract.verified:
            return False, f"ZDR contract not verified for {provider_name}"
        
        # Check if verification is stale
        if contract.verification_date:
            try:
                verify_date = datetime.fromisoformat(contract.verification_date)
                if (datetime.now() - verify_date).days > 365:
                    return False, f"ZDR verification expired for {provider_name}"
            except ValueError:
                pass
        
        # Check required certifications
        required = {ProviderCertification.ZDR, ProviderCertification.SOC2_TYPE2}
        missing = required - set(contract.certifications)
        if missing:
            return False, f"Missing required certifications: {', '.join(m.value for m in missing)}"
        
        return True, "ZDR verified"
    
    def get_contract(self, provider_name: str) -> Optional[ZDRContract]:
        """Get provider contract."""
        return self.contracts.get(provider_name)
    
    def list_verified_providers(self) -> List[str]:
        """List all ZDR-verified providers."""
        return [
            name for name, contract in self.contracts.items()
            if contract.verified
        ]


# ==================== Audit Logger ====================

class AuditLogger:
    """Audit logger for ZDR routing decisions (no content persistence)."""
    
    def __init__(self, log_dir: str = "logs", retention_days: int = 90):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "zdr_audit.jsonl"
        self.retention_days = retention_days
        self._lock = asyncio.Lock()
        self._entries: List[AuditEntry] = []
    
    async def log(self, entry: AuditEntry):
        """Log audit entry."""
        async with self._lock:
            # Write to file
            with open(self.log_file, "a") as f:
                f.write(entry.model_dump_json() + "\n")
            
            # Keep in memory for queries
            self._entries.append(entry)
            
            # Cleanup old entries
            await self._cleanup()
    
    async def _cleanup(self):
        """Remove entries older than retention period."""
        cutoff = time.time() - (self.retention_days * 24 * 3600)
        self._entries = [
            e for e in self._entries
            if datetime.fromisoformat(e.timestamp.replace("Z", "+00:00")).timestamp() > cutoff
        ]
    
    async def get_entries(
        self,
        since: Optional[float] = None,
        provider: Optional[str] = None,
        client_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 1000
    ) -> List[AuditEntry]:
        """Get audit entries with filters."""
        async with self._lock:
            entries = list(self._entries)
        
        if since:
            entries = [e for e in entries if datetime.fromisoformat(e.timestamp.replace("Z", "+00:00")).timestamp() >= since]
        
        if provider:
            entries = [e for e in entries if e.provider == provider]
        
        if client_id:
            entries = [e for e in entries if e.client_id == client_id]
        
        if status:
            entries = [e for e in entries if e.status == status]
        
        # Sort by timestamp descending
        entries.sort(key=lambda e: e.timestamp, reverse=True)
        
        return entries[:limit]
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get audit statistics."""
        async with self._lock:
            entries = list(self._entries)
        
        if not entries:
            return {"total": 0}
        
        by_decision = defaultdict(int)
        by_provider = defaultdict(int)
        by_classification = defaultdict(int)
        by_status = defaultdict(int)
        pii_detected_count = 0
        
        for e in entries:
            by_decision[e.routing_decision.value] += 1
            by_provider[e.provider] += 1
            by_classification[e.data_classification.value] += 1
            by_status[e.status] += 1
            if e.pii_detected:
                pii_detected_count += 1
        
        return {
            "total": len(entries),
            "by_decision": dict(by_decision),
            "by_provider": dict(by_provider),
            "by_classification": dict(by_classification),
            "by_status": dict(by_status),
            "pii_detected_count": pii_detected_count,
            "pii_detection_rate": pii_detected_count / len(entries) if entries else 0,
        }


# ==================== ZDR Router ====================

class ZDRRouter:
    """
    Zero-Data-Retention Router for LLM requests.
    
    Enforces ZDR policies by:
    - Only allowing ZDR-compliant providers
    - Classifying data sensitivity
    - Routing based on classification rules
    - Stripping/anonymizing PII before cloud requests
    - Auditing all routing decisions (no content stored)
    """
    
    def __init__(
        self,
        providers_config: Optional[str] = None,
        rules_config: Optional[str] = None,
        contracts_config: Optional[str] = None,
        log_dir: str = "logs",
    ):
        self.log_dir = log_dir
        
        # Components
        self.providers: Dict[str, ZDRProviderConfig] = {}
        self.rules: List[RoutingRule] = []
        self.contract_verifier = ContractVerifier(contracts_config)
        self.pii_detector = PIIDetector()
        self.data_classifier = DataClassifier()
        self.audit_logger = AuditLogger(log_dir)
        
        # Load configurations
        if providers_config and Path(providers_config).exists():
            self.load_providers(providers_config)
        
        if rules_config and Path(rules_config).exists():
            self.load_rules(rules_config)
        
        # Sort rules by priority
        self.rules.sort(key=lambda r: r.priority)
    
    def load_providers(self, config_path: str):
        """Load ZDR provider configurations."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f) or {}
        
        for provider_data in config.get("providers", []):
            # Convert string enums
            provider_data["certifications"] = [
                ProviderCertification(c) for c in provider_data.get("certifications", [])
            ]
            provider_data["max_data_classification"] = DataClassification(
                provider_data.get("max_data_classification", "internal")
            )
            provider_data["requires_approval_for"] = [
                DataClassification(c) for c in provider_data.get("requires_approval_for", [])
            ]
            
            provider = ZDRProviderConfig(**provider_data)
            self.providers[provider.name] = provider
            
            # Add to contract verifier
            contract = ZDRContract(
                provider=provider.name,
                verified=provider.zdr_verified,
                verification_date=provider.zdr_verification_date,
                contract_url=provider.zdr_contract_url,
                certifications=provider.certifications,
            )
            self.contract_verifier.add_contract(contract)
    
    def load_rules(self, config_path: str):
        """Load routing rules."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f) or {}
        
        for rule_data in config.get("rules", []):
            rule_data["action"] = RoutingAction(rule_data.get("action", "allow"))
            rule = RoutingRule(**rule_data)
            self.rules.append(rule)
        
        # Sort by priority
        self.rules.sort(key=lambda r: r.priority)
    
    def add_provider(self, provider: ZDRProviderConfig):
        """Add a ZDR provider."""
        self.providers[provider.name] = provider
    
    def add_rule(self, rule: RoutingRule):
        """Add a routing rule."""
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority)
    
    def get_zdr_providers(self, classification: Optional[DataClassification] = None) -> List[ZDRProviderConfig]:
        """Get list of ZDR-compliant providers, optionally filtered by classification."""
        providers = []
        
        for provider in self.providers.values():
            if not provider.enabled:
                continue
            
            # Verify ZDR contract
            verified, _ = self.contract_verifier.verify_provider(provider.name)
            if not verified:
                continue
            
            # Check classification support
            if classification:
                # Check if provider supports this classification level
                priority_order = [
                    DataClassification.PUBLIC,
                    DataClassification.INTERNAL,
                    DataClassification.CONFIDENTIAL,
                    DataClassification.RESTRICTED,
                    DataClassification.PII,
                    DataClassification.PHI,
                    DataClassification.FINANCIAL,
                    DataClassification.CREDENTIALS,
                ]
                
                provider_max_idx = priority_order.index(provider.max_data_classification)
                requested_idx = priority_order.index(classification)
                
                if requested_idx > provider_max_idx:
                    continue  # Provider doesn't support this classification level
            
            providers.append(provider)
        
        return providers
    
    def classify_request(
        self,
        messages: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None
    ) -> Tuple[DataClassification, Dict[str, List[str]]]:
        """Classify request and detect PII."""
        # Combine all message content
        full_text = "\n".join(msg.get("content", "") for msg in messages)
        
        # Classify
        classification = self.data_classifier.classify(full_text, context)
        
        # Detect PII
        pii_findings = self.pii_detector.detect(full_text)
        
        return classification, pii_findings
    
    def match_rules(
        self,
        classification: DataClassification,
        pii_findings: Dict[str, List[str]],
        context: Optional[Dict[str, Any]] = None
    ) -> List[RoutingRule]:
        """Match routing rules based on classification and PII findings."""
        matched = []
        
        for rule in self.rules:
            if not rule.enabled:
                continue
            
            conditions = rule.conditions
            match = True
            
            # Check data classification
            if "data_classification" in conditions:
                allowed = conditions["data_classification"]
                if isinstance(allowed, str):
                    allowed = [allowed]
                if classification.value not in [a.value if isinstance(a, DataClassification) else a for a in allowed]:
                    match = False
            
            # Check PII presence
            if "contains_pii" in conditions and match:
                if conditions["contains_pii"] and not pii_findings:
                    match = False
                elif not conditions["contains_pii"] and pii_findings:
                    match = False
            
            # Check PHI presence
            if "contains_phi" in conditions and match:
                has_phi = any("phi_" in k for k in pii_findings.keys())
                if conditions["contains_phi"] != has_phi:
                    match = False
            
            # Check credentials presence
            if "contains_credentials" in conditions and match:
                has_creds = any(k in ["api_key", "jwt", "aws_key", "private_key", "password", "credit_card", "ssn"] for k in pii_findings.keys())
                if conditions["contains_credentials"] != has_creds:
                    match = False
            
            # Check client ID
            if "client_id" in conditions and match:
                allowed_clients = conditions["client_id"]
                if isinstance(allowed_clients, str):
                    allowed_clients = [allowed_clients]
                client_id = context.get("client_id") if context else None
                if client_id not in allowed_clients:
                    match = False
            
            # Check model
            if "model" in conditions and match:
                allowed_models = conditions["model"]
                if isinstance(allowed_models, str):
                    allowed_models = [allowed_models]
                model = context.get("model") if context else None
                if model not in allowed_models:
                    match = False
            
            # Check request size
            if "request_size" in conditions and match:
                max_tokens = conditions["request_size"]
                request_tokens = context.get("tokens_estimate", 0) if context else 0
                if request_tokens > max_tokens:
                    match = False
            
            if match:
                matched.append(rule)
        
        return matched
    
    def apply_rule(
        self,
        rule: RoutingRule,
        messages: List[Dict[str, Any]],
        pii_findings: Dict[str, List[str]]
    ) -> Tuple[List[Dict[str, Any]], RoutingAction]:
        """Apply routing rule to messages."""
        action = rule.action
        processed_messages = messages
        
        if action == RoutingAction.STRIP_PII:
            # Strip PII from messages
            processed_messages = []
            for msg in messages:
                content = msg.get("content", "")
                stripped = self.pii_detector.strip_pii(content, rule.pii_fields_to_strip)
                processed_messages.append({**msg, "content": stripped})
        
        elif action == RoutingAction.ANONYMIZE:
            # Anonymize PII
            processed_messages = []
            for msg in messages:
                content = msg.get("content", "")
                anonymized = self.pii_detector.anonymize(content, rule.anonymization_rules)
                processed_messages.append({**msg, "content": anonymized})
        
        return processed_messages, action
    
    async def route_request(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        preferred_provider: Optional[str] = None,
        client_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Route request according to ZDR policies.
        
        Returns:
            Dict with:
            - provider: Selected provider name
            - messages: Processed messages (may be stripped/anonymized)
            - action: Routing action taken
            - classification: Data classification
            - pii_detected: Whether PII was found
            - pii_types: Types of PII detected
            - rules_matched: List of matched rule names
            - allowed: Whether request is allowed
        """
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        # Build context
        full_context = context or {}
        full_context["client_id"] = client_id
        full_context["model"] = model
        
        # Estimate tokens
        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        tokens_estimate = total_chars // 4
        full_context["tokens_estimate"] = tokens_estimate
        
        # Classify and detect PII
        classification, pii_findings = self.classify_request(messages, full_context)
        pii_detected = bool(pii_findings)
        pii_types = list(pii_findings.keys())
        
        # Match rules
        matched_rules = self.match_rules(classification, pii_findings, full_context)
        rule_names = [r.name for r in matched_rules]
        
        # Determine action from highest priority matched rule
        final_action = RoutingAction.ALLOW
        final_messages = messages
        
        for rule in matched_rules:
            final_messages, final_action = self.apply_rule(rule, final_messages, pii_findings)
            # Stop at first DENY or REQUIRE_APPROVAL
            if final_action in [RoutingAction.DENY, RoutingAction.REQUIRE_APPROVAL]:
                break
        
        # Select provider based on action
        provider = None
        allowed = True
        error = None
        
        if final_action == RoutingAction.DENY:
            allowed = False
            error = "Request denied by ZDR policy"
        
        elif final_action == RoutingAction.REQUIRE_APPROVAL:
            allowed = False
            error = "Request requires manual approval"
        
        elif final_action == RoutingAction.LOCAL_ONLY:
            # Only use local/ZDR providers with highest compliance
            zdr_providers = self.get_zdr_providers(classification)
            local_providers = [p for p in zdr_providers if p.type in ["ollama", "local"]]
            if local_providers:
                provider = local_providers[0].name
            else:
                allowed = False
                error = "No local ZDR provider available"
        
        else:
            # ALLOW, STRIP_PII, ANONYMIZE - select from ZDR providers
            zdr_providers = self.get_zdr_providers(classification)
            
            # Filter by rule allowed/denied providers
            if matched_rules:
                rule = matched_rules[0]  # Highest priority
                if rule.allowed_providers:
                    zdr_providers = [p for p in zdr_providers if p.name in rule.allowed_providers]
                if rule.denied_providers:
                    zdr_providers = [p for p in zdr_providers if p.name not in rule.denied_providers]
            
            # Use preferred provider if available and compliant
            if preferred_provider:
                for p in zdr_providers:
                    if p.name == preferred_provider:
                        provider = p.name
                        break
            
            # Otherwise use first available (highest priority)
            if not provider and zdr_providers:
                provider = zdr_providers[0].name
            
            if not provider:
                allowed = False
                error = "No ZDR-compliant provider available for this classification"
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Audit log
        audit_entry = AuditEntry(
            timestamp=datetime.utcnow().isoformat() + "Z",
            request_id=request_id,
            client_id=client_id,
            provider=provider or "none",
            model=model or "unknown",
            data_classification=classification,
            routing_decision=final_action,
            rules_matched=rule_names,
            pii_detected=pii_detected,
            pii_types=pii_types,
            tokens_estimate=tokens_estimate,
            latency_ms=latency_ms,
            status="routed" if allowed else "blocked",
            error=error,
        )
        await self.audit_logger.log(audit_entry)
        
        return {
            "allowed": allowed,
            "provider": provider,
            "messages": final_messages,
            "action": final_action.value,
            "classification": classification.value,
            "pii_detected": pii_detected,
            "pii_types": pii_types,
            "rules_matched": rule_names,
            "error": error,
            "request_id": request_id,
        }
    
    async def audit_log(
        self,
        since: Optional[float] = None,
        provider: Optional[str] = None,
        client_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 1000
    ) -> List[AuditEntry]:
        """Get audit log entries."""
        return await self.audit_logger.get_entries(since, provider, client_id, status, limit)
    
    async def audit_stats(self) -> Dict[str, Any]:
        """Get audit statistics."""
        return await self.audit_logger.get_stats()
    
    def verify_provider(self, provider_name: str) -> Tuple[bool, str]:
        """Verify a provider's ZDR compliance."""
        return self.contract_verifier.verify_provider(provider_name)
    
    def list_verified_providers(self) -> List[str]:
        """List all ZDR-verified providers."""
        return self.contract_verifier.list_verified_providers()
    
    def get_provider_info(self, provider_name: str) -> Optional[ZDRProviderConfig]:
        """Get provider configuration."""
        return self.providers.get(provider_name)
    
    def list_rules(self) -> List[RoutingRule]:
        """List all routing rules."""
        return self.rules


# ==================== Default Configurations ====================

DEFAULT_PROVIDERS_CONFIG = """
providers:
  - name: ollama
    type: ollama
    base_url: http://localhost:11434
    certifications: [zdr, soc2_type2, hipaa]
    zdr_verified: true
    zdr_verification_date: "2026-01-01"
    data_regions: ["local"]
    max_data_classification: financial
    pii_handling: strip
    priority: 0
    enabled: true

  - name: local-llama
    type: local
    base_url: http://localhost:8080
    certifications: [zdr, soc2_type2, hipaa]
    zdr_verified: true
    zdr_verification_date: "2026-01-01"
    data_regions: ["local"]
    max_data_classification: financial
    pii_handling: strip
    priority: 1
    enabled: true
"""

DEFAULT_RULES_CONFIG = """
rules:
  - name: credentials_block
    description: Block requests containing credentials
    conditions:
      contains_credentials: true
    action: deny
    priority: 100

  - name: phi_local_only
    description: PHI data must stay local
    conditions:
      data_classification: phi
    action: local_only
    priority: 90

  - name: pii_strip_cloud
    description: Strip PII before sending to cloud
    conditions:
      contains_pii: true
    action: strip_pii
    pii_fields_to_strip: [email, phone, ssn, credit_card, api_key, jwt, aws_key, private_key, password]
    priority: 80

  - name: financial_strip
    description: Strip financial data for cloud
    conditions:
      data_classification: financial
    action: strip_pii
    pii_fields_to_strip: [credit_card, ssn]
    priority: 70

  - name: confidential_approval
    description: Confidential data requires approval for cloud
    conditions:
      data_classification: confidential
    action: require_approval
    priority: 60

  - name: internal_allow_zdr
    description: Internal data allowed on ZDR providers
    conditions:
      data_classification: internal
    action: allow
    priority: 10

  - name: public_allow_all
    description: Public data allowed on all ZDR providers
    conditions:
      data_classification: public
    action: allow
    priority: 0
"""


def create_zdr_router_from_defaults(log_dir: str = "logs") -> ZDRRouter:
    """Create ZDR router with default configurations."""
    import tempfile
    
    # Write default configs to temp files
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(DEFAULT_PROVIDERS_CONFIG)
        providers_path = f.name
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(DEFAULT_RULES_CONFIG)
        rules_path = f.name
    
    return ZDRRouter(
        providers_config=providers_path,
        rules_config=rules_path,
        log_dir=log_dir,
    )


# ==================== CLI ====================

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="ZDR Router")
    parser.add_argument("--providers-config", help="Path to providers config YAML")
    parser.add_argument("--rules-config", help="Path to rules config YAML")
    parser.add_argument("--contracts-config", help="Path to contracts config YAML")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    args = parser.parse_args()
    
    router = ZDRRouter(
        providers_config=args.providers_config,
        rules_config=args.rules_config,
        contracts_config=args.contracts_config,
        log_dir=args.log_dir,
    )
    
    # If no configs, use defaults
    if not args.providers_config and not args.rules_config:
        router = create_zdr_router_from_defaults(args.log_dir)
    
    # Create FastAPI app
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    from typing import List, Optional
    import uvicorn
    
    app = FastAPI(title="ZDR Router")
    
    class RouteRequest(BaseModel):
        messages: List[Dict[str, Any]]
        model: Optional[str] = None
        provider: Optional[str] = None
        client_id: Optional[str] = None
        context: Optional[Dict[str, Any]] = None
    
    @app.post("/v1/route")
    async def route(request: RouteRequest):
        try:
            result = await router.route_request(
                request.messages,
                model=request.model,
                preferred_provider=request.provider,
                client_id=request.client_id,
                context=request.context,
            )
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/v1/audit")
    async def audit(
        since: Optional[float] = None,
        provider: Optional[str] = None,
        client_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 1000
    ):
        return await router.audit_log(since, provider, client_id, status, limit)
    
    @app.get("/v1/audit/stats")
    async def audit_stats():
        return await router.audit_stats()
    
    @app.get("/v1/providers")
    async def providers():
        return {
            name: provider.model_dump()
            for name, provider in router.providers.items()
        }
    
    @app.get("/v1/rules")
    async def rules():
        return [rule.model_dump() for rule in router.rules]
    
    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "router": "zdr-router",
            "providers": len(router.providers),
            "rules": len(router.rules),
        }
    
    logger.info(f"Starting ZDR Router HTTP server on {args.host}:{args.port}")
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    asyncio.run(main())