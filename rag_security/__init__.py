"""
Phase 23: RAG Security Package

Comprehensive security toolkit for Retrieval-Augmented Generation systems.

Modules:
- rag_acl: Document-level ACL + RBAC with OPA/Casbin policies
- pii_scrubber: PII detection and redaction with Presidio NER
- inversion_defense: Embedding inversion attack defense
- poisoning_detection: Data poisoning/anomaly detection
- tenant_isolation: Cross-tenant/session isolation
- ephemeral_index: Zero-disk in-memory vector index
- provenance_signing: KG source signing with COSE/DSSE/Sigstore

Version: 1.0.0
"""

from __future__ import annotations

import logging

# Version
__version__ = "1.0.0"

logger = logging.getLogger(__name__)
__author__ = "AI-Swarm"
__description__ = "RAG Security Toolkit for Phase 23"

# rag_acl (P23-T1)
from .rag_acl import (
    Action,
    Effect,
    Subject,
    Resource,
    PolicyRule,
    AccessDecision,
    AuditEntry,
    RAGAccessControl,
    create_subject,
    create_resource,
)

# pii_scrubber (P23-T2)
from .pii_scrubber import (
    PIIEntityType,
    RedactionStrategy,
    PIIFinding,
    ScrubResult,
    CustomRecognizer,
    PIIScrubber,
    quick_scrub,
    download_spacy_models,
)

# inversion_defense (P23-T4)
from .inversion_defense import (
    DefenseStrategy,
    AccessLevel,
    EmbeddingMetadata,
    ProtectedEmbedding,
    AccessContext,
    VerificationResult,
    InversionDefense,
    quick_protect,
    calculate_dp_noise_scale,
)

# poisoning_detection (P23-T5)
from .poisoning_detection import (
    DetectionMethod,
    ThreatLevel,
    DetectionConfig,
    AnomalyResult,
    QuarantineEntry,
    TrainingStats,
    PoisoningDetector,
    quick_detect,
    compute_mahalanobis_distance,
    compute_cosine_anomaly_scores,
)

# tenant_isolation (P23-T6)
from .tenant_isolation import (
    IsolationLevel,
    VectorDBType,
    TenantConfig,
    TenantNamespace,
    ScopedQuery,
    TenantIsolation,
    create_isolation,
)

# ephemeral_index (P23-T7)
from .ephemeral_index import (
    IndexBackend,
    DistanceMetric,
    IndexConfig,
    VectorEntry,
    SearchResult,
    IndexStats,
    EphemeralIndex,
    create_index,
    SessionIndex,
)

# provenance_signing (P23-T8)
from .provenance_signing import (
    SignatureAlgorithm,
    SignatureFormat,
    TrustPolicy,
    SigningKey,
    SignedPayload,
    VerificationResult,
    ProvenanceRecord,
    ProvenanceSigner,
    quick_sign,
    quick_verify,
    canonicalize_json,
    compute_payload_hash,
)

# Public API
__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__description__",
    
    # rag_acl (P23-T1)
    "Action",
    "Effect",
    "Subject",
    "Resource",
    "PolicyRule",
    "AccessDecision",
    "AuditEntry",
    "RAGAccessControl",
    "create_subject",
    "create_resource",
    
    # pii_scrubber (P23-T2)
    "PIIEntityType",
    "RedactionStrategy",
    "PIIFinding",
    "ScrubResult",
    "CustomRecognizer",
    "PIIScrubber",
    "quick_scrub",
    "download_spacy_models",
    
    # inversion_defense (P23-T4)
    "DefenseStrategy",
    "AccessLevel",
    "EmbeddingMetadata",
    "ProtectedEmbedding",
    "AccessContext",
    "VerificationResult",
    "InversionDefense",
    "quick_protect",
    "calculate_dp_noise_scale",
    
    # poisoning_detection (P23-T5)
    "DetectionMethod",
    "ThreatLevel",
    "DetectionConfig",
    "AnomalyResult",
    "QuarantineEntry",
    "TrainingStats",
    "PoisoningDetector",
    "quick_detect",
    "compute_mahalanobis_distance",
    "compute_cosine_anomaly_scores",
    
    # tenant_isolation (P23-T6)
    "IsolationLevel",
    "VectorDBType",
    "TenantConfig",
    "TenantNamespace",
    "ScopedQuery",
    "TenantIsolation",
    "create_isolation",
    
    # ephemeral_index (P23-T7)
    "IndexBackend",
    "DistanceMetric",
    "IndexConfig",
    "VectorEntry",
    "SearchResult",
    "IndexStats",
    "EphemeralIndex",
    "create_index",
    "SessionIndex",
    
    # provenance_signing (P23-T8)
    "SignatureAlgorithm",
    "SignatureFormat",
    "TrustPolicy",
    "SigningKey",
    "SignedPayload",
    "VerificationResult as ProvenanceVerificationResult",  # Alias to avoid conflict
    "ProvenanceRecord",
    "ProvenanceSigner",
    "quick_sign",
    "quick_verify",
    "canonicalize_json",
    "compute_payload_hash",
]

# Module groups for easy importing
RAG_ACL = [
    "Action", "Effect", "Subject", "Resource", "PolicyRule",
    "AccessDecision", "AuditEntry", "RAGAccessControl",
    "create_subject", "create_resource",
]

PII_SCRUBBER = [
    "PIIEntityType", "RedactionStrategy", "PIIFinding", "ScrubResult",
    "CustomRecognizer", "PIIScrubber", "quick_scrub", "download_spacy_models",
]

INVERSION_DEFENSE = [
    "DefenseStrategy", "AccessLevel", "EmbeddingMetadata", "ProtectedEmbedding",
    "AccessContext", "VerificationResult", "InversionDefense",
    "quick_protect", "calculate_dp_noise_scale",
]

POISONING_DETECTION = [
    "DetectionMethod", "ThreatLevel", "DetectionConfig", "AnomalyResult",
    "QuarantineEntry", "TrainingStats", "PoisoningDetector",
    "quick_detect", "compute_mahalanobis_distance", "compute_cosine_anomaly_scores",
]

TENANT_ISOLATION = [
    "IsolationLevel", "VectorDBType", "TenantConfig", "TenantNamespace",
    "ScopedQuery", "TenantIsolation", "create_isolation",
]

EPHEMERAL_INDEX = [
    "IndexBackend", "DistanceMetric", "IndexConfig", "VectorEntry",
    "SearchResult", "IndexStats", "EphemeralIndex", "create_index", "SessionIndex",
]

PROVENANCE_SIGNING = [
    "SignatureAlgorithm", "SignatureFormat", "TrustPolicy", "SigningKey",
    "SignedPayload", "ProvenanceVerificationResult", "ProvenanceRecord",
    "ProvenanceSigner", "quick_sign", "quick_verify",
    "canonicalize_json", "compute_payload_hash",
]

# All modules
MODULES = {
    "rag_acl": RAG_ACL,
    "pii_scrubber": PII_SCRUBBER,
    "inversion_defense": INVERSION_DEFENSE,
    "poisoning_detection": POISONING_DETECTION,
    "tenant_isolation": TENANT_ISOLATION,
    "ephemeral_index": EPHEMERAL_INDEX,
    "provenance_signing": PROVENANCE_SIGNING,
}


def get_module_exports(module_name: str) -> list[str]:
    """Get exported names for a module."""
    return MODULES.get(module_name, [])


def list_modules() -> list[str]:
    """List all available modules."""
    return list(MODULES.keys())


# Convenience: create a full security pipeline
def create_security_pipeline(
    enable_acl: bool = True,
    enable_pii: bool = True,
    enable_inversion: bool = True,
    enable_poisoning: bool = True,
    enable_tenant: bool = True,
    enable_ephemeral: bool = True,
    enable_provenance: bool = True,
    skip_missing_deps: bool = True,
    **kwargs,
) -> dict[str, Any]:
    """
    Create a configured security pipeline with all enabled components.
    
    Args:
        enable_*: Whether to include each component
        skip_missing_deps: If True, skip components with missing dependencies
        **kwargs: Per-component configuration dicts
        
    Returns dict with initialized components.
    """
    pipeline = {}
    
    if enable_acl:
        pipeline["acl"] = RAGAccessControl(**kwargs.get("acl", {}))
    
    if enable_pii:
        pipeline["pii"] = PIIScrubber(**kwargs.get("pii", {}))
    
    if enable_inversion:
        pipeline["inversion"] = InversionDefense(**kwargs.get("inversion", {}))
    
    if enable_poisoning:
        try:
            pipeline["poisoning"] = PoisoningDetector(**kwargs.get("poisoning", {}))
        except RuntimeError as e:
            if not skip_missing_deps:
                raise
            logger.warning(f"Skipping poisoning detector: {e}")
    
    if enable_tenant:
        pipeline["tenant"] = TenantIsolation(**kwargs.get("tenant", {}))
    
    if enable_ephemeral:
        # Default to NUMPY_BRUTE if no backend specified and FAISS not available
        ephemeral_config = kwargs.get("ephemeral", {})
        if "backend" not in ephemeral_config:
            ephemeral_config = {**ephemeral_config, "backend": IndexBackend.NUMPY_BRUTE}
        try:
            pipeline["ephemeral"] = EphemeralIndex(**ephemeral_config)
        except RuntimeError as e:
            if not skip_missing_deps:
                raise
            logger.warning(f"Skipping ephemeral index: {e}")
    
    if enable_provenance:
        pipeline["provenance"] = ProvenanceSigner(**kwargs.get("provenance", {}))
    
    return pipeline
