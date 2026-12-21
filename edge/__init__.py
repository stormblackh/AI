"""
Edge & Distributed AI Package

Phase 15: Edge & Distributed AI
- api_gateway: Multi-provider LLM gateway with load balancing, key rotation, fallbacks, budget tracking
- zdr_routing: Zero-Data-Retention enforcement router
"""

from .api_gateway import (
    APIGateway,
    ProviderConfig,
    ProviderType,
    ModelCapabilities,
    BudgetConfig,
    LoadBalancerStrategy,
    RequestLogEntry,
    create_gateway_from_env,
)

from .zdr_routing import (
    ZDRRouter,
    ZDRProviderConfig,
    RoutingRule,
    RoutingAction,
    DataClassification,
    ProviderCertification,
    AuditEntry,
    PIIDetector,
    DataClassifier,
    ContractVerifier,
    AuditLogger,
    create_zdr_router_from_defaults,
)

__all__ = [
    # API Gateway
    "APIGateway",
    "ProviderConfig",
    "ProviderType",
    "ModelCapabilities",
    "BudgetConfig",
    "LoadBalancerStrategy",
    "RequestLogEntry",
    "create_gateway_from_env",
    # ZDR Router
    "ZDRRouter",
    "ZDRProviderConfig",
    "RoutingRule",
    "RoutingAction",
    "DataClassification",
    "ProviderCertification",
    "AuditEntry",
    "PIIDetector",
    "DataClassifier",
    "ContractVerifier",
    "AuditLogger",
    "create_zdr_router_from_defaults",
]

__version__ = "1.0.0"