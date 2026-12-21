"""
Phase 24 Sandbox Security Package

Provides security layers for sandbox execution:
- Risk tiering for tool actions (P24-T4)
- Command AST parsing with injection detection (P24-T6)
- Circuit breaker with rate limiting, budget, loop detection (P24-T7)
- MCP binary signing with cosign/sigstore (P24-T8)
"""

# Risk Tiering (P24-T4)
from .risk_tiering import (
    RiskTier,
    EscalationStep,
    RiskAssessment,
    RiskTiering,
    quick_tier,
    quick_requires_approval,
)

# AST Parser (P24-T6)
from .ast_parser import (
    NodeType,
    ASTNode,
    ParseResult,
    CommandASTParser,
    parse_command,
    is_command_safe,
    sanitize_command,
)

# Circuit Breaker (P24-T7)
from .circuit_breaker import (
    CircuitState,
    TokenBucket,
    BudgetTracker,
    LoopDetector,
    CircuitBreakerStatus,
    CircuitBreaker,
    CircuitBreakerOpenError,
    create_circuit_breaker,
)

# MCP Signing (P24-T8)
from .mcp_signing import (
    Signature,
    HashPin,
    RugPullChange,
    Manifest,
    MCPSigner,
    create_signer,
    quick_sign,
    quick_verify,
    quick_pin,
)

__all__ = [
    # Risk Tiering
    "RiskTier",
    "EscalationStep",
    "RiskAssessment",
    "RiskTiering",
    "quick_tier",
    "quick_requires_approval",
    
    # AST Parser
    "NodeType",
    "ASTNode",
    "ParseResult",
    "CommandASTParser",
    "parse_command",
    "is_command_safe",
    "sanitize_command",
    
    # Circuit Breaker
    "CircuitState",
    "TokenBucket",
    "BudgetTracker",
    "LoopDetector",
    "CircuitBreakerStatus",
    "CircuitBreaker",
    "CircuitBreakerOpenError",
    "create_circuit_breaker",
    
    # MCP Signing
    "Signature",
    "HashPin",
    "RugPullChange",
    "Manifest",
    "MCPSigner",
    "create_signer",
    "quick_sign",
    "quick_verify",
    "quick_pin",
    
    # Package
    "__version__",
    "create_security_stack",
]

__version__ = "1.0.0"
__author__ = "AI-swarm Team"

# Convenience: create a full security stack
def create_security_stack(
    risk_tiering_config: dict = None,
    ast_parser_config: dict = None,
    circuit_breaker_config: dict = None,
    mcp_signer_config: dict = None
) -> dict:
    """
    Create a complete security stack with all components.
    
    Returns dict with all initialized components.
    """
    return {
        "risk_tiering": RiskTiering(**(risk_tiering_config or {})),
        "ast_parser": CommandASTParser(**(ast_parser_config or {})),
        "circuit_breaker": CircuitBreaker(**(circuit_breaker_config or {})),
        "mcp_signer": MCPSigner(**(mcp_signer_config or {})),
    }