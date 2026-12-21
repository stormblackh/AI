"""
Phase 34: MCP & Multi-Agent Protocol Deep Security
===================================================

This package provides security primitives for MCP (Model Context Protocol)
and A2A (Agent-to-Agent) communications.

Modules:
- mcp_tool_integrity: Tool integrity verification (SRI hashes, in-toto layouts)
- confused_deputy: Confused deputy defense (token binding, context isolation)
- oauth_pkce_mcp: OAuth 2.1 + PKCE for MCP authentication
- jsonrpc_validation: JSON-RPC 2.0 validation with strict schemas
- a2a_crypto_signing: A2A cryptographic operations (Ed25519, JWT, mTLS, JWS)

Dependencies:
- cryptography: Cryptographic primitives
- jwt: JSON Web Tokens
- jsonschema: JSON Schema validation
- in-toto: Supply chain integrity (optional)

Version: 34.0.0
"""

from .mcp_tool_integrity import (
    MCPToolIntegrity,
    ToolManifest,
    InTotoLink,
    InTotoLayout,
    compute_sri_hash,
    verify_sri_hash,
)

from .confused_deputy import (
    ConfusedDeputyDefense,
    BoundToken,
    IsolatedContext,
)

from .oauth_pkce_mcp import (
    OAuthPKCEMCP,
    ClientRegistration,
    AuthorizationRequest,
    TokenResponse,
    PKCEChallenge,
    OAuthError,
    TokenType,
    generate_pkce_pair,
    verify_pkce_pair,
)

from .jsonrpc_validation import (
    JSONRPCValidator,
    ValidationResult,
    RateLimitConfig,
    validate_jsonrpc_request,
    validate_jsonrpc_response,
    sanitize_jsonrpc_request,
    JSONRPC_REQUEST_SCHEMA,
    JSONRPC_RESPONSE_SCHEMA,
    JSONRPC_NOTIFICATION_SCHEMA,
)

from .a2a_crypto_signing import (
    A2ACrypto,
    KeyPair,
    JWSMessage,
    EncryptedMessage,
    TLSConfig,
    KeyType,
    generate_ed25519_keypair,
    sign_message,
    verify_message,
)

__all__ = [
    # mcp_tool_integrity
    "MCPToolIntegrity",
    "ToolManifest",
    "InTotoLink",
    "InTotoLayout",
    "compute_sri_hash",
    "verify_sri_hash",
    
    # confused_deputy
    "ConfusedDeputyDefense",
    "BoundToken",
    "IsolatedContext",
    
    # oauth_pkce_mcp
    "OAuthPKCEMCP",
    "ClientRegistration",
    "AuthorizationRequest",
    "TokenResponse",
    "PKCEChallenge",
    "OAuthError",
    "TokenType",
    "generate_pkce_pair",
    "verify_pkce_pair",
    
    # jsonrpc_validation
    "JSONRPCValidator",
    "ValidationResult",
    "RateLimitConfig",
    "validate_jsonrpc_request",
    "validate_jsonrpc_response",
    "sanitize_jsonrpc_request",
    "JSONRPC_REQUEST_SCHEMA",
    "JSONRPC_RESPONSE_SCHEMA",
    "JSONRPC_NOTIFICATION_SCHEMA",
    
    # a2a_crypto_signing
    "A2ACrypto",
    "KeyPair",
    "JWSMessage",
    "EncryptedMessage",
    "TLSConfig",
    "KeyType",
    "generate_ed25519_keypair",
    "sign_message",
    "verify_message",
]

__version__ = "34.0.0"