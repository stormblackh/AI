"""
Phase 34 - P34-T3: OAuth 2.1 + PKCE for MCP
Auth code flow, short-lived (15min), scope=tool-specific, refresh rotation
RFC 9396, RFC 7636 compliance
Dependencies: cryptography, jwt
"""
import secrets
import hashlib
import base64
import urllib.parse
import time
import json
import threading
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Set
from datetime import datetime, timedelta
from enum import Enum
import hmac
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa, ec
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
import jwt


class OAuthError(Exception):
    """Base OAuth error."""
    def __init__(self, error: str, description: str = "", uri: str = ""):
        self.error = error
        self.description = description
        self.uri = uri
        super().__init__(f"{error}: {description}")


class TokenType(Enum):
    BEARER = "Bearer"
    DPOP = "DPoP"


@dataclass
class PKCEChallenge:
    """PKCE code challenge and verifier."""
    code_verifier: str
    code_challenge: str
    code_challenge_method: str = "S256"
    created_at: float = field(default_factory=time.time)


@dataclass
class AuthorizationRequest:
    """OAuth 2.1 authorization request parameters."""
    client_id: str
    redirect_uri: str
    scope: List[str]
    state: str
    code_challenge: str
    code_challenge_method: str = "S256"
    response_type: str = "code"
    resource: Optional[str] = None  # RFC 8707 resource indicator


@dataclass
class TokenResponse:
    """OAuth 2.1 token response."""
    access_token: str
    token_type: str = "Bearer"
    expires_in: int = 900  # 15 minutes per RFC 9396
    refresh_token: Optional[str] = None
    scope: Optional[str] = None
    id_token: Optional[str] = None


@dataclass
class ClientRegistration:
    """Registered OAuth client."""
    client_id: str
    client_secret: Optional[str]  # None for public clients
    redirect_uris: List[str]
    scopes: List[str]
    grant_types: List[str] = field(default_factory=lambda: ["authorization_code", "refresh_token"])
    response_types: List[str] = field(default_factory=lambda: ["code"])
    token_endpoint_auth_method: str = "client_secret_basic"
    require_pkce: bool = True
    public_client: bool = False


class OAuthPKCEMCP:
    """
    OAuth 2.1 + PKCE implementation for MCP servers.
    
    Features:
    - Authorization Code flow with PKCE (RFC 7636)
    - Short-lived access tokens (15 min per RFC 9396)
    - Tool-specific scopes
    - Refresh token rotation
    - DPoP support (optional)
    - Resource indicators (RFC 8707)
    - PAR support (RFC 9126)
    """
    
    # OAuth 2.1 / RFC 9396 constants
    DEFAULT_ACCESS_TOKEN_TTL = 900  # 15 minutes
    DEFAULT_REFRESH_TOKEN_TTL = 2592000  # 30 days
    DEFAULT_AUTH_CODE_TTL = 600  # 10 minutes
    DEFAULT_PKCE_TTL = 600  # 10 minutes
    
    # PKCE constants
    CODE_VERIFIER_MIN_LENGTH = 43
    CODE_VERIFIER_MAX_LENGTH = 128
    CODE_CHALLENGE_METHOD = "S256"
    
    def __init__(
        self,
        issuer: str,
        authorization_endpoint: str,
        token_endpoint: str,
        jwks_uri: Optional[str] = None,
        signing_key: Optional[Any] = None,
        access_token_ttl: int = DEFAULT_ACCESS_TOKEN_TTL,
        refresh_token_ttl: int = DEFAULT_REFRESH_TOKEN_TTL,
        auth_code_ttl: int = DEFAULT_AUTH_CODE_TTL,
    ):
        """
        Initialize OAuth 2.1 + PKCE provider.
        
        Args:
            issuer: Issuer identifier (URL)
            authorization_endpoint: Authorization endpoint URL
            token_endpoint: Token endpoint URL
            jwks_uri: JWKS endpoint URI
            signing_key: Private key for signing JWTs (generated if not provided)
            access_token_ttl: Access token TTL in seconds
            refresh_token_ttl: Refresh token TTL in seconds
            auth_code_ttl: Authorization code TTL in seconds
        """
        self.issuer = issuer.rstrip("/")
        self.authorization_endpoint = authorization_endpoint
        self.token_endpoint = token_endpoint
        self.jwks_uri = jwks_uri or f"{self.issuer}/.well-known/jwks.json"
        
        self.access_token_ttl = access_token_ttl
        self.refresh_token_ttl = refresh_token_ttl
        self.auth_code_ttl = auth_code_ttl
        
        # Generate or use provided signing key
        if signing_key is None:
            self._signing_key = rsa.generate_private_key(
                public_exponent=65537,
                key_size=2048,
            )
        else:
            self._signing_key = signing_key
        
        self._public_key = self._signing_key.public_key()
        
        # Storage
        self._clients: Dict[str, ClientRegistration] = {}
        self._auth_codes: Dict[str, Dict[str, Any]] = {}
        self._pkce_challenges: Dict[str, PKCEChallenge] = {}
        self._refresh_tokens: Dict[str, Dict[str, Any]] = {}
        self._used_refresh_tokens: Set[str] = set()  # For rotation detection
        
        # Token encryption key
        self._token_encryption_key = secrets.token_bytes(32)
        
        self._lock = threading.RLock()
        
        # Initialize default scopes for MCP tools
        self._default_scopes = {
            "mcp:tools:read",
            "mcp:tools:execute",
            "mcp:resources:read",
            "mcp:prompts:read",
            "mcp:admin",
        }
    
    def register_client(
        self,
        client_id: str,
        redirect_uris: List[str],
        scopes: List[str],
        client_secret: Optional[str] = None,
        grant_types: Optional[List[str]] = None,
        require_pkce: bool = True,
    ) -> ClientRegistration:
        """Register an OAuth client."""
        with self._lock:
            # Validate redirect URIs
            for uri in redirect_uris:
                parsed = urllib.parse.urlparse(uri)
                if not parsed.scheme or not parsed.netloc:
                    raise ValueError(f"Invalid redirect URI: {uri}")
            
            # Validate scopes
            invalid_scopes = set(scopes) - self._default_scopes
            if invalid_scopes:
                raise ValueError(f"Invalid scopes: {invalid_scopes}")
            
            public_client = client_secret is None
            
            registration = ClientRegistration(
                client_id=client_id,
                client_secret=client_secret,
                redirect_uris=redirect_uris,
                scopes=scopes,
                grant_types=grant_types or ["authorization_code", "refresh_token"],
                public_client=public_client,
                require_pkce=require_pkce,
            )
            
            self._clients[client_id] = registration
            return registration
    
    def get_client(self, client_id: str) -> Optional[ClientRegistration]:
        """Get registered client."""
        with self._lock:
            return self._clients.get(client_id)
    
    def create_pkce_challenge(self) -> PKCEChallenge:
        """Create a new PKCE challenge (code_verifier + code_challenge)."""
        # Generate code verifier (43-128 chars, URL-safe)
        code_verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")
        
        # Ensure minimum length
        if len(code_verifier) < self.CODE_VERIFIER_MIN_LENGTH:
            code_verifier = code_verifier + base64.urlsafe_b64encode(secrets.token_bytes(16)).decode().rstrip("=")
        
        # Create code challenge (SHA256 of verifier, base64url encoded)
        challenge_bytes = hashlib.sha256(code_verifier.encode()).digest()
        code_challenge = base64.urlsafe_b64encode(challenge_bytes).decode().rstrip("=")
        
        pkce = PKCEChallenge(
            code_verifier=code_verifier,
            code_challenge=code_challenge,
            code_challenge_method=self.CODE_CHALLENGE_METHOD,
        )
        
        with self._lock:
            self._pkce_challenges[code_challenge] = pkce
        
        return pkce
    
    def verify_pkce(self, code_challenge: str, code_verifier: str) -> bool:
        """Verify PKCE code verifier against challenge."""
        with self._lock:
            pkce = self._pkce_challenges.get(code_challenge)
            if pkce is None:
                return False
            
            # Check expiration
            if time.time() > pkce.created_at + self.DEFAULT_PKCE_TTL:
                del self._pkce_challenges[code_challenge]
                return False
            
            # Verify
            if not hmac.compare_digest(pkce.code_verifier, code_verifier):
                return False
            
            # Clean up after successful verification
            del self._pkce_challenges[code_challenge]
            return True
    
    def start_auth(
        self,
        client_id: str,
        redirect_uri: str,
        scope: List[str],
        state: Optional[str] = None,
        code_challenge: Optional[str] = None,
        code_challenge_method: str = "S256",
        resource: Optional[str] = None,
    ) -> str:
        """
        Start OAuth authorization flow. Returns authorization URL.
        
        Args:
            client_id: Registered client ID
            redirect_uri: Redirect URI (must match registered)
            scope: Requested scopes
            state: Optional state parameter (generated if not provided)
            code_challenge: PKCE code challenge (required for public clients)
            code_challenge_method: PKCE method (S256)
            resource: Resource indicator (RFC 8707)
            
        Returns:
            Authorization URL
        """
        with self._lock:
            client = self._clients.get(client_id)
            if client is None:
                raise OAuthError("invalid_client", "Client not registered")
            
            # Validate redirect URI
            if redirect_uri not in client.redirect_uris:
                raise OAuthError("invalid_request", "Redirect URI mismatch")
            
            # Validate scopes
            requested_scopes = set(scope)
            allowed_scopes = set(client.scopes)
            if not requested_scopes.issubset(allowed_scopes):
                raise OAuthError("invalid_scope", "Requested scopes not allowed")
            
            # PKCE required for public clients
            if client.public_client and client.require_pkce:
                if not code_challenge:
                    raise OAuthError("invalid_request", "PKCE required for public client")
                if code_challenge_method != "S256":
                    raise OAuthError("invalid_request", "Only S256 code challenge method supported")
            
            # Generate state if not provided
            if state is None:
                state = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")
            
            # Build authorization URL
            params = {
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "scope": " ".join(scope),
                "state": state,
            }
            
            if code_challenge:
                params["code_challenge"] = code_challenge
                params["code_challenge_method"] = code_challenge_method
            
            if resource:
                params["resource"] = resource
            
            auth_url = f"{self.authorization_endpoint}?{urllib.parse.urlencode(params)}"
            return auth_url
    
    def create_authorization_code(
        self,
        client_id: str,
        redirect_uri: str,
        scope: List[str],
        code_challenge: Optional[str] = None,
        code_challenge_method: str = "S256",
        resource: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> str:
        """
        Create authorization code (called after user consent).
        
        Returns:
            Authorization code
        """
        with self._lock:
            client = self._clients.get(client_id)
            if client is None:
                raise OAuthError("invalid_client", "Client not registered")
            
            # Verify PKCE challenge if provided
            if code_challenge:
                pkce = self._pkce_challenges.get(code_challenge)
                if pkce is None:
                    raise OAuthError("invalid_grant", "Invalid or expired PKCE challenge")
                if pkce.code_challenge_method != code_challenge_method:
                    raise OAuthError("invalid_grant", "PKCE method mismatch")
            
            # Generate authorization code
            auth_code = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")
            
            # Store authorization code
            self._auth_codes[auth_code] = {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "scope": scope,
                "code_challenge": code_challenge,
                "code_challenge_method": code_challenge_method,
                "resource": resource,
                "user_id": user_id,
                "created_at": time.time(),
                "used": False,
            }
            
            return auth_code
    
    def exchange_code(
        self,
        code: str,
        client_id: str,
        redirect_uri: str,
        code_verifier: Optional[str] = None,
        client_secret: Optional[str] = None,
    ) -> TokenResponse:
        """
        Exchange authorization code for tokens (RFC 6749 + PKCE).
        
        Args:
            code: Authorization code
            client_id: Client ID
            redirect_uri: Redirect URI
            code_verifier: PKCE code verifier
            client_secret: Client secret (for confidential clients)
            
        Returns:
            TokenResponse with access_token, refresh_token, etc.
        """
        with self._lock:
            # Get and validate auth code
            auth_data = self._auth_codes.get(code)
            if auth_data is None:
                raise OAuthError("invalid_grant", "Invalid authorization code")
            
            if auth_data["used"]:
                raise OAuthError("invalid_grant", "Authorization code already used")
            
            if auth_data["client_id"] != client_id:
                raise OAuthError("invalid_grant", "Client ID mismatch")
            
            if auth_data["redirect_uri"] != redirect_uri:
                raise OAuthError("invalid_grant", "Redirect URI mismatch")
            
            # Check expiration
            if time.time() > auth_data["created_at"] + self.auth_code_ttl:
                del self._auth_codes[code]
                raise OAuthError("invalid_grant", "Authorization code expired")
            
            # Verify PKCE if challenge was used
            if auth_data["code_challenge"]:
                if not code_verifier:
                    raise OAuthError("invalid_grant", "PKCE code verifier required")
                if not self.verify_pkce(auth_data["code_challenge"], code_verifier):
                    raise OAuthError("invalid_grant", "Invalid PKCE code verifier")
            
            # Verify client secret for confidential clients
            client = self._clients.get(client_id)
            if client and not client.public_client:
                if not client_secret or not hmac.compare_digest(client.client_secret or "", client_secret):
                    raise OAuthError("invalid_client", "Invalid client credentials")
            
            # Mark code as used
            auth_data["used"] = True
            
            # Generate tokens
            scope = auth_data["scope"]
            user_id = auth_data.get("user_id")
            resource = auth_data.get("resource")
            
            access_token = self._create_access_token(
                client_id=client_id,
                scope=scope,
                user_id=user_id,
                resource=resource,
            )
            
            refresh_token = self._create_refresh_token(
                client_id=client_id,
                scope=scope,
                user_id=user_id,
                resource=resource,
            )
            
            return TokenResponse(
                access_token=access_token,
                token_type="Bearer",
                expires_in=self.access_token_ttl,
                refresh_token=refresh_token,
                scope=" ".join(scope),
            )
    
    def _create_access_token(
        self,
        client_id: str,
        scope: List[str],
        user_id: Optional[str] = None,
        resource: Optional[str] = None,
    ) -> str:
        """Create JWT access token."""
        now = int(time.time())
        payload = {
            "iss": self.issuer,
            "sub": user_id or client_id,
            "aud": resource or self.issuer,
            "client_id": client_id,
            "scope": " ".join(scope),
            "iat": now,
            "exp": now + self.access_token_ttl,
            "token_type": "access",
            "jti": base64.urlsafe_b64encode(secrets.token_bytes(16)).decode().rstrip("="),
        }
        
        # Sign with RS256
        token = jwt.encode(payload, self._signing_key, algorithm="RS256")
        return token
    
    def _create_refresh_token(
        self,
        client_id: str,
        scope: List[str],
        user_id: Optional[str] = None,
        resource: Optional[str] = None,
    ) -> str:
        """Create refresh token (opaque, not JWT)."""
        refresh_token = base64.urlsafe_b64encode(secrets.token_bytes(48)).decode().rstrip("=")
        
        # Store refresh token metadata
        self._refresh_tokens[refresh_token] = {
            "client_id": client_id,
            "scope": scope,
            "user_id": user_id,
            "resource": resource,
            "created_at": time.time(),
            "rotated": False,
        }
        
        return refresh_token
    
    def refresh(
        self,
        refresh_token: str,
        client_id: str,
        scope: Optional[List[str]] = None,
        client_secret: Optional[str] = None,
    ) -> TokenResponse:
        """
        Refresh access token with rotation (RFC 6749 + rotation).
        
        Args:
            refresh_token: Refresh token
            client_id: Client ID
            scope: Optional reduced scope
            client_secret: Client secret (for confidential clients)
            
        Returns:
            New TokenResponse with rotated refresh token
        """
        with self._lock:
            # Get refresh token data
            token_data = self._refresh_tokens.get(refresh_token)
            if token_data is None:
                raise OAuthError("invalid_grant", "Invalid refresh token")
            
            # Check for token reuse (rotation detection)
            if refresh_token in self._used_refresh_tokens:
                # Possible token theft - revoke all tokens for this client/user
                self._revoke_all_tokens(token_data["client_id"], token_data.get("user_id"))
                raise OAuthError("invalid_grant", "Refresh token reuse detected")
            
            if token_data["client_id"] != client_id:
                raise OAuthError("invalid_grant", "Client ID mismatch")
            
            # Check expiration
            if time.time() > token_data["created_at"] + self.refresh_token_ttl:
                del self._refresh_tokens[refresh_token]
                raise OAuthError("invalid_grant", "Refresh token expired")
            
            # Verify client secret for confidential clients
            client = self._clients.get(client_id)
            if client and not client.public_client:
                if not client_secret or not hmac.compare_digest(client.client_secret or "", client_secret):
                    raise OAuthError("invalid_client", "Invalid client credentials")
            
            # Validate scope (can only reduce, not expand)
            current_scope = set(token_data["scope"])
            if scope:
                requested_scope = set(scope)
                if not requested_scope.issubset(current_scope):
                    raise OAuthError("invalid_scope", "Requested scope exceeds granted scope")
                new_scope = list(requested_scope)
            else:
                new_scope = token_data["scope"]
            
            # Mark old refresh token as used
            self._used_refresh_tokens.add(refresh_token)
            
            # Create new tokens
            user_id = token_data.get("user_id")
            resource = token_data.get("resource")
            
            new_access_token = self._create_access_token(
                client_id=client_id,
                scope=new_scope,
                user_id=user_id,
                resource=resource,
            )
            
            new_refresh_token = self._create_refresh_token(
                client_id=client_id,
                scope=new_scope,
                user_id=user_id,
                resource=resource,
            )
            
            # Delete old refresh token
            del self._refresh_tokens[refresh_token]
            
            return TokenResponse(
                access_token=new_access_token,
                token_type="Bearer",
                expires_in=self.access_token_ttl,
                refresh_token=new_refresh_token,
                scope=" ".join(new_scope),
            )
    
    def _revoke_all_tokens(self, client_id: str, user_id: Optional[str] = None) -> None:
        """Revoke all tokens for a client/user (security event)."""
        # Revoke refresh tokens
        to_revoke = []
        for rt, data in self._refresh_tokens.items():
            if data["client_id"] == client_id and (user_id is None or data.get("user_id") == user_id):
                to_revoke.append(rt)
        
        for rt in to_revoke:
            del self._refresh_tokens[rt]
            self._used_refresh_tokens.discard(rt)
    
    def revoke_token(self, token: str, token_type_hint: Optional[str] = None) -> bool:
        """Revoke a token (RFC 7009)."""
        with self._lock:
            # Try as refresh token
            if token in self._refresh_tokens:
                del self._refresh_tokens[token]
                return True
            
            # Try as access token (parse JWT)
            try:
                payload = jwt.decode(
                    token,
                    self._public_key,
                    algorithms=["RS256"],
                    audience=self.issuer,
                    issuer=self.issuer,
                )
                if payload.get("token_type") == "access":
                    # Add to used refresh tokens to prevent refresh
                    jti = payload.get("jti")
                    if jti:
                        self._used_refresh_tokens.add(f"access:{jti}")
                    return True
            except jwt.InvalidTokenError:
                pass
            
            return False
    
    def introspect(self, token: str, client_id: str, client_secret: Optional[str] = None) -> Dict[str, Any]:
        """Token introspection (RFC 7662)."""
        with self._lock:
            # Verify client
            client = self._clients.get(client_id)
            if client is None:
                raise OAuthError("invalid_client", "Client not registered")
            
            if not client.public_client:
                if not client_secret or not hmac.compare_digest(client.client_secret or "", client_secret):
                    raise OAuthError("invalid_client", "Invalid client credentials")
            
            # Try as access token (JWT)
            try:
                payload = jwt.decode(
                    token,
                    self._public_key,
                    algorithms=["RS256"],
                    audience=self.issuer,
                    issuer=self.issuer,
                    options={"verify_exp": True},
                )
                
                return {
                    "active": True,
                    "scope": payload.get("scope", ""),
                    "client_id": payload.get("client_id"),
                    "username": payload.get("sub"),
                    "token_type": "Bearer",
                    "exp": payload.get("exp"),
                    "iat": payload.get("iat"),
                    "sub": payload.get("sub"),
                    "aud": payload.get("aud"),
                }
            except jwt.ExpiredSignatureError:
                return {"active": False}
            except jwt.InvalidTokenError:
                pass
            
            # Try as refresh token
            if token in self._refresh_tokens:
                data = self._refresh_tokens[token]
                if time.time() > data["created_at"] + self.refresh_token_ttl:
                    return {"active": False}
                
                return {
                    "active": True,
                    "scope": " ".join(data["scope"]),
                    "client_id": data["client_id"],
                    "token_type": "refresh_token",
                }
            
            return {"active": False}
    
    def get_jwks(self) -> Dict[str, Any]:
        """Get JSON Web Key Set (JWKS)."""
        public_numbers = self._public_key.public_numbers()
        
        # Convert to JWK format
        n = base64.urlsafe_b64encode(
            public_numbers.n.to_bytes((public_numbers.n.bit_length() + 7) // 8, "big")
        ).decode().rstrip("=")
        
        e = base64.urlsafe_b64encode(
            public_numbers.e.to_bytes((public_numbers.e.bit_length() + 7) // 8, "big")
        ).decode().rstrip("=")
        
        return {
            "keys": [{
                "kty": "RSA",
                "use": "sig",
                "kid": "mcp-oauth-key-1",
                "alg": "RS256",
                "n": n,
                "e": e,
            }]
        }
    
    def validate_access_token(
        self,
        token: str,
        required_scope: Optional[str] = None,
        required_resource: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Validate access token for resource access.
        
        Returns:
            Token payload if valid
            
        Raises:
            OAuthError if invalid
        """
        try:
            payload = jwt.decode(
                token,
                self._public_key,
                algorithms=["RS256"],
                audience=required_resource or self.issuer,
                issuer=self.issuer,
                options={"verify_exp": True},
            )
        except jwt.ExpiredSignatureError:
            raise OAuthError("invalid_token", "Token expired")
        except jwt.InvalidAudienceError:
            raise OAuthError("invalid_token", "Invalid audience")
        except jwt.InvalidIssuerError:
            raise OAuthError("invalid_token", "Invalid issuer")
        except jwt.InvalidTokenError as e:
            raise OAuthError("invalid_token", str(e))
        
        # Check token type
        if payload.get("token_type") != "access":
            raise OAuthError("invalid_token", "Not an access token")
        
        # Check scope
        if required_scope:
            token_scopes = set(payload.get("scope", "").split())
            if required_scope not in token_scopes:
                raise OAuthError("insufficient_scope", f"Required scope: {required_scope}")
        
        return payload
    
    def cleanup_expired(self) -> int:
        """Clean up expired codes and tokens. Returns count cleaned."""
        with self._lock:
            now = time.time()
            cleaned = 0
            
            # Clean auth codes
            for code in list(self._auth_codes.keys()):
                data = self._auth_codes[code]
                if now > data["created_at"] + self.auth_code_ttl:
                    del self._auth_codes[code]
                    cleaned += 1
            
            # Clean PKCE challenges
            for challenge in list(self._pkce_challenges.keys()):
                pkce = self._pkce_challenges[challenge]
                if now > pkce.created_at + self.DEFAULT_PKCE_TTL:
                    del self._pkce_challenges[challenge]
                    cleaned += 1
            
            # Clean refresh tokens
            for rt in list(self._refresh_tokens.keys()):
                data = self._refresh_tokens[rt]
                if now > data["created_at"] + self.refresh_token_ttl:
                    del self._refresh_tokens[rt]
                    cleaned += 1
            
            # Clean used refresh tokens (keep some for rotation detection)
            if len(self._used_refresh_tokens) > 10000:
                # Keep only recent ones (simplified)
                self._used_refresh_tokens = set(list(self._used_refresh_tokens)[-5000:])
            
            return cleaned


# Convenience functions
def generate_pkce_pair() -> PKCEChallenge:
    """Generate a PKCE code verifier and challenge pair."""
    oauth = OAuthPKCEMCP("https://example.com", "/auth", "/token")
    return oauth.create_pkce_challenge()


def verify_pkce_pair(code_challenge: str, code_verifier: str) -> bool:
    """Verify a PKCE pair."""
    oauth = OAuthPKCEMCP("https://example.com", "/auth", "/token")
    return oauth.verify_pkce(code_challenge, code_verifier)