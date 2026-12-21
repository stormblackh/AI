"""
Phase 34 - P34-T5: A2A Crypto Signing
Ed25519 keypair per agent, JWT (ES256), mutual TLS, message signing (JWS), replay protection
Dependencies: cryptography, jwt
"""
import secrets
import time
import json
import base64
import hashlib
import hmac
import threading
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple, Union, Set
from datetime import datetime, timedelta
from enum import Enum
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, ec, rsa, padding
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.x509 import CertificateBuilder, NameAttribute, SubjectAlternativeName, DNSName
from cryptography.x509.oid import NameOID
import jwt


class KeyType(Enum):
    ED25519 = "Ed25519"
    ES256 = "ES256"  # ECDSA P-256 + SHA-256
    RS256 = "RS256"  # RSA + SHA-256


@dataclass
class KeyPair:
    """Cryptographic key pair."""
    key_type: KeyType
    private_key: Any
    public_key: Any
    key_id: str
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JWSMessage:
    """JWS (JSON Web Signature) message."""
    payload: Dict[str, Any]
    protected_header: Dict[str, Any]
    signature: str
    header: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EncryptedMessage:
    """Encrypted message envelope."""
    ciphertext: str
    nonce: str
    tag: str
    recipient_key_id: str
    sender_key_id: str
    algorithm: str = "A256GCM"
    timestamp: float = field(default_factory=time.time)


@dataclass
class TLSConfig:
    """Mutual TLS configuration."""
    cert: Any
    private_key: Any
    ca_cert: Optional[Any] = None
    verify_hostname: bool = True


class A2ACrypto:
    """
    Agent-to-Agent (A2A) cryptographic operations.
    
    Features:
    - Ed25519 keypair per agent (fast signing)
    - JWT with ES256 for tokens
    - Mutual TLS for transport security
    - JWS message signing
    - Replay protection with nonces/timestamps
    - Authenticated encryption (AES-GCM / ChaCha20-Poly1305)
    """
    
    # Replay protection
    DEFAULT_NONCE_TTL = 300  # 5 minutes
    DEFAULT_TIMESTAMP_SKEW = 60  # 1 minute clock skew tolerance
    MAX_NONCE_HISTORY = 10000
    
    def __init__(
        self,
        agent_id: str,
        default_key_type: KeyType = KeyType.ED25519,
        nonce_ttl: int = DEFAULT_NONCE_TTL,
        timestamp_skew: int = DEFAULT_TIMESTAMP_SKEW,
    ):
        """
        Initialize A2A crypto for an agent.
        
        Args:
            agent_id: Unique agent identifier
            default_key_type: Default key type for new keys
            nonce_ttl: Nonce validity period in seconds
            timestamp_skew: Allowed clock skew in seconds
        """
        self.agent_id = agent_id
        self.default_key_type = default_key_type
        self.nonce_ttl = nonce_ttl
        self.timestamp_skew = timestamp_skew
        
        # Key storage
        self._keys: Dict[str, KeyPair] = {}
        self._key_by_id: Dict[str, KeyPair] = {}
        
        # Replay protection
        self._used_nonces: Set[str] = set()
        self._nonce_timestamps: Dict[str, float] = {}
        self._nonce_lock = threading.Lock()
        
        # Known peer public keys
        self._peer_keys: Dict[str, Any] = {}  # peer_id -> public_key
        
        # TLS config
        self._tls_config: Optional[TLSConfig] = None
        
        # Statistics
        self._stats = {
            "signatures_created": 0,
            "signatures_verified": 0,
            "encryptions": 0,
            "decryptions": 0,
            "replay_blocked": 0,
            "tls_handshakes": 0,
        }
        self._stats_lock = threading.Lock()
        
        # Generate default key pair
        self.generate_keypair(key_type=default_key_type, key_id="default")
    
    def generate_keypair(
        self,
        key_type: KeyType = KeyType.ED25519,
        key_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> KeyPair:
        """
        Generate a new cryptographic key pair.
        
        Args:
            key_type: Type of key to generate
            key_id: Optional key identifier (generated if not provided)
            metadata: Optional metadata
            
        Returns:
            KeyPair object
        """
        if key_id is None:
            key_id = f"{key_type.value.lower()}-{secrets.token_urlsafe(8)}"
        
        if key_id in self._key_by_id:
            raise ValueError(f"Key ID already exists: {key_id}")
        
        if key_type == KeyType.ED25519:
            private_key = ed25519.Ed25519PrivateKey.generate()
            public_key = private_key.public_key()
        elif key_type == KeyType.ES256:
            private_key = ec.generate_private_key(ec.SECP256R1())
            public_key = private_key.public_key()
        elif key_type == KeyType.RS256:
            private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            public_key = private_key.public_key()
        else:
            raise ValueError(f"Unsupported key type: {key_type}")
        
        keypair = KeyPair(
            key_type=key_type,
            private_key=private_key,
            public_key=public_key,
            key_id=key_id,
            metadata=metadata or {},
        )
        
        self._keys[key_id] = keypair
        self._key_by_id[key_id] = keypair
        
        return keypair
    
    def get_keypair(self, key_id: str) -> Optional[KeyPair]:
        """Get key pair by ID."""
        return self._key_by_id.get(key_id)
    
    def get_default_keypair(self) -> KeyPair:
        """Get default key pair."""
        return self._key_by_id["default"]
    
    def export_public_key(self, key_id: str = "default") -> bytes:
        """Export public key in PEM format."""
        keypair = self.get_keypair(key_id)
        if keypair is None:
            raise ValueError(f"Key not found: {key_id}")
        
        return keypair.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    
    def export_private_key(
        self,
        key_id: str = "default",
        password: Optional[bytes] = None,
    ) -> bytes:
        """Export private key in PEM format (encrypted if password provided)."""
        keypair = self.get_keypair(key_id)
        if keypair is None:
            raise ValueError(f"Key not found: {key_id}")
        
        encryption = serialization.BestAvailableEncryption(password) if password else serialization.NoEncryption()
        
        return keypair.private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=encryption,
        )
    
    def import_peer_key(self, peer_id: str, public_key_pem: bytes) -> None:
        """Import a peer's public key."""
        public_key = serialization.load_pem_public_key(public_key_pem)
        self._peer_keys[peer_id] = public_key
    
    def get_peer_key(self, peer_id: str) -> Optional[Any]:
        """Get peer's public key."""
        return self._peer_keys.get(peer_id)
    
    # ==================== Signing (JWS) ====================
    
    def sign(
        self,
        message: Union[Dict[str, Any], bytes, str],
        key_id: str = "default",
        protected_header: Optional[Dict[str, Any]] = None,
        unprotected_header: Optional[Dict[str, Any]] = None,
    ) -> JWSMessage:
        """
        Sign a message using JWS (RFC 7515).
        
        Args:
            message: Message to sign (dict, bytes, or string)
            key_id: Key ID to use for signing
            protected_header: Protected JWS header
            unprotected_header: Unprotected JWS header
            
        Returns:
            JWSMessage with signature
        """
        keypair = self.get_keypair(key_id)
        if keypair is None:
            raise ValueError(f"Key not found: {key_id}")
        
        # Prepare payload
        if isinstance(message, dict):
            payload_bytes = json.dumps(message, separators=(",", ":"), sort_keys=True).encode()
        elif isinstance(message, str):
            payload_bytes = message.encode()
        else:
            payload_bytes = message
        
        # Build protected header
        protected = {
            "alg": self._get_jws_alg(keypair.key_type),
            "kid": key_id,
            "typ": "JWS",
            "iat": int(time.time()),
        }
        if protected_header:
            protected.update(protected_header)
        
        protected_b64 = base64.urlsafe_b64encode(
            json.dumps(protected, separators=(",", ":"), sort_keys=True).encode()
        ).decode().rstrip("=")
        
        payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode().rstrip("=")
        
        signing_input = f"{protected_b64}.{payload_b64}"
        
        # Sign
        if keypair.key_type == KeyType.ED25519:
            signature = keypair.private_key.sign(signing_input.encode())
        elif keypair.key_type == KeyType.ES256:
            signature = keypair.private_key.sign(
                signing_input.encode(),
                ec.ECDSA(hashes.SHA256()),
            )
            # Convert DER to raw r||s format for JWS
            signature = self._der_to_raw_signature(signature)
        elif keypair.key_type == KeyType.RS256:
            signature = keypair.private_key.sign(
                signing_input.encode(),
                padding.PKCS1v15(),
                hashes.SHA256(),
            )
        else:
            raise ValueError(f"Unsupported key type for signing: {keypair.key_type}")
        
        signature_b64 = base64.urlsafe_b64encode(signature).decode().rstrip("=")
        
        jws = JWSMessage(
            payload=message if isinstance(message, dict) else {"data": base64.b64encode(payload_bytes).decode()},
            protected_header=protected,
            signature=signature_b64,
            header=unprotected_header or {},
        )
        
        with self._stats_lock:
            self._stats["signatures_created"] += 1
        
        return jws
    
    def _get_jws_alg(self, key_type: KeyType) -> str:
        """Get JWS algorithm identifier for key type."""
        return {
            KeyType.ED25519: "EdDSA",
            KeyType.ES256: "ES256",
            KeyType.RS256: "RS256",
        }[key_type]
    
    def _der_to_raw_signature(self, der_sig: bytes) -> bytes:
        """Convert DER-encoded ECDSA signature to raw r||s format."""
        # Simple DER parsing for ECDSA signature
        # This is a simplified version; use cryptography's utilities in production
        from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
        r, s = decode_dss_signature(der_sig)
        return r.to_bytes(32, "big") + s.to_bytes(32, "big")
    
    def verify(
        self,
        jws: JWSMessage,
        public_key: Optional[Any] = None,
        key_id: Optional[str] = None,
    ) -> bool:
        """
        Verify a JWS message.
        
        Args:
            jws: JWSMessage to verify
            public_key: Public key to verify with (or use key_id to look up peer key)
            key_id: Key ID to look up peer key
            
        Returns:
            True if valid, False otherwise
        """
        # Get verification key
        if public_key is None:
            if key_id is None:
                key_id = jws.protected_header.get("kid")
            if key_id is None:
                return False
            public_key = self._peer_keys.get(key_id)
            if public_key is None:
                return False
        
        # Reconstruct signing input
        protected_b64 = base64.urlsafe_b64encode(
            json.dumps(jws.protected_header, separators=(",", ":"), sort_keys=True).encode()
        ).decode().rstrip("=")
        
        if isinstance(jws.payload, dict):
            payload_bytes = json.dumps(jws.payload, separators=(",", ":"), sort_keys=True).encode()
        else:
            payload_bytes = jws.payload
        
        payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode().rstrip("=")
        
        signing_input = f"{protected_b64}.{payload_b64}"
        
        # Decode signature
        try:
            signature = base64.urlsafe_b64decode(jws.signature + "==")
        except Exception:
            return False
        
        # Verify based on algorithm
        alg = jws.protected_header.get("alg", "")
        
        try:
            if alg == "EdDSA":
                public_key.verify(signature, signing_input.encode())
            elif alg == "ES256":
                # Convert raw r||s back to DER
                der_sig = self._raw_to_der_signature(signature)
                public_key.verify(der_sig, signing_input.encode(), ec.ECDSA(hashes.SHA256()))
            elif alg == "RS256":
                public_key.verify(signature, signing_input.encode(), padding.PKCS1v15(), hashes.SHA256())
            else:
                return False
        except Exception:
            return False
        
        with self._stats_lock:
            self._stats["signatures_verified"] += 1
        
        return True
    
    def _raw_to_der_signature(self, raw_sig: bytes) -> bytes:
        """Convert raw r||s signature to DER format."""
        from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
        if len(raw_sig) != 64:
            raise ValueError("Invalid raw signature length")
        r = int.from_bytes(raw_sig[:32], "big")
        s = int.from_bytes(raw_sig[32:], "big")
        return encode_dss_signature(r, s)
    
    def sign_compact(
        self,
        message: Union[Dict[str, Any], bytes, str],
        key_id: str = "default",
    ) -> str:
        """Create compact JWS (header.payload.signature)."""
        jws = self.sign(message, key_id)
        protected_b64 = base64.urlsafe_b64encode(
            json.dumps(jws.protected_header, separators=(",", ":"), sort_keys=True).encode()
        ).decode().rstrip("=")
        
        if isinstance(jws.payload, dict):
            payload_bytes = json.dumps(jws.payload, separators=(",", ":"), sort_keys=True).encode()
        else:
            payload_bytes = jws.payload
        
        payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode().rstrip("=")
        
        return f"{protected_b64}.{payload_b64}.{jws.signature}"
    
    def verify_compact(
        self,
        compact_jws: str,
        public_key: Optional[Any] = None,
        key_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[Dict]]:
        """Verify compact JWS and return payload."""
        try:
            parts = compact_jws.split(".")
            if len(parts) != 3:
                return False, None
            
            protected_b64, payload_b64, signature_b64 = parts
            
            protected = json.loads(base64.urlsafe_b64decode(protected_b64 + "==").decode())
            payload = json.loads(base64.urlsafe_b64decode(payload_b64 + "==").decode())
            
            jws = JWSMessage(
                payload=payload,
                protected_header=protected,
                signature=signature_b64,
            )
            
            if key_id is None:
                key_id = protected.get("kid")
            
            valid = self.verify(jws, public_key, key_id)
            return valid, payload if valid else None
        except Exception:
            return False, None
    
    # ==================== JWT (ES256) ====================
    
    def create_jwt(
        self,
        claims: Dict[str, Any],
        key_id: str = "default",
        algorithm: str = "ES256",
        ttl: int = 3600,
    ) -> str:
        """
        Create a JWT (RFC 7519).
        
        Args:
            claims: JWT claims
            key_id: Key ID for signing
            algorithm: Signing algorithm (ES256, RS256, EdDSA)
            ttl: Time to live in seconds
            
        Returns:
            JWT token string
        """
        keypair = self.get_keypair(key_id)
        if keypair is None:
            raise ValueError(f"Key not found: {key_id}")
        
        now = int(time.time())
        payload = {
            "iss": self.agent_id,
            "iat": now,
            "exp": now + ttl,
            "jti": base64.urlsafe_b64encode(secrets.token_bytes(16)).decode().rstrip("="),
            **claims,
        }
        
        # Use private key for signing
        private_key_pem = self.export_private_key(key_id)
        
        token = jwt.encode(payload, private_key_pem, algorithm=algorithm, headers={"kid": key_id})
        return token
    
    def verify_jwt(
        self,
        token: str,
        public_key: Optional[Any] = None,
        key_id: Optional[str] = None,
        audience: Optional[str] = None,
        issuer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Verify and decode a JWT.
        
        Args:
            token: JWT token string
            public_key: Public key for verification
            key_id: Key ID to look up peer key
            audience: Expected audience
            issuer: Expected issuer
            
        Returns:
            Decoded claims
            
        Raises:
            jwt.InvalidTokenError if invalid
        """
        if public_key is None:
            if key_id is None:
                # Extract from header
                header = jwt.get_unverified_header(token)
                key_id = header.get("kid")
            if key_id is None:
                raise jwt.InvalidTokenError("No key ID in token")
            public_key = self._peer_keys.get(key_id)
            if public_key is None:
                raise jwt.InvalidTokenError(f"Unknown key ID: {key_id}")
        
        public_key_pem = public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        
        options = {}
        if audience is not None:
            options["audience"] = audience
        if issuer is not None:
            options["issuer"] = issuer
        
        # Determine algorithm from header
        header = jwt.get_unverified_header(token)
        algorithm = header.get("alg", "ES256")
        
        claims = jwt.decode(
            token,
            public_key_pem,
            algorithms=[algorithm],
            options=options,
        )
        
        return claims
    
    # ==================== Encryption ====================
    
    def encrypt(
        self,
        message: Union[Dict[str, Any], bytes, str],
        recipient_public_key: Any,
        sender_key_id: str = "default",
        algorithm: str = "A256GCM",
    ) -> EncryptedMessage:
        """
        Encrypt a message for a recipient using ECIES-like hybrid encryption.
        
        Args:
            message: Message to encrypt
            recipient_public_key: Recipient's public key
            sender_key_id: Sender's key ID
            algorithm: Encryption algorithm (A256GCM, XC20P)
            
        Returns:
            EncryptedMessage envelope
        """
        sender_keypair = self.get_keypair(sender_key_id)
        if sender_keypair is None:
            raise ValueError(f"Sender key not found: {sender_key_id}")
        
        # Prepare plaintext
        if isinstance(message, dict):
            plaintext = json.dumps(message, separators=(",", ":")).encode()
        elif isinstance(message, str):
            plaintext = message.encode()
        else:
            plaintext = message
        
        # Generate ephemeral key pair for ECDH
        if isinstance(recipient_public_key, ec.EllipticCurvePublicKey):
            ephemeral_private = ec.generate_private_key(ec.SECP256R1())
            shared_key = ephemeral_private.exchange(ec.ECDH(), recipient_public_key)
            
            # Derive encryption key
            derived_key = HKDF(
                algorithm=hashes.SHA256(),
                length=32,
                salt=None,
                info=b"a2a-encryption",
            ).derive(shared_key)
            
            ephemeral_public_bytes = ephemeral_private.public_key().public_bytes(
                encoding=serialization.Encoding.X962,
                format=serialization.PublicFormat.UncompressedPoint,
            )
        else:
            raise ValueError("Recipient key must be EC public key for ECIES")
        
        # Encrypt with AES-GCM or ChaCha20-Poly1305
        if algorithm == "A256GCM":
            aead = AESGCM(derived_key)
        elif algorithm == "XC20P":
            aead = ChaCha20Poly1305(derived_key)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        nonce = secrets.token_bytes(12)
        ciphertext = aead.encrypt(nonce, plaintext, None)
        
        # Split ciphertext and tag (GCM appends tag)
        tag = ciphertext[-16:]
        ciphertext_only = ciphertext[:-16]
        
        encrypted = EncryptedMessage(
            ciphertext=base64.b64encode(ciphertext_only).decode(),
            nonce=base64.b64encode(nonce).decode(),
            tag=base64.b64encode(tag).decode(),
            recipient_key_id="ephemeral",
            sender_key_id=sender_key_id,
            algorithm=algorithm,
        )
        
        with self._stats_lock:
            self._stats["encryptions"] += 1
        
        return encrypted
    
    def decrypt(
        self,
        encrypted: EncryptedMessage,
        recipient_key_id: str = "default",
    ) -> bytes:
        """
        Decrypt an encrypted message.
        
        Args:
            encrypted: EncryptedMessage envelope
            recipient_key_id: Recipient's private key ID
            
        Returns:
            Decrypted plaintext
        """
        recipient_keypair = self.get_keypair(recipient_key_id)
        if recipient_keypair is None:
            raise ValueError(f"Recipient key not found: {recipient_key_id}")
        
        # For simplicity, this requires the ephemeral public key to be included
        # In a real implementation, you'd store/receive the ephemeral public key
        raise NotImplementedError("Decryption requires ephemeral public key from sender")
    
    def encrypt_symmetric(
        self,
        message: Union[Dict[str, Any], bytes, str],
        key: bytes,
        algorithm: str = "A256GCM",
    ) -> EncryptedMessage:
        """Encrypt with a pre-shared symmetric key."""
        if isinstance(message, dict):
            plaintext = json.dumps(message, separators=(",", ":")).encode()
        elif isinstance(message, str):
            plaintext = message.encode()
        else:
            plaintext = message
        
        if algorithm == "A256GCM":
            aead = AESGCM(key)
        elif algorithm == "XC20P":
            aead = ChaCha20Poly1305(key)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        nonce = secrets.token_bytes(12)
        ciphertext = aead.encrypt(nonce, plaintext, None)
        
        tag = ciphertext[-16:]
        ciphertext_only = ciphertext[:-16]
        
        return EncryptedMessage(
            ciphertext=base64.b64encode(ciphertext_only).decode(),
            nonce=base64.b64encode(nonce).decode(),
            tag=base64.b64encode(tag).decode(),
            recipient_key_id="symmetric",
            sender_key_id="symmetric",
            algorithm=algorithm,
        )
    
    def decrypt_symmetric(
        self,
        encrypted: EncryptedMessage,
        key: bytes,
    ) -> bytes:
        """Decrypt with a pre-shared symmetric key."""
        if encrypted.algorithm == "A256GCM":
            aead = AESGCM(key)
        elif encrypted.algorithm == "XC20P":
            aead = ChaCha20Poly1305(key)
        else:
            raise ValueError(f"Unsupported algorithm: {encrypted.algorithm}")
        
        nonce = base64.b64decode(encrypted.nonce)
        ciphertext = base64.b64decode(encrypted.ciphertext) + base64.b64decode(encrypted.tag)
        
        plaintext = aead.decrypt(nonce, ciphertext, None)
        
        with self._stats_lock:
            self._stats["decryptions"] += 1
        
        return plaintext
    
    # ==================== Mutual TLS ====================
    
    def generate_tls_cert(
        self,
        key_id: str = "default",
        san_dns: Optional[List[str]] = None,
        valid_days: int = 365,
    ) -> TLSConfig:
        """
        Generate a self-signed TLS certificate for mutual TLS.
        
        Args:
            key_id: Key ID to use for certificate
            san_dns: Subject Alternative Names (DNS)
            valid_days: Certificate validity in days
            
        Returns:
            TLSConfig with certificate and private key
        """
        keypair = self.get_keypair(key_id)
        if keypair is None:
            raise ValueError(f"Key not found: {key_id}")
        
        if keypair.key_type != KeyType.RS256:
            raise ValueError("TLS certificates require RSA keys")
        
        # Build certificate
        subject = issuer = [
            NameAttribute(NameOID.COMMON_NAME, self.agent_id),
            NameAttribute(NameOID.ORGANIZATION_NAME, "A2A Agent"),
        ]
        
        builder = CertificateBuilder()
        builder = builder.subject_name(subject)
        builder = builder.issuer_name(issuer)
        builder = builder.public_key(keypair.public_key)
        builder = builder.serial_number(secrets.randbits(128))
        builder = builder.not_valid_before(datetime.utcnow())
        builder = builder.not_valid_after(datetime.utcnow() + timedelta(days=valid_days))
        
        # Add SAN extension
        if san_dns:
            san = SubjectAlternativeName([DNSName(d) for d in san_dns])
            builder = builder.add_extension(san, critical=False)
        
        # Sign certificate
        cert = builder.sign(keypair.private_key, hashes.SHA256())
        
        self._tls_config = TLSConfig(
            cert=cert,
            private_key=keypair.private_key,
        )
        
        return self._tls_config
    
    def get_tls_config(self) -> Optional[TLSConfig]:
        """Get current TLS configuration."""
        return self._tls_config
    
    def verify_tls_cert(
        self,
        cert: Any,
        trusted_ca: Optional[Any] = None,
    ) -> bool:
        """Verify a TLS certificate (simplified)."""
        # In production, use proper certificate chain validation
        try:
            # Check validity period
            now = datetime.utcnow()
            if now < cert.not_valid_before_utc or now > cert.not_valid_after_utc:
                return False
            
            # Check signature if CA provided
            if trusted_ca:
                trusted_ca.public_key().verify(
                    cert.signature,
                    cert.tbs_certificate_bytes,
                    padding.PKCS1v15(),
                    cert.signature_hash_algorithm,
                )
            
            with self._stats_lock:
                self._stats["tls_handshakes"] += 1
            
            return True
        except Exception:
            return False
    
    # ==================== Replay Protection ====================
    
    def generate_nonce(self) -> str:
        """Generate a cryptographically secure nonce."""
        return base64.urlsafe_b64encode(secrets.token_bytes(24)).decode().rstrip("=")
    
    def check_nonce(self, nonce: str, timestamp: Optional[float] = None) -> bool:
        """
        Check and record a nonce for replay protection.
        
        Args:
            nonce: Nonce to check
            timestamp: Optional timestamp (current time if not provided)
            
        Returns:
            True if nonce is fresh, False if replay detected
        """
        with self._nonce_lock:
            now = timestamp or time.time()
            
            # Check timestamp skew
            if timestamp is not None:
                if abs(now - timestamp) > self.timestamp_skew:
                    return False
            
            # Check if nonce already used
            if nonce in self._used_nonces:
                with self._stats_lock:
                    self._stats["replay_blocked"] += 1
                return False
            
            # Check nonce age
            if nonce in self._nonce_timestamps:
                nonce_time = self._nonce_timestamps[nonce]
                if now - nonce_time > self.nonce_ttl:
                    # Expired - remove and allow
                    self._used_nonces.discard(nonce)
                    del self._nonce_timestamps[nonce]
                else:
                    return False
            
            # Record nonce
            self._used_nonces.add(nonce)
            self._nonce_timestamps[nonce] = now
            
            # Cleanup old nonces
            if len(self._used_nonces) > self.MAX_NONCE_HISTORY:
                cutoff = now - self.nonce_ttl
                expired = [n for n, t in self._nonce_timestamps.items() if t < cutoff]
                for n in expired:
                    self._used_nonces.discard(n)
                    del self._nonce_timestamps[n]
            
            return True
    
    def create_signed_envelope(
        self,
        message: Dict[str, Any],
        key_id: str = "default",
        nonce: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a signed message envelope with replay protection."""
        if nonce is None:
            nonce = self.generate_nonce()
        
        timestamp = time.time()
        
        envelope = {
            "v": 1,
            "nonce": nonce,
            "ts": timestamp,
            "sender": self.agent_id,
            "payload": message,
        }
        
        jws = self.sign(envelope, key_id)
        
        return {
            "envelope": envelope,
            "signature": jws.signature,
            "protected_header": jws.protected_header,
        }
    
    def verify_signed_envelope(
        self,
        envelope_data: Dict[str, Any],
        sender_id: str,
    ) -> Tuple[bool, Optional[Dict]]:
        """Verify a signed message envelope."""
        envelope = envelope_data.get("envelope")
        signature = envelope_data.get("signature")
        protected_header = envelope_data.get("protected_header")
        
        if not envelope or not signature or not protected_header:
            return False, None
        
        # Check replay protection
        nonce = envelope.get("nonce")
        timestamp = envelope.get("ts")
        sender = envelope.get("sender")
        
        if sender != sender_id:
            return False, None
        
        if not self.check_nonce(nonce, timestamp):
            return False, None
        
        # Verify signature
        jws = JWSMessage(
            payload=envelope,
            protected_header=protected_header,
            signature=signature,
        )
        
        sender_key = self._peer_keys.get(sender_id)
        if sender_key is None:
            return False, None
        
        valid = self.verify(jws, sender_key)
        return valid, envelope.get("payload") if valid else None
    
    # ==================== Utilities ====================
    
    def get_stats(self) -> Dict[str, int]:
        """Get cryptographic operation statistics."""
        with self._stats_lock:
            return copy.deepcopy(self._stats)
    
    def list_keys(self) -> List[Dict[str, Any]]:
        """List all key pairs."""
        return [
            {
                "key_id": kp.key_id,
                "key_type": kp.key_type.value,
                "created_at": kp.created_at,
                "metadata": kp.metadata,
            }
            for kp in self._keys.values()
        ]
    
    def rotate_keys(self) -> KeyPair:
        """Rotate default key pair."""
        # Archive old default
        old_default = self._key_by_id.get("default")
        if old_default:
            old_default.key_id = f"archived-{int(old_default.created_at)}"
            self._key_by_id[old_default.key_id] = old_default
        
        # Generate new default
        return self.generate_keypair(key_type=self.default_key_type, key_id="default")


# Convenience functions
def generate_ed25519_keypair() -> Tuple[bytes, bytes]:
    """Generate Ed25519 keypair (private, public) in PEM format."""
    crypto = A2ACrypto("temp")
    kp = crypto.generate_keypair(KeyType.ED25519)
    return crypto.export_private_key(kp.key_id), crypto.export_public_key(kp.key_id)


def sign_message(message: Union[Dict, bytes], private_key_pem: bytes) -> str:
    """Sign a message with Ed25519 private key (compact JWS)."""
    private_key = serialization.load_pem_private_key(private_key_pem, password=None)
    payload = json.dumps(message, separators=(",", ":"), sort_keys=True).encode() if isinstance(message, dict) else message
    protected = {"alg": "EdDSA", "typ": "JWS", "iat": int(time.time())}
    protected_b64 = base64.urlsafe_b64encode(json.dumps(protected, separators=(",", ":")).encode()).decode().rstrip("=")
    payload_b64 = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    signing_input = f"{protected_b64}.{payload_b64}"
    signature = private_key.sign(signing_input.encode())
    signature_b64 = base64.urlsafe_b64encode(signature).decode().rstrip("=")
    return f"{protected_b64}.{payload_b64}.{signature_b64}"


def verify_message(compact_jws: str, public_key_pem: bytes) -> Tuple[bool, Optional[Dict]]:
    """Verify a compact JWS message."""
    public_key = serialization.load_pem_public_key(public_key_pem)
    try:
        parts = compact_jws.split(".")
        if len(parts) != 3:
            return False, None
        protected_b64, payload_b64, signature_b64 = parts
        protected = json.loads(base64.urlsafe_b64decode(protected_b64 + "==").decode())
        payload = json.loads(base64.urlsafe_b64decode(payload_b64 + "==").decode())
        signing_input = f"{protected_b64}.{payload_b64}"
        signature = base64.urlsafe_b64decode(signature_b64 + "==")
        public_key.verify(signature, signing_input.encode())
        return True, payload
    except Exception:
        return False, None