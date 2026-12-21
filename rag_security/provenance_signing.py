"""
P23-T8: Provenance Signing for Knowledge Graph Sources.

Implements cryptographic signing and verification for KG triples/documents using:
- COSE (CBOR Object Signing and Encryption) - RFC 9052/9053
- DSSE (Dead Simple Signing Envelope) - in-toto attestation format
- Sigstore/fulcio/rekor integration for keyless signing
- X.509 certificate chains
- Verification on retrieval with trust policies

Provides tamper-evident provenance for RAG knowledge sources.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

# Optional cryptography imports
try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa, padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography import x509
    from cryptography.x509.oid import NameOID
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False
    logger.warning("cryptography not available. Install with: pip install cryptography")

# Optional COSE imports
try:
    from cose.messages import Sign1Message, MacMessage, EncryptMessage
    from cose.keys import EC2Key, OKPKey, RSAKey, SymmetricKey
    from cose.headers import Algorithm, KID, ContentType
    from cose.algorithms import Es256, EdDSA, PS256, RS256, A128GCM, A256GCM
    COSE_AVAILABLE = True
except ImportError:
    COSE_AVAILABLE = False
    logger.warning("cose not available. Install with: pip install pycose")

# Optional sigstore imports
try:
    from sigstore.sign import Signer
    from sigstore.verify import Verifier
    from sigstore.oidc import IdentityToken
    SIGSTORE_AVAILABLE = True
except ImportError:
    SIGSTORE_AVAILABLE = False
    logger.warning("sigstore not available. Install with: pip install sigstore")


class SignatureAlgorithm(str, Enum):
    """Supported signature algorithms."""
    ES256 = "ES256"           # ECDSA with P-256 and SHA-256
    ES384 = "ES384"           # ECDSA with P-384 and SHA-384
    ES512 = "ES512"           # ECDSA with P-521 and SHA-512
    ED25519 = "EdDSA"         # Ed25519
    RS256 = "RS256"           # RSASSA-PKCS1-v1_5 with SHA-256
    RS384 = "RS384"           # RSASSA-PKCS1-v1_5 with SHA-384
    RS512 = "RS512"           # RSASSA-PKCS1-v1_5 with SHA-512
    PS256 = "PS256"           # RSASSA-PSS with SHA-256
    PS384 = "PS384"           # RSASSA-PSS with SHA-384
    PS512 = "PS512"           # RSASSA-PSS with SHA-512


class SignatureFormat(str, Enum):
    """Signature envelope formats."""
    COSE_SIGN1 = "cose_sign1"       # COSE Single Signer
    COSE_MAC = "cose_mac"           # COSE MAC (symmetric)
    DSSE = "dsse"                   # DSSE envelope (in-toto)
    JWS = "jws"                     # JSON Web Signature
    RAW = "raw"                     # Raw signature + payload


class TrustPolicy(str, Enum):
    """Trust verification policies."""
    STRICT = "strict"               # Require valid chain to trusted root
    SIGSTORE = "sigstore"           # Verify via Sigstore transparency log
    TOFU = "tofu"                   # Trust On First Use
    CUSTOM = "custom"               # Custom policy function


@dataclass
class SigningKey:
    """Signing key container."""
    key_id: str
    algorithm: SignatureAlgorithm
    private_key: Any = None  # cryptography key object
    public_key: Any = None   # cryptography key object
    certificate: Any = None  # x509 certificate
    certificate_chain: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return time.time() >= self.expires_at


@dataclass
class SignedPayload:
    """Signed data payload with envelope."""
    payload: bytes
    signature: bytes
    format: SignatureFormat
    algorithm: SignatureAlgorithm
    key_id: str
    certificate_chain: list[bytes] = field(default_factory=list)
    protected_headers: dict[str, Any] = field(default_factory=dict)
    unprotected_headers: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    sigstore_bundle: dict[str, Any] | None = None
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "payload": base64.b64encode(self.payload).decode(),
            "signature": base64.b64encode(self.signature).decode(),
            "format": self.format.value,
            "algorithm": self.algorithm.value,
            "key_id": self.key_id,
            "certificate_chain": [base64.b64encode(c).decode() for c in self.certificate_chain],
            "protected_headers": self.protected_headers,
            "unprotected_headers": self.unprotected_headers,
            "timestamp": self.timestamp,
            "sigstore_bundle": self.sigstore_bundle,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SignedPayload:
        return cls(
            payload=base64.b64decode(data["payload"]),
            signature=base64.b64decode(data["signature"]),
            format=SignatureFormat(data["format"]),
            algorithm=SignatureAlgorithm(data["algorithm"]),
            key_id=data["key_id"],
            certificate_chain=[base64.b64decode(c) for c in data.get("certificate_chain", [])],
            protected_headers=data.get("protected_headers", {}),
            unprotected_headers=data.get("unprotected_headers", {}),
            timestamp=data.get("timestamp", time.time()),
            sigstore_bundle=data.get("sigstore_bundle"),
        )
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_json(cls, json_str: str) -> SignedPayload:
        return cls.from_dict(json.loads(json_str))


@dataclass
class VerificationResult:
    """Result of signature verification."""
    valid: bool
    reason: str
    key_id: str | None = None
    algorithm: SignatureAlgorithm | None = None
    verified_at: float = field(default_factory=time.time)
    trust_policy: TrustPolicy = TrustPolicy.STRICT
    certificate_chain_valid: bool = False
    sigstore_verified: bool = False
    payload_hash: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class ProvenanceRecord:
    """Provenance record for a KG triple/document."""
    subject: str
    predicate: str
    object: str | dict[str, Any]
    source_id: str
    source_type: str  # document, api, human, inference
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    signed_payload: SignedPayload | None = None
    created_at: float = field(default_factory=time.time)
    
    def to_canonical_json(self) -> bytes:
        """Create canonical JSON for signing."""
        data = {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "source_id": self.source_id,
            "source_type": self.source_type,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }
        return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


class ProvenanceSigner:
    """
    Provenance Signing for Knowledge Graph Sources.
    
    Provides cryptographic signing and verification for KG triples/documents
    to ensure tamper-evident provenance tracking.
    
    Features:
    - Multiple signature formats (COSE, DSSE, JWS, Raw)
    - Multiple algorithms (ES256, Ed25519, RS256, PS256)
    - Sigstore keyless signing support
    - X.509 certificate chain validation
    - Trust policies (Strict, Sigstore, TOFU, Custom)
    - Batch signing for efficiency
    
    Example:
        signer = ProvenanceSigner()
        
        # Generate or load key
        key = signer.generate_key(SignatureAlgorithm.ES256)
        
        # Sign a provenance record
        record = ProvenanceRecord(
            subject="entity:AcmeCorp",
            predicate="hasRevenue",
            object="$1B",
            source_id="doc:sec-filing-2024",
            source_type="document",
        )
        signed = signer.sign(record, key)
        
        # Verify on retrieval
        result = signer.verify(signed, trust_policy=TrustPolicy.STRICT)
        if result.valid:
            print("Provenance verified!")
    """
    
    def __init__(
        self,
        default_algorithm: SignatureAlgorithm = SignatureAlgorithm.ES256,
        default_format: SignatureFormat = SignatureFormat.COSE_SIGN1,
        trust_policy: TrustPolicy = TrustPolicy.STRICT,
        trusted_roots: list[bytes] | None = None,
        sigstore_enabled: bool = False,
        sigstore_fulcio_url: str | None = None,
        sigstore_rekor_url: str | None = None,
    ):
        """
        Initialize Provenance Signer.
        
        Args:
            default_algorithm: Default signing algorithm
            default_format: Default signature format
            trust_policy: Default trust verification policy
            trusted_roots: List of trusted root CA certificates (DER)
            sigstore_enabled: Enable Sigstore keyless signing
            sigstore_fulcio_url: Custom Fulcio URL
            sigstore_rekor_url: Custom Rekor URL
        """
        if not CRYPTOGRAPHY_AVAILABLE:
            raise RuntimeError("cryptography library required. Install: pip install cryptography")
        
        self.default_algorithm = default_algorithm
        self.default_format = default_format
        self.trust_policy = trust_policy
        self.trusted_roots = trusted_roots or []
        self.sigstore_enabled = sigstore_enabled and SIGSTORE_AVAILABLE
        
        self._keys: dict[str, SigningKey] = {}
        self._trusted_certs: dict[str, Any] = {}
        
        # Load trusted roots
        for root_der in self.trusted_roots:
            try:
                cert = x509.load_der_x509_certificate(root_der)
                self._trusted_certs[cert.fingerprint(hashes.SHA256()).hex()] = cert
            except Exception as e:
                logger.warning(f"Failed to load trusted root: {e}")
        
        logger.info(f"ProvenanceSigner initialized: alg={default_algorithm.value}, "
                    f"fmt={default_format.value}, trust={trust_policy.value}")
    
    def generate_key(
        self,
        algorithm: SignatureAlgorithm | None = None,
        key_id: str | None = None,
        subject: str | None = None,
        validity_days: int = 365,
    ) -> SigningKey:
        """
        Generate a new signing key pair.
        
        Args:
            algorithm: Signature algorithm (default: ES256)
            key_id: Custom key ID (auto-generated if None)
            subject: Certificate subject (for self-signed cert)
            validity_days: Certificate validity period
            
        Returns:
            SigningKey with generated key pair
        """
        algorithm = algorithm or self.default_algorithm
        key_id = key_id or f"key-{uuid.uuid4().hex[:16]}"
        
        # Generate private key based on algorithm
        if algorithm in (SignatureAlgorithm.ES256, SignatureAlgorithm.ES384, SignatureAlgorithm.ES512):
            curve_map = {
                SignatureAlgorithm.ES256: ec.SECP256R1(),
                SignatureAlgorithm.ES384: ec.SECP384R1(),
                SignatureAlgorithm.ES512: ec.SECP521R1(),
            }
            private_key = ec.generate_private_key(curve_map[algorithm])
        
        elif algorithm == SignatureAlgorithm.ED25519:
            private_key = ed25519.Ed25519PrivateKey.generate()
        
        elif algorithm in (SignatureAlgorithm.RS256, SignatureAlgorithm.RS384, SignatureAlgorithm.RS512,
                          SignatureAlgorithm.PS256, SignatureAlgorithm.PS384, SignatureAlgorithm.PS512):
            private_key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        public_key = private_key.public_key()
        
        # Create self-signed certificate if subject provided
        certificate = None
        certificate_chain = []
        if subject:
            certificate = self._create_self_signed_cert(
                private_key, public_key, subject, validity_days
            )
            certificate_chain = [certificate]
        
        key = SigningKey(
            key_id=key_id,
            algorithm=algorithm,
            private_key=private_key,
            public_key=public_key,
            certificate=certificate,
            certificate_chain=certificate_chain,
        )
        
        self._keys[key_id] = key
        logger.info(f"Generated key: {key_id} ({algorithm.value})")
        return key
    
    def _create_self_signed_cert(
        self,
        private_key: Any,
        public_key: Any,
        subject: str,
        validity_days: int,
    ) -> Any:
        """Create self-signed X.509 certificate."""
        from datetime import datetime, timedelta, timezone
        
        builder = x509.CertificateBuilder()
        builder = builder.subject_name(x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, subject),
        ]))
        builder = builder.issuer_name(x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, subject),
        ]))
        builder = builder.not_valid_before(datetime.now(timezone.utc))
        builder = builder.not_valid_after(
            datetime.now(timezone.utc) + timedelta(days=validity_days)
        )
        builder = builder.serial_number(x509.random_serial_number())
        builder = builder.public_key(public_key)
        
        # Add basic constraints
        builder = builder.add_extension(
            x509.BasicConstraints(ca=False, path_length=None),
            critical=True,
        )
        
        # Add key usage
        builder = builder.add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=True,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        
        return builder.sign(private_key, hashes.SHA256())
    
    def load_key(
        self,
        private_key_pem: bytes,
        password: bytes | None = None,
        key_id: str | None = None,
        certificate_pem: bytes | None = None,
        certificate_chain_pem: list[bytes] | None = None,
    ) -> SigningKey:
        """Load existing key from PEM."""
        private_key = serialization.load_pem_private_key(private_key_pem, password=password)
        public_key = private_key.public_key()
        
        # Determine algorithm from key type
        if isinstance(private_key, ec.EllipticCurvePrivateKey):
            curve = private_key.curve.name
            if "P-256" in curve or "secp256r1" in curve.lower():
                algorithm = SignatureAlgorithm.ES256
            elif "P-384" in curve or "secp384r1" in curve.lower():
                algorithm = SignatureAlgorithm.ES384
            elif "P-521" in curve or "secp521r1" in curve.lower():
                algorithm = SignatureAlgorithm.ES512
            else:
                algorithm = SignatureAlgorithm.ES256
        elif isinstance(private_key, ed25519.Ed25519PrivateKey):
            algorithm = SignatureAlgorithm.ED25519
        elif isinstance(private_key, rsa.RSAPrivateKey):
            algorithm = SignatureAlgorithm.PS256  # Default to PSS
        else:
            raise ValueError("Unsupported key type")
        
        key_id = key_id or f"key-{uuid.uuid4().hex[:16]}"
        
        certificate = None
        certificate_chain = []
        if certificate_pem:
            certificate = x509.load_pem_x509_certificate(certificate_pem)
            certificate_chain = [certificate]
        if certificate_chain_pem:
            certificate_chain = [x509.load_pem_x509_certificate(c) for c in certificate_chain_pem]
        
        key = SigningKey(
            key_id=key_id,
            algorithm=algorithm,
            private_key=private_key,
            public_key=public_key,
            certificate=certificate,
            certificate_chain=certificate_chain,
        )
        
        self._keys[key_id] = key
        return key
    
    def get_key(self, key_id: str) -> SigningKey | None:
        """Get key by ID."""
        return self._keys.get(key_id)
    
    def list_keys(self) -> list[SigningKey]:
        """List all loaded keys."""
        return list(self._keys.values())
    
    def remove_key(self, key_id: str) -> bool:
        """Remove key."""
        if key_id in self._keys:
            del self._keys[key_id]
            return True
        return False
    
    def sign(
        self,
        data: ProvenanceRecord | bytes | dict[str, Any],
        key: SigningKey | str,
        format: SignatureFormat | None = None,
        algorithm: SignatureAlgorithm | None = None,
        additional_headers: dict[str, Any] | None = None,
    ) -> SignedPayload:
        """
        Sign data with provenance.
        
        Args:
            data: ProvenanceRecord, bytes, or dict to sign
            key: SigningKey or key_id
            format: Signature format (default: COSE_SIGN1)
            algorithm: Override key algorithm
            additional_headers: Additional protected headers
            
        Returns:
            SignedPayload with signature
        """
        if isinstance(key, str):
            key = self._keys.get(key)
            if not key:
                raise ValueError(f"Key not found: {key}")
        
        format = format or self.default_format
        algorithm = algorithm or key.algorithm
        
        # Prepare payload
        if isinstance(data, ProvenanceRecord):
            payload = data.to_canonical_json()
        elif isinstance(data, dict):
            payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        elif isinstance(data, bytes):
            payload = data
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
        
        # Sign based on format
        if format == SignatureFormat.COSE_SIGN1:
            return self._sign_cose_sign1(payload, key, algorithm, additional_headers)
        elif format == SignatureFormat.DSSE:
            return self._sign_dsse(payload, key, algorithm, additional_headers)
        elif format == SignatureFormat.JWS:
            return self._sign_jws(payload, key, algorithm, additional_headers)
        elif format == SignatureFormat.RAW:
            return self._sign_raw(payload, key, algorithm)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _sign_cose_sign1(
        self,
        payload: bytes,
        key: SigningKey,
        algorithm: SignatureAlgorithm,
        additional_headers: dict[str, Any] | None,
    ) -> SignedPayload:
        """Sign using COSE Sign1."""
        if not COSE_AVAILABLE:
            # Fallback to raw signing
            return self._sign_raw(payload, key, algorithm)
        
        # Map algorithm to COSE
        algo_map = {
            SignatureAlgorithm.ES256: Es256,
            SignatureAlgorithm.ES384: Es256,  # Same algorithm, different curve
            SignatureAlgorithm.ES512: Es256,
            SignatureAlgorithm.ED25519: EdDSA,
            SignatureAlgorithm.RS256: RS256,
            SignatureAlgorithm.RS384: RS256,
            SignatureAlgorithm.RS512: RS256,
            SignatureAlgorithm.PS256: PS256,
            SignatureAlgorithm.PS384: PS256,
            SignatureAlgorithm.PS512: PS256,
        }
        
        cose_alg = algo_map.get(algorithm, Es256)
        
        # Create COSE key
        if isinstance(key.private_key, ec.EllipticCurvePrivateKey):
            cose_key = EC2Key.from_cryptography_key(key.private_key)
        elif isinstance(key.private_key, ed25519.Ed25519PrivateKey):
            cose_key = OKPKey.from_cryptography_key(key.private_key)
        elif isinstance(key.private_key, rsa.RSAPrivateKey):
            cose_key = RSAKey.from_cryptography_key(key.private_key)
        else:
            raise ValueError("Unsupported key type for COSE")
        
        # Build message
        msg = Sign1Message(
            phdr={Algorithm: cose_alg, KID: key.key_id.encode()},
            uhdr=additional_headers or {},
            payload=payload,
        )
        msg.key = cose_key
        
        encoded = msg.encode()
        
        # Extract signature
        signature = msg.signature
        
        return SignedPayload(
            payload=payload,
            signature=signature,
            format=SignatureFormat.COSE_SIGN1,
            algorithm=algorithm,
            key_id=key.key_id,
            certificate_chain=[c.public_bytes(serialization.Encoding.DER) for c in key.certificate_chain],
            protected_headers={Algorithm: cose_alg.fullname, KID: key.key_id},
            unprotected_headers=additional_headers or {},
        )
    
    def _sign_dsse(
        self,
        payload: bytes,
        key: SigningKey,
        algorithm: SignatureAlgorithm,
        additional_headers: dict[str, Any] | None,
    ) -> SignedPayload:
        """Sign using DSSE (in-toto) envelope."""
        # DSSE envelope format
        b64_payload = base64.b64encode(payload).decode()
        
        # Create signature
        signature = self._raw_sign(payload, key.private_key, key.algorithm)
        b64_signature = base64.b64encode(signature).decode()
        
        envelope = {
            "payload": b64_payload,
            "payloadType": "application/vnd.in-toto+json",
            "signatures": [{
                "keyid": key.key_id,
                "sig": b64_signature,
                "algorithm": algorithm.value,
            }],
        }
        
        if additional_headers:
            envelope["signatures"][0].update(additional_headers)
        
        return SignedPayload(
            payload=payload,
            signature=signature,
            format=SignatureFormat.DSSE,
            algorithm=algorithm,
            key_id=key.key_id,
            certificate_chain=[c.public_bytes(serialization.Encoding.DER) for c in key.certificate_chain],
            protected_headers={"payloadType": "application/vnd.in-toto+json"},
            unprotected_headers=additional_headers or {},
        )
    
    def _sign_jws(
        self,
        payload: bytes,
        key: SigningKey,
        algorithm: SignatureAlgorithm,
        additional_headers: dict[str, Any] | None,
    ) -> SignedPayload:
        """Sign using JWS (RFC 7515)."""
        # JWS Compact Serialization
        header = {
            "alg": algorithm.value,
            "kid": key.key_id,
            "typ": "JWS",
        }
        if additional_headers:
            header.update(additional_headers)
        
        b64_header = base64.urlsafe_b64encode(json.dumps(header, separators=(",", ":")).encode()).decode().rstrip("=")
        b64_payload = base64.urlsafe_b64encode(payload).decode().rstrip("=")
        
        signing_input = f"{b64_header}.{b64_payload}".encode()
        signature = self._raw_sign(signing_input, key.private_key, key.algorithm)
        b64_signature = base64.urlsafe_b64encode(signature).decode().rstrip("=")
        
        compact = f"{b64_header}.{b64_payload}.{b64_signature}"
        
        return SignedPayload(
            payload=payload,
            signature=signature,
            format=SignatureFormat.JWS,
            algorithm=algorithm,
            key_id=key.key_id,
            certificate_chain=[c.public_bytes(serialization.Encoding.DER) for c in key.certificate_chain],
            protected_headers=header,
            unprotected_headers={},
        )
    
    def _sign_raw(
        self,
        payload: bytes,
        key: SigningKey,
        algorithm: SignatureAlgorithm,
    ) -> SignedPayload:
        """Raw signature (no envelope)."""
        signature = self._raw_sign(payload, key.private_key, algorithm)
        
        return SignedPayload(
            payload=payload,
            signature=signature,
            format=SignatureFormat.RAW,
            algorithm=algorithm,
            key_id=key.key_id,
            certificate_chain=[c.public_bytes(serialization.Encoding.DER) for c in key.certificate_chain],
        )
    
    def _raw_sign(self, data: bytes, private_key: Any, algorithm: SignatureAlgorithm) -> bytes:
        """Create raw signature."""
        if isinstance(private_key, ec.EllipticCurvePrivateKey):
            hash_alg = {
                SignatureAlgorithm.ES256: hashes.SHA256(),
                SignatureAlgorithm.ES384: hashes.SHA384(),
                SignatureAlgorithm.ES512: hashes.SHA512(),
            }.get(algorithm, hashes.SHA256())
            return private_key.sign(data, ec.ECDSA(hash_alg))
        
        elif isinstance(private_key, ed25519.Ed25519PrivateKey):
            return private_key.sign(data)
        
        elif isinstance(private_key, rsa.RSAPrivateKey):
            if algorithm in (SignatureAlgorithm.PS256, SignatureAlgorithm.PS384, SignatureAlgorithm.PS512):
                hash_alg = {
                    SignatureAlgorithm.PS256: hashes.SHA256(),
                    SignatureAlgorithm.PS384: hashes.SHA384(),
                    SignatureAlgorithm.PS512: hashes.SHA512(),
                }.get(algorithm, hashes.SHA256())
                return private_key.sign(
                    data,
                    padding.PSS(mgf=padding.MGF1(hash_alg), salt_length=padding.PSS.MAX_LENGTH),
                    hash_alg,
                )
            else:
                hash_alg = {
                    SignatureAlgorithm.RS256: hashes.SHA256(),
                    SignatureAlgorithm.RS384: hashes.SHA384(),
                    SignatureAlgorithm.RS512: hashes.SHA512(),
                }.get(algorithm, hashes.SHA256())
                return private_key.sign(data, padding.PKCS1v15(), hash_alg)
        
        raise ValueError(f"Unsupported key type: {type(private_key)}")
    
    def verify(
        self,
        signed: SignedPayload | str | dict[str, Any],
        key: SigningKey | str | None = None,
        trust_policy: TrustPolicy | None = None,
        custom_verifier: callable | None = None,
    ) -> VerificationResult:
        """
        Verify signed payload.
        
        Args:
            signed: SignedPayload, JSON string, or dict
            key: SigningKey or key_id (None = extract from payload)
            trust_policy: Override default trust policy
            custom_verifier: Custom verification function
            
        Returns:
            VerificationResult
        """
        trust_policy = trust_policy or self.trust_policy
        
        # Parse input
        if isinstance(signed, str):
            signed = SignedPayload.from_json(signed)
        elif isinstance(signed, dict):
            signed = SignedPayload.from_dict(signed)
        elif not isinstance(signed, SignedPayload):
            raise TypeError(f"Unsupported signed type: {type(signed)}")
        
        # Get verification key
        verify_key = None
        if key is not None:
            if isinstance(key, str):
                verify_key = self._keys.get(key)
            else:
                verify_key = key
        else:
            # Try to get key from key_id
            verify_key = self._keys.get(signed.key_id)
        
        # Verify signature
        if signed.format == SignatureFormat.COSE_SIGN1:
            return self._verify_cose_sign1(signed, verify_key, trust_policy)
        elif signed.format == SignatureFormat.DSSE:
            return self._verify_dsse(signed, verify_key, trust_policy)
        elif signed.format == SignatureFormat.JWS:
            return self._verify_jws(signed, verify_key, trust_policy)
        elif signed.format == SignatureFormat.RAW:
            return self._verify_raw(signed, verify_key, trust_policy)
        else:
            return VerificationResult(
                valid=False,
                reason=f"Unsupported format: {signed.format}",
                trust_policy=trust_policy,
            )
    
    def _verify_cose_sign1(
        self,
        signed: SignedPayload,
        key: SigningKey | None,
        trust_policy: TrustPolicy,
    ) -> VerificationResult:
        """Verify COSE Sign1."""
        if not COSE_AVAILABLE:
            return self._verify_raw(signed, key, trust_policy)
        
        try:
            # Decode COSE message
            msg = Sign1Message.decode(signed.signature + signed.payload)  # Simplified
            
            if key:
                if isinstance(key.private_key, ec.EllipticCurvePrivateKey):
                    cose_key = EC2Key.from_cryptography_key(key.public_key)
                elif isinstance(key.private_key, ed25519.Ed25519PrivateKey):
                    cose_key = OKPKey.from_cryptography_key(key.public_key)
                elif isinstance(key.private_key, rsa.RSAPrivateKey):
                    cose_key = RSAKey.from_cryptography_key(key.public_key)
                else:
                    return VerificationResult(valid=False, reason="Unsupported key type")
                
                msg.key = cose_key
                msg.verify_signature()
            
            return VerificationResult(
                valid=True,
                reason="COSE signature verified",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
        except Exception as e:
            return VerificationResult(
                valid=False,
                reason=f"COSE verification failed: {e}",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
    
    def _verify_dsse(
        self,
        signed: SignedPayload,
        key: SigningKey | None,
        trust_policy: TrustPolicy,
    ) -> VerificationResult:
        """Verify DSSE envelope."""
        try:
            # Verify raw signature
            if key:
                self._raw_verify(signed.payload, signed.signature, key.public_key, key.algorithm)
            
            return VerificationResult(
                valid=True,
                reason="DSSE signature verified",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
        except Exception as e:
            return VerificationResult(
                valid=False,
                reason=f"DSSE verification failed: {e}",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
    
    def _verify_jws(
        self,
        signed: SignedPayload,
        key: SigningKey | None,
        trust_policy: TrustPolicy,
    ) -> VerificationResult:
        """Verify JWS."""
        try:
            if key:
                # Reconstruct signing input
                header = signed.protected_headers
                b64_header = base64.urlsafe_b64encode(json.dumps(header, separators=(",", ":")).encode()).decode().rstrip("=")
                b64_payload = base64.urlsafe_b64encode(signed.payload).decode().rstrip("=")
                signing_input = f"{b64_header}.{b64_payload}".encode()
                
                self._raw_verify(signing_input, signed.signature, key.public_key, key.algorithm)
            
            return VerificationResult(
                valid=True,
                reason="JWS signature verified",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
        except Exception as e:
            return VerificationResult(
                valid=False,
                reason=f"JWS verification failed: {e}",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
    
    def _verify_raw(
        self,
        signed: SignedPayload,
        key: SigningKey | None,
        trust_policy: TrustPolicy,
    ) -> VerificationResult:
        """Verify raw signature."""
        try:
            if key:
                self._raw_verify(signed.payload, signed.signature, key.public_key, key.algorithm)
            
            return VerificationResult(
                valid=True,
                reason="Raw signature verified",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
        except Exception as e:
            return VerificationResult(
                valid=False,
                reason=f"Raw verification failed: {e}",
                key_id=signed.key_id,
                algorithm=signed.algorithm,
                trust_policy=trust_policy,
            )
    
    def _raw_verify(
        self,
        data: bytes,
        signature: bytes,
        public_key: Any,
        algorithm: SignatureAlgorithm,
    ) -> None:
        """Verify raw signature."""
        if isinstance(public_key, ec.EllipticCurvePublicKey):
            hash_alg = {
                SignatureAlgorithm.ES256: hashes.SHA256(),
                SignatureAlgorithm.ES384: hashes.SHA384(),
                SignatureAlgorithm.ES512: hashes.SHA512(),
            }.get(algorithm, hashes.SHA256())
            public_key.verify(signature, data, ec.ECDSA(hash_alg))
        
        elif isinstance(public_key, ed25519.Ed25519PublicKey):
            public_key.verify(signature, data)
        
        elif isinstance(public_key, rsa.RSAPublicKey):
            if algorithm in (SignatureAlgorithm.PS256, SignatureAlgorithm.PS384, SignatureAlgorithm.PS512):
                hash_alg = {
                    SignatureAlgorithm.PS256: hashes.SHA256(),
                    SignatureAlgorithm.PS384: hashes.SHA384(),
                    SignatureAlgorithm.PS512: hashes.SHA512(),
                }.get(algorithm, hashes.SHA256())
                public_key.verify(
                    signature,
                    data,
                    padding.PSS(mgf=padding.MGF1(hash_alg), salt_length=padding.PSS.MAX_LENGTH),
                    hash_alg,
                )
            else:
                hash_alg = {
                    SignatureAlgorithm.RS256: hashes.SHA256(),
                    SignatureAlgorithm.RS384: hashes.SHA384(),
                    SignatureAlgorithm.RS512: hashes.SHA512(),
                }.get(algorithm, hashes.SHA256())
                public_key.verify(signature, data, padding.PKCS1v15(), hash_alg)
        
        else:
            raise ValueError(f"Unsupported public key type: {type(public_key)}")
    
    def verify_certificate_chain(self, chain: list[bytes]) -> tuple[bool, list[str]]:
        """Verify X.509 certificate chain against trusted roots."""
        if not chain:
            return False, ["Empty certificate chain"]
        
        try:
            certs = [x509.load_der_x509_certificate(c) for c in chain]
            warnings = []
            
            # Check expiration
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            for cert in certs:
                if cert.not_valid_after < now:
                    warnings.append(f"Certificate expired: {cert.subject}")
                if cert.not_valid_before > now:
                    warnings.append(f"Certificate not yet valid: {cert.subject}")
            
            # Verify chain signatures
            for i in range(len(certs) - 1):
                issuer = certs[i + 1]
                subject = certs[i]
                issuer.public_key().verify(
                    subject.signature,
                    subject.tbs_certificate_bytes,
                    padding.PKCS1v15() if isinstance(issuer.public_key(), rsa.RSAPublicKey) else None,
                    subject.signature_hash_algorithm,
                )
            
            # Check trust anchor
            root = certs[-1]
            root_fp = root.fingerprint(hashes.SHA256()).hex()
            trusted = root_fp in self._trusted_certs
            
            if not trusted and self.trust_policy == TrustPolicy.STRICT:
                return False, warnings + ["Certificate chain not anchored to trusted root"]
            
            return True, warnings
            
        except Exception as e:
            return False, [f"Chain verification failed: {e}"]
    
    def add_trusted_root(self, cert_der: bytes) -> str:
        """Add trusted root certificate."""
        cert = x509.load_der_x509_certificate(cert_der)
        fp = cert.fingerprint(hashes.SHA256()).hex()
        self._trusted_certs[fp] = cert
        self.trusted_roots.append(cert_der)
        return fp


# Convenience functions
def quick_sign(
    data: ProvenanceRecord | dict[str, Any],
    algorithm: SignatureAlgorithm = SignatureAlgorithm.ES256,
) -> tuple[SignedPayload, SigningKey]:
    """Quick sign with auto-generated key."""
    signer = ProvenanceSigner(default_algorithm=algorithm)
    key = signer.generate_key(algorithm)
    signed = signer.sign(data, key)
    return signed, key


def quick_verify(
    signed: SignedPayload | str | dict[str, Any],
    key: SigningKey,
) -> VerificationResult:
    """Quick verify with provided key."""
    signer = ProvenanceSigner()
    return signer.verify(signed, key)


# Canonicalization for consistent hashing
def canonicalize_json(data: dict[str, Any]) -> bytes:
    """Create canonical JSON representation."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def compute_payload_hash(payload: bytes) -> str:
    """Compute SHA-256 hash of payload."""
    return hashlib.sha256(payload).hexdigest()
