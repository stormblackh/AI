"""
P23-T4: Embedding Inversion Defense for RAG Systems.

Implements protection against embedding inversion attacks through:
- Gaussian noise injection (differential privacy)
- Dimension reduction (random projection)
- Access control verification
- Query-time verification
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class DefenseStrategy(str, Enum):
    """Defense strategies for embedding protection."""
    NOISE_INJECTION = "noise_injection"       # Add Gaussian noise
    DIMENSION_REDUCTION = "dimension_reduction"  # Random projection
    HYBRID = "hybrid"                          # Both noise + reduction
    QUANTIZATION = "quantization"              # Quantize to lower precision
    PERMUTATION = "permutation"                # Random permutation


class AccessLevel(str, Enum):
    """Access levels for embedding access control."""
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


@dataclass
class EmbeddingMetadata:
    """Metadata associated with embeddings."""
    doc_id: str
    tenant_id: str | None = None
    owner_id: str | None = None
    classification: AccessLevel = AccessLevel.INTERNAL
    created_at: float = field(default_factory=time.time)
    version: int = 1
    checksum: str | None = None
    custom: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProtectedEmbedding:
    """Protected embedding with metadata."""
    vector: np.ndarray
    metadata: EmbeddingMetadata
    protection_applied: list[DefenseStrategy] = field(default_factory=list)
    noise_scale: float = 0.0
    projection_seed: int | None = None
    original_dim: int | None = None
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "vector": self.vector.tolist(),
            "metadata": {
                "doc_id": self.metadata.doc_id,
                "tenant_id": self.metadata.tenant_id,
                "owner_id": self.metadata.owner_id,
                "classification": self.metadata.classification.value,
                "created_at": self.metadata.created_at,
                "version": self.metadata.version,
                "checksum": self.metadata.checksum,
                "custom": self.metadata.custom,
            },
            "protection_applied": [s.value for s in self.protection_applied],
            "noise_scale": self.noise_scale,
            "projection_seed": self.projection_seed,
            "original_dim": self.original_dim,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProtectedEmbedding:
        metadata = EmbeddingMetadata(
            doc_id=data["metadata"]["doc_id"],
            tenant_id=data["metadata"].get("tenant_id"),
            owner_id=data["metadata"].get("owner_id"),
            classification=AccessLevel(data["metadata"].get("classification", "internal")),
            created_at=data["metadata"].get("created_at", time.time()),
            version=data["metadata"].get("version", 1),
            checksum=data["metadata"].get("checksum"),
            custom=data["metadata"].get("custom", {}),
        )
        
        return cls(
            vector=np.array(data["vector"], dtype=np.float32),
            metadata=metadata,
            protection_applied=[DefenseStrategy(s) for s in data.get("protection_applied", [])],
            noise_scale=data.get("noise_scale", 0.0),
            projection_seed=data.get("projection_seed"),
            original_dim=data.get("original_dim"),
        )


@dataclass
class AccessContext:
    """Context for access verification."""
    user_id: str
    roles: list[str] = field(default_factory=list)
    tenant_id: str | None = None
    clearance: AccessLevel = AccessLevel.INTERNAL
    purpose: str = "search"
    ip_address: str | None = None
    session_id: str | None = None


@dataclass
class VerificationResult:
    """Result of access verification."""
    allowed: bool
    reason: str
    required_clearance: AccessLevel | None = None
    user_clearance: AccessLevel | None = None
    tenant_match: bool = True
    timestamp: float = field(default_factory=time.time)


class InversionDefense:
    """
    Embedding Inversion Defense for RAG Systems.
    
    Protects against embedding inversion attacks where adversaries attempt to
    reconstruct original text from embeddings through:
    
    1. **Noise Injection**: Adds calibrated Gaussian noise (differential privacy)
    2. **Dimension Reduction**: Random projection to lower dimensional space
    3. **Quantization**: Reduces precision to limit information leakage
    4. **Permutation**: Randomly permutes dimensions
    5. **Access Control**: Verifies user permissions before serving embeddings
    
    Example:
        defense = InversionDefense(
            strategy=DefenseStrategy.HYBRID,
            noise_scale=0.01,
            target_dim=256,
        )
        
        protected = defense.protect(embeddings, metadata_list)
        
        # Later, verify access before serving
        if defense.verify_access(user_context, query_embedding):
            return protected_embeddings
    """
    
    def __init__(
        self,
        strategy: DefenseStrategy = DefenseStrategy.HYBRID,
        noise_scale: float = 0.01,
        target_dim: int | None = None,
        quantization_bits: int = 16,
        seed: int | None = None,
        epsilon: float = 1.0,  # Differential privacy epsilon
        delta: float = 1e-5,   # Differential privacy delta
        enable_access_control: bool = True,
    ):
        """
        Initialize Inversion Defense.
        
        Args:
            strategy: Defense strategy to apply
            noise_scale: Standard deviation for Gaussian noise
            target_dim: Target dimension for reduction (None = keep original)
            quantization_bits: Bits for quantization (8, 16, 32)
            seed: Random seed for reproducibility
            epsilon: DP epsilon parameter
            delta: DP delta parameter
            enable_access_control: Whether to enforce access control
        """
        self.strategy = strategy
        self.noise_scale = noise_scale
        self.target_dim = target_dim
        self.quantization_bits = quantization_bits
        self.seed = seed or secrets.randbits(32)
        self.epsilon = epsilon
        self.delta = delta
        self.enable_access_control = enable_access_control
        
        self._rng = np.random.default_rng(self.seed)
        self._projection_matrix: np.ndarray | None = None
        self._permutation_indices: np.ndarray | None = None
        self._access_policies: dict[str, list[AccessLevel]] = {}
        
        logger.info(f"InversionDefense initialized: strategy={strategy.value}, "
                    f"noise_scale={noise_scale}, target_dim={target_dim}")
    
    def protect(
        self,
        embeddings: np.ndarray | list[np.ndarray],
        metadata: list[EmbeddingMetadata] | None = None,
    ) -> list[ProtectedEmbedding]:
        """
        Apply protection to embeddings.
        
        Args:
            embeddings: Array of shape (n, d) or list of vectors
            metadata: Optional metadata for each embedding
            
        Returns:
            List of ProtectedEmbedding objects
        """
        # Ensure 2D array
        if isinstance(embeddings, list):
            embeddings = np.stack(embeddings)
        
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        n, d = embeddings.shape
        
        if metadata is None:
            metadata = [
                EmbeddingMetadata(doc_id=f"doc_{i}", checksum=self._checksum(embeddings[i]))
                for i in range(n)
            ]
        elif len(metadata) != n:
            raise ValueError(f"Metadata length ({len(metadata)}) != embeddings count ({n})")
        
        # Initialize projection/permutation if needed
        if self.strategy in (DefenseStrategy.DIMENSION_REDUCTION, DefenseStrategy.HYBRID):
            self._init_projection(d)
        
        if self.strategy in (DefenseStrategy.PERMUTATION, DefenseStrategy.HYBRID):
            self._init_permutation(d)
        
        protected = []
        for i in range(n):
            vec = embeddings[i].copy().astype(np.float32)
            meta = metadata[i]
            applied = []
            noise_applied = 0.0
            proj_seed = None
            orig_dim = d
            
            # Determine final dimension for permutation
            final_dim = self.target_dim if (self.target_dim and self.target_dim < d) else d
            
            # Initialize permutation for final dimension
            if self.strategy in (DefenseStrategy.PERMUTATION, DefenseStrategy.HYBRID):
                self._init_permutation(final_dim)
            
            # Apply defenses in order
            if self.strategy in (DefenseStrategy.NOISE_INJECTION, DefenseStrategy.HYBRID):
                vec = self._add_noise(vec)
                applied.append(DefenseStrategy.NOISE_INJECTION)
                noise_applied = self.noise_scale
            
            if self.strategy in (DefenseStrategy.DIMENSION_REDUCTION, DefenseStrategy.HYBRID):
                vec, proj_seed = self._reduce_dimensions(vec)
                applied.append(DefenseStrategy.DIMENSION_REDUCTION)
                orig_dim = d
            
            if self.strategy == DefenseStrategy.QUANTIZATION:
                vec = self._quantize(vec)
                applied.append(DefenseStrategy.QUANTIZATION)
            
            if self.strategy in (DefenseStrategy.PERMUTATION, DefenseStrategy.HYBRID):
                vec = self._permute(vec)
                applied.append(DefenseStrategy.PERMUTATION)
            
            # Update metadata checksum
            meta.checksum = self._checksum(vec)
            
            protected.append(ProtectedEmbedding(
                vector=vec,
                metadata=meta,
                protection_applied=applied,
                noise_scale=noise_applied,
                projection_seed=proj_seed,
                original_dim=orig_dim,
            ))
        
        logger.debug(f"Protected {n} embeddings with {self.strategy.value}")
        return protected
    
    def _init_projection(self, original_dim: int) -> None:
        """Initialize random projection matrix."""
        if self.target_dim is None or self.target_dim >= original_dim:
            self.target_dim = original_dim
            return
        
        # Use Gaussian random projection (Johnson-Lindenstrauss)
        self._projection_matrix = self._rng.normal(
            0, 1 / np.sqrt(self.target_dim),
            size=(original_dim, self.target_dim)
        ).astype(np.float32)
        
        logger.debug(f"Initialized projection: {original_dim} -> {self.target_dim}")
    
    def _init_permutation(self, dim: int) -> None:
        """Initialize random permutation indices."""
        self._permutation_indices = self._rng.permutation(dim)
        logger.debug(f"Initialized permutation for dim={dim}")
    
    def _add_noise(self, vector: np.ndarray) -> np.ndarray:
        """Add calibrated Gaussian noise for differential privacy."""
        # Calibrate noise for (epsilon, delta)-DP using Gaussian mechanism
        # sigma = sqrt(2 * ln(1.25/delta)) * sensitivity / epsilon
        sensitivity = 1.0  # L2 sensitivity for normalized embeddings
        sigma = np.sqrt(2 * np.log(1.25 / self.delta)) * sensitivity / self.epsilon
        
        noise = self._rng.normal(0, sigma, size=vector.shape).astype(np.float32)
        return vector + noise * self.noise_scale
    
    def _reduce_dimensions(self, vector: np.ndarray) -> tuple[np.ndarray, int]:
        """Apply random projection to reduce dimensions."""
        if self._projection_matrix is None:
            self._init_projection(vector.shape[0])
        
        if self.target_dim >= vector.shape[0]:
            return vector, self.seed
        
        projected = vector @ self._projection_matrix
        return projected.astype(np.float32), self.seed
    
    def _quantize(self, vector: np.ndarray) -> np.ndarray:
        """Quantize vector to lower precision."""
        if self.quantization_bits >= 32:
            return vector
        
        # Symmetric quantization
        max_val = np.max(np.abs(vector))
        if max_val == 0:
            return vector
        
        scale = max_val / (2 ** (self.quantization_bits - 1) - 1)
        quantized = np.round(vector / scale).astype(np.int32)
        dequantized = (quantized * scale).astype(np.float32)
        
        return dequantized
    
    def _permute(self, vector: np.ndarray) -> np.ndarray:
        """Apply random permutation to dimensions."""
        if self._permutation_indices is None:
            self._init_permutation(vector.shape[0])
        
        return vector[self._permutation_indices]
    
    def _checksum(self, vector: np.ndarray) -> str:
        """Compute checksum for integrity verification."""
        return hashlib.sha256(vector.tobytes()).hexdigest()[:16]
    
    def verify_access(
        self,
        context: AccessContext,
        embedding_metadata: EmbeddingMetadata | None = None,
        required_clearance: AccessLevel | None = None,
    ) -> VerificationResult:
        """
        Verify user access to embeddings.
        
        Args:
            context: User access context
            embedding_metadata: Metadata of embedding being accessed
            required_clearance: Minimum clearance required
            
        Returns:
            VerificationResult with access decision
        """
        if not self.enable_access_control:
            return VerificationResult(
                allowed=True,
                reason="Access control disabled",
            )
        
        # Check tenant isolation
        tenant_match = True
        if embedding_metadata and embedding_metadata.tenant_id:
            tenant_match = context.tenant_id == embedding_metadata.tenant_id
            if not tenant_match:
                return VerificationResult(
                    allowed=False,
                    reason=f"Tenant mismatch: user={context.tenant_id}, resource={embedding_metadata.tenant_id}",
                    tenant_match=False,
                    user_clearance=context.clearance,
                    required_clearance=embedding_metadata.classification,
                )
        
        # Check clearance level
        required = required_clearance or (embedding_metadata.classification if embedding_metadata else AccessLevel.INTERNAL)
        clearance_order = [
            AccessLevel.PUBLIC,
            AccessLevel.INTERNAL,
            AccessLevel.CONFIDENTIAL,
            AccessLevel.RESTRICTED,
        ]
        
        user_level = clearance_order.index(context.clearance)
        required_level = clearance_order.index(required)
        
        if user_level < required_level:
            return VerificationResult(
                allowed=False,
                reason=f"Insufficient clearance: {context.clearance.value} < {required.value}",
                required_clearance=required,
                user_clearance=context.clearance,
                tenant_match=tenant_match,
            )
        
        # Check role-based policies
        if embedding_metadata and embedding_metadata.doc_id in self._access_policies:
            allowed_levels = self._access_policies[embedding_metadata.doc_id]
            if context.clearance not in allowed_levels and AccessLevel.PUBLIC not in allowed_levels:
                return VerificationResult(
                    allowed=False,
                    reason=f"Role policy denies access to {embedding_metadata.doc_id}",
                    required_clearance=required,
                    user_clearance=context.clearance,
                    tenant_match=tenant_match,
                )
        
        return VerificationResult(
            allowed=True,
            reason="Access granted",
            required_clearance=required,
            user_clearance=context.clearance,
            tenant_match=tenant_match,
        )
    
    def set_access_policy(self, doc_id: str, allowed_levels: list[AccessLevel]) -> None:
        """Set access policy for a specific document."""
        self._access_policies[doc_id] = allowed_levels
    
    def remove_access_policy(self, doc_id: str) -> bool:
        """Remove access policy for a document."""
        if doc_id in self._access_policies:
            del self._access_policies[doc_id]
            return True
        return False
    
    def estimate_reconstruction_error(
        self,
        original: np.ndarray,
        protected: ProtectedEmbedding,
    ) -> dict[str, float]:
        """
        Estimate reconstruction error for protected embedding.
        Higher error = better protection against inversion.
        """
        # Reconstruct as best as possible
        reconstructed = protected.vector.copy()
        
        # Reverse permutation if applied
        if DefenseStrategy.PERMUTATION in protected.protection_applied and self._permutation_indices is not None:
            inv_perm = np.argsort(self._permutation_indices)
            reconstructed = reconstructed[inv_perm]
        
        # Can't reverse projection or noise easily
        # Pad to original dimension if reduced
        if protected.original_dim and len(reconstructed) < protected.original_dim:
            padding = np.zeros(protected.original_dim - len(reconstructed))
            reconstructed = np.concatenate([reconstructed, padding])
        
        # Compute metrics
        mse = np.mean((original - reconstructed) ** 2)
        cosine_sim = np.dot(original, reconstructed) / (
            np.linalg.norm(original) * np.linalg.norm(reconstructed) + 1e-10
        )
        
        return {
            "mse": float(mse),
            "cosine_similarity": float(cosine_sim),
            "reconstruction_error": float(1 - cosine_sim),
            "snr_db": float(10 * np.log10(np.var(original) / (mse + 1e-10))),
        }
    
    def get_protection_info(self) -> dict[str, Any]:
        """Get current protection configuration."""
        return {
            "strategy": self.strategy.value,
            "noise_scale": self.noise_scale,
            "target_dim": self.target_dim,
            "quantization_bits": self.quantization_bits,
            "seed": self.seed,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "access_control_enabled": self.enable_access_control,
            "projection_matrix_shape": self._projection_matrix.shape if self._projection_matrix is not None else None,
            "permutation_length": len(self._permutation_indices) if self._permutation_indices is not None else None,
        }


# Convenience function for quick protection
def quick_protect(
    embeddings: np.ndarray,
    strategy: DefenseStrategy = DefenseStrategy.HYBRID,
    noise_scale: float = 0.01,
    target_dim: int | None = None,
) -> list[ProtectedEmbedding]:
    """Quick embedding protection with default settings."""
    defense = InversionDefense(
        strategy=strategy,
        noise_scale=noise_scale,
        target_dim=target_dim,
    )
    return defense.protect(embeddings)


# Utility: Calculate optimal noise scale for target privacy budget
def calculate_dp_noise_scale(
    epsilon: float,
    delta: float,
    sensitivity: float = 1.0,
    composition_steps: int = 1,
) -> float:
    """
    Calculate Gaussian noise scale for (epsilon, delta)-DP.
    
    Uses advanced composition for multiple queries.
    """
    # Gaussian mechanism: sigma = sensitivity * sqrt(2 * ln(1.25/delta)) / epsilon
    # With advanced composition for k queries: epsilon_total = sqrt(2k ln(1/delta')) * epsilon + k * epsilon * (e^epsilon - 1)
    # Simplified: scale epsilon by sqrt(composition_steps)
    effective_epsilon = epsilon / np.sqrt(composition_steps)
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / effective_epsilon
    return float(sigma)
