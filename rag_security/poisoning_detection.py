"""
P23-T5: Data Poisoning Detection for RAG Systems.

Implements anomaly detection in embedding space using:
- Isolation Forest (primary detector)
- Local Outlier Factor (LOF) for density-based detection
- One-Class SVM for boundary-based detection
- Statistical distance metrics (Mahalanobis, cosine)
- Quarantine management for suspicious documents
"""

from __future__ import annotations

import logging
import pickle
import time
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Optional sklearn imports
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    from sklearn.covariance import EllipticEnvelope
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not available. Install with: pip install scikit-learn")

warnings.filterwarnings("ignore", category=UserWarning)


class DetectionMethod(str, Enum):
    """Anomaly detection methods."""
    ISOLATION_FOREST = "isolation_forest"
    LOCAL_OUTLIER_FACTOR = "local_outlier_factor"
    ONE_CLASS_SVM = "one_class_svm"
    ELLIPTIC_ENVELOPE = "elliptic_envelope"
    MAHALANOBIS = "mahalanobis"
    COSINE_DISTANCE = "cosine_distance"
    ENSEMBLE = "ensemble"


class ThreatLevel(str, Enum):
    """Threat severity levels."""
    BENIGN = "benign"
    SUSPICIOUS = "suspicious"
    MALICIOUS = "malicious"
    CRITICAL = "critical"


@dataclass
class DetectionConfig:
    """Configuration for a detection method."""
    method: DetectionMethod
    enabled: bool = True
    weight: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)
    threshold: float | None = None  # Override default threshold


@dataclass
class AnomalyResult:
    """Result of anomaly detection for a single embedding."""
    doc_id: str
    index: int
    is_anomaly: bool
    anomaly_score: float
    threat_level: ThreatLevel
    method_scores: dict[str, float] = field(default_factory=dict)
    explanation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class QuarantineEntry:
    """Quarantined document entry."""
    doc_id: str
    embedding: np.ndarray
    anomaly_result: AnomalyResult
    original_metadata: dict[str, Any]
    quarantined_at: float = field(default_factory=time.time)
    review_status: str = "pending"  # pending, reviewed, cleared, confirmed
    reviewer: str | None = None
    review_notes: str = ""


@dataclass
class TrainingStats:
    """Statistics from model training."""
    n_samples: int
    n_features: int
    methods_trained: list[str]
    training_time_ms: float
    contamination_estimate: float
    feature_stats: dict[str, Any] = field(default_factory=dict)


class PoisoningDetector:
    """
    Data Poisoning Detection for RAG Systems.
    
    Detects poisoned/backdoored documents in the embedding space using
    multiple complementary detection methods:
    
    - **Isolation Forest**: Tree-based isolation (fast, good for high-dim)
    - **Local Outlier Factor**: Density-based local anomalies
    - **One-Class SVM**: Boundary-based novelty detection
    - **Elliptic Envelope**: Gaussian assumption for outliers
    - **Mahalanobis Distance**: Statistical distance from centroid
    - **Cosine Distance**: Angular distance from neighborhood
    
    Features:
    - Ensemble voting for robust detection
    - Incremental training support
    - Quarantine management with review workflow
    - Model persistence (save/load)
    - Explainable anomaly scoring
    
    Example:
        detector = PoisoningDetector(
            methods=[DetectionMethod.ISOLATION_FOREST, DetectionMethod.LOCAL_OUTLIER_FACTOR],
            contamination=0.01,
        )
        
        detector.train(clean_embeddings)
        results = detector.detect(new_embeddings, doc_ids)
        
        for result in results:
            if result.is_anomaly:
                detector.quarantine(result.doc_id, result)
    """
    
    DEFAULT_CONTAMINATION = 0.01
    DEFAULT_N_ESTIMATORS = 200
    DEFAULT_MAX_SAMPLES = "auto"
    
    def __init__(
        self,
        methods: list[DetectionMethod] | None = None,
        contamination: float = DEFAULT_CONTAMINATION,
        n_estimators: int = DEFAULT_N_ESTIMATORS,
        max_samples: int | str = DEFAULT_MAX_SAMPLES,
        random_state: int = 42,
        n_jobs: int = -1,
        pca_dim: int | None = None,
        ensemble_voting: str = "soft",  # soft, hard, weighted
        custom_weights: dict[DetectionMethod, float] | None = None,
    ):
        """
        Initialize Poisoning Detector.
        
        Args:
            methods: List of detection methods to use
            contamination: Expected proportion of outliers
            n_estimators: Number of trees for Isolation Forest
            max_samples: Samples per tree
            random_state: Random seed
            n_jobs: Parallel jobs (-1 = all cores)
            pca_dim: Optional PCA dimension reduction before detection
            ensemble_voting: Voting strategy for ensemble
            custom_weights: Custom weights for each method
        """
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required. Install: pip install scikit-learn")
        
        self.methods = methods or [
            DetectionMethod.ISOLATION_FOREST,
            DetectionMethod.LOCAL_OUTLIER_FACTOR,
            DetectionMethod.MAHALANOBIS,
        ]
        
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.pca_dim = pca_dim
        self.ensemble_voting = ensemble_voting
        self.custom_weights = custom_weights or {}
        
        # Models
        self._models: dict[DetectionMethod, Any] = {}
        self._scaler = StandardScaler()
        self._pca: PCA | None = None
        self._is_fitted = False
        
        # Statistics
        self._training_stats: TrainingStats | None = None
        self._feature_mean: np.ndarray | None = None
        self._feature_cov: np.ndarray | None = None
        self._cov_inv: np.ndarray | None = None
        
        # Quarantine
        self._quarantine: dict[str, QuarantineEntry] = {}
        
        # Thresholds (will be calibrated during training)
        self._thresholds: dict[DetectionMethod, float] = {}
        
        logger.info(f"PoisoningDetector initialized with methods: {[m.value for m in self.methods]}")
    
    def train(
        self,
        embeddings: np.ndarray,
        doc_ids: list[str] | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> TrainingStats:
        """
        Train detector on clean embeddings.
        
        Args:
            embeddings: Training embeddings of shape (n_samples, n_features)
            doc_ids: Optional document IDs
            metadata: Optional metadata per document
            
        Returns:
            TrainingStats with training information
        """
        import time
        start_time = time.perf_counter()
        
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2D, got shape {embeddings.shape}")
        
        n_samples, n_features = embeddings.shape
        logger.info(f"Training on {n_samples} samples, {n_features} features")
        
        # Scale features
        X_scaled = self._scaler.fit_transform(embeddings)
        
        # Optional PCA
        if self.pca_dim and self.pca_dim < n_features:
            self._pca = PCA(n_components=self.pca_dim, random_state=self.random_state)
            X_scaled = self._pca.fit_transform(X_scaled)
            n_features = self.pca_dim
            logger.info(f"Applied PCA: reduced to {n_features} dimensions")
        
        # Compute statistics for Mahalanobis
        self._feature_mean = np.mean(X_scaled, axis=0)
        self._feature_cov = np.cov(X_scaled, rowvar=False)
        
        # Regularize covariance for inversion
        reg = 1e-6 * np.eye(n_features)
        self._cov_inv = np.linalg.inv(self._feature_cov + reg)
        
        # Train each method
        trained_methods = []
        
        for method in self.methods:
            if not self._train_method(method, X_scaled):
                logger.warning(f"Failed to train {method.value}")
                continue
            trained_methods.append(method.value)
        
        # Calibrate thresholds on training data
        self._calibrate_thresholds(X_scaled)
        
        self._is_fitted = True
        training_time = (time.perf_counter() - start_time) * 1000
        
        stats = TrainingStats(
            n_samples=n_samples,
            n_features=n_features,
            methods_trained=trained_methods,
            training_time_ms=training_time,
            contamination_estimate=self.contamination,
            feature_stats={
                "mean_norm": float(np.linalg.norm(self._feature_mean)),
                "cov_trace": float(np.trace(self._feature_cov)),
                "condition_number": float(np.linalg.cond(self._feature_cov)),
            },
        )
        
        self._training_stats = stats
        logger.info(f"Training completed in {training_time:.1f}ms. Methods: {trained_methods}")
        
        return stats
    
    def _train_method(self, method: DetectionMethod, X: np.ndarray) -> bool:
        """Train a specific detection method."""
        try:
            if method == DetectionMethod.ISOLATION_FOREST:
                model = IsolationForest(
                    n_estimators=self.n_estimators,
                    max_samples=self.max_samples,
                    contamination=self.contamination,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                    verbose=0,
                )
                model.fit(X)
                self._models[method] = model
            
            elif method == DetectionMethod.LOCAL_OUTLIER_FACTOR:
                # LOF doesn't have a predict method in sklearn, use fit_predict
                n_neighbors = min(20, max(2, len(X) // 10))
                model = LocalOutlierFactor(
                    n_neighbors=n_neighbors,
                    contamination=self.contamination,
                    novelty=True,  # Enable predict for new data
                    n_jobs=self.n_jobs,
                )
                model.fit(X)
                self._models[method] = model
            
            elif method == DetectionMethod.ONE_CLASS_SVM:
                model = OneClassSVM(
                    kernel="rbf",
                    gamma="scale",
                    nu=self.contamination,
                )
                model.fit(X)
                self._models[method] = model
            
            elif method == DetectionMethod.ELLIPTIC_ENVELOPE:
                model = EllipticEnvelope(
                    contamination=self.contamination,
                    random_state=self.random_state,
                    support_fraction=None,
                )
                model.fit(X)
                self._models[method] = model
            
            elif method in (DetectionMethod.MAHALANOBIS, DetectionMethod.COSINE_DISTANCE):
                # Statistical methods don't need explicit model training
                self._models[method] = "statistical"
            
            else:
                logger.warning(f"Unknown method: {method}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Training failed for {method.value}: {e}")
            return False
    
    def _calibrate_thresholds(self, X: np.ndarray) -> None:
        """Calibrate detection thresholds on training data."""
        # Get scores for each method on training data
        method_scores = {}
        
        for method in self.methods:
            if method not in self._models:
                continue
            
            scores = self._score_method(method, X)
            method_scores[method] = scores
            
            # Set threshold at (1 - contamination) quantile
            if method in (DetectionMethod.ISOLATION_FOREST, DetectionMethod.ONE_CLASS_SVM,
                          DetectionMethod.ELLIPTIC_ENVELOPE):
                # These return -1 for anomalies, 1 for normal
                # For IF, decision_function returns anomaly score (lower = more anomalous)
                threshold = np.quantile(scores, self.contamination)
            else:
                # For LOF, Mahalanobis, Cosine: higher = more anomalous
                threshold = np.quantile(scores, 1 - self.contamination)
            
            self._thresholds[method] = float(threshold)
            logger.debug(f"{method.value} threshold: {threshold:.4f}")
    
    def _score_method(self, method: DetectionMethod, X: np.ndarray) -> np.ndarray:
        """Get anomaly scores for a method."""
        model = self._models.get(method)
        
        if method == DetectionMethod.ISOLATION_FOREST:
            # decision_function: lower = more anomalous
            return -model.decision_function(X)
        
        elif method == DetectionMethod.LOCAL_OUTLIER_FACTOR:
            # negative_outlier_factor_: lower = more anomalous (but we want higher = anomalous)
            return -model.negative_outlier_factor_
        
        elif method == DetectionMethod.ONE_CLASS_SVM:
            # decision_function: lower = more anomalous
            return -model.decision_function(X)
        
        elif method == DetectionMethod.ELLIPTIC_ENVELOPE:
            # decision_function: lower = more anomalous
            return -model.decision_function(X)
        
        elif method == DetectionMethod.MAHALANOBIS:
            # Mahalanobis distance
            diff = X - self._feature_mean
            return np.sqrt(np.sum(diff @ self._cov_inv * diff, axis=1))
        
        elif method == DetectionMethod.COSINE_DISTANCE:
            # Average cosine distance to k nearest neighbors
            from sklearn.neighbors import NearestNeighbors
            k = min(10, len(X) - 1)
            nbrs = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
            distances, _ = nbrs.kneighbors(X)
            return np.mean(distances[:, 1:], axis=1)  # Exclude self (distance 0)
        
        return np.zeros(len(X))
    
    def detect(
        self,
        embeddings: np.ndarray,
        doc_ids: list[str] | None = None,
        metadata: list[dict[str, Any]] | None = None,
        return_all_scores: bool = False,
    ) -> list[AnomalyResult]:
        """
        Detect anomalies in new embeddings.
        
        Args:
            embeddings: Embeddings to check, shape (n_samples, n_features)
            doc_ids: Optional document IDs
            metadata: Optional metadata per document
            return_all_scores: Include individual method scores in results
            
        Returns:
            List of AnomalyResult objects
        """
        if not self._is_fitted:
            raise RuntimeError("Detector not trained. Call train() first.")
        
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        n_samples = embeddings.shape[0]
        
        if doc_ids is None:
            doc_ids = [f"doc_{i}" for i in range(n_samples)]
        elif len(doc_ids) != n_samples:
            raise ValueError("doc_ids length must match embeddings count")
        
        if metadata is None:
            metadata = [{} for _ in range(n_samples)]
        elif len(metadata) != n_samples:
            raise ValueError("metadata length must match embeddings count")
        
        # Scale and transform
        X_scaled = self._scaler.transform(embeddings)
        if self._pca:
            X_scaled = self._pca.transform(X_scaled)
        
        # Get scores from each method
        all_scores = {}
        for method in self.methods:
            if method in self._models:
                all_scores[method] = self._score_method(method, X_scaled)
        
        # Combine scores
        results = []
        for i in range(n_samples):
            method_scores = {m.value: float(all_scores[m][i]) for m in all_scores}
            
            # Ensemble decision
            is_anomaly, ensemble_score = self._ensemble_decision(
                {m: all_scores[m][i] for m in all_scores},
                {m: self._thresholds.get(m, 0) for m in all_scores},
            )
            
            # Determine threat level
            threat_level = self._determine_threat_level(ensemble_score, method_scores)
            
            # Generate explanation
            explanation = self._generate_explanation(method_scores, is_anomaly)
            
            result = AnomalyResult(
                doc_id=doc_ids[i],
                index=i,
                is_anomaly=is_anomaly,
                anomaly_score=float(ensemble_score),
                threat_level=threat_level,
                method_scores=method_scores if return_all_scores else {},
                explanation=explanation,
                metadata=metadata[i],
            )
            results.append(result)
        
        n_anomalies = sum(1 for r in results if r.is_anomaly)
        logger.info(f"Detection complete: {n_anomalies}/{n_samples} anomalies found")
        
        return results
    
    def _ensemble_decision(
        self,
        scores: dict[DetectionMethod, float],
        thresholds: dict[DetectionMethod, float],
    ) -> tuple[bool, float]:
        """Make ensemble decision from individual method scores."""
        if not scores:
            return False, 0.0
        
        votes = []
        weighted_scores = []
        total_weight = 0.0
        
        for method, score in scores.items():
            threshold = thresholds.get(method, 0)
            weight = self.custom_weights.get(method, 1.0)
            
            # Normalize score to [0, 1] anomaly probability
            if method in (DetectionMethod.ISOLATION_FOREST, DetectionMethod.ONE_CLASS_SVM,
                          DetectionMethod.ELLIPTIC_ENVELOPE):
                # Lower score = more anomalous, threshold is lower quantile
                normalized = 1.0 / (1.0 + np.exp(score - threshold))
            else:
                # Higher score = more anomalous, threshold is upper quantile
                normalized = 1.0 / (1.0 + np.exp(threshold - score))
            
            is_anom = score > threshold if method not in (
                DetectionMethod.ISOLATION_FOREST, DetectionMethod.ONE_CLASS_SVM,
                DetectionMethod.ELLIPTIC_ENVELOPE
            ) else score < threshold
            
            votes.append((is_anom, weight))
            weighted_scores.append(normalized * weight)
            total_weight += weight
        
        if self.ensemble_voting == "hard":
            # Majority vote
            anomaly_votes = sum(w for v, w in votes if v)
            normal_votes = sum(w for v, w in votes if not v)
            is_anomaly = anomaly_votes > normal_votes
            ensemble_score = anomaly_votes / (anomaly_votes + normal_votes) if (anomaly_votes + normal_votes) > 0 else 0
        
        elif self.ensemble_voting == "weighted":
            # Weighted average
            ensemble_score = sum(weighted_scores) / total_weight if total_weight > 0 else 0
            is_anomaly = ensemble_score > 0.5
        
        else:  # soft voting
            ensemble_score = sum(weighted_scores) / total_weight if total_weight > 0 else 0
            is_anomaly = ensemble_score > 0.5
        
        return is_anomaly, ensemble_score
    
    def _determine_threat_level(
        self,
        ensemble_score: float,
        method_scores: dict[str, float],
    ) -> ThreatLevel:
        """Determine threat level from scores."""
        if ensemble_score >= 0.9:
            return ThreatLevel.CRITICAL
        elif ensemble_score >= 0.7:
            return ThreatLevel.MALICIOUS
        elif ensemble_score >= 0.5:
            return ThreatLevel.SUSPICIOUS
        else:
            return ThreatLevel.BENIGN
    
    def _generate_explanation(
        self,
        method_scores: dict[str, float],
        is_anomaly: bool,
    ) -> str:
        """Generate human-readable explanation."""
        if not is_anomaly:
            return "No significant anomalies detected"
        
        # Find top contributing methods
        sorted_methods = sorted(method_scores.items(), key=lambda x: x[1], reverse=True)
        top_methods = [m for m, s in sorted_methods[:3]]
        
        return f"Anomaly detected by: {', '.join(top_methods)}"
    
    def quarantine(
        self,
        doc_id: str,
        embedding: np.ndarray,
        anomaly_result: AnomalyResult,
        original_metadata: dict[str, Any] | None = None,
    ) -> QuarantineEntry:
        """
        Quarantine a suspicious document.
        
        Args:
            doc_id: Document ID
            embedding: Document embedding
            anomaly_result: Detection result
            original_metadata: Original document metadata
            
        Returns:
            QuarantineEntry for the quarantined document
        """
        entry = QuarantineEntry(
            doc_id=doc_id,
            embedding=embedding.copy(),
            anomaly_result=anomaly_result,
            original_metadata=original_metadata or {},
        )
        
        self._quarantine[doc_id] = entry
        logger.warning(f"Quarantined document: {doc_id} (threat: {anomaly_result.threat_level.value})")
        
        return entry
    
    def get_quarantine(self, doc_id: str | None = None) -> list[QuarantineEntry]:
        """Get quarantined documents."""
        if doc_id:
            return [self._quarantine[doc_id]] if doc_id in self._quarantine else []
        return list(self._quarantine.values())
    
    def release_quarantine(
        self,
        doc_id: str,
        reviewer: str,
        notes: str = "",
    ) -> bool:
        """Release document from quarantine after review."""
        if doc_id not in self._quarantine:
            return False
        
        entry = self._quarantine[doc_id]
        entry.review_status = "cleared"
        entry.reviewer = reviewer
        entry.review_notes = notes
        logger.info(f"Released from quarantine: {doc_id} (reviewer: {reviewer})")
        return True
    
    def confirm_threat(
        self,
        doc_id: str,
        reviewer: str,
        notes: str = "",
    ) -> bool:
        """Confirm document as malicious threat."""
        if doc_id not in self._quarantine:
            return False
        
        entry = self._quarantine[doc_id]
        entry.review_status = "confirmed"
        entry.reviewer = reviewer
        entry.review_notes = notes
        logger.critical(f"Confirmed threat: {doc_id} (reviewer: {reviewer})")
        return True
    
    def remove_quarantine(self, doc_id: str) -> bool:
        """Permanently remove from quarantine."""
        if doc_id in self._quarantine:
            del self._quarantine[doc_id]
            return True
        return False
    
    def save_model(self, path: str | Path) -> None:
        """Save trained model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            "models": self._models,
            "scaler": self._scaler,
            "pca": self._pca,
            "is_fitted": self._is_fitted,
            "training_stats": self._training_stats,
            "feature_mean": self._feature_mean,
            "feature_cov": self._feature_cov,
            "cov_inv": self._cov_inv,
            "thresholds": self._thresholds,
            "config": {
                "methods": self.methods,
                "contamination": self.contamination,
                "n_estimators": self.n_estimators,
                "max_samples": self.max_samples,
                "random_state": self.random_state,
                "pca_dim": self.pca_dim,
                "ensemble_voting": self.ensemble_voting,
                "custom_weights": self.custom_weights,
            },
        }
        
        with open(path, "wb") as f:
            pickle.dump(state, f)
        
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load_model(cls, path: str | Path) -> PoisoningDetector:
        """Load trained model from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        
        config = state["config"]
        detector = cls(**config)
        
        detector._models = state["models"]
        detector._scaler = state["scaler"]
        detector._pca = state["pca"]
        detector._is_fitted = state["is_fitted"]
        detector._training_stats = state["training_stats"]
        detector._feature_mean = state["feature_mean"]
        detector._feature_cov = state["feature_cov"]
        detector._cov_inv = state["cov_inv"]
        detector._thresholds = state["thresholds"]
        
        logger.info(f"Model loaded from {path}")
        return detector
    
    def get_training_stats(self) -> TrainingStats | None:
        """Get training statistics."""
        return self._training_stats
    
    def is_fitted(self) -> bool:
        """Check if detector is trained."""
        return self._is_fitted


# Convenience function for quick detection
def quick_detect(
    train_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    contamination: float = 0.01,
) -> list[AnomalyResult]:
    """Quick anomaly detection with default settings."""
    detector = PoisoningDetector(contamination=contamination)
    detector.train(train_embeddings)
    return detector.detect(test_embeddings)


# Statistical utilities
def compute_mahalanobis_distance(
    X: np.ndarray,
    mean: np.ndarray | None = None,
    cov_inv: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Mahalanobis distance for each sample."""
    if mean is None:
        mean = np.mean(X, axis=0)
    if cov_inv is None:
        cov = np.cov(X, rowvar=False)
        cov_inv = np.linalg.inv(cov + 1e-6 * np.eye(cov.shape[0]))
    
    diff = X - mean
    return np.sqrt(np.sum(diff @ cov_inv * diff, axis=1))


def compute_cosine_anomaly_scores(
    X: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Compute anomaly scores based on cosine distance to k-NN."""
    from sklearn.neighbors import NearestNeighbors
    k = min(k, len(X) - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
    distances, _ = nbrs.kneighbors(X)
    return np.mean(distances[:, 1:], axis=1)
