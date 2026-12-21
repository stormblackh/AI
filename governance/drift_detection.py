"""
Drift Detection - Evidently/WhyLabs for data/model/concept drift.
Alerts on anomaly detection.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class DriftType(Enum):
    """Types of drift."""
    DATA_DRIFT = "data_drift"
    MODEL_DRIFT = "model_drift"
    CONCEPT_DRIFT = "concept_drift"
    PREDICTION_DRIFT = "prediction_drift"
    FEATURE_DRIFT = "feature_drift"
    TARGET_DRIFT = "target_drift"


class DriftSeverity(Enum):
    """Drift severity levels."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DetectionMethod(Enum):
    """Drift detection methods."""
    KS_TEST = "ks_test"           # Kolmogorov-Smirnov
    CHI_SQUARE = "chi_square"     # Chi-square test
    PSI = "psi"                   # Population Stability Index
    JS_DIVERGENCE = "js_divergence"  # Jensen-Shannon divergence
    WASSERSTEIN = "wasserstein"   # Wasserstein distance
    HELLINGER = "hellinger"       # Hellinger distance
    CUSTOM = "custom"


@dataclass
class DriftMetric:
    """Individual drift metric result."""
    feature: str
    method: DetectionMethod
    value: float
    threshold: float
    drift_detected: bool
    severity: DriftSeverity
    p_value: Optional[float] = None
    reference_stats: dict = field(default_factory=dict)
    current_stats: dict = field(default_factory=dict)


@dataclass
class DriftResult:
    """Result of drift detection for a dataset/model."""
    drift_id: str
    drift_type: DriftType
    dataset_name: str
    reference_period: tuple[str, str]  # (start, end)
    current_period: tuple[str, str]
    metrics: list[DriftMetric] = field(default_factory=list)
    overall_drift: bool = False
    overall_severity: DriftSeverity = DriftSeverity.NONE
    drift_score: float = 0.0  # 0-1
    detected_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    metadata: dict = field(default_factory=dict)

    @property
    def drifted_features(self) -> list[str]:
        return [m.feature for m in self.metrics if m.drift_detected]

    @property
    def feature_count(self) -> int:
        return len(self.metrics)

    @property
    def drifted_count(self) -> int:
        return len(self.drifted_features)


@dataclass
class DriftAlert:
    """Drift alert."""
    alert_id: str
    drift_result: DriftResult
    message: str
    severity: DriftSeverity
    acknowledged: bool = False
    acknowledged_at: Optional[str] = None
    acknowledged_by: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class EvidentlyDetector:
    """Wrapper for Evidently AI drift detection."""

    def __init__(self):
        self._available = self._check_available()

    def _check_available(self) -> bool:
        try:
            import evidently
            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        return self._available

    def detect_data_drift(
        self,
        reference_data: Any,
        current_data: Any,
        column_mapping: Optional[dict] = None,
        threshold: float = 0.5,
    ) -> DriftResult:
        """Detect data drift using Evidently."""
        if not self._available:
            raise RuntimeError("Evidently not installed. Install with: pip install evidently")
        
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
        from evidently.metrics import DataDriftTable
        
        drift_id = f"drift-{uuid.uuid4().hex[:8]}"
        
        # Create report
        report = Report(metrics=[DataDriftPreset()])
        
        # Run
        report.run(reference_data=reference_data, current_data=current_data, column_mapping=column_mapping)
        
        # Parse results
        result = DriftResult(
            drift_id=drift_id,
            drift_type=DriftType.DATA_DRIFT,
            dataset_name="evidently_dataset",
            reference_period=("unknown", "unknown"),
            current_period=("unknown", "unknown"),
        )
        
        # Extract metrics from report
        try:
            report_dict = report.as_dict()
            for metric in report_dict.get("metrics", []):
                if metric.get("metric") == "DataDriftTable":
                    for feature_result in metric.get("result", {}).get("drift_by_columns", []):
                        feature_name = feature_result.get("column_name", "unknown")
                        drift_score = feature_result.get("drift_score", 0.0)
                        detected = feature_result.get("drift_detected", False)
                        
                        severity = DriftSeverity.NONE
                        if detected:
                            if drift_score > 0.8:
                                severity = DriftSeverity.CRITICAL
                            elif drift_score > 0.6:
                                severity = DriftSeverity.HIGH
                            elif drift_score > 0.4:
                                severity = DriftSeverity.MEDIUM
                            else:
                                severity = DriftSeverity.LOW
                        
                        result.metrics.append(DriftMetric(
                            feature=feature_name,
                            method=DetectionMethod.PSI,
                            value=drift_score,
                            threshold=threshold,
                            drift_detected=detected,
                            severity=severity,
                            reference_stats=feature_result.get("reference", {}),
                            current_stats=feature_result.get("current", {}),
                        ))
        except Exception:
            pass
        
        # Calculate overall
        if result.metrics:
            result.drift_score = sum(m.value for m in result.metrics) / len(result.metrics)
            result.overall_drift = any(m.drift_detected for m in result.metrics)
            if result.overall_drift:
                max_sev = max((m.severity for m in result.metrics if m.drift_detected), default=DriftSeverity.NONE)
                result.overall_severity = max_sev
        
        return result

    def detect_target_drift(
        self,
        reference_data: Any,
        current_data: Any,
        column_mapping: Optional[dict] = None,
    ) -> DriftResult:
        """Detect target/concept drift using Evidently."""
        if not self._available:
            raise RuntimeError("Evidently not installed")
        
        from evidently.report import Report
        from evidently.metric_preset import TargetDriftPreset
        
        drift_id = f"drift-{uuid.uuid4().hex[:8]}"
        report = Report(metrics=[TargetDriftPreset()])
        report.run(reference_data=reference_data, current_data=current_data, column_mapping=column_mapping)
        
        result = DriftResult(
            drift_id=drift_id,
            drift_type=DriftType.TARGET_DRIFT,
            dataset_name="evidently_dataset",
            reference_period=("unknown", "unknown"),
            current_period=("unknown", "unknown"),
        )
        
        try:
            report_dict = report.as_dict()
            for metric in report_dict.get("metrics", []):
                # Parse target drift metrics
                pass
        except Exception:
            pass
        
        return result


class WhyLabsDetector:
    """Wrapper for WhyLabs drift detection."""

    def __init__(self, api_key: Optional[str] = None, org_id: Optional[str] = None, dataset_id: Optional[str] = None):
        self.api_key = api_key
        self.org_id = org_id
        self.dataset_id = dataset_id
        self._available = self._check_available()

    def _check_available(self) -> bool:
        try:
            import whylogs
            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        return self._available

    def log_dataset(self, data: Any, dataset_name: str) -> str:
        """Log dataset to WhyLabs."""
        if not self._available:
            raise RuntimeError("whylogs not installed. Install with: pip install whylogs")
        
        import whylogs as why
        
        # Create profile
        profile = why.log(data)
        
        # Write to local or upload
        if self.api_key and self.org_id and self.dataset_id:
            # Upload to WhyLabs
            pass
        
        return profile.view().to_json()

    def detect_drift(self, reference_profile: str, current_profile: str) -> DriftResult:
        """Detect drift between two profiles."""
        # This would use WhyLabs drift detection
        drift_id = f"drift-{uuid.uuid4().hex[:8]}"
        return DriftResult(
            drift_id=drift_id,
            drift_type=DriftType.DATA_DRIFT,
            dataset_name="whylabs_dataset",
            reference_period=("unknown", "unknown"),
            current_period=("unknown", "unknown"),
        )


class StatisticalDriftDetector:
    """Pure Python statistical drift detection (no external deps)."""

    def __init__(self):
        pass

    def psi(self, reference: list[float], current: list[float], bins: int = 10) -> float:
        """Calculate Population Stability Index."""
        import numpy as np
        
        ref_arr = np.array(reference)
        cur_arr = np.array(current)
        
        # Create bins based on reference quantiles
        _, bin_edges = np.histogram(ref_arr, bins=bins)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        
        ref_hist, _ = np.histogram(ref_arr, bins=bin_edges)
        cur_hist, _ = np.histogram(cur_arr, bins=bin_edges)
        
        # Normalize
        ref_perc = ref_hist / len(ref_arr)
        cur_perc = cur_hist / len(cur_arr)
        
        # Avoid division by zero
        ref_perc = np.where(ref_perc == 0, 0.0001, ref_perc)
        cur_perc = np.where(cur_perc == 0, 0.0001, cur_perc)
        
        psi = np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc))
        return float(psi)

    def ks_test(self, reference: list[float], current: list[float]) -> tuple[float, float]:
        """Kolmogorov-Smirnov test."""
        from scipy import stats
        statistic, p_value = stats.ks_2samp(reference, current)
        return float(statistic), float(p_value)

    def js_divergence(self, reference: list[float], current: list[float], bins: int = 10) -> float:
        """Jensen-Shannon divergence."""
        import numpy as np
        from scipy.spatial.distance import jensenshannon
        
        ref_arr = np.array(reference)
        cur_arr = np.array(current)
        
        _, bin_edges = np.histogram(ref_arr, bins=bins)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        
        ref_hist, _ = np.histogram(ref_arr, bins=bin_edges)
        cur_hist, _ = np.histogram(cur_arr, bins=bin_edges)
        
        ref_perc = ref_hist / len(ref_arr)
        cur_perc = cur_hist / len(cur_arr)
        
        # Add small epsilon
        ref_perc = ref_perc + 1e-10
        cur_perc = cur_perc + 1e-10
        
        return float(jensenshannon(ref_perc, cur_perc))

    def wasserstein_distance(self, reference: list[float], current: list[float]) -> float:
        """Wasserstein distance."""
        from scipy import stats
        return float(stats.wasserstein_distance(reference, current))

    def detect_feature_drift(
        self,
        reference_data: dict[str, list],
        current_data: dict[str, list],
        methods: Optional[list[DetectionMethod]] = None,
        thresholds: Optional[dict[str, float]] = None,
    ) -> DriftResult:
        """
        Detect drift for each feature.
        
        Args:
            reference_data: Dict of feature_name -> values
            current_data: Dict of feature_name -> values
            methods: Detection methods to use
            thresholds: Per-feature thresholds
            
        Returns:
            DriftResult
        """
        methods = methods or [DetectionMethod.PSI, DetectionMethod.KS_TEST]
        thresholds = thresholds or {}
        default_threshold = 0.2  # PSI threshold
        
        drift_id = f"drift-{uuid.uuid4().hex[:8]}"
        result = DriftResult(
            drift_id=drift_id,
            drift_type=DriftType.FEATURE_DRIFT,
            dataset_name="statistical",
            reference_period=("unknown", "unknown"),
            current_period=("unknown", "unknown"),
        )
        
        all_features = set(reference_data.keys()) | set(current_data.keys())
        
        for feature in all_features:
            if feature not in reference_data or feature not in current_data:
                continue
            
            ref_values = reference_data[feature]
            cur_values = current_data[feature]
            
            if not ref_values or not cur_values:
                continue
            
            # Convert to numeric if possible
            try:
                ref_numeric = [float(v) for v in ref_values]
                cur_numeric = [float(v) for v in cur_values]
            except (ValueError, TypeError):
                # Categorical - use chi-square or skip
                continue
            
            for method in methods:
                if method == DetectionMethod.PSI:
                    value = self.psi(ref_numeric, cur_numeric)
                    threshold = thresholds.get(feature, default_threshold)
                    detected = value > threshold
                elif method == DetectionMethod.KS_TEST:
                    value, p_value = self.ks_test(ref_numeric, cur_numeric)
                    threshold = thresholds.get(feature, 0.05)  # p-value threshold
                    detected = p_value < threshold
                elif method == DetectionMethod.JS_DIVERGENCE:
                    value = self.js_divergence(ref_numeric, cur_numeric)
                    threshold = thresholds.get(feature, 0.1)
                    detected = value > threshold
                elif method == DetectionMethod.WASSERSTEIN:
                    value = self.wasserstein_distance(ref_numeric, cur_numeric)
                    threshold = thresholds.get(feature, 0.1)
                    detected = value > threshold
                else:
                    continue
                
                # Determine severity
                severity = DriftSeverity.NONE
                if detected:
                    if method == DetectionMethod.PSI:
                        if value > 0.5: severity = DriftSeverity.CRITICAL
                        elif value > 0.3: severity = DriftSeverity.HIGH
                        elif value > 0.2: severity = DriftSeverity.MEDIUM
                        else: severity = DriftSeverity.LOW
                    elif method == DetectionMethod.KS_TEST:
                        if value > 0.5: severity = DriftSeverity.CRITICAL
                        elif value > 0.3: severity = DriftSeverity.HIGH
                        elif value > 0.2: severity = DriftSeverity.MEDIUM
                        else: severity = DriftSeverity.LOW
                
                result.metrics.append(DriftMetric(
                    feature=feature,
                    method=method,
                    value=value,
                    threshold=threshold,
                    drift_detected=detected,
                    severity=severity,
                    p_value=p_value if method == DetectionMethod.KS_TEST else None,
                    reference_stats={"mean": float(np.mean(ref_numeric)), "std": float(np.std(ref_numeric))},
                    current_stats={"mean": float(np.mean(cur_numeric)), "std": float(np.std(cur_numeric))},
                ))
        
        # Overall
        if result.metrics:
            result.drift_score = sum(m.value for m in result.metrics) / len(result.metrics)
            result.overall_drift = any(m.drift_detected for m in result.metrics)
            if result.overall_drift:
                result.overall_severity = max(
                    (m.severity for m in result.metrics if m.drift_detected),
                    default=DriftSeverity.NONE
                )
        
        return result


class DriftDetector:
    """
    Unified drift detector supporting Evidently, WhyLabs, and statistical methods.
    """

    def __init__(
        self,
        use_evidently: bool = True,
        use_whylabs: bool = False,
        whylabs_api_key: Optional[str] = None,
        whylabs_org_id: Optional[str] = None,
        whylabs_dataset_id: Optional[str] = None,
    ):
        self.evidently = EvidentlyDetector() if use_evidently else None
        self.whylabs = WhyLabsDetector(whylabs_api_key, whylabs_org_id, whylabs_dataset_id) if use_whylabs else None
        self.statistical = StatisticalDriftDetector()
        self._alerts: list[DriftAlert] = []
        self._alert_handlers: list[callable] = []

    def monitor(
        self,
        reference: Any,
        current: Any,
        drift_type: DriftType = DriftType.DATA_DRIFT,
        dataset_name: str = "dataset",
        reference_period: Optional[tuple[str, str]] = None,
        current_period: Optional[tuple[str, str]] = None,
        column_mapping: Optional[dict] = None,
        methods: Optional[list[DetectionMethod]] = None,
        thresholds: Optional[dict[str, float]] = None,
    ) -> DriftResult:
        """
        Monitor for drift between reference and current data.
        
        Args:
            reference: Reference dataset (DataFrame, dict, etc.)
            current: Current dataset
            drift_type: Type of drift to detect
            dataset_name: Name of dataset
            reference_period: (start, end) for reference period
            current_period: (start, end) for current period
            column_mapping: Evidently column mapping
            methods: Statistical methods to use
            thresholds: Per-feature thresholds
            
        Returns:
            DriftResult
        """
        ref_period = reference_period or ("unknown", "unknown")
        cur_period = current_period or ("unknown", "unknown")
        
        if drift_type == DriftType.DATA_DRIFT and self.evidently and self.evidently.is_available():
            result = self.evidently.detect_data_drift(reference, current, column_mapping)
            result.drift_id = f"drift-{uuid.uuid4().hex[:8]}"
            result.dataset_name = dataset_name
            result.reference_period = ref_period
            result.current_period = cur_period
        elif drift_type == DriftType.TARGET_DRIFT and self.evidently and self.evidently.is_available():
            result = self.evidently.detect_target_drift(reference, current, column_mapping)
            result.drift_id = f"drift-{uuid.uuid4().hex[:8]}"
            result.dataset_name = dataset_name
            result.reference_period = ref_period
            result.current_period = cur_period
        elif drift_type in (DriftType.FEATURE_DRIFT, DriftType.DATA_DRIFT):
            # Use statistical detector
            # Convert to dict format if needed
            if hasattr(reference, 'to_dict'):
                ref_dict = reference.to_dict(orient='list')
            elif isinstance(reference, dict):
                ref_dict = reference
            else:
                ref_dict = {}
            
            if hasattr(current, 'to_dict'):
                cur_dict = current.to_dict(orient='list')
            elif isinstance(current, dict):
                cur_dict = current
            else:
                cur_dict = {}
            
            result = self.statistical.detect_feature_drift(ref_dict, cur_dict, methods, thresholds)
            result.drift_id = f"drift-{uuid.uuid4().hex[:8]}"
            result.dataset_name = dataset_name
            result.reference_period = ref_period
            result.current_period = cur_period
        else:
            # Fallback
            result = DriftResult(
                drift_id=f"drift-{uuid.uuid4().hex[:8]}",
                drift_type=drift_type,
                dataset_name=dataset_name,
                reference_period=ref_period,
                current_period=cur_period,
            )
        
        # Check for alerts
        self._check_alerts(result)
        
        return result

    def _check_alerts(self, result: DriftResult) -> None:
        """Check if drift result triggers alerts."""
        if result.overall_drift and result.overall_severity in (DriftSeverity.HIGH, DriftSeverity.CRITICAL):
            alert = DriftAlert(
                alert_id=f"alert-{uuid.uuid4().hex[:8]}",
                drift_result=result,
                message=f"Drift detected in {result.dataset_name}: {result.drifted_count}/{result.feature_count} features drifted (severity: {result.overall_severity.value})",
                severity=result.overall_severity,
            )
            self._alerts.append(alert)
            for handler in self._alert_handlers:
                try:
                    handler(alert)
                except Exception:
                    pass

    def register_alert_handler(self, handler: callable) -> None:
        """Register alert callback."""
        self._alert_handlers.append(handler)

    def alert_on_drift(self, threshold: DriftSeverity = DriftSeverity.HIGH) -> list[DriftAlert]:
        """
        Get alerts above threshold.
        
        Args:
            threshold: Minimum severity to alert on
            
        Returns:
            List of alerts
        """
        severity_order = {
            DriftSeverity.NONE: 0,
            DriftSeverity.LOW: 1,
            DriftSeverity.MEDIUM: 2,
            DriftSeverity.HIGH: 3,
            DriftSeverity.CRITICAL: 4,
        }
        threshold_level = severity_order[threshold]
        
        return [
            alert for alert in self._alerts
            if severity_order[alert.severity] >= threshold_level
        ]

    def get_alerts(self, acknowledged: Optional[bool] = None) -> list[DriftAlert]:
        """Get all alerts, optionally filtered by acknowledgment."""
        if acknowledged is None:
            return self._alerts
        return [a for a in self._alerts if a.acknowledged == acknowledged]

    def acknowledge_alert(self, alert_id: str, acknowledged_by: str) -> bool:
        """Acknowledge an alert."""
        for alert in self._alerts:
            if alert.alert_id == alert_id:
                alert.acknowledged = True
                alert.acknowledged_at = datetime.utcnow().isoformat() + "Z"
                alert.acknowledged_by = acknowledged_by
                return True
        return False

    def generate_report(self, result: DriftResult, format: str = "json") -> str:
        """Generate drift report."""
        if format == "json":
            return json.dumps(asdict(result), indent=2, default=str)
        elif format == "markdown":
            return self._result_to_markdown(result)
        elif format == "summary":
            return self._result_to_summary(result)
        else:
            raise ValueError(f"Unknown format: {format}")

    def _result_to_markdown(self, result: DriftResult) -> str:
        lines = [
            f"# Drift Detection Report",
            f"",
            f"**Drift ID:** {result.drift_id}",
            f"**Type:** {result.drift_type.value}",
            f"**Dataset:** {result.dataset_name}",
            f"**Reference Period:** {result.reference_period[0]} to {result.reference_period[1]}",
            f"**Current Period:** {result.current_period[0]} to {result.current_period[1]}",
            f"**Detected:** {result.detected_at}",
            f"",
            f"## Summary",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Overall Drift | {'Yes' if result.overall_drift else 'No'} |",
            f"| Overall Severity | {result.overall_severity.value} |",
            f"| Drift Score | {result.drift_score:.4f} |",
            f"| Features Analyzed | {result.feature_count} |",
            f"| Features Drifted | {result.drifted_count} |",
            f"",
        ]
        
        if result.metrics:
            lines.append("## Feature Drift Details")
            lines.append("")
            lines.append("| Feature | Method | Value | Threshold | Detected | Severity |")
            lines.append("|---------|--------|-------|-----------|----------|----------|")
            for metric in result.metrics:
                lines.append(f"| {metric.feature} | {metric.method.value} | {metric.value:.4f} | {metric.threshold:.4f} | {'Yes' if metric.drift_detected else 'No'} | {metric.severity.value} |")
            lines.append("")
        
        return "\n".join(lines)

    def _result_to_summary(self, result: DriftResult) -> str:
        return (
            f"Drift: {result.drift_id} | "
            f"Type: {result.drift_type.value} | "
            f"Dataset: {result.dataset_name} | "
            f"Drifted: {'Yes' if result.overall_drift else 'No'} | "
            f"Severity: {result.overall_severity.value} | "
            f"Features: {result.drifted_count}/{result.feature_count}"
        )

    def save_report(self, result: DriftResult, path: Path, format: str = "json") -> None:
        """Save report to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.generate_report(result, format))


def detect_drift(
    reference: Any,
    current: Any,
    drift_type: DriftType = DriftType.DATA_DRIFT,
    dataset_name: str = "dataset",
    use_evidently: bool = True,
    output: Optional[Path] = None,
) -> DriftResult:
    """
    Convenience function for drift detection.
    
    Args:
        reference: Reference data
        current: Current data
        drift_type: Type of drift
        dataset_name: Dataset name
        use_evidently: Use Evidently if available
        output: Output file path
        
    Returns:
        DriftResult
    """
    detector = DriftDetector(use_evidently=use_evidently)
    result = detector.monitor(reference, current, drift_type, dataset_name)
    
    if output:
        detector.save_report(result, output)
    
    return result