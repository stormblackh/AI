"""
AI-Swarm Governance Package
Phase 26: Governance & Compliance

Provides:
- AI-BOM generation (SPDX, CycloneDX)
- Supply chain scanning (Syft, Grype, Trivy)
- Kill switch / panic button
- Compliance mapping (OWASP Top 10 LLM, NIST AI RMF, ISO 42001)
- Automated red-teaming (Garak, PyRIT, custom)
- Drift detection (Evidently, WhyLabs, statistical)
"""

from __future__ import annotations

# AI-BOM (P26-T1)
from .ai_bom import (
    AIBOM,
    AIComponent,
    ComponentType,
    DataInfo,
    Dependency,
    License,
    LicenseType,
    ModelInfo,
    generate,
    validate,
)

# Supply Chain Scan (P26-T2)
from .supply_chain_scan import (
    ConfigIssue,
    SBOMComponent,
    ScanReport,
    ScanTargetType,
    ScanTool,
    Severity,
    SupplyChainScanner,
    Vulnerability,
    scan_supply_chain,
)

# Kill Switch (P26-T4)
from .kill_switch import (
    CleanupAction,
    KillMethod,
    KillSwitch,
    KillSwitchState,
    KillSwitchStatus,
    activate_kill_switch,
    get_kill_switch,
    kill_switch_status,
    register_global_cleanup,
)

# Compliance Map (P26-T5)
from .compliance_map import (
    ComplianceMap,
    ComplianceReport,
    ComplianceStandard,
    Control,
    ControlAssessment,
    ControlStatus,
    Evidence,
    EvidenceType,
    ISO_42001_CONTROLS,
    NIST_AI_RMF_CONTROLS,
    OWASP_TOP_10_LLM_CONTROLS,
    create_compliance_map,
    quick_assess,
)

# Red Teaming Auto (P26-T3)
from .red_teaming_auto import (
    AttackCategory,
    AttackResult,
    AutoRedTeamer,
    ProbeResult,
    RedTeamReport,
    RedTeamTool,
    Severity as RedTeamSeverity,
    run_red_team,
)

# Drift Detection (P26-T4)
from .drift_detection import (
    DetectionMethod,
    DriftAlert,
    DriftDetector,
    DriftMetric,
    DriftResult,
    DriftSeverity,
    DriftType,
    EvidentlyDetector,
    StatisticalDriftDetector,
    WhyLabsDetector,
    detect_drift,
)

__version__ = "26.0.0"

__all__ = [
    # AI-BOM
    "AIBOM",
    "AIComponent",
    "ComponentType",
    "DataInfo",
    "Dependency",
    "License",
    "LicenseType",
    "ModelInfo",
    "generate",
    "validate",
    
    # Supply Chain Scan
    "ConfigIssue",
    "SBOMComponent",
    "ScanReport",
    "ScanTargetType",
    "ScanTool",
    "Severity",
    "SupplyChainScanner",
    "Vulnerability",
    "scan_supply_chain",
    
    # Kill Switch
    "CleanupAction",
    "KillMethod",
    "KillSwitch",
    "KillSwitchState",
    "KillSwitchStatus",
    "activate_kill_switch",
    "get_kill_switch",
    "kill_switch_status",
    "register_global_cleanup",
    
    # Compliance Map
    "ComplianceMap",
    "ComplianceReport",
    "ComplianceStandard",
    "Control",
    "ControlAssessment",
    "ControlStatus",
    "Evidence",
    "EvidenceType",
    "ISO_42001_CONTROLS",
    "NIST_AI_RMF_CONTROLS",
    "OWASP_TOP_10_LLM_CONTROLS",
    "create_compliance_map",
    "quick_assess",
    
    # Red Teaming
    "AttackCategory",
    "AttackResult",
    "AutoRedTeamer",
    "ProbeResult",
    "RedTeamReport",
    "RedTeamTool",
    "RedTeamSeverity",
    "run_red_team",
    
    # Drift Detection
    "DetectionMethod",
    "DriftAlert",
    "DriftDetector",
    "DriftMetric",
    "DriftResult",
    "DriftSeverity",
    "DriftType",
    "EvidentlyDetector",
    "StatisticalDriftDetector",
    "WhyLabsDetector",
    "detect_drift",
]

# Phase 26 Task mapping for reference
PHASE_26_TASKS = {
    "P26-T1": "ai_bom - AI Bill of Materials (SPDX, CycloneDX)",
    "P26-T2": "supply_chain_scan - Supply chain scanning (Syft, Grype, Trivy)",
    "P26-T3": "red_teaming_auto - Automated red-teaming (Garak, PyRIT, custom)",
    "P26-T4": "kill_switch + drift_detection - Kill switch & drift detection",
    "P26-T5": "compliance_map - Compliance mapping (OWASP, NIST, ISO)",
}

# Dependencies required
REQUIRED_DEPENDENCIES = {
    "core": [
        "cyclonedx-bom",
        "spdx-tools",
    ],
    "supply_chain": [
        "syft",
        "grype",
        "trivy",
    ],
    "red_teaming": [
        "garak",
        "pyrit",
    ],
    "drift_detection": [
        "evidently",
        "whylogs",
        "scipy",
        "numpy",
    ],
    "compliance": [],
}

OPTIONAL_DEPENDENCIES = {
    "whylabs": ["whylabs"],
    "yaml": ["pyyaml"],
}


def check_dependencies() -> dict[str, bool]:
    """Check which optional dependencies are available."""
    import importlib.util
    
    results = {}
    for category, deps in REQUIRED_DEPENDENCIES.items():
        for dep in deps:
            results[dep] = importlib.util.find_spec(dep.replace("-", "_")) is not None
    
    for category, deps in OPTIONAL_DEPENDENCIES.items():
        for dep in deps:
            results[dep] = importlib.util.find_spec(dep.replace("-", "_")) is not None
    
    return results


def get_missing_dependencies() -> list[str]:
    """Get list of missing required dependencies."""
    return [dep for dep, available in check_dependencies().items() if not available]


def install_dependencies(category: str = "all") -> list[str]:
    """Get pip install commands for dependencies."""
    cmds = []
    
    if category in ("all", "core"):
        cmds.append("pip install cyclonedx-bom spdx-tools")
    
    if category in ("all", "supply_chain"):
        cmds.append("pip install syft grype trivy")
        # Note: syft, grype, trivy are typically installed via binary releases
        # See: https://github.com/anchore/syft, https://github.com/anchore/grype, https://github.com/aquasecurity/trivy
    
    if category in ("all", "red_teaming"):
        cmds.append("pip install garak pyrit")
    
    if category in ("all", "drift_detection"):
        cmds.append("pip install evidently whylogs scipy numpy")
    
    if category in ("all", "whylabs"):
        cmds.append("pip install whylabs")
    
    if category in ("all", "yaml"):
        cmds.append("pip install pyyaml")
    
    return cmds