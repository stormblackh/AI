#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference Security Package - Phase 25

This package provides security enforcement layers for LLM inference:
- ZDR Enforcement (P25-T2): Zero-Data-Retention policy enforcement
- SafeTensors Enforcement (P25-T6): Safe model loading without pickle
- Secret Scanner (P25-T8): Secret detection in AI outputs

Exports:
    ZDREnforcer, ZDREnforcementConfig, EnforcementAction, EnforcementFinding, EnforcementResult
    SafeTensorsEnforcer, SafeTensorsConfig, ValidationResult, LoadResult, ConversionResult
    SecretScanner, SecretScannerConfig, ScanResult, SecretFinding, RedactionResult
"""

# Version
__version__ = "25.0.0"
__phase__ = "Phase 25 Inference Security"

from pathlib import Path  # perbaikan pre-existing v11
from typing import Any, Dict, List, Optional, Tuple, Union  # perbaikan pre-existing v11

# ==================== ZDR Enforcement (P25-T2) ====================
from .zdr_enforcement import (
    # Enums
    EnforcementAction,
    AuditHeader,
    
    # Data classes
    EnforcementFinding,
    EnforcementResult,
    
    # Configuration
    ZDREnforcementConfig,
    
    # Main class
    ZDREnforcer,
    
    # Factory
    create_zdr_enforcer_from_defaults,
    
    # Default config
    DEFAULT_CONFIG as ZDR_DEFAULT_CONFIG,
)

# ==================== SafeTensors Enforcement (P25-T6) ====================
from .safetensors_only import (
    # Enums
    ValidationStatus,
    ConversionStatus,
    LoadBackend,
    
    # Data classes
    TensorInfo,
    ModelMetadata,
    ValidationResult,
    ConversionResult,
    LoadResult,
    
    # Configuration
    SafeTensorsConfig,
    
    # Exceptions
    SafeTensorsError,
    UnsafeFormatError,
    ValidationError,
    ConversionError,
    LoadError,
    
    # Main class
    SafeTensorsEnforcer,
    
    # Factory
    create_enforcer_from_defaults,
    
    # Default config
    DEFAULT_CONFIG as SAFETENSORS_DEFAULT_CONFIG,
)

# ==================== Secret Scanner (P25-T8) ====================
from .secret_scanner import (
    # Enums
    Severity,
    FindingType,
    ScanAction,
    
    # Data classes
    SecretFinding,
    ScanResult,
    RedactionResult,
    
    # Configuration
    SecretScannerConfig,
    
    # Exceptions
    SecretScannerError,
    ScanTimeoutError,
    ToolNotFoundError,
    
    # Main class
    SecretScanner,
    
    # Factory
    create_scanner_from_defaults,
    
    # Default config
    DEFAULT_CONFIG as SECRET_SCANNER_DEFAULT_CONFIG,
    
    # Utility
    calculate_entropy,
)

# ==================== Public API ====================
__all__ = [
    # Version
    "__version__",
    "__phase__",
    
    # ZDR Enforcement
    "EnforcementAction",
    "AuditHeader",
    "EnforcementFinding",
    "EnforcementResult",
    "ZDREnforcementConfig",
    "ZDREnforcer",
    "create_zdr_enforcer_from_defaults",
    "ZDR_DEFAULT_CONFIG",
    
    # SafeTensors Enforcement
    "ValidationStatus",
    "ConversionStatus",
    "LoadBackend",
    "TensorInfo",
    "ModelMetadata",
    "ValidationResult",
    "ConversionResult",
    "LoadResult",
    "SafeTensorsConfig",
    "SafeTensorsError",
    "UnsafeFormatError",
    "ValidationError",
    "ConversionError",
    "LoadError",
    "SafeTensorsEnforcer",
    "create_enforcer_from_defaults",
    "SAFETENSORS_DEFAULT_CONFIG",
    
    # Secret Scanner
    "Severity",
    "FindingType",
    "ScanAction",
    "SecretFinding",
    "ScanResult",
    "RedactionResult",
    "SecretScannerConfig",
    "SecretScannerError",
    "ScanTimeoutError",
    "ToolNotFoundError",
    "SecretScanner",
    "create_scanner_from_defaults",
    "SECRET_SCANNER_DEFAULT_CONFIG",
    "calculate_entropy",
]


# ==================== Convenience Functions ====================

def create_all_enforcers(
    zdr_config_path: Optional[str] = None,
    safetensors_config_path: Optional[str] = None,
    secret_scanner_config_path: Optional[str] = None,
) -> Tuple[ZDREnforcer, SafeTensorsEnforcer, SecretScanner]:
    """
    Create all three enforcers with default or custom configurations.
    
    Args:
        zdr_config_path: Path to ZDR config YAML
        safetensors_config_path: Path to SafeTensors config JSON
        secret_scanner_config_path: Path to Secret Scanner config JSON
        
    Returns:
        Tuple of (ZDREnforcer, SafeTensorsEnforcer, SecretScanner)
    """
    zdr = create_zdr_enforcer_from_defaults(zdr_config_path)
    safetensors = create_enforcer_from_defaults(safetensors_config_path)
    secrets = create_scanner_from_defaults(secret_scanner_config_path)
    return zdr, safetensors, secrets


async def scan_and_enforce(
    text: str,
    secret_scanner: SecretScanner,
    zdr_enforcer: Optional[ZDREnforcer] = None,
    safetensors_enforcer: Optional[SafeTensorsEnforcer] = None,
    file_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convenience function to scan text for secrets and apply enforcement.
    
    Args:
        text: Text to scan
        secret_scanner: SecretScanner instance
        zdr_enforcer: Optional ZDREnforcer for provider checks
        safetensors_enforcer: Optional SafeTensorsEnforcer for model validation
        file_path: Optional file path for context
        
    Returns:
        Dictionary with scan results and enforcement actions
    """
    # Scan for secrets
    scan_result = await secret_scanner.scan(text, file_path=file_path)
    
    result = {
        "scan_result": scan_result.to_dict(),
        "actions": {},
    }
    
    # Determine action based on findings
    if scan_result.should_block:
        result["actions"]["block"] = True
        result["actions"]["reason"] = "Critical or high severity secrets detected"
        
        if secret_scanner.config.quarantine_on_block:
            quarantine_path = secret_scanner.quarantine_content(
                text, scan_result.findings, source=file_path or "inline"
            )
            result["actions"]["quarantined"] = str(quarantine_path)
    else:
        result["actions"]["block"] = False
    
    # Redact if needed
    if scan_result.findings:
        redaction = secret_scanner.redact(text, scan_result.findings)
        result["actions"]["redacted"] = True
        result["actions"]["redacted_text"] = redaction.redacted_text
        result["actions"]["redaction_count"] = redaction.redaction_count
    else:
        result["actions"]["redacted"] = False
    
    return result


def validate_model_pipeline(
    model_path: Union[str, Path],
    safetensors_enforcer: SafeTensorsEnforcer,
    secret_scanner: Optional[SecretScanner] = None,
    convert_if_needed: bool = True,
) -> Dict[str, Any]:
    """
    Full model validation pipeline.
    
    Args:
        model_path: Path to model file
        safetensors_enforcer: SafeTensorsEnforcer instance
        secret_scanner: Optional SecretScanner for scanning model metadata
        convert_if_needed: Convert to SafeTensors if unsafe format
        
    Returns:
        Dictionary with validation and conversion results
    """
    model_path = Path(model_path)
    
    # Validate
    validation = safetensors_enforcer.validate_model(model_path)
    
    result = {
        "path": str(model_path),
        "validation": validation.to_dict() if hasattr(validation, 'to_dict') else {
            "status": validation.status.value,
            "is_safe": validation.is_safe,
            "error_message": validation.error_message,
        },
    }
    
    # If unsafe and conversion enabled
    if not validation.is_safe and convert_if_needed:
        # Generate safe output path
        safe_path = model_path.with_suffix('.safetensors')
        
        conversion = safetensors_enforcer.convert_to_safetensors(model_path, safe_path)
        result["conversion"] = {
            "status": conversion.status.value,
            "source": conversion.source_path,
            "dest": conversion.dest_path,
            "tensors_converted": conversion.tensors_converted,
            "error_message": conversion.error_message,
        }
        
        # Re-validate converted file
        if conversion.status == ConversionStatus.SUCCESS:
            revalidation = safetensors_enforcer.validate_model(safe_path)
            result["revalidation"] = {
                "status": revalidation.status.value,
                "is_safe": revalidation.is_safe,
            }
    
    # Scan for secrets in model metadata (if applicable)
    if secret_scanner and validation.metadata and validation.metadata.metadata:
        metadata_text = json.dumps(validation.metadata.metadata)
        scan_result = secret_scanner.scan_sync(metadata_text, file_path=str(model_path))
        result["secret_scan"] = scan_result.to_dict()
    
    return result


# Type hints for convenience functions
from typing import Optional, Tuple, Union
from pathlib import Path