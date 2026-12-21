#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SafeTensors Enforcement - Safe model loading without pickle deserialization.

Features:
- Reject .pt/.bin/.pkl files (pickle-based formats)
- Verify SafeTensors file headers and structure
- Safe model loading via safetensors library
- Convert unsafe formats to SafeTensors
- Integration with model registry and inference pipeline

API:
    validate_model(path) -> bool
    load_safetensors(path) -> model
    convert_to_safetensors(src, dst)

Dependencies: safetensors, torch (optional), numpy
"""

import hashlib
import json
import logging
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as load_safetensors_torch, save_file as save_safetensors_torch
    from safetensors.numpy import load_file as load_safetensors_numpy, save_file as save_safetensors_numpy
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False
    safe_open = None
    load_safetensors_torch = None
    save_safetensors_torch = None
    load_safetensors_numpy = None
    save_safetensors_numpy = None

logger = logging.getLogger("safetensors-enforcement")


# ==================== Constants ====================

# Magic bytes for SafeTensors format
SAFETENSORS_MAGIC = b"safetensors"

# Known unsafe extensions
UNSAFE_EXTENSIONS = {
    ".pt", ".pth", ".bin", ".pkl", ".pickle",
    ".ckpt", ".model", ".weights", ".h5", ".hdf5"
}

# Safe extensions
SAFE_EXTENSIONS = {".safetensors", ".st"}

# Maximum header size to read for validation (SafeTensors header is typically < 1MB)
MAX_HEADER_SIZE = 2 * 1024 * 1024


# ==================== Enums ====================

class ValidationStatus(str, Enum):
    """Model validation status."""
    VALID = "valid"
    INVALID_FORMAT = "invalid_format"
    UNSAFE_EXTENSION = "unsafe_extension"
    CORRUPTED = "corrupted"
    HEADER_MISMATCH = "header_mismatch"
    SIZE_MISMATCH = "size_mismatch"
    UNKNOWN_ERROR = "unknown_error"


class ConversionStatus(str, Enum):
    """Model conversion status."""
    SUCCESS = "success"
    FAILED = "failed"
    UNSUPPORTED_SOURCE = "unsupported_source"
    DESTINATION_EXISTS = "destination_exists"
    PERMISSION_ERROR = "permission_error"


class LoadBackend(str, Enum):
    """Backend for loading tensors."""
    SAFETENSORS = "safetensors"
    TORCH = "torch"
    NUMPY = "numpy"
    AUTO = "auto"


# ==================== Data Classes ====================

@dataclass
class TensorInfo:
    """Information about a tensor in the model."""
    name: str
    shape: Tuple[int, ...]
    dtype: str
    data_offsets: Tuple[int, int]
    size_bytes: int


@dataclass
class ModelMetadata:
    """Metadata extracted from SafeTensors file."""
    tensors: Dict[str, TensorInfo] = field(default_factory=dict)
    metadata: Dict[str, str] = field(default_factory=dict)
    total_size: int = 0
    tensor_count: int = 0
    header_size: int = 0
    format_version: str = "1.0"
    is_valid: bool = True
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Result of model validation."""
    status: ValidationStatus
    path: str
    is_safe: bool
    metadata: Optional[ModelMetadata] = None
    error_message: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


@dataclass
class ConversionResult:
    """Result of model conversion."""
    status: ConversionStatus
    source_path: str
    dest_path: str
    tensors_converted: int = 0
    total_size: int = 0
    error_message: Optional[str] = None
    duration_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


@dataclass
class LoadResult:
    """Result of model loading."""
    success: bool
    tensors: Dict[str, Any] = field(default_factory=dict)
    metadata: Optional[ModelMetadata] = None
    error_message: Optional[str] = None
    backend_used: LoadBackend = LoadBackend.AUTO
    load_time_ms: float = 0.0


# ==================== Configuration ====================

@dataclass
class SafeTensorsConfig:
    """Configuration for SafeTensors enforcement."""
    # Enforcement
    enforce_safetensors_only: bool = True
    reject_unsafe_extensions: bool = True
    allowed_extensions: List[str] = field(default_factory=lambda: [".safetensors", ".st"])
    blocked_extensions: List[str] = field(default_factory=lambda: [
        ".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".model", ".weights", ".h5", ".hdf5"
    ])
    
    # Validation
    verify_header: bool = True
    verify_checksums: bool = False  # Requires metadata with checksums
    max_file_size_gb: float = 50.0
    max_tensors: int = 10000
    
    # Loading
    preferred_backend: LoadBackend = LoadBackend.AUTO
    use_mmap: bool = True
    device: str = "cpu"  # cpu, cuda, mps
    
    # Conversion
    conversion_overwrite: bool = False
    conversion_preserve_metadata: bool = True
    conversion_dtype: Optional[str] = None  # None = preserve original
    
    # Security
    quarantine_unsafe: bool = True
    quarantine_dir: str = "quarantine/models"
    scan_for_pickle: bool = True
    
    # Audit
    audit_all_operations: bool = True
    audit_log_dir: str = "logs/safetensors"


# ==================== Exceptions ====================

class SafeTensorsError(Exception):
    """Base exception for SafeTensors operations."""
    pass


class UnsafeFormatError(SafeTensorsError):
    """Raised when unsafe format is detected."""
    pass


class ValidationError(SafeTensorsError):
    """Raised when validation fails."""
    pass


class ConversionError(SafeTensorsError):
    """Raised when conversion fails."""
    pass


class LoadError(SafeTensorsError):
    """Raised when loading fails."""
    pass


# ==================== SafeTensors Enforcer ====================

class SafeTensorsEnforcer:
    """
    SafeTensors enforcement layer for model loading.
    
    Rejects pickle-based formats (.pt, .bin, .pkl) and enforces
    SafeTensors format for secure model loading.
    """
    
    def __init__(self, config: Optional[SafeTensorsConfig] = None, config_path: Optional[str] = None):
        self.config = config or SafeTensorsConfig()
        
        if config_path and Path(config_path).exists():
            self.load_config(config_path)
        
        # Validate dependencies
        self._validate_dependencies()
        
        # Quarantine directory
        self.quarantine_dir = Path(self.config.quarantine_dir)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        
        # Audit directory
        self.audit_dir = Path(self.config.audit_log_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        
        # Extension sets
        self._allowed_extensions = set(self.config.allowed_extensions)
        self._blocked_extensions = set(self.config.blocked_extensions)
        
        logger.info("SafeTensorsEnforcer initialized")
    
    def _validate_dependencies(self):
        """Validate required dependencies are available."""
        if not SAFETENSORS_AVAILABLE:
            logger.warning("safetensors library not available - some features limited")
        
        if self.config.preferred_backend == LoadBackend.TORCH and not TORCH_AVAILABLE:
            logger.warning("torch not available, falling back to numpy backend")
            self.config.preferred_backend = LoadBackend.NUMPY
    
    def load_config(self, path: str):
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Convert enum strings
        if "preferred_backend" in data:
            data["preferred_backend"] = LoadBackend(data["preferred_backend"])
        
        self.config = SafeTensorsConfig(**data)
        logger.info(f"Loaded SafeTensors config from {path}")
    
    def save_config(self, path: str):
        """Save configuration to JSON file."""
        data = {
            "enforce_safetensors_only": self.config.enforce_safetensors_only,
            "reject_unsafe_extensions": self.config.reject_unsafe_extensions,
            "allowed_extensions": self.config.allowed_extensions,
            "blocked_extensions": self.config.blocked_extensions,
            "verify_header": self.config.verify_header,
            "verify_checksums": self.config.verify_checksums,
            "max_file_size_gb": self.config.max_file_size_gb,
            "max_tensors": self.config.max_tensors,
            "preferred_backend": self.config.preferred_backend.value,
            "use_mmap": self.config.use_mmap,
            "device": self.config.device,
            "conversion_overwrite": self.config.conversion_overwrite,
            "conversion_preserve_metadata": self.config.conversion_preserve_metadata,
            "conversion_dtype": self.config.conversion_dtype,
            "quarantine_unsafe": self.config.quarantine_unsafe,
            "quarantine_dir": self.config.quarantine_dir,
            "scan_for_pickle": self.config.scan_for_pickle,
            "audit_all_operations": self.config.audit_all_operations,
            "audit_log_dir": self.config.audit_log_dir,
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    # ==================== Extension Checking ====================
    
    def _check_extension(self, path: Path) -> Tuple[bool, str]:
        """
        Check if file extension is allowed.
        
        Returns:
            (is_allowed, reason)
        """
        suffix = path.suffix.lower()
        
        if suffix in self._blocked_extensions:
            return False, f"Blocked extension: {suffix}"
        
        if self.config.enforce_safetensors_only and suffix not in self._allowed_extensions:
            return False, f"Extension not in allowlist: {suffix}"
        
        return True, "Extension allowed"
    
    def is_safe_extension(self, path: Union[str, Path]) -> bool:
        """Quick check if file has safe extension."""
        path = Path(path)
        allowed, _ = self._check_extension(path)
        return allowed
    
    # ==================== Header Validation ====================
    
    def _read_header(self, path: Path) -> Tuple[bytes, int]:
        """Read SafeTensors header from file."""
        with open(path, 'rb') as f:
            # Read first 8 bytes for header size (uint64)
            header_size_bytes = f.read(8)
            if len(header_size_bytes) < 8:
                raise ValidationError("File too small for SafeTensors header")
            
            header_size = struct.unpack("<Q", header_size_bytes)[0]
            
            # Sanity check on header size
            if header_size > MAX_HEADER_SIZE:
                raise ValidationError(f"Header size {header_size} exceeds maximum {MAX_HEADER_SIZE}")
            
            # Read header JSON
            header_json = f.read(header_size)
            if len(header_json) < header_size:
                raise ValidationError("Truncated header")
            
            return header_json, header_size
    
    def _parse_header(self, header_json: bytes) -> Dict[str, Any]:
        """Parse SafeTensors header JSON."""
        try:
            header = json.loads(header_json.decode('utf-8'))
            return header
        except json.JSONDecodeError as e:
            raise ValidationError(f"Invalid JSON in header: {e}")
    
    def _validate_header_structure(self, header: Dict[str, Any]) -> List[str]:
        """Validate header structure and return list of errors."""
        errors = []
        
        # Check for __metadata__ key (reserved)
        if "__metadata__" in header:
            metadata = header["__metadata__"]
            if not isinstance(metadata, dict):
                errors.append("__metadata__ must be a dictionary")
        
        # Validate each tensor entry
        tensor_count = 0
        for key, value in header.items():
            if key == "__metadata__":
                continue
            
            tensor_count += 1
            
            if not isinstance(value, dict):
                errors.append(f"Tensor '{key}': value must be a dictionary")
                continue
            
            # Required fields
            required_fields = ["dtype", "shape", "data_offsets"]
            for field_name in required_fields:
                if field_name not in value:
                    errors.append(f"Tensor '{key}': missing required field '{field_name}'")
            
            # Validate dtype
            if "dtype" in value:
                valid_dtypes = {
                    "F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8",
                    "U8", "BOOL", "F8_E4M3", "F8_E5M2"
                }
                if value["dtype"] not in valid_dtypes:
                    errors.append(f"Tensor '{key}': invalid dtype '{value['dtype']}'")
            
            # Validate shape
            if "shape" in value:
                if not isinstance(value["shape"], list):
                    errors.append(f"Tensor '{key}': shape must be a list")
                elif not all(isinstance(d, int) and d >= 0 for d in value["shape"]):
                    errors.append(f"Tensor '{key}': shape must contain non-negative integers")
            
            # Validate data_offsets
            if "data_offsets" in value:
                offsets = value["data_offsets"]
                if not isinstance(offsets, list) or len(offsets) != 2:
                    errors.append(f"Tensor '{key}': data_offsets must be a list of 2 integers")
                elif not all(isinstance(o, int) and o >= 0 for o in offsets):
                    errors.append(f"Tensor '{key}': data_offsets must contain non-negative integers")
                elif offsets[0] > offsets[1]:
                    errors.append(f"Tensor '{key}': data_offsets[0] must be <= data_offsets[1]")
        
        if tensor_count > self.config.max_tensors:
            errors.append(f"Too many tensors: {tensor_count} > {self.config.max_tensors}")
        
        return errors
    
    def _verify_data_integrity(self, path: Path, header: Dict[str, Any], header_size: int) -> List[str]:
        """Verify tensor data matches header specifications."""
        errors = []
        file_size = path.stat().st_size
        
        expected_data_start = 8 + header_size
        max_data_end = expected_data_start
        
        for key, value in header.items():
            if key == "__metadata__":
                continue
            
            if "data_offsets" not in value:
                continue
            
            offsets = value["data_offsets"]
            data_start = expected_data_start + offsets[0]
            data_end = expected_data_start + offsets[1]
            
            # Check bounds
            if data_start < expected_data_start:
                errors.append(f"Tensor '{key}': data starts before tensor data section")
            
            if data_end > file_size:
                errors.append(f"Tensor '{key}': data extends beyond file end ({data_end} > {file_size})")
            
            # Verify size matches shape and dtype
            if "shape" in value and "dtype" in value:
                shape = value["shape"]
                dtype = value["dtype"]
                
                # Calculate expected size
                dtype_sizes = {
                    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
                    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                    "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1
                }
                
                element_size = dtype_sizes.get(dtype)
                if element_size:
                    num_elements = 1
                    for dim in shape:
                        num_elements *= dim
                    expected_size = num_elements * element_size
                    actual_size = offsets[1] - offsets[0]
                    
                    if expected_size != actual_size:
                        errors.append(
                            f"Tensor '{key}': size mismatch - "
                            f"expected {expected_size} bytes (shape={shape}, dtype={dtype}), "
                            f"got {actual_size} bytes"
                        )
            
            max_data_end = max(max_data_end, data_end)
        
        # Check for trailing data
        if max_data_end < file_size:
            trailing = file_size - max_data_end
            if trailing > 1024:  # Allow small padding
                errors.append(f"File has {trailing} bytes of trailing data after tensors")
        
        return errors
    
    def _scan_for_pickle(self, path: Path) -> List[str]:
        """Scan file for pickle signatures."""
        warnings = []
        
        if not self.config.scan_for_pickle:
            return warnings
        
        # Known pickle magic bytes
        pickle_magic = [
            b'\x80\x00',  # Protocol 0
            b'\x80\x01',  # Protocol 1
            b'\x80\x02',  # Protocol 2
            b'\x80\x03',  # Protocol 3
            b'\x80\x04',  # Protocol 4
            b'\x80\x05',  # Protocol 5
        ]
        
        # Also check for common torch serialization markers
        torch_markers = [
            b'storage',
            b'torch.',
            b'_torch.',
            b'__torch__',
        ]
        
        try:
            with open(path, 'rb') as f:
                # Read first 1MB to check for pickle signatures
                sample = f.read(1024 * 1024)
                
                for magic in pickle_magic:
                    if magic in sample:
                        warnings.append(f"Pickle magic bytes detected: {magic.hex()}")
                        break
                
                for marker in torch_markers:
                    if marker in sample:
                        warnings.append(f"Torch serialization marker detected: {marker.decode('ascii', errors='ignore')}")
                        break
        except Exception as e:
            warnings.append(f"Could not scan for pickle: {e}")
        
        return warnings
    
    # ==================== Public API ====================
    
    def validate_model(self, path: Union[str, Path]) -> ValidationResult:
        """
        Validate a model file for SafeTensors compliance.
        
        Args:
            path: Path to model file
            
        Returns:
            ValidationResult with status and details
        """
        path = Path(path)
        
        # Check file exists
        if not path.exists():
            return ValidationResult(
                status=ValidationStatus.INVALID_FORMAT,
                path=str(path),
                is_safe=False,
                error_message="File does not exist",
            )
        
        # Check file size
        file_size = path.stat().st_size
        max_size = self.config.max_file_size_gb * 1024 * 1024 * 1024
        if file_size > max_size:
            return ValidationResult(
                status=ValidationStatus.INVALID_FORMAT,
                path=str(path),
                is_safe=False,
                error_message=f"File size {file_size} exceeds maximum {max_size}",
                details={"file_size": file_size, "max_size": max_size},
            )
        
        # Check extension
        if self.config.reject_unsafe_extensions:
            allowed, reason = self._check_extension(path)
            if not allowed:
                return ValidationResult(
                    status=ValidationStatus.UNSAFE_EXTENSION,
                    path=str(path),
                    is_safe=False,
                    error_message=reason,
                    details={"extension": path.suffix.lower()},
                )
        
        # Validate SafeTensors format
        if not SAFETENSORS_AVAILABLE:
            return ValidationResult(
                status=ValidationStatus.UNKNOWN_ERROR,
                path=str(path),
                is_safe=False,
                error_message="safetensors library not available",
            )
        
        try:
            # Read and parse header
            header_json, header_size = self._read_header(path)
            header = self._parse_header(header_json)
            
            # Validate header structure
            struct_errors = self._validate_header_structure(header)
            
            # Verify data integrity
            integrity_errors = self._verify_data_integrity(path, header, header_size)
            
            # Scan for pickle
            pickle_warnings = self._scan_for_pickle(path)
            
            all_errors = struct_errors + integrity_errors
            
            if all_errors:
                return ValidationResult(
                    status=ValidationStatus.CORRUPTED if integrity_errors else ValidationStatus.HEADER_MISMATCH,
                    path=str(path),
                    is_safe=False,
                    error_message="; ".join(all_errors[:5]),  # Limit error message length
                    details={
                        "structure_errors": struct_errors,
                        "integrity_errors": integrity_errors,
                        "pickle_warnings": pickle_warnings,
                    },
                )
            
            # Build metadata
            metadata = self._build_metadata(header, header_size, file_size)
            
            # Log audit
            if self.config.audit_all_operations:
                self._audit_operation("validate", str(path), "success", {"tensor_count": metadata.tensor_count})
            
            return ValidationResult(
                status=ValidationStatus.VALID,
                path=str(path),
                is_safe=True,
                metadata=metadata,
                details={"pickle_warnings": pickle_warnings},
            )
            
        except ValidationError as e:
            return ValidationResult(
                status=ValidationStatus.INVALID_FORMAT,
                path=str(path),
                is_safe=False,
                error_message=str(e),
            )
        except Exception as e:
            logger.error(f"Validation error for {path}: {e}")
            return ValidationResult(
                status=ValidationStatus.UNKNOWN_ERROR,
                path=str(path),
                is_safe=False,
                error_message=f"Unexpected error: {e}",
            )
    
    def _build_metadata(self, header: Dict[str, Any], header_size: int, file_size: int) -> ModelMetadata:
        """Build ModelMetadata from parsed header."""
        tensors = {}
        total_size = 0
        
        for key, value in header.items():
            if key == "__metadata__":
                continue
            
            offsets = value.get("data_offsets", [0, 0])
            shape = value.get("shape", [])
            dtype = value.get("dtype", "UNKNOWN")
            
            dtype_sizes = {
                "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
                "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1
            }
            
            element_size = dtype_sizes.get(dtype, 0)
            num_elements = 1
            for dim in shape:
                num_elements *= dim
            tensor_size = num_elements * element_size
            
            tensors[key] = TensorInfo(
                name=key,
                shape=tuple(shape),
                dtype=dtype,
                data_offsets=tuple(offsets),
                size_bytes=tensor_size,
            )
            total_size += tensor_size
        
        return ModelMetadata(
            tensors=tensors,
            metadata=header.get("__metadata__", {}),
            total_size=total_size,
            tensor_count=len(tensors),
            header_size=header_size,
            format_version=header.get("__metadata__", {}).get("format_version", "1.0"),
            is_valid=True,
        )
    
    def load_safetensors(
        self,
        path: Union[str, Path],
        backend: Optional[LoadBackend] = None,
        device: Optional[str] = None,
    ) -> LoadResult:
        """
        Load a SafeTensors model file.
        
        Args:
            path: Path to .safetensors file
            backend: Backend to use (auto-detect if None)
            device: Device to load tensors to (cpu, cuda, mps)
            
        Returns:
            LoadResult with tensors dict and metadata
        """
        import time
        start_time = time.time()
        
        path = Path(path)
        
        # Validate first
        validation = self.validate_model(path)
        if not validation.is_safe:
            return LoadResult(
                success=False,
                error_message=f"Validation failed: {validation.error_message}",
            )
        
        # Determine backend
        backend = backend or self.config.preferred_backend
        if backend == LoadBackend.AUTO:
            if TORCH_AVAILABLE and (device and device != "cpu"):
                backend = LoadBackend.TORCH
            elif TORCH_AVAILABLE:
                backend = LoadBackend.TORCH
            else:
                backend = LoadBackend.NUMPY
        
        device = device or self.config.device
        
        try:
            tensors = {}
            
            if backend == LoadBackend.TORCH and TORCH_AVAILABLE and load_safetensors_torch:
                tensors = load_safetensors_torch(str(path), device=device)
            elif backend == LoadBackend.NUMPY and load_safetensors_numpy:
                tensors = load_safetensors_numpy(str(path))
            elif backend == LoadBackend.SAFETENSORS and safe_open:
                # Low-level API
                with safe_open(str(path), framework="pt" if TORCH_AVAILABLE else "np", device=device) as f:
                    for key in f.keys():
                        tensors[key] = f.get_tensor(key)
            else:
                # Fallback
                if load_safetensors_numpy:
                    tensors = load_safetensors_numpy(str(path))
                elif TORCH_AVAILABLE and load_safetensors_torch:
                    tensors = load_safetensors_torch(str(path), device="cpu")
                else:
                    raise LoadError("No available backend for loading")
            
            load_time = (time.time() - start_time) * 1000
            
            # Log audit
            if self.config.audit_all_operations:
                self._audit_operation("load", str(path), "success", {
                    "backend": backend.value,
                    "tensor_count": len(tensors),
                    "load_time_ms": load_time,
                })
            
            return LoadResult(
                success=True,
                tensors=tensors,
                metadata=validation.metadata,
                backend_used=backend,
                load_time_ms=load_time,
            )
            
        except Exception as e:
            load_time = (time.time() - start_time) * 1000
            logger.error(f"Load error for {path}: {e}")
            
            if self.config.audit_all_operations:
                self._audit_operation("load", str(path), "failed", {
                    "backend": backend.value,
                    "error": str(e),
                    "load_time_ms": load_time,
                })
            
            return LoadResult(
                success=False,
                error_message=str(e),
                backend_used=backend,
                load_time_ms=load_time,
            )
    
    def convert_to_safetensors(
        self,
        src: Union[str, Path],
        dst: Union[str, Path],
        overwrite: Optional[bool] = None,
        dtype: Optional[str] = None,
    ) -> ConversionResult:
        """
        Convert model from unsafe format to SafeTensors.
        
        Args:
            src: Source model path (.pt, .bin, .pkl, etc.)
            dst: Destination path (.safetensors)
            overwrite: Overwrite destination if exists
            dtype: Target dtype (None = preserve original)
            
        Returns:
            ConversionResult with status and details
        """
        import time
        start_time = time.time()
        
        src = Path(src)
        dst = Path(dst)
        
        overwrite = overwrite if overwrite is not None else self.config.conversion_overwrite
        dtype = dtype or self.config.conversion_dtype
        
        # Check source exists
        if not src.exists():
            return ConversionResult(
                status=ConversionStatus.FAILED,
                source_path=str(src),
                dest_path=str(dst),
                error_message="Source file does not exist",
            )
        
        # Check destination
        if dst.exists() and not overwrite:
            return ConversionResult(
                status=ConversionStatus.DESTINATION_EXISTS,
                source_path=str(src),
                dest_path=str(dst),
                error_message="Destination exists and overwrite=False",
            )
        
        # Check source extension
        src_suffix = src.suffix.lower()
        if src_suffix not in UNSAFE_EXTENSIONS and src_suffix not in SAFE_EXTENSIONS:
            return ConversionResult(
                status=ConversionStatus.UNSUPPORTED_SOURCE,
                source_path=str(src),
                dest_path=str(dst),
                error_message=f"Unsupported source extension: {src_suffix}",
            )
        
        if not SAFETENSORS_AVAILABLE:
            return ConversionResult(
                status=ConversionStatus.FAILED,
                source_path=str(src),
                dest_path=str(dst),
                error_message="safetensors library not available",
            )
        
        try:
            tensors = {}
            
            # Load from source based on extension
            if src_suffix in {".pt", ".pth", ".bin", ".ckpt"}:
                if not TORCH_AVAILABLE:
                    return ConversionResult(
                        status=ConversionStatus.FAILED,
                        source_path=str(src),
                        dest_path=str(dst),
                        error_message="torch required to load .pt/.pth/.bin/.ckpt files",
                    )
                # Load torch checkpoint
                checkpoint = torch.load(str(src), map_location="cpu", weights_only=True)
                
                # Extract state_dict if wrapped
                if isinstance(checkpoint, dict):
                    if "state_dict" in checkpoint:
                        tensors = checkpoint["state_dict"]
                    elif "model" in checkpoint:
                        tensors = checkpoint["model"]
                    else:
                        tensors = checkpoint
                else:
                    raise ConversionError("Checkpoint does not contain a state dict")
                
                # Convert to numpy if needed
                if isinstance(tensors, dict):
                    tensors = {k: v.cpu().numpy() if hasattr(v, 'cpu') else v for k, v in tensors.items()}
            
            elif src_suffix in {".pkl", ".pickle"}:
                # SECURITY: We explicitly DO NOT support loading pickle files
                # This is intentional - pickle is unsafe
                return ConversionResult(
                    status=ConversionStatus.FAILED,
                    source_path=str(src),
                    dest_path=str(dst),
                    error_message="Pickle format (.pkl/.pickle) conversion not supported for security reasons. Use torch.load with weights_only=True instead.",
                )
            
            elif src_suffix in {".h5", ".hdf5"}:
                # Try h5py
                try:
                    import h5py
                    with h5py.File(str(src), 'r') as f:
                        def extract_h5(group, prefix=""):
                            result = {}
                            for key, value in group.items():
                                full_key = f"{prefix}{key}"
                                if isinstance(value, h5py.Dataset):
                                    result[full_key] = value[()]
                                elif isinstance(value, h5py.Group):
                                    result.update(extract_h5(value, f"{full_key}/"))
                            return result
                        tensors = extract_h5(f)
                except ImportError:
                    return ConversionResult(
                        status=ConversionStatus.FAILED,
                        source_path=str(src),
                        dest_path=str(dst),
                        error_message="h5py required for .h5/.hdf5 conversion",
                    )
            
            elif src_suffix in SAFE_EXTENSIONS:
                # Already SafeTensors - just copy/convert
                load_result = self.load_safetensors(src, backend=LoadBackend.NUMPY)
                if not load_result.success:
                    return ConversionResult(
                        status=ConversionStatus.FAILED,
                        source_path=str(src),
                        dest_path=str(dst),
                        error_message=f"Failed to load source SafeTensors: {load_result.error_message}",
                    )
                tensors = load_result.tensors
            
            else:
                return ConversionResult(
                    status=ConversionStatus.UNSUPPORTED_SOURCE,
                    source_path=str(src),
                    dest_path=str(dst),
                    error_message=f"Unsupported source format: {src_suffix}",
                )
            
            # Apply dtype conversion if requested
            if dtype:
                numpy_dtype = getattr(np, dtype, None)
                if numpy_dtype:
                    tensors = {k: v.astype(numpy_dtype) for k, v in tensors.items()}
                else:
                    logger.warning(f"Unknown dtype {dtype}, preserving original")
            
            # Save as SafeTensors
            metadata = {}
            if self.config.conversion_preserve_metadata:
                metadata["format_version"] = "1.0"
                metadata["converted_from"] = src_suffix
                metadata["conversion_timestamp"] = datetime.utcnow().isoformat() + "Z"
            
            save_safetensors_numpy(tensors, str(dst), metadata=metadata)
            
            # Verify conversion
            validation = self.validate_model(dst)
            if not validation.is_safe:
                # Clean up failed conversion
                if dst.exists():
                    dst.unlink()
                return ConversionResult(
                    status=ConversionStatus.FAILED,
                    source_path=str(src),
                    dest_path=str(dst),
                    error_message=f"Converted file failed validation: {validation.error_message}",
                )
            
            duration = (time.time() - start_time) * 1000
            
            # Log audit
            if self.config.audit_all_operations:
                self._audit_operation("convert", str(src), "success", {
                    "dest": str(dst),
                    "tensors_converted": len(tensors),
                    "duration_ms": duration,
                })
            
            return ConversionResult(
                status=ConversionStatus.SUCCESS,
                source_path=str(src),
                dest_path=str(dst),
                tensors_converted=len(tensors),
                total_size=validation.metadata.total_size if validation.metadata else 0,
                duration_ms=duration,
            )
            
        except Exception as e:
            duration = (time.time() - start_time) * 1000
            logger.error(f"Conversion error {src} -> {dst}: {e}")
            
            # Clean up partial file
            if dst.exists():
                try:
                    dst.unlink()
                except Exception:
                    pass
            
            if self.config.audit_all_operations:
                self._audit_operation("convert", str(src), "failed", {
                    "dest": str(dst),
                    "error": str(e),
                    "duration_ms": duration,
                })
            
            return ConversionResult(
                status=ConversionStatus.FAILED,
                source_path=str(src),
                dest_path=str(dst),
                error_message=str(e),
                duration_ms=duration,
            )
    
    def quarantine_model(self, path: Union[str, Path], reason: str) -> Path:
        """
        Quarantine an unsafe model file.
        
        Args:
            path: Path to model file
            reason: Reason for quarantine
            
        Returns:
            Path to quarantined file
        """
        path = Path(path)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        quarantine_name = f"{timestamp}_{path.name}.quarantine"
        quarantine_path = self.quarantine_dir / quarantine_name
        
        # Move file to quarantine
        import shutil
        shutil.move(str(path), str(quarantine_path))
        
        # Write quarantine metadata
        meta_path = quarantine_path.with_suffix('.quarantine.json')
        with open(meta_path, 'w') as f:
            json.dump({
                "original_path": str(path),
                "quarantine_path": str(quarantine_path),
                "reason": reason,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "file_size": quarantine_path.stat().st_size,
                "file_hash": self._file_hash(quarantine_path),
            }, f, indent=2)
        
        logger.warning(f"Quarantined {path} to {quarantine_path}: {reason}")
        
        if self.config.audit_all_operations:
            self._audit_operation("quarantine", str(path), "success", {
                "quarantine_path": str(quarantine_path),
                "reason": reason,
            })
        
        return quarantine_path
    
    def _file_hash(self, path: Path) -> str:
        """Compute SHA256 hash of file."""
        sha256 = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()
    
    def _audit_operation(self, operation: str, path: str, status: str, details: Dict[str, Any]):
        """Log audit entry."""
        audit_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "operation": operation,
            "path": path,
            "status": status,
            "details": details,
        }
        
        audit_file = self.audit_dir / f"safetensors_audit_{datetime.utcnow().strftime('%Y%m%d')}.jsonl"
        with open(audit_file, 'a') as f:
            f.write(json.dumps(audit_entry) + '\n')
    
    # ==================== Utility ====================
    
    def list_quarantined(self) -> List[Dict[str, Any]]:
        """List quarantined models."""
        quarantined = []
        for meta_file in self.quarantine_dir.glob("*.quarantine.json"):
            try:
                with open(meta_file, 'r') as f:
                    quarantined.append(json.load(f))
            except Exception:
                pass
        return quarantined
    
    def get_audit_log(self, date: Optional[str] = None, limit: int = 1000) -> List[Dict[str, Any]]:
        """Get audit log entries."""
        if date is None:
            date = datetime.utcnow().strftime('%Y%m%d')
        
        audit_file = self.audit_dir / f"safetensors_audit_{date}.jsonl"
        if not audit_file.exists():
            return []
        
        entries = []
        with open(audit_file, 'r') as f:
            for line in f:
                if len(entries) >= limit:
                    break
                try:
                    entries.append(json.loads(line.strip()))
                except Exception:
                    pass
        
        return entries[-limit:]


# ==================== Default Config ====================

DEFAULT_CONFIG = {
    "enforce_safetensors_only": True,
    "reject_unsafe_extensions": True,
    "allowed_extensions": [".safetensors", ".st"],
    "blocked_extensions": [".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".model", ".weights", ".h5", ".hdf5"],
    "verify_header": True,
    "verify_checksums": False,
    "max_file_size_gb": 50.0,
    "max_tensors": 10000,
    "preferred_backend": "auto",
    "use_mmap": True,
    "device": "cpu",
    "conversion_overwrite": False,
    "conversion_preserve_metadata": True,
    "conversion_dtype": None,
    "quarantine_unsafe": True,
    "quarantine_dir": "quarantine/models",
    "scan_for_pickle": True,
    "audit_all_operations": True,
    "audit_log_dir": "logs/safetensors",
}


def create_enforcer_from_defaults(config_path: Optional[str] = None) -> SafeTensorsEnforcer:
    """Create SafeTensorsEnforcer with default configuration."""
    if config_path and Path(config_path).exists():
        return SafeTensorsEnforcer(config_path=config_path)
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(DEFAULT_CONFIG, f, indent=2)
        temp_path = f.name
    
    return SafeTensorsEnforcer(config_path=temp_path)


# ==================== CLI ====================

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="SafeTensors Enforcement CLI")
    parser.add_argument("--config", help="Path to config JSON")
    parser.add_argument("--validate", help="Validate a model file")
    parser.add_argument("--load", help="Load a SafeTensors model")
    parser.add_argument("--convert", nargs=2, metavar=("SRC", "DST"), help="Convert model to SafeTensors")
    parser.add_argument("--quarantine", help="Quarantine a model file")
    parser.add_argument("--list-quarantined", action="store_true", help="List quarantined models")
    parser.add_argument("--audit-log", help="Show audit log for date (YYYYMMDD)")
    parser.add_argument("--backend", choices=["auto", "safetensors", "torch", "numpy"], default="auto", help="Load backend")
    parser.add_argument("--device", default="cpu", help="Device for torch backend")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite destination on convert")
    parser.add_argument("--dtype", help="Target dtype for conversion")
    args = parser.parse_args()
    
    enforcer = create_enforcer_from_defaults(args.config)
    
    if args.validate:
        result = enforcer.validate_model(args.validate)
        print(f"Path: {result.path}")
        print(f"Status: {result.status.value}")
        print(f"Safe: {result.is_safe}")
        if result.error_message:
            print(f"Error: {result.error_message}")
        if result.metadata:
            print(f"Tensors: {result.metadata.tensor_count}")
            print(f"Total size: {result.metadata.total_size} bytes")
    
    if args.load:
        backend = LoadBackend(args.backend)
        result = enforcer.load_safetensors(args.load, backend=backend, device=args.device)
        print(f"Success: {result.success}")
        if result.success:
            print(f"Tensors loaded: {len(result.tensors)}")
            print(f"Backend: {result.backend_used.value}")
            print(f"Load time: {result.load_time_ms:.2f}ms")
            for name, tensor in list(result.tensors.items())[:5]:
                print(f"  {name}: shape={tensor.shape}, dtype={tensor.dtype}")
            if len(result.tensors) > 5:
                print(f"  ... and {len(result.tensors) - 5} more")
        else:
            print(f"Error: {result.error_message}")
    
    if args.convert:
        src, dst = args.convert
        result = enforcer.convert_to_safetensors(src, dst, overwrite=args.overwrite, dtype=args.dtype)
        print(f"Status: {result.status.value}")
        print(f"Source: {result.source_path}")
        print(f"Dest: {result.dest_path}")
        if result.error_message:
            print(f"Error: {result.error_message}")
        else:
            print(f"Tensors converted: {result.tensors_converted}")
            print(f"Total size: {result.total_size} bytes")
            print(f"Duration: {result.duration_ms:.2f}ms")
    
    if args.quarantine:
        qpath = enforcer.quarantine_model(args.quarantine, "Manual quarantine via CLI")
        print(f"Quarantined to: {qpath}")
    
    if args.list_quarantined:
        quarantined = enforcer.list_quarantined()
        print(f"Quarantined models ({len(quarantined)}):")
        for q in quarantined:
            print(f"  {q['quarantine_path']} - {q['reason']} ({q['timestamp']})")
    
    if args.audit_log:
        entries = enforcer.get_audit_log(args.audit_log)
        print(f"Audit log ({len(entries)} entries):")
        for e in entries[-10:]:
            print(f"  {e['timestamp']} {e['operation']} {e['path']} {e['status']}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    import asyncio
    asyncio.run(main())