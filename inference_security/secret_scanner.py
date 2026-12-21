#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Secret Scanner - Scan AI outputs for secrets before execution/sending.

Features:
- Gitleaks integration for secret detection
- TruffleHog integration for high-entropy secrets
- Custom regex patterns for API keys, tokens, credentials
- Scan before exec/send, block/quarantine findings
- Redaction of detected secrets

API:
    scan(text) -> findings[]
    scan_file(path) -> findings[]
    redact(text) -> redacted

Dependencies: gitleaks, trufflehog (external tools), regex
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Set, Tuple, Union

logger = logging.getLogger("secret-scanner")


# ==================== Constants ====================

# Common secret patterns
SECRET_PATTERNS: Dict[str, Pattern] = {
    # AWS
    "aws_access_key_id": re.compile(r'AKIA[0-9A-Z]{16}'),
    "aws_secret_access_key": re.compile(r'[A-Za-z0-9/+=]{40}'),
    "aws_session_token": re.compile(r'Fwo[G-Z][A-Za-z0-9/+=]{32,}'),
    
    # GitHub
    "github_pat": re.compile(r'ghp_[A-Za-z0-9]{36}'),
    "github_oauth": re.compile(r'gho_[A-Za-z0-9]{36}'),
    "github_app_token": re.compile(r'ghs_[A-Za-z0-9]{36}'),
    "github_refresh": re.compile(r'ghr_[A-Za-z0-9]{36}'),
    
    # GitLab
    "gitlab_pat": re.compile(r'glpat-[A-Za-z0-9_-]{20,}'),
    
    # Slack
    "slack_token": re.compile(r'xox[baprs]-[A-Za-z0-9-]{10,}'),
    
    # Google
    "google_api_key": re.compile(r'AIza[0-9A-Za-z_-]{35}'),
    "google_oauth": re.compile(r'ya29\.[A-Za-z0-9_-]+'),
    
    # Azure
    "azure_key": re.compile(r'[A-Za-z0-9]{44}'),
    
    # Database URLs
    "postgres_url": re.compile(r'postgres(?:ql)?://[^:\s]+:[^@\s]+@[^/\s]+/\w+'),
    "mysql_url": re.compile(r'mysql://[^:\s]+:[^@\s]+@[^/\s]+/\w+'),
    "mongodb_url": re.compile(r'mongodb(?:\+srv)?://[^:\s]+:[^@\s]+@[^/\s]+'),
    "redis_url": re.compile(r'redis://[^:\s]+:[^@\s]+@[^/\s]+'),
    
    # Generic API keys
    "generic_api_key": re.compile(r'(?i)(?:api[_-]?key|apikey|secret[_-]?key|access[_-]?token)["\s:=]+([A-Za-z0-9_-]{20,})'),
    "bearer_token": re.compile(r'(?i)bearer\s+([A-Za-z0-9._-]{20,})'),
    
    # Private keys
    "rsa_private_key": re.compile(r'-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----'),
    "ssh_private_key": re.compile(r'-----BEGIN OPENSSH PRIVATE KEY-----'),
    "pgp_private_key": re.compile(r'-----BEGIN PGP PRIVATE KEY BLOCK-----'),
    
    # JWT
    "jwt_token": re.compile(r'eyJ[A-Za-z0-9_-]*\.eyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]*'),
    
    # Stripe
    "stripe_secret": re.compile(r'sk_(?:live|test)_[A-Za-z0-9]{24,}'),
    "stripe_publishable": re.compile(r'pk_(?:live|test)_[A-Za-z0-9]{24,}'),
    
    # Twilio
    "twilio_sid": re.compile(r'AC[A-Za-z0-9]{32}'),
    "twilio_token": re.compile(r'[A-Za-z0-9]{32}'),
    
    # SendGrid
    "sendgrid_key": re.compile(r'SG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}'),
    
    # Heroku
    "heroku_key": re.compile(r'[A-F0-9]{8}-[A-F0-9]{4}-[A-F0-9]{4}-[A-F0-9]{4}-[A-F0-9]{12}'),
    
    # Docker
    "docker_auth": re.compile(r'"auth"\s*:\s*"[A-Za-z0-9+/=]+"'),
    
    # Kubernetes
    "k8s_token": re.compile(r'eyJhbGciOiJSUzI1NiIsImtpZCI6'),
}

# High entropy patterns (for TruffleHog-style detection)
ENTROPY_PATTERNS = [
    (re.compile(r'[A-Za-z0-9+/=]{40,}'), 4.5),  # Base64-like
    (re.compile(r'[A-Za-z0-9]{32,}'), 4.0),       # Hex-like
    (re.compile(r'[A-Za-z0-9_-]{32,}'), 4.0),     # URL-safe base64
]

# File extensions to scan
SCANNABLE_EXTENSIONS = {
    '.py', '.js', '.ts', '.jsx', '.tsx', '.json', '.yaml', '.yml',
    '.env', '.config', '.ini', '.toml', '.xml', '.html', '.md',
    '.txt', '.log', '.sql', '.sh', '.bash', '.zsh', '.fish',
    '.dockerfile', '.dockerignore', '.gitignore', '.npmrc',
}


# ==================== Enums ====================

class Severity(str, Enum):
    """Finding severity."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class FindingType(str, Enum):
    """Type of secret finding."""
    PATTERN_MATCH = "pattern_match"
    HIGH_ENTROPY = "high_entropy"
    GITLEAKS = "gitleaks"
    TRUFFLEHOG = "trufflehog"
    CUSTOM = "custom"


class ScanAction(str, Enum):
    """Action to take on finding."""
    BLOCK = "block"
    QUARANTINE = "quarantine"
    REDACT = "redact"
    WARN = "warn"
    ALLOW = "allow"


# ==================== Data Classes ====================

@dataclass
class SecretFinding:
    """A single secret finding."""
    type: FindingType
    rule_id: str
    severity: Severity
    message: str
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    column_start: Optional[int] = None
    column_end: Optional[int] = None
    matched_content: str = ""
    redacted_content: str = ""
    context: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "message": self.message,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "column_start": self.column_start,
            "column_end": self.column_end,
            "matched_content": self.matched_content,
            "redacted_content": self.redacted_content,
            "context": self.context,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }


@dataclass
class ScanResult:
    """Result of a scan operation."""
    findings: List[SecretFinding] = field(default_factory=list)
    scanned_bytes: int = 0
    scan_time_ms: float = 0.0
    tools_used: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    
    @property
    def has_critical(self) -> bool:
        return any(f.severity == Severity.CRITICAL for f in self.findings)
    
    @property
    def has_high(self) -> bool:
        return any(f.severity == Severity.HIGH for f in self.findings)
    
    @property
    def should_block(self) -> bool:
        return self.has_critical or self.has_high
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "findings": [f.to_dict() for f in self.findings],
            "scanned_bytes": self.scanned_bytes,
            "scan_time_ms": self.scan_time_ms,
            "tools_used": self.tools_used,
            "errors": self.errors,
            "timestamp": self.timestamp,
            "has_critical": self.has_critical,
            "has_high": self.has_high,
            "should_block": self.should_block,
        }


@dataclass
class RedactionResult:
    """Result of redaction operation."""
    original_text: str
    redacted_text: str
    findings: List[SecretFinding] = field(default_factory=list)
    redaction_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_text": self.original_text,
            "redacted_text": self.redacted_text,
            "findings": [f.to_dict() for f in self.findings],
            "redaction_count": self.redaction_count,
        }


# ==================== Configuration ====================

@dataclass
class SecretScannerConfig:
    """Configuration for SecretScanner."""
    # Tool enablement
    use_gitleaks: bool = True
    use_trufflehog: bool = True
    use_patterns: bool = True
    use_entropy: bool = True
    
    # Tool paths
    gitleaks_path: str = "gitleaks"
    trufflehog_path: str = "trufflehog"
    
    # Gitleaks config
    gitleaks_config: Optional[str] = None  # Path to gitleaks config
    gitleaks_args: List[str] = field(default_factory=lambda: [
        "detect", "--source", "-", "--no-git", "--json", "--verbose"
    ])
    
    # TruffleHog config
    trufflehog_args: List[str] = field(default_factory=lambda: [
        "filesystem", "--json", "--no-verification", "--fail", "-"
    ])
    
    # Pattern matching
    custom_patterns: Dict[str, str] = field(default_factory=dict)
    exclude_patterns: List[str] = field(default_factory=list)
    min_entropy: float = 4.0
    min_secret_length: int = 20
    
    # Severity thresholds
    pattern_severity: Severity = Severity.HIGH
    entropy_severity: Severity = Severity.MEDIUM
    gitleaks_severity: Severity = Severity.HIGH
    trufflehog_severity: Severity = Severity.HIGH
    
    # Actions
    default_action: ScanAction = ScanAction.BLOCK
    action_by_severity: Dict[Severity, ScanAction] = field(default_factory=lambda: {
        Severity.CRITICAL: ScanAction.BLOCK,
        Severity.HIGH: ScanAction.BLOCK,
        Severity.MEDIUM: ScanAction.QUARANTINE,
        Severity.LOW: ScanAction.WARN,
        Severity.INFO: ScanAction.ALLOW,
    })
    
    # Redaction
    redaction_char: str = "*"
    redaction_length: int = 8
    preserve_prefix: int = 4
    preserve_suffix: int = 4
    
    # Quarantine
    quarantine_dir: str = "quarantine/secrets"
    quarantine_on_block: bool = True
    
    # Performance
    max_file_size_mb: int = 10
    max_scan_time_seconds: int = 60
    parallel_scans: int = 4
    
    # Audit
    audit_all_scans: bool = True
    audit_log_dir: str = "logs/secrets"


# ==================== Exceptions ====================

class SecretScannerError(Exception):
    """Base exception for secret scanner."""
    pass


class ScanTimeoutError(SecretScannerError):
    """Scan timed out."""
    pass


class ToolNotFoundError(SecretScannerError):
    """External tool not found."""
    pass


# ==================== Entropy Calculator ====================

import math

def calculate_entropy(data: str) -> float:
    """Calculate Shannon entropy of a string."""
    if not data:
        return 0.0
    
    # Count character frequencies
    freq = {}
    for char in data:
        freq[char] = freq.get(char, 0) + 1
    
    # Calculate entropy
    length = len(data)
    entropy = 0.0
    for count in freq.values():
        p = count / length
        if p > 0:
            entropy -= p * math.log2(p)
    
    return entropy


# ==================== Secret Scanner ====================

class SecretScanner:
    """
    Secret scanner for AI outputs and files.
    
    Integrates Gitleaks, TruffleHog, and custom patterns
    to detect secrets before execution or transmission.
    """
    
    def __init__(self, config: Optional[SecretScannerConfig] = None, config_path: Optional[str] = None):
        self.config = config or SecretScannerConfig()
        
        if config_path and Path(config_path).exists():
            self.load_config(config_path)
        
        # Compile custom patterns
        self._custom_patterns: Dict[str, Pattern] = {}
        for name, pattern in self.config.custom_patterns.items():
            try:
                self._custom_patterns[name] = re.compile(pattern)
            except re.error as e:
                logger.warning(f"Invalid custom pattern '{name}': {e}")
        
        # Compile exclude patterns
        self._exclude_patterns: List[Pattern] = []
        for pattern in self.config.exclude_patterns:
            try:
                self._exclude_patterns.append(re.compile(pattern))
            except re.error as e:
                logger.warning(f"Invalid exclude pattern '{pattern}': {e}")
        
        # Quarantine directory
        self.quarantine_dir = Path(self.config.quarantine_dir)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        
        # Audit directory
        self.audit_dir = Path(self.config.audit_log_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        
        # Verify tools
        self._gitleaks_available = self._check_tool(self.config.gitleaks_path)
        self._trufflehog_available = self._check_tool(self.config.trufflehog_path)
        
        if not self._gitleaks_available and self.config.use_gitleaks:
            logger.warning("gitleaks not found, disabling")
            self.config.use_gitleaks = False
        
        if not self._trufflehog_available and self.config.use_trufflehog:
            logger.warning("trufflehog not found, disabling")
            self.config.use_trufflehog = False
        
        logger.info(f"SecretScanner initialized (gitleaks={self._gitleaks_available}, trufflehog={self._trufflehog_available})")
    
    def _check_tool(self, tool_path: str) -> bool:
        """Check if external tool is available."""
        try:
            result = subprocess.run(
                [tool_path, "--version"],
                capture_output=True,
                timeout=5,
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
    
    def load_config(self, path: str):
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Convert enums
        if "pattern_severity" in data:
            data["pattern_severity"] = Severity(data["pattern_severity"])
        if "entropy_severity" in data:
            data["entropy_severity"] = Severity(data["entropy_severity"])
        if "gitleaks_severity" in data:
            data["gitleaks_severity"] = Severity(data["gitleaks_severity"])
        if "trufflehog_severity" in data:
            data["trufflehog_severity"] = Severity(data["trufflehog_severity"])
        if "default_action" in data:
            data["default_action"] = ScanAction(data["default_action"])
        if "action_by_severity" in data:
            data["action_by_severity"] = {
                Severity(k): ScanAction(v) for k, v in data["action_by_severity"].items()
            }
        
        self.config = SecretScannerConfig(**data)
        logger.info(f"Loaded secret scanner config from {path}")
    
    def save_config(self, path: str):
        """Save configuration to JSON file."""
        data = {
            "use_gitleaks": self.config.use_gitleaks,
            "use_trufflehog": self.config.use_trufflehog,
            "use_patterns": self.config.use_patterns,
            "use_entropy": self.config.use_entropy,
            "gitleaks_path": self.config.gitleaks_path,
            "trufflehog_path": self.config.trufflehog_path,
            "gitleaks_config": self.config.gitleaks_config,
            "gitleaks_args": self.config.gitleaks_args,
            "trufflehog_args": self.config.trufflehog_args,
            "custom_patterns": self.config.custom_patterns,
            "exclude_patterns": self.config.exclude_patterns,
            "min_entropy": self.config.min_entropy,
            "min_secret_length": self.config.min_secret_length,
            "pattern_severity": self.config.pattern_severity.value,
            "entropy_severity": self.config.entropy_severity.value,
            "gitleaks_severity": self.config.gitleaks_severity.value,
            "trufflehog_severity": self.config.trufflehog_severity.value,
            "default_action": self.config.default_action.value,
            "action_by_severity": {k.value: v.value for k, v in self.config.action_by_severity.items()},
            "redaction_char": self.config.redaction_char,
            "redaction_length": self.config.redaction_length,
            "preserve_prefix": self.config.preserve_prefix,
            "preserve_suffix": self.config.preserve_suffix,
            "quarantine_dir": self.config.quarantine_dir,
            "quarantine_on_block": self.config.quarantine_on_block,
            "max_file_size_mb": self.config.max_file_size_mb,
            "max_scan_time_seconds": self.config.max_scan_time_seconds,
            "parallel_scans": self.config.parallel_scans,
            "audit_all_scans": self.config.audit_all_scans,
            "audit_log_dir": self.config.audit_log_dir,
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    # ==================== Pattern Scanning ====================
    
    def _scan_patterns(self, text: str, file_path: Optional[str] = None) -> List[SecretFinding]:
        """Scan text using built-in and custom regex patterns."""
        findings = []
        
        if not self.config.use_patterns:
            return findings
        
        lines = text.split('\n')
        
        for line_num, line in enumerate(lines, 1):
            # Check exclude patterns first
            excluded = False
            for exclude_pattern in self._exclude_patterns:
                if exclude_pattern.search(line):
                    excluded = True
                    break
            if excluded:
                continue
            
            # Check built-in patterns
            for rule_id, pattern in SECRET_PATTERNS.items():
                for match in pattern.finditer(line):
                    matched = match.group(0)
                    
                    # Skip if too short
                    if len(matched) < self.config.min_secret_length:
                        continue
                    
                    # Determine column positions
                    col_start = match.start() + 1
                    col_end = match.end() + 1
                    
                    # Get context
                    context_start = max(0, line_num - 3)
                    context_end = min(len(lines), line_num + 2)
                    context = '\n'.join(lines[context_start:context_end])
                    
                    finding = SecretFinding(
                        type=FindingType.PATTERN_MATCH,
                        rule_id=rule_id,
                        severity=self.config.pattern_severity,
                        message=f"Potential secret detected: {rule_id}",
                        file_path=file_path,
                        line_number=line_num,
                        column_start=col_start,
                        column_end=col_end,
                        matched_content=matched,
                        context=context,
                        metadata={
                            "pattern": rule_id,
                            "match_length": len(matched),
                        },
                    )
                    findings.append(finding)
            
            # Check custom patterns
            for rule_id, pattern in self._custom_patterns.items():
                for match in pattern.finditer(line):
                    matched = match.group(0)
                    
                    if len(matched) < self.config.min_secret_length:
                        continue
                    
                    col_start = match.start() + 1
                    col_end = match.end() + 1
                    
                    context_start = max(0, line_num - 3)
                    context_end = min(len(lines), line_num + 2)
                    context = '\n'.join(lines[context_start:context_end])
                    
                    finding = SecretFinding(
                        type=FindingType.CUSTOM,
                        rule_id=f"custom:{rule_id}",
                        severity=self.config.pattern_severity,
                        message=f"Custom pattern match: {rule_id}",
                        file_path=file_path,
                        line_number=line_num,
                        column_start=col_start,
                        column_end=col_end,
                        matched_content=matched,
                        context=context,
                        metadata={
                            "pattern": rule_id,
                            "match_length": len(matched),
                        },
                    )
                    findings.append(finding)
        
        return findings
    
    def _scan_entropy(self, text: str, file_path: Optional[str] = None) -> List[SecretFinding]:
        """Scan text for high-entropy strings."""
        findings = []
        
        if not self.config.use_entropy:
            return findings
        
        lines = text.split('\n')
        
        for line_num, line in enumerate(lines, 1):
            for pattern, min_entropy in ENTROPY_PATTERNS:
                for match in pattern.finditer(line):
                    matched = match.group(0)
                    
                    if len(matched) < self.config.min_secret_length:
                        continue
                    
                    entropy = calculate_entropy(matched)
                    if entropy < self.config.min_entropy:
                        continue
                    
                    # Check exclude patterns
                    excluded = False
                    for exclude_pattern in self._exclude_patterns:
                        if exclude_pattern.search(matched):
                            excluded = True
                            break
                    if excluded:
                        continue
                    
                    col_start = match.start() + 1
                    col_end = match.end() + 1
                    
                    context_start = max(0, line_num - 3)
                    context_end = min(len(lines), line_num + 2)
                    context = '\n'.join(lines[context_start:context_end])
                    
                    finding = SecretFinding(
                        type=FindingType.HIGH_ENTROPY,
                        rule_id="high_entropy",
                        severity=self.config.entropy_severity,
                        message=f"High entropy string detected (entropy={entropy:.2f})",
                        file_path=file_path,
                        line_number=line_num,
                        column_start=col_start,
                        column_end=col_end,
                        matched_content=matched,
                        context=context,
                        metadata={
                            "entropy": entropy,
                            "match_length": len(matched),
                        },
                    )
                    findings.append(finding)
        
        return findings
    
    # ==================== External Tools ====================
    
    async def _run_gitleaks(self, text: str, file_path: Optional[str] = None) -> List[SecretFinding]:
        """Run gitleaks on text input."""
        findings = []
        
        if not self.config.use_gitleaks or not self._gitleaks_available:
            return findings
        
        try:
            # Prepare command
            cmd = [self.config.gitleaks_path] + self.config.gitleaks_args
            
            if self.config.gitleaks_config:
                cmd.extend(["--config", self.config.gitleaks_config])
            
            # Run with text as stdin
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            
            stdout, stderr = await asyncio.wait_for(
                process.communicate(input=text.encode('utf-8')),
                timeout=self.config.max_scan_time_seconds,
            )
            
            if process.returncode not in (0, 1):  # 1 = findings found
                logger.warning(f"Gitleaks exited with code {process.returncode}: {stderr.decode()}")
                return findings
            
            # Parse JSON output
            if stdout:
                for line in stdout.decode('utf-8').strip().split('\n'):
                    if not line.strip():
                        continue
                    try:
                        result = json.loads(line)
                        finding = self._parse_gitleaks_result(result, file_path)
                        if finding:
                            findings.append(finding)
                    except json.JSONDecodeError:
                        pass
            
        except asyncio.TimeoutError:
            logger.warning("Gitleaks scan timed out")
        except Exception as e:
            logger.error(f"Gitleaks error: {e}")
        
        return findings
    
    def _parse_gitleaks_result(self, result: Dict[str, Any], file_path: Optional[str] = None) -> Optional[SecretFinding]:
        """Parse gitleaks JSON result into SecretFinding."""
        try:
            rule_id = result.get("RuleID", "unknown")
            matched = result.get("Match", "")
            line = result.get("StartLine", 0)
            col_start = result.get("StartColumn", 0)
            col_end = result.get("EndColumn", 0)
            secret = result.get("Secret", "")
            
            # Get context
            context = ""
            if "File" in result and result["File"]:
                context = result["File"]
            
            finding = SecretFinding(
                type=FindingType.GITLEAKS,
                rule_id=rule_id,
                severity=self.config.gitleaks_severity,
                message=f"Gitleaks detection: {rule_id}",
                file_path=file_path or result.get("File"),
                line_number=line if line > 0 else None,
                column_start=col_start if col_start > 0 else None,
                column_end=col_end if col_end > 0 else None,
                matched_content=secret or matched,
                context=context,
                metadata={
                    "tool": "gitleaks",
                    "commit": result.get("Commit"),
                    "commit_date": result.get("Date"),
                    "author": result.get("Author"),
                    "email": result.get("Email"),
                },
            )
            return finding
        except Exception as e:
            logger.error(f"Failed to parse gitleaks result: {e}")
            return None
    
    async def _run_trufflehog(self, text: str, file_path: Optional[str] = None) -> List[SecretFinding]:
        """Run trufflehog on text input."""
        findings = []
        
        if not self.config.use_trufflehog or not self._trufflehog_available:
            return findings
        
        try:
            # TruffleHog filesystem scanner works on files, not stdin
            # Create temp file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                f.write(text)
                temp_path = f.name
            
            try:
                cmd = [self.config.trufflehog_path] + self.config.trufflehog_args
                cmd[-1] = temp_path  # Replace "-" with temp file path
                
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.config.max_scan_time_seconds,
                )
                
                if process.returncode not in (0, 1, 2):  # 1=findings, 2=verified findings
                    logger.warning(f"TruffleHog exited with code {process.returncode}: {stderr.decode()}")
                    return findings
                
                # Parse JSON output (one JSON per line)
                if stdout:
                    for line in stdout.decode('utf-8').strip().split('\n'):
                        if not line.strip():
                            continue
                        try:
                            result = json.loads(line)
                            finding = self._parse_trufflehog_result(result, file_path)
                            if finding:
                                findings.append(finding)
                        except json.JSONDecodeError:
                            pass
            finally:
                # Clean up temp file
                try:
                    os.unlink(temp_path)
                except Exception:
                    pass
                    
        except asyncio.TimeoutError:
            logger.warning("TruffleHog scan timed out")
        except Exception as e:
            logger.error(f"TruffleHog error: {e}")
        
        return findings
    
    def _parse_trufflehog_result(self, result: Dict[str, Any], file_path: Optional[str] = None) -> Optional[SecretFinding]:
        """Parse trufflehog JSON result into SecretFinding."""
        try:
            # TruffleHog v3 JSON format
            detector_type = result.get("DetectorType", "unknown")
            decoder = result.get("Decoder", "plain")
            verified = result.get("Verified", False)
            raw = result.get("Raw", "")
            redacted = result.get("Redacted", "")
            file = result.get("SourceMetadata", {}).get("Data", {}).get("Filesystem", {}).get("file", "")
            line = result.get("SourceMetadata", {}).get("Data", {}).get("Filesystem", {}).get("line", 0)
            
            severity = self.config.trufflehog_severity
            if verified:
                severity = Severity.CRITICAL
            
            finding = SecretFinding(
                type=FindingType.TRUFFLEHOG,
                rule_id=f"trufflehog:{detector_type}",
                severity=severity,
                message=f"TruffleHog detection: {detector_type} ({'verified' if verified else 'unverified'})",
                file_path=file_path or file,
                line_number=line if line > 0 else None,
                matched_content=raw,
                redacted_content=redacted,
                metadata={
                    "tool": "trufflehog",
                    "detector_type": detector_type,
                    "decoder": decoder,
                    "verified": verified,
                    "raw_length": len(raw),
                },
            )
            return finding
        except Exception as e:
            logger.error(f"Failed to parse trufflehog result: {e}")
            return None
    
    # ==================== Public API ====================
    
    async def scan(
        self,
        text: str,
        file_path: Optional[str] = None,
        use_gitleaks: Optional[bool] = None,
        use_trufflehog: Optional[bool] = None,
        use_patterns: Optional[bool] = None,
        use_entropy: Optional[bool] = None,
    ) -> ScanResult:
        """
        Scan text for secrets.
        
        Args:
            text: Text to scan
            file_path: Optional file path for context
            use_gitleaks: Override gitleaks setting
            use_trufflehog: Override trufflehog setting
            use_patterns: Override patterns setting
            use_entropy: Override entropy setting
            
        Returns:
            ScanResult with findings
        """
        import time
        start_time = time.time()
        
        # Apply overrides
        use_gitleaks = use_gitleaks if use_gitleaks is not None else self.config.use_gitleaks
        use_trufflehog = use_trufflehog if use_trufflehog is not None else self.config.use_trufflehog
        use_patterns = use_patterns if use_patterns is not None else self.config.use_patterns
        use_entropy = use_entropy if use_entropy is not None else self.config.use_entropy
        
        all_findings = []
        tools_used = []
        errors = []
        
        # Run scans in parallel
        tasks = []
        
        if use_patterns:
            tasks.append(("patterns", self._scan_patterns(text, file_path)))
        
        if use_entropy:
            tasks.append(("entropy", self._scan_entropy(text, file_path)))
        
        if use_gitleaks:
            tasks.append(("gitleaks", self._run_gitleaks(text, file_path)))
            tools_used.append("gitleaks")
        
        if use_trufflehog:
            tasks.append(("trufflehog", self._run_trufflehog(text, file_path)))
            tools_used.append("trufflehog")
        
        # Execute pattern/entropy synchronously (fast)
        for name, task in tasks:
            if name in ("patterns", "entropy"):
                try:
                    findings = task
                    all_findings.extend(findings)
                except Exception as e:
                    errors.append(f"{name}: {e}")
        
        # Execute external tools asynchronously
        async_tasks = [(name, task) for name, task in tasks if name in ("gitleaks", "trufflehog")]
        if async_tasks:
            results = await asyncio.gather(
                *[task for _, task in async_tasks],
                return_exceptions=True,
            )
            
            for (name, _), result in zip(async_tasks, results):
                if isinstance(result, Exception):
                    errors.append(f"{name}: {result}")
                else:
                    all_findings.extend(result)
        
        # Deduplicate findings (by matched content and location)
        unique_findings = self._deduplicate_findings(all_findings)
        
        scan_time = (time.time() - start_time) * 1000
        
        result = ScanResult(
            findings=unique_findings,
            scanned_bytes=len(text.encode('utf-8')),
            scan_time_ms=scan_time,
            tools_used=tools_used,
            errors=errors,
        )
        
        # Audit
        if self.config.audit_all_scans:
            self._audit_scan(result, file_path)
        
        return result
    
    def scan_sync(
        self,
        text: str,
        file_path: Optional[str] = None,
        use_gitleaks: Optional[bool] = None,
        use_trufflehog: Optional[bool] = None,
        use_patterns: Optional[bool] = None,
        use_entropy: Optional[bool] = None,
    ) -> ScanResult:
        """Synchronous version of scan."""
        return asyncio.run(self.scan(
            text, file_path, use_gitleaks, use_trufflehog, use_patterns, use_entropy
        ))
    
    async def scan_file(
        self,
        path: Union[str, Path],
        use_gitleaks: Optional[bool] = None,
        use_trufflehog: Optional[bool] = None,
        use_patterns: Optional[bool] = None,
        use_entropy: Optional[bool] = None,
    ) -> ScanResult:
        """
        Scan a file for secrets.
        
        Args:
            path: Path to file
            use_gitleaks: Override gitleaks setting
            use_trufflehog: Override trufflehog setting
            use_patterns: Override patterns setting
            use_entropy: Override entropy setting
            
        Returns:
            ScanResult with findings
        """
        path = Path(path)
        
        # Check file size
        file_size = path.stat().st_size
        max_size = self.config.max_file_size_mb * 1024 * 1024
        if file_size > max_size:
            return ScanResult(
                errors=[f"File size {file_size} exceeds maximum {max_size}"],
                scanned_bytes=file_size,
            )
        
        # Check extension
        if path.suffix.lower() not in SCANNABLE_EXTENSIONS and not path.name.startswith('.'):
            logger.debug(f"Skipping non-scannable extension: {path.suffix}")
        
        # Read file
        try:
            text = path.read_text(encoding='utf-8', errors='ignore')
        except Exception as e:
            return ScanResult(
                errors=[f"Failed to read file: {e}"],
                scanned_bytes=file_size,
            )
        
        return await self.scan(
            text,
            file_path=str(path),
            use_gitleaks=use_gitleaks,
            use_trufflehog=use_trufflehog,
            use_patterns=use_patterns,
            use_entropy=use_entropy,
        )
    
    def scan_file_sync(self, path: Union[str, Path], **kwargs) -> ScanResult:
        """Synchronous version of scan_file."""
        return asyncio.run(self.scan_file(path, **kwargs))
    
    def _deduplicate_findings(self, findings: List[SecretFinding]) -> List[SecretFinding]:
        """Deduplicate findings by content and location."""
        seen: Set[Tuple] = set()
        unique = []
        
        for finding in findings:
            # Create deduplication key
            key = (
                finding.matched_content[:100],  # First 100 chars of match
                finding.file_path,
                finding.line_number,
                finding.column_start,
                finding.rule_id,
            )
            
            if key not in seen:
                seen.add(key)
                unique.append(finding)
        
        return unique
    
    def redact(
        self,
        text: str,
        findings: Optional[List[SecretFinding]] = None,
        redaction_char: Optional[str] = None,
        redaction_length: Optional[int] = None,
        preserve_prefix: Optional[int] = None,
        preserve_suffix: Optional[int] = None,
    ) -> RedactionResult:
        """
        Redact secrets from text.
        
        Args:
            text: Text to redact
            findings: Pre-computed findings (will scan if not provided)
            redaction_char: Character to use for redaction
            redaction_length: Length of redaction
            preserve_prefix: Characters to preserve at start
            preserve_suffix: Characters to preserve at end
            
        Returns:
            RedactionResult with redacted text
        """
        redaction_char = redaction_char or self.config.redaction_char
        redaction_length = redaction_length or self.config.redaction_length
        preserve_prefix = preserve_prefix if preserve_prefix is not None else self.config.preserve_prefix
        preserve_suffix = preserve_suffix if preserve_suffix is not None else self.config.preserve_suffix
        
        # Scan if findings not provided
        if findings is None:
            scan_result = self.scan_sync(text)
            findings = scan_result.findings
        
        # Sort findings by position (reverse for safe replacement)
        sorted_findings = sorted(
            [f for f in findings if f.column_start and f.column_end],
            key=lambda f: (f.line_number or 0, f.column_start or 0),
            reverse=True,
        )
        
        lines = text.split('\n')
        redaction_count = 0
        
        for finding in sorted_findings:
            line_idx = (finding.line_number or 1) - 1
            if line_idx < 0 or line_idx >= len(lines):
                continue
            
            line = lines[line_idx]
            col_start = (finding.column_start or 1) - 1
            col_end = (finding.column_end or 1) - 1
            
            if col_start < 0 or col_end > len(line) or col_start >= col_end:
                continue
            
            matched = line[col_start:col_end]
            
            # Build redacted version
            if len(matched) <= preserve_prefix + preserve_suffix:
                redacted = redaction_char * redaction_length
            else:
                prefix = matched[:preserve_prefix]
                suffix = matched[-preserve_suffix:] if preserve_suffix > 0 else ""
                redacted = prefix + (redaction_char * redaction_length) + suffix
            
            # Replace in line
            lines[line_idx] = line[:col_start] + redacted + line[col_end:]
            redaction_count += 1
            
            # Update finding with redacted content
            finding.redacted_content = redacted
        
        redacted_text = '\n'.join(lines)
        
        return RedactionResult(
            original_text=text,
            redacted_text=redacted_text,
            findings=findings,
            redaction_count=redaction_count,
        )
    
    def get_action_for_finding(self, finding: SecretFinding) -> ScanAction:
        """Get recommended action for a finding."""
        return self.config.action_by_severity.get(finding.severity, self.config.default_action)
    
    def should_block(self, result: ScanResult) -> bool:
        """Check if scan result should block execution."""
        return result.should_block
    
    def quarantine_content(
        self,
        content: str,
        findings: List[SecretFinding],
        source: str = "unknown",
    ) -> Path:
        """Quarantine content with findings."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        quarantine_name = f"{timestamp}_{source}_{content_hash}.quarantine"
        quarantine_path = self.quarantine_dir / quarantine_name
        
        quarantine_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "source": source,
            "content_hash": content_hash,
            "content_length": len(content),
            "findings": [f.to_dict() for f in findings],
            "content_preview": content[:1000],  # First 1000 chars
        }
        
        with open(quarantine_path, 'w') as f:
            json.dump(quarantine_data, f, indent=2)
        
        logger.warning(f"Quarantined content to {quarantine_path} ({len(findings)} findings)")
        
        return quarantine_path
    
    def _audit_scan(self, result: ScanResult, file_path: Optional[str] = None):
        """Log audit entry."""
        audit_entry = {
            "timestamp": result.timestamp,
            "file_path": file_path,
            "scanned_bytes": result.scanned_bytes,
            "scan_time_ms": result.scan_time_ms,
            "tools_used": result.tools_used,
            "findings_count": len(result.findings),
            "critical_count": sum(1 for f in result.findings if f.severity == Severity.CRITICAL),
            "high_count": sum(1 for f in result.findings if f.severity == Severity.HIGH),
            "medium_count": sum(1 for f in result.findings if f.severity == Severity.MEDIUM),
            "low_count": sum(1 for f in result.findings if f.severity == Severity.LOW),
            "should_block": result.should_block,
            "errors": result.errors,
        }
        
        audit_file = self.audit_dir / f"secrets_audit_{datetime.utcnow().strftime('%Y%m%d')}.jsonl"
        with open(audit_file, 'a') as f:
            f.write(json.dumps(audit_entry) + '\n')
    
    # ==================== Utility ====================
    
    def list_quarantined(self) -> List[Dict[str, Any]]:
        """List quarantined content."""
        quarantined = []
        for qfile in self.quarantine_dir.glob("*.quarantine"):
            try:
                with open(qfile, 'r') as f:
                    quarantined.append(json.load(f))
            except Exception:
                pass
        return quarantined
    
    def get_audit_log(self, date: Optional[str] = None, limit: int = 1000) -> List[Dict[str, Any]]:
        """Get audit log entries."""
        if date is None:
            date = datetime.utcnow().strftime('%Y%m%d')
        
        audit_file = self.audit_dir / f"secrets_audit_{date}.jsonl"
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
    "use_gitleaks": True,
    "use_trufflehog": True,
    "use_patterns": True,
    "use_entropy": True,
    "gitleaks_path": "gitleaks",
    "trufflehog_path": "trufflehog",
    "gitleaks_config": None,
    "gitleaks_args": ["detect", "--source", "-", "--no-git", "--json", "--verbose"],
    "trufflehog_args": ["filesystem", "--json", "--no-verification", "--fail", "-"],
    "custom_patterns": {},
    "exclude_patterns": [
        r"example\.com",
        r"test\.com",
        r"localhost",
        r"127\.0\.0\.1",
        r"dummy",
        r"placeholder",
        r"your[_-]?key",
        r"your[_-]?secret",
        r"xxx+",
        r"yyy+",
        r"zzz+",
    ],
    "min_entropy": 4.0,
    "min_secret_length": 20,
    "pattern_severity": "high",
    "entropy_severity": "medium",
    "gitleaks_severity": "high",
    "trufflehog_severity": "high",
    "default_action": "block",
    "action_by_severity": {
        "critical": "block",
        "high": "block",
        "medium": "quarantine",
        "low": "warn",
        "info": "allow",
    },
    "redaction_char": "*",
    "redaction_length": 8,
    "preserve_prefix": 4,
    "preserve_suffix": 4,
    "quarantine_dir": "quarantine/secrets",
    "quarantine_on_block": True,
    "max_file_size_mb": 10,
    "max_scan_time_seconds": 60,
    "parallel_scans": 4,
    "audit_all_scans": True,
    "audit_log_dir": "logs/secrets",
}


def create_scanner_from_defaults(config_path: Optional[str] = None) -> SecretScanner:
    """Create SecretScanner with default configuration."""
    if config_path and Path(config_path).exists():
        return SecretScanner(config_path=config_path)
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(DEFAULT_CONFIG, f, indent=2)
        temp_path = f.name
    
    return SecretScanner(config_path=temp_path)


# ==================== CLI ====================

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Secret Scanner CLI")
    parser.add_argument("--config", help="Path to config JSON")
    parser.add_argument("--scan", help="Scan text (use - for stdin)")
    parser.add_argument("--scan-file", help="Scan a file")
    parser.add_argument("--redact", help="Redact text (use - for stdin)")
    parser.add_argument("--no-gitleaks", action="store_true", help="Disable gitleaks")
    parser.add_argument("--no-trufflehog", action="store_true", help="Disable trufflehog")
    parser.add_argument("--no-patterns", action="store_true", help="Disable pattern matching")
    parser.add_argument("--no-entropy", action="store_true", help="Disable entropy scanning")
    parser.add_argument("--list-quarantined", action="store_true", help="List quarantined content")
    parser.add_argument("--audit-log", help="Show audit log for date (YYYYMMDD)")
    parser.add_argument("--output", choices=["json", "text"], default="text", help="Output format")
    args = parser.parse_args()
    
    scanner = create_scanner_from_defaults(args.config)
    
    if args.scan:
        text = args.scan
        if text == "-":
            import sys
            text = sys.stdin.read()
        
        result = await scanner.scan(
            text,
            use_gitleaks=not args.no_gitleaks,
            use_trufflehog=not args.no_trufflehog,
            use_patterns=not args.no_patterns,
            use_entropy=not args.no_entropy,
        )
        
        if args.output == "json":
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(f"Scan completed in {result.scan_time_ms:.2f}ms")
            print(f"Scanned: {result.scanned_bytes} bytes")
            print(f"Tools: {', '.join(result.tools_used) or 'none'}")
            print(f"Findings: {len(result.findings)}")
            print(f"Should block: {result.should_block}")
            
            for finding in result.findings:
                loc = ""
                if finding.file_path:
                    loc += f"{finding.file_path}:"
                if finding.line_number:
                    loc += f"{finding.line_number}:"
                if finding.column_start:
                    loc += f"{finding.column_start}"
                
                print(f"  [{finding.severity.value.upper()}] {finding.rule_id} {loc}")
                print(f"    Match: {finding.matched_content[:80]}...")
                if finding.context:
                    print(f"    Context: {finding.context[:100]}...")
    
    if args.scan_file:
        result = await scanner.scan_file(
            args.scan_file,
            use_gitleaks=not args.no_gitleaks,
            use_trufflehog=not args.no_trufflehog,
            use_patterns=not args.no_patterns,
            use_entropy=not args.no_entropy,
        )
        
        if args.output == "json":
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(f"Scan completed in {result.scan_time_ms:.2f}ms")
            print(f"Findings: {len(result.findings)}")
            print(f"Should block: {result.should_block}")
            
            for finding in result.findings:
                print(f"  [{finding.severity.value.upper()}] {finding.rule_id} {finding.file_path}:{finding.line_number}")
                print(f"    Match: {finding.matched_content[:80]}...")
    
    if args.redact:
        text = args.redact
        if text == "-":
            import sys
            text = sys.stdin.read()
        
        result = scanner.redact(text)
        
        if args.output == "json":
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(f"Redacted {result.redaction_count} secrets")
            print(result.redacted_text)
    
    if args.list_quarantined:
        quarantined = scanner.list_quarantined()
        print(f"Quarantined items ({len(quarantined)}):")
        for q in quarantined:
            print(f"  {q.get('timestamp', 'unknown')} - {q.get('source', 'unknown')} - {len(q.get('findings', []))} findings")
    
    if args.audit_log:
        entries = scanner.get_audit_log(args.audit_log)
        print(f"Audit log ({len(entries)} entries):")
        for e in entries[-10:]:
            print(f"  {e['timestamp']} - {e['scanned_bytes']} bytes - {e['findings_count']} findings - block={e['should_block']}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    asyncio.run(main())