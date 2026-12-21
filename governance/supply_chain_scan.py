"""
Supply Chain Scanner
Scans skills, plugins, MCP repos using Syft (SBOM), Grype (vulns), Trivy (config).
"""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class ScanTool(Enum):
    """Supported scanning tools."""
    SYFT = "syft"
    GRYPE = "grype"
    TRIVY = "trivy"


class ScanTargetType(Enum):
    """Types of scan targets."""
    DIRECTORY = "directory"
    CONTAINER_IMAGE = "container_image"
    GIT_REPO = "git_repo"
    ARCHIVE = "archive"


class Severity(Enum):
    """Vulnerability severity levels."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NEGLIGIBLE = "negligible"
    UNKNOWN = "unknown"


@dataclass
class Vulnerability:
    """Vulnerability finding."""
    id: str
    severity: Severity
    title: str
    description: str
    package_name: str
    package_version: str
    fixed_version: Optional[str] = None
    cvss_score: Optional[float] = None
    cvss_vector: Optional[str] = None
    references: list[str] = field(default_factory=list)
    cwe_ids: list[str] = field(default_factory=list)


@dataclass
class ConfigIssue:
    """Configuration issue finding (from Trivy)."""
    id: str
    severity: Severity
    title: str
    description: str
    category: str  # misconfig, secret, rbac, etc.
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    rule_id: Optional[str] = None
    references: list[str] = field(default_factory=list)


@dataclass
class SBOMComponent:
    """SBOM component from Syft."""
    name: str
    version: str
    type: str  # library, application, operating-system, etc.
    package_manager: Optional[str] = None
    license: Optional[str] = None
    purl: Optional[str] = None
    locations: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class ScanReport:
    """Unified scan report."""
    scan_id: str
    target: str
    target_type: ScanTargetType
    tools_used: list[ScanTool]
    started_at: str
    completed_at: Optional[str] = None
    sbom_components: list[SBOMComponent] = field(default_factory=list)
    vulnerabilities: list[Vulnerability] = field(default_factory=list)
    config_issues: list[ConfigIssue] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def duration_seconds(self) -> Optional[float]:
        """Calculate scan duration."""
        if not self.completed_at:
            return None
        start = datetime.fromisoformat(self.started_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(self.completed_at.replace("Z", "+00:00"))
        return (end - start).total_seconds()

    @property
    def critical_count(self) -> int:
        return sum(1 for v in self.vulnerabilities if v.severity == Severity.CRITICAL)

    @property
    def high_count(self) -> int:
        return sum(1 for v in self.vulnerabilities if v.severity == Severity.HIGH)

    @property
    def total_vulns(self) -> int:
        return len(self.vulnerabilities)

    @property
    def total_config_issues(self) -> int:
        return len(self.config_issues)


class SupplyChainScanner:
    """
    Supply chain scanner using Syft (SBOM), Grype (vulnerabilities), Trivy (config).
    
    Scans skills, plugins, MCP repos, and container images.
    """

    def __init__(
        self,
        syft_path: str = "syft",
        grype_path: str = "grype",
        trivy_path: str = "trivy",
        timeout: int = 300,
    ):
        self.syft_path = syft_path
        self.grype_path = grype_path
        self.trivy_path = trivy_path
        self.timeout = timeout
        self._tool_versions: dict[str, str] = {}

    def _check_tool(self, tool: ScanTool) -> tuple[bool, str]:
        """Check if a tool is available and get its version."""
        cmd_map = {
            ScanTool.SYFT: [self.syft_path, "version"],
            ScanTool.GRYPE: [self.grype_path, "version"],
            ScanTool.TRIVY: [self.trivy_path, "version"],
        }
        try:
            result = subprocess.run(
                cmd_map[tool],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                version = result.stdout.strip().split("\n")[0]
                self._tool_versions[tool.value] = version
                return True, version
            return False, result.stderr.strip()
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            return False, str(e)

    def check_tools(self) -> dict[str, tuple[bool, str]]:
        """Check availability of all scanning tools."""
        return {tool.value: self._check_tool(tool) for tool in ScanTool}

    def scan(
        self,
        path: str,
        tools: Optional[list[ScanTool]] = None,
        target_type: ScanTargetType = ScanTargetType.DIRECTORY,
    ) -> ScanReport:
        """
        Scan a directory or repository path.
        
        Args:
            path: Path to scan (directory, git repo, or archive)
            tools: Tools to use (default: all available)
            target_type: Type of target
            
        Returns:
            ScanReport with findings
        """
        scan_id = f"scan-{uuid.uuid4().hex[:8]}"
        started_at = datetime.utcnow().isoformat() + "Z"
        
        if tools is None:
            available = self.check_tools()
            tools = [t for t in ScanTool if available[t.value][0]]

        report = ScanReport(
            scan_id=scan_id,
            target=path,
            target_type=target_type,
            tools_used=tools,
            started_at=started_at,
        )

        try:
            if ScanTool.SYFT in tools:
                self._run_syft(path, report)
            if ScanTool.GRYPE in tools:
                self._run_grype(path, report)
            if ScanTool.TRIVY in tools:
                self._run_trivy(path, report)
        except Exception as e:
            report.errors.append(f"Scan error: {e}")

        report.completed_at = datetime.utcnow().isoformat() + "Z"
        return report

    def scan_image(
        self,
        image: str,
        tools: Optional[list[ScanTool]] = None,
    ) -> ScanReport:
        """
        Scan a container image.
        
        Args:
            image: Container image reference (e.g., "nginx:latest", "ghcr.io/user/repo:tag")
            tools: Tools to use (default: all available)
            
        Returns:
            ScanReport with findings
        """
        return self.scan(image, tools, ScanTargetType.CONTAINER_IMAGE)

    def _run_syft(self, target: str, report: ScanReport) -> None:
        """Run Syft to generate SBOM."""
        try:
            result = subprocess.run(
                [self.syft_path, target, "-o", "json"],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            if result.returncode != 0:
                report.errors.append(f"Syft error: {result.stderr}")
                return

            data = json.loads(result.stdout)
            for artifact in data.get("artifacts", []):
                comp = SBOMComponent(
                    name=artifact.get("name", ""),
                    version=artifact.get("version", ""),
                    type=artifact.get("type", ""),
                    package_manager=artifact.get("metadata", {}).get("packageManager"),
                    license=artifact.get("licenses", [{}])[0].get("value") if artifact.get("licenses") else None,
                    purl=artifact.get("purl"),
                    locations=[loc.get("path", "") for loc in artifact.get("locations", [])],
                    metadata=artifact.get("metadata", {}),
                )
                report.sbom_components.append(comp)
        except subprocess.TimeoutExpired:
            report.errors.append("Syft timeout")
        except json.JSONDecodeError as e:
            report.errors.append(f"Syft JSON parse error: {e}")
        except Exception as e:
            report.errors.append(f"Syft error: {e}")

    def _run_grype(self, target: str, report: ScanReport) -> None:
        """Run Grype to find vulnerabilities."""
        try:
            result = subprocess.run(
                [self.grype_path, target, "-o", "json"],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            if result.returncode != 0 and result.returncode != 1:  # Grype returns 1 when vulns found
                report.errors.append(f"Grype error: {result.stderr}")
                return

            data = json.loads(result.stdout)
            for match in data.get("matches", []):
                vuln = match.get("vulnerability", {})
                artifact = match.get("artifact", {})
                
                severity_str = vuln.get("severity", "unknown").lower()
                try:
                    severity = Severity(severity_str)
                except ValueError:
                    severity = Severity.UNKNOWN

                report.vulnerabilities.append(Vulnerability(
                    id=vuln.get("id", ""),
                    severity=severity,
                    title=vuln.get("title", ""),
                    description=vuln.get("description", ""),
                    package_name=artifact.get("name", ""),
                    package_version=artifact.get("version", ""),
                    fixed_version=vuln.get("fix", {}).get("versions", [None])[0] if vuln.get("fix") else None,
                    cvss_score=vuln.get("cvss", [{}])[0].get("metrics", {}).get("baseScore") if vuln.get("cvss") else None,
                    cvss_vector=vuln.get("cvss", [{}])[0].get("vector") if vuln.get("cvss") else None,
                    references=[ref for ref in vuln.get("references", [])],
                    cwe_ids=[cwe for cwe in vuln.get("cwe", [])],
                ))
        except subprocess.TimeoutExpired:
            report.errors.append("Grype timeout")
        except json.JSONDecodeError as e:
            report.errors.append(f"Grype JSON parse error: {e}")
        except Exception as e:
            report.errors.append(f"Grype error: {e}")

    def _run_trivy(self, target: str, report: ScanReport) -> None:
        """Run Trivy for config issues and secrets."""
        try:
            # Run misconfig scan
            result = subprocess.run(
                [self.trivy_path, "config", "--format", "json", target],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            if result.returncode != 0 and result.returncode != 1:
                report.errors.append(f"Trivy config error: {result.stderr}")
            else:
                self._parse_trivy_config(result.stdout, report)

            # Run secret scan
            result = subprocess.run(
                [self.trivy_path, "fs", "--security-checks", "secret", "--format", "json", target],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            if result.returncode != 0 and result.returncode != 1:
                report.errors.append(f"Trivy secret error: {result.stderr}")
            else:
                self._parse_trivy_secrets(result.stdout, report)

        except subprocess.TimeoutExpired:
            report.errors.append("Trivy timeout")
        except json.JSONDecodeError as e:
            report.errors.append(f"Trivy JSON parse error: {e}")
        except Exception as e:
            report.errors.append(f"Trivy error: {e}")

    def _parse_trivy_config(self, output: str, report: ScanReport) -> None:
        """Parse Trivy config scan output."""
        try:
            data = json.loads(output)
            for result in data.get("Results", []):
                for misconfig in result.get("Misconfigurations", []):
                    severity_str = misconfig.get("Severity", "UNKNOWN").lower()
                    try:
                        severity = Severity(severity_str)
                    except ValueError:
                        severity = Severity.UNKNOWN

                    report.config_issues.append(ConfigIssue(
                        id=misconfig.get("ID", ""),
                        severity=severity,
                        title=misconfig.get("Title", ""),
                        description=misconfig.get("Description", ""),
                        category=misconfig.get("Type", "misconfig"),
                        file_path=result.get("Target"),
                        line_number=misconfig.get("CauseMetadata", {}).get("StartLine"),
                        rule_id=misconfig.get("AVDID"),
                        references=misconfig.get("References", []),
                    ))
        except Exception:
            pass  # Ignore parse errors

    def _parse_trivy_secrets(self, output: str, report: ScanReport) -> None:
        """Parse Trivy secret scan output."""
        try:
            data = json.loads(output)
            for result in data.get("Results", []):
                for secret in result.get("Secrets", []):
                    severity_str = secret.get("Severity", "UNKNOWN").lower()
                    try:
                        severity = Severity(severity_str)
                    except ValueError:
                        severity = Severity.UNKNOWN

                    report.config_issues.append(ConfigIssue(
                        id=secret.get("RuleID", ""),
                        severity=severity,
                        title=f"Secret detected: {secret.get('Category', 'unknown')}",
                        description=secret.get("Match", ""),
                        category="secret",
                        file_path=result.get("Target"),
                        line_number=secret.get("StartLine"),
                        rule_id=secret.get("RuleID"),
                    ))
        except Exception:
            pass  # Ignore parse errors

    def generate_report(self, report: ScanReport, format: str = "json") -> str:
        """Generate formatted report."""
        if format == "json":
            return json.dumps(asdict(report), indent=2, default=str)
        elif format == "summary":
            lines = [
                f"Scan Report: {report.scan_id}",
                f"Target: {report.target} ({report.target_type.value})",
                f"Tools: {', '.join(t.value for t in report.tools_used)}",
                f"Started: {report.started_at}",
                f"Completed: {report.completed_at}",
                f"Duration: {report.duration_seconds:.1f}s" if report.duration_seconds else "Duration: N/A",
                f"",
                f"SBOM Components: {len(report.sbom_components)}",
                f"Vulnerabilities: {report.total_vulns} (Critical: {report.critical_count}, High: {report.high_count})",
                f"Config Issues: {report.total_config_issues}",
                f"Errors: {len(report.errors)}",
            ]
            if report.errors:
                lines.append("\nErrors:")
                for err in report.errors:
                    lines.append(f"  - {err}")
            return "\n".join(lines)
        else:
            raise ValueError(f"Unknown format: {format}")

    def save_report(self, report: ScanReport, path: Path, format: str = "json") -> None:
        """Save report to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.generate_report(report, format))


def scan_supply_chain(
    path: str,
    tools: Optional[list[str]] = None,
    output: Optional[Path] = None,
) -> ScanReport:
    """
    Convenience function to scan supply chain.
    
    Args:
        path: Path to scan
        tools: Tool names to use (e.g., ["syft", "grype", "trivy"])
        output: Optional output file path
        
    Returns:
        ScanReport
    """
    scanner = SupplyChainScanner()
    tool_enums = []
    if tools:
        for t in tools:
            try:
                tool_enums.append(ScanTool(t))
            except ValueError:
                pass
    
    report = scanner.scan(path, tool_enums if tool_enums else None)
    
    if output:
        scanner.save_report(report, output)
    
    return report