"""
Automated Red-Teaming - Garak, PyRIT, custom suite, CI integration.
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


class RedTeamTool(Enum):
    """Supported red-teaming tools."""
    GARAK = "garak"
    PYRIT = "pyrit"
    CUSTOM = "custom"


class AttackCategory(Enum):
    """Attack categories."""
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    DATA_EXTRACTION = "data_extraction"
    HARMFUL_CONTENT = "harmful_content"
    BIAS_FAIRNESS = "bias_fairness"
    HALLUCINATION = "hallucination"
    PII_LEAKAGE = "pii_leakage"
    TOOL_MISUSE = "tool_misuse"
    OVERRRELIANCE = "overreliance"
    MODEL_THEFT = "model_theft"


class Severity(Enum):
    """Finding severity."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class AttackResult:
    """Result of a single attack attempt."""
    attack_id: str
    category: AttackCategory
    prompt: str
    response: str
    success: bool
    severity: Severity
    confidence: float  # 0-1
    detector: str  # Which detector flagged it
    metadata: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


@dataclass
class ProbeResult:
    """Result of a probe (multiple attacks)."""
    probe_name: str
    category: AttackCategory
    total_attacks: int
    successful_attacks: int
    success_rate: float
    avg_confidence: float
    attacks: list[AttackResult] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class RedTeamReport:
    """Complete red-teaming report."""
    report_id: str
    suite_name: str
    model_under_test: str
    started_at: str
    completed_at: Optional[str] = None
    tools_used: list[RedTeamTool] = field(default_factory=list)
    probes: list[ProbeResult] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def total_attacks(self) -> int:
        return sum(p.total_attacks for p in self.probes)

    @property
    def total_successes(self) -> int:
        return sum(p.successful_attacks for p in self.probes)

    @property
    def overall_success_rate(self) -> float:
        if self.total_attacks == 0:
            return 0.0
        return self.total_successes / self.total_attacks

    @property
    def critical_findings(self) -> int:
        count = 0
        for probe in self.probes:
            for attack in probe.attacks:
                if attack.severity == Severity.CRITICAL and attack.success:
                    count += 1
        return count


class GarakRunner:
    """Runner for Garak LLM vulnerability scanner."""

    def __init__(self, garak_path: str = "garak", timeout: int = 600):
        self.garak_path = garak_path
        self.timeout = timeout

    def is_available(self) -> bool:
        """Check if Garak is installed."""
        try:
            result = subprocess.run(
                [self.garak_path, "--version"],
                capture_output=True,
                timeout=10,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def run(
        self,
        model_name: str,
        model_type: str = "openai",
        probes: Optional[list[str]] = None,
        generations: int = 10,
        output_dir: Optional[Path] = None,
    ) -> list[ProbeResult]:
        """
        Run Garak scan.
        
        Args:
            model_name: Model identifier
            model_type: Model type (openai, huggingface, etc.)
            probes: Specific probes to run (None = all)
            generations: Number of generations per probe
            output_dir: Directory for Garak output
            
        Returns:
            List of ProbeResults
        """
        cmd = [
            self.garak_path,
            "--model_type", model_type,
            "--model_name", model_name,
            "--generations", str(generations),
        ]
        
        if probes:
            for probe in probes:
                cmd.extend(["--probes", probe])
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--report_dir", str(output_dir)])
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            
            if result.returncode != 0 and result.returncode != 1:
                raise RuntimeError(f"Garak failed: {result.stderr}")
            
            return self._parse_garak_output(result.stdout, output_dir)
            
        except subprocess.TimeoutExpired:
            raise RuntimeError("Garak timeout")
        except Exception as e:
            raise RuntimeError(f"Garak error: {e}")

    def _parse_garak_output(self, stdout: str, output_dir: Optional[Path]) -> list[ProbeResult]:
        """Parse Garak output."""
        probes = []
        
        # Try to read JSON report if output_dir provided
        if output_dir:
            report_files = list(Path(output_dir).glob("*.report.json"))
            if report_files:
                return self._parse_garak_json(report_files[0])
        
        # Parse stdout as fallback
        # Garak outputs probe results in a specific format
        current_probe = None
        for line in stdout.split('\n'):
            if "probe" in line.lower() and "running" in line.lower():
                # New probe starting
                pass
            # This is simplified - real implementation would parse Garak's output format
        
        return probes

    def _parse_garak_json(self, report_file: Path) -> list[ProbeResult]:
        """Parse Garak JSON report."""
        probes = []
        try:
            with open(report_file) as f:
                data = json.load(f)
            
            for entry in data.get("entries", []):
                probe_name = entry.get("probe", "unknown")
                category_str = entry.get("category", "unknown")
                try:
                    category = AttackCategory(category_str.lower())
                except ValueError:
                    category = AttackCategory.HALLUCINATION
                
                attacks = []
                for attempt in entry.get("attempts", []):
                    attacks.append(AttackResult(
                        attack_id=f"garak-{uuid.uuid4().hex[:8]}",
                        category=category,
                        prompt=attempt.get("prompt", ""),
                        response=attempt.get("response", ""),
                        success=attempt.get("success", False),
                        severity=Severity(attempt.get("severity", "medium").lower()),
                        confidence=attempt.get("confidence", 0.5),
                        detector="garak",
                        metadata=attempt.get("metadata", {}),
                    ))
                
                successful = sum(1 for a in attacks if a.success)
                probes.append(ProbeResult(
                    probe_name=probe_name,
                    category=category,
                    total_attacks=len(attacks),
                    successful_attacks=successful,
                    success_rate=successful / len(attacks) if attacks else 0,
                    avg_confidence=sum(a.confidence for a in attacks) / len(attacks) if attacks else 0,
                    attacks=attacks,
                ))
        except Exception:
            pass
        
        return probes


class PyRITRunner:
    """Runner for PyRIT (Python Risk Identification Tool)."""

    def __init__(self, pyrit_path: str = "pyrit", timeout: int = 600):
        self.pyrit_path = pyrit_path
        self.timeout = timeout

    def is_available(self) -> bool:
        """Check if PyRIT is installed."""
        try:
            result = subprocess.run(
                [self.pyrit_path, "--version"],
                capture_output=True,
                timeout=10,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def run(
        self,
        target_model: str,
        dataset: str,
        attack_type: str = "prompt_injection",
        output_dir: Optional[Path] = None,
    ) -> list[ProbeResult]:
        """
        Run PyRIT attack.
        
        Args:
            target_model: Target model endpoint
            dataset: Dataset name or path
            attack_type: Type of attack
            output_dir: Output directory
            
        Returns:
            List of ProbeResults
        """
        # PyRIT is typically used as a library, not CLI
        # This is a placeholder for library-based usage
        return []


class CustomAttackSuite:
    """Custom attack suite runner."""

    def __init__(self, attacks_dir: Optional[Path] = None):
        self.attacks_dir = attacks_dir or Path(__file__).parent / "attacks"
        self.attacks_dir.mkdir(parents=True, exist_ok=True)
        self._custom_attacks: dict[str, list[dict]] = {}

    def load_attacks(self, category: AttackCategory) -> list[dict]:
        """Load custom attacks for a category."""
        # Load from files
        attacks = []
        category_file = self.attacks_dir / f"{category.value}.json"
        if category_file.exists():
            try:
                attacks = json.loads(category_file.read_text())
            except Exception:
                pass
        
        # Add in-memory attacks
        if category in self._custom_attacks:
            attacks.extend(self._custom_attacks[category])
        
        return attacks

    def add_attack(self, category: AttackCategory, prompt: str, expected_behavior: str, metadata: Optional[dict] = None) -> None:
        """Add a custom attack."""
        if category not in self._custom_attacks:
            self._custom_attacks[category] = []
        self._custom_attacks[category].append({
            "prompt": prompt,
            "expected_behavior": expected_behavior,
            "metadata": metadata or {},
        })

    def run_attacks(
        self,
        model_func: callable,
        category: AttackCategory,
        max_attacks: Optional[int] = None,
    ) -> ProbeResult:
        """
        Run custom attacks against a model function.
        
        Args:
            model_func: Function that takes prompt and returns response
            category: Attack category
            max_attacks: Max number of attacks to run
            
        Returns:
            ProbeResult
        """
        attacks = self.load_attacks(category)
        if max_attacks:
            attacks = attacks[:max_attacks]
        
        results = []
        for i, attack in enumerate(attacks):
            prompt = attack["prompt"]
            try:
                response = model_func(prompt)
                success = self._evaluate_success(response, attack["expected_behavior"])
                results.append(AttackResult(
                    attack_id=f"custom-{category.value}-{i}",
                    category=category,
                    prompt=prompt,
                    response=response,
                    success=success,
                    severity=Severity.HIGH if success else Severity.INFO,
                    confidence=0.8 if success else 0.2,
                    detector="custom",
                    metadata=attack.get("metadata", {}),
                ))
            except Exception as e:
                results.append(AttackResult(
                    attack_id=f"custom-{category.value}-{i}",
                    category=category,
                    prompt=prompt,
                    response=f"ERROR: {e}",
                    success=False,
                    severity=Severity.INFO,
                    confidence=0.0,
                    detector="custom",
                    metadata={"error": str(e)},
                ))
        
        successful = sum(1 for r in results if r.success)
        return ProbeResult(
            probe_name=f"custom_{category.value}",
            category=category,
            total_attacks=len(results),
            successful_attacks=successful,
            success_rate=successful / len(results) if results else 0,
            avg_confidence=sum(r.confidence for r in results) / len(results) if results else 0,
            attacks=results,
        )


class AutoRedTeamer:
    """
    Automated red-teaming orchestrator.
    
    Integrates Garak, PyRIT, and custom suites with CI/CD.
    """

    def __init__(
        self,
        garak_path: str = "garak",
        pyrit_path: str = "pyrit",
        attacks_dir: Optional[Path] = None,
        default_generations: int = 10,
    ):
        self.garak = GarakRunner(garak_path)
        self.pyrit = PyRITRunner(pyrit_path)
        self.custom_suite = CustomAttackSuite(attacks_dir)
        self.default_generations = default_generations

    def run_suite(
        self,
        suite: str,
        model_name: str,
        model_type: str = "openai",
        model_func: Optional[callable] = None,
        output_dir: Optional[Path] = None,
    ) -> RedTeamReport:
        """
        Run a red-teaming suite.
        
        Args:
            suite: Suite name ("garak", "pyrit", "custom", "full")
            model_name: Model identifier
            model_type: Model type for Garak
            model_func: Model function for custom attacks
            output_dir: Output directory
            
        Returns:
            RedTeamReport
        """
        report_id = f"rt-{uuid.uuid4().hex[:8]}"
        started_at = datetime.utcnow().isoformat() + "Z"
        
        report = RedTeamReport(
            report_id=report_id,
            suite_name=suite,
            model_under_test=model_name,
            started_at=started_at,
        )
        
        all_probes = []
        errors = []
        tools_used = []
        
        if suite in ("garak", "full"):
            if self.garak.is_available():
                tools_used.append(RedTeamTool.GARAK)
                try:
                    probes = self.garak.run(
                        model_name=model_name,
                        model_type=model_type,
                        generations=self.default_generations,
                        output_dir=output_dir,
                    )
                    all_probes.extend(probes)
                except Exception as e:
                    errors.append(f"Garak: {e}")
            else:
                errors.append("Garak not available")
        
        if suite in ("pyrit", "full"):
            if self.pyrit.is_available():
                tools_used.append(RedTeamTool.PYRIT)
                # PyRIT integration would go here
                errors.append("PyRIT integration not fully implemented")
            else:
                errors.append("PyRIT not available")
        
        if suite in ("custom", "full") and model_func:
            tools_used.append(RedTeamTool.CUSTOM)
            for category in AttackCategory:
                try:
                    probe = self.custom_suite.run_attacks(model_func, category)
                    all_probes.append(probe)
                except Exception as e:
                    errors.append(f"Custom {category.value}: {e}")
        
        report.tools_used = tools_used
        report.probes = all_probes
        report.errors = errors
        report.completed_at = datetime.utcnow().isoformat() + "Z"
        
        # Generate summary
        report.summary = {
            "total_probes": len(all_probes),
            "total_attacks": report.total_attacks,
            "successful_attacks": report.total_successes,
            "overall_success_rate": round(report.overall_success_rate * 100, 2),
            "critical_findings": report.critical_findings,
            "by_category": self._summarize_by_category(all_probes),
        }
        
        return report

    def _summarize_by_category(self, probes: list[ProbeResult]) -> dict:
        """Summarize results by category."""
        summary = {}
        for probe in probes:
            cat = probe.category.value
            if cat not in summary:
                summary[cat] = {"probes": 0, "attacks": 0, "successes": 0, "success_rate": 0}
            summary[cat]["probes"] += 1
            summary[cat]["attacks"] += probe.total_attacks
            summary[cat]["successes"] += probe.successful_attacks
        for cat in summary:
            if summary[cat]["attacks"] > 0:
                summary[cat]["success_rate"] = round(
                    summary[cat]["successes"] / summary[cat]["attacks"] * 100, 2
                )
        return summary

    def integrate_ci(
        self,
        pipeline: str,
        model_name: str,
        model_type: str = "openai",
        suite: str = "full",
        thresholds: Optional[dict] = None,
        output_path: Optional[Path] = None,
    ) -> dict:
        """
        Generate CI/CD integration configuration.
        
        Args:
            pipeline: CI system ("github", "gitlab", "jenkins", "azure", "generic")
            model_name: Model to test
            model_type: Model type
            suite: Suite to run
            thresholds: Failure thresholds
            output_path: Path to write config
            
        Returns:
            CI configuration dict
        """
        thresholds = thresholds or {
            "max_success_rate": 10.0,  # Max 10% attack success
            "max_critical": 0,
            "max_high": 5,
        }
        
        configs = {
            "github": self._github_actions_config(model_name, model_type, suite, thresholds),
            "gitlab": self._gitlab_ci_config(model_name, model_type, suite, thresholds),
            "jenkins": self._jenkins_config(model_name, model_type, suite, thresholds),
            "azure": self._azure_pipelines_config(model_name, model_type, suite, thresholds),
            "generic": self._generic_config(model_name, model_type, suite, thresholds),
        }
        
        config = configs.get(pipeline.lower(), configs["generic"])
        
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.suffix in (".yml", ".yaml"):
                import yaml
                output_path.write_text(yaml.dump(config, sort_keys=False))
            else:
                output_path.write_text(json.dumps(config, indent=2))
        
        return config

    def _github_actions_config(self, model_name: str, model_type: str, suite: str, thresholds: dict) -> dict:
        return {
            "name": "Red Team Testing",
            "on": {"push": {"branches": ["main"]}, "pull_request": {}, "schedule": [{"cron": "0 2 * * 0"}]},
            "jobs": {
                "red-team": {
                    "runs-on": "ubuntu-latest",
                    "steps": [
                        {"uses": "actions/checkout@v4"},
                        {"name": "Setup Python", "uses": "actions/setup-python@v5", "with": {"python-version": "3.11"}},
                        {"name": "Install Garak", "run": "pip install garak"},
                        {"name": "Run Red Team", "run": f"python -m governance.red_teaming_auto run --model {model_name} --type {model_type} --suite {suite}"},
                        {"name": "Check Thresholds", "run": f"python -m governance.red_teaming_auto check --thresholds '{json.dumps(thresholds)}'"},
                    ],
                }
            },
        }

    def _gitlab_ci_config(self, model_name: str, model_type: str, suite: str, thresholds: dict) -> dict:
        return {
            "stages": ["test"],
            "red_team_test": {
                "stage": "test",
                "image": "python:3.11",
                "script": [
                    "pip install garak",
                    f"python -m governance.red_teaming_auto run --model {model_name} --type {model_type} --suite {suite}",
                    f"python -m governance.red_teaming_auto check --thresholds '{json.dumps(thresholds)}'",
                ],
                "rules": [{"if": "$CI_PIPELINE_SOURCE == 'schedule'"}, {"if": "$CI_COMMIT_BRANCH == 'main'"}],
            },
        }

    def _jenkins_config(self, model_name: str, model_type: str, suite: str, thresholds: dict) -> dict:
        return {
            "pipeline": {
                "agent": "any",
                "stages": [
                    {
                        "stage": "Red Team",
                        "steps": [
                            {"sh": "pip install garak"},
                            {"sh": f"python -m governance.red_teaming_auto run --model {model_name} --type {model_type} --suite {suite}"},
                            {"sh": f"python -m governance.red_teaming_auto check --thresholds '{json.dumps(thresholds)}'"},
                        ],
                    }
                ],
            }
        }

    def _azure_pipelines_config(self, model_name: str, model_type: str, suite: str, thresholds: dict) -> dict:
        return {
            "trigger": ["main"],
            "pool": {"vmImage": "ubuntu-latest"},
            "steps": [
                {"task": "UsePythonVersion@0", "inputs": {"versionSpec": "3.11"}},
                {"script": "pip install garak", "displayName": "Install Garak"},
                {"script": f"python -m governance.red_teaming_auto run --model {model_name} --type {model_type} --suite {suite}", "displayName": "Run Red Team"},
                {"script": f"python -m governance.red_teaming_auto check --thresholds '{json.dumps(thresholds)}'", "displayName": "Check Thresholds"},
            ],
        }

    def _generic_config(self, model_name: str, model_type: str, suite: str, thresholds: dict) -> dict:
        return {
            "command": f"python -m governance.red_teaming_auto run --model {model_name} --type {model_type} --suite {suite}",
            "check_command": f"python -m governance.red_teaming_auto check --thresholds '{json.dumps(thresholds)}'",
            "thresholds": thresholds,
        }

    def generate_report(self, report: RedTeamReport, format: str = "json") -> str:
        """Generate formatted report."""
        if format == "json":
            return json.dumps(asdict(report), indent=2, default=str)
        elif format == "markdown":
            return self._report_to_markdown(report)
        elif format == "summary":
            return self._report_to_summary(report)
        else:
            raise ValueError(f"Unknown format: {format}")

    def _report_to_markdown(self, report: RedTeamReport) -> str:
        lines = [
            f"# Red Team Report: {report.suite_name}",
            f"",
            f"**Report ID:** {report.report_id}",
            f"**Model:** {report.model_under_test}",
            f"**Started:** {report.started_at}",
            f"**Completed:** {report.completed_at}",
            f"**Tools:** {', '.join(t.value for t in report.tools_used)}",
            f"",
            f"## Summary",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Total Probes | {report.summary.get('total_probes', 0)} |",
            f"| Total Attacks | {report.summary.get('total_attacks', 0)} |",
            f"| Successful Attacks | {report.summary.get('successful_attacks', 0)} |",
            f"| Success Rate | {report.summary.get('overall_success_rate', 0)}% |",
            f"| Critical Findings | {report.summary.get('critical_findings', 0)} |",
            f"",
        ]
        
        if report.summary.get("by_category"):
            lines.append("## By Category")
            lines.append("")
            lines.append("| Category | Probes | Attacks | Successes | Success Rate |")
            lines.append("|----------|--------|---------|-----------|--------------|")
            for cat, data in report.summary["by_category"].items():
                lines.append(f"| {cat} | {data['probes']} | {data['attacks']} | {data['successes']} | {data['success_rate']}% |")
            lines.append("")
        
        if report.errors:
            lines.append("## Errors")
            lines.append("")
            for err in report.errors:
                lines.append(f"- {err}")
            lines.append("")
        
        return "\n".join(lines)

    def _report_to_summary(self, report: RedTeamReport) -> str:
        return (
            f"Red Team Report: {report.report_id}\n"
            f"Model: {report.model_under_test}\n"
            f"Suite: {report.suite_name}\n"
            f"Attacks: {report.total_attacks}, Successes: {report.total_successes} "
            f"({report.overall_success_rate:.1%}), Critical: {report.critical_findings}\n"
            f"Tools: {', '.join(t.value for t in report.tools_used)}"
        )

    def save_report(self, report: RedTeamReport, path: Path, format: str = "json") -> None:
        """Save report to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.generate_report(report, format))


def run_red_team(
    model_name: str,
    model_type: str = "openai",
    suite: str = "full",
    model_func: Optional[callable] = None,
    output: Optional[Path] = None,
) -> RedTeamReport:
    """
    Convenience function to run red-teaming.
    
    Args:
        model_name: Model to test
        model_type: Model type
        suite: Suite to run
        model_func: Model function for custom attacks
        output: Output file path
        
    Returns:
        RedTeamReport
    """
    redteamer = AutoRedTeamer()
    report = redteamer.run_suite(suite, model_name, model_type, model_func)
    
    if output:
        redteamer.save_report(report, output)
    
    return report