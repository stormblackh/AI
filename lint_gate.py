"""
Auto-Lint Gate: Runs ruff, mypy/pyright, and formatters.
Generates pre-commit hooks and integrates with CI.
"""

import os
import json
import yaml
import subprocess
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Set
from pathlib import Path
from enum import Enum
import re


class LintTool(Enum):
    RUFF = "ruff"
    RUFF_FORMAT = "ruff_format"
    MYPY = "mypy"
    PYRIGHT = "pyright"
    ESLINT = "eslint"
    PRETTIER = "prettier"
    GOFMT = "gofmt"
    RUSTFMT = "rustfmt"
    CLIPPY = "clippy"


class Severity(Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class LintIssue:
    """Represents a single lint issue."""
    tool: LintTool
    file_path: str
    line: int
    column: int
    severity: Severity
    code: str
    message: str
    fixable: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool.value,
            "file_path": self.file_path,
            "line": self.line,
            "column": self.column,
            "severity": self.severity.value,
            "code": self.code,
            "message": self.message,
            "fixable": self.fixable
        }


@dataclass
class LintResult:
    """Result of a lint run."""
    tool: LintTool
    success: bool
    issues: List[LintIssue] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    duration_ms: float = 0
    
    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.ERROR)
    
    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.WARNING)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool.value,
            "success": self.success,
            "issues": [i.to_dict() for i in self.issues],
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "error_count": self.error_count,
            "warning_count": self.warning_count
        }


@dataclass
class LintGateConfig:
    """Configuration for lint gate."""
    # Tool enablement
    enable_ruff: bool = True
    enable_ruff_format: bool = True
    enable_mypy: bool = True
    enable_pyright: bool = False
    enable_eslint: bool = False
    enable_prettier: bool = False
    enable_gofmt: bool = False
    enable_rustfmt: bool = False
    enable_clippy: bool = False
    
    # Ruff settings
    ruff_select: List[str] = field(default_factory=lambda: ["E", "F", "I", "W", "UP", "B", "C4", "PTH", "T10", "T20", "PIE", "SIM", "RUF"])
    ruff_ignore: List[str] = field(default_factory=list)
    ruff_line_length: int = 100
    ruff_target_version: str = "py311"
    ruff_fix: bool = True
    
    # Mypy settings
    mypy_strict: bool = True
    mypy_ignore_missing_imports: bool = True
    mypy_disallow_untyped_defs: bool = True
    mypy_config_file: Optional[str] = None
    
    # Pyright settings
    pyright_config_file: Optional[str] = None
    
    # ESLint settings
    eslint_config_file: Optional[str] = None
    eslint_ext: List[str] = field(default_factory=lambda: [".js", ".jsx", ".ts", ".tsx"])
    
    # Prettier settings
    prettier_config_file: Optional[str] = None
    
    # General settings
    exclude_patterns: List[str] = field(default_factory=lambda: [
        "**/__pycache__/**",
        "**/.git/**",
        "**/node_modules/**",
        "**/target/**",
        "**/build/**",
        "**/dist/**",
        "**/*.min.js",
        "**/*.pyc",
    ])
    include_patterns: List[str] = field(default_factory=lambda: ["**/*.py"])
    max_line_length: int = 100
    fail_on_warning: bool = False
    auto_fix: bool = True
    
    # Thresholds
    max_errors: int = 0
    max_warnings: int = 100
    
    @classmethod
    def from_file(cls, path: str) -> "LintGateConfig":
        """Load config from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)
    
    def to_file(self, path: str):
        """Save config to YAML file."""
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)
    
    def get_enabled_tools(self) -> List[LintTool]:
        """Get list of enabled tools."""
        tools = []
        if self.enable_ruff:
            tools.append(LintTool.RUFF)
        if self.enable_ruff_format:
            tools.append(LintTool.RUFF_FORMAT)
        if self.enable_mypy:
            tools.append(LintTool.MYPY)
        if self.enable_pyright:
            tools.append(LintTool.PYRIGHT)
        if self.enable_eslint:
            tools.append(LintTool.ESLINT)
        if self.enable_prettier:
            tools.append(LintTool.PRETTIER)
        if self.enable_gofmt:
            tools.append(LintTool.GOFMT)
        if self.enable_rustfmt:
            tools.append(LintTool.RUSTFMT)
        if self.enable_clippy:
            tools.append(LintTool.CLIPPY)
        return tools


class ToolRunner:
    """Runs individual lint tools."""
    
    @staticmethod
    def run_command(cmd: List[str], cwd: str, timeout: int = 120) -> subprocess.CompletedProcess:
        """Run a command and return result."""
        return subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout
        )
    
    @classmethod
    def run_ruff(cls, config: LintGateConfig, cwd: str, files: List[str], fix: bool = False) -> LintResult:
        """Run ruff linter."""
        import time
        start = time.time()
        
        cmd = ["ruff", "check"]
        
        # Add select/ignore
        if config.ruff_select:
            cmd.extend(["--select", ",".join(config.ruff_select)])
        if config.ruff_ignore:
            cmd.extend(["--ignore", ",".join(config.ruff_ignore)])
        cmd.extend(["--line-length", str(config.ruff_line_length)])
        cmd.extend(["--target-version", config.ruff_target_version])
        
        if fix and config.ruff_fix:
            cmd.append("--fix")
        
        # Output format
        cmd.extend(["--output-format", "json"])
        
        # Add files
        cmd.extend(files)
        
        try:
            result = cls.run_command(cmd, cwd)
            duration = (time.time() - start) * 1000
            
            issues = []
            if result.stdout:
                try:
                    ruff_output = json.loads(result.stdout)
                    for item in ruff_output:
                        issues.append(LintIssue(
                            tool=LintTool.RUFF,
                            file_path=item.get("filename", ""),
                            line=item.get("location", {}).get("row", 0),
                            column=item.get("location", {}).get("column", 0),
                            severity=Severity.ERROR if item.get("code", "").startswith("E") else Severity.WARNING,
                            code=item.get("code", ""),
                            message=item.get("message", ""),
                            fixable=item.get("fixable", False)
                        ))
                except json.JSONDecodeError:
                    pass
            
            return LintResult(
                tool=LintTool.RUFF,
                success=result.returncode == 0,
                issues=issues,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
                duration_ms=duration
            )
        except subprocess.TimeoutExpired:
            return LintResult(
                tool=LintTool.RUFF,
                success=False,
                issues=[LintIssue(LintTool.RUFF, "", 0, 0, Severity.ERROR, "TIMEOUT", "Ruff timed out")],
                stderr="Timeout",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
        except FileNotFoundError:
            return LintResult(
                tool=LintTool.RUFF,
                success=False,
                issues=[LintIssue(LintTool.RUFF, "", 0, 0, Severity.ERROR, "NOT_FOUND", "Ruff not installed")],
                stderr="Ruff not found",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
    
    @classmethod
    def run_ruff_format(cls, config: LintGateConfig, cwd: str, files: List[str], fix: bool = False) -> LintResult:
        """Run ruff format (formatter)."""
        import time
        start = time.time()
        
        cmd = ["ruff", "format"]
        cmd.extend(["--line-length", str(config.ruff_line_length)])
        
        if not fix:
            cmd.append("--check")
        
        cmd.extend(files)
        
        try:
            result = cls.run_command(cmd, cwd)
            duration = (time.time() - start) * 1000
            
            issues = []
            if result.returncode != 0 and result.stdout:
                # Parse format output
                for line in result.stdout.strip().split("\n"):
                    if "would reformat" in line or "reformatted" in line:
                        parts = line.split()
                        if len(parts) >= 2:
                            file_path = parts[-1]
                            issues.append(LintIssue(
                                tool=LintTool.RUFF_FORMAT,
                                file_path=file_path,
                                line=0,
                                column=0,
                                severity=Severity.WARNING,
                                code="FORMAT",
                                message=line.strip(),
                                fixable=True
                            ))
            
            return LintResult(
                tool=LintTool.RUFF_FORMAT,
                success=result.returncode == 0,
                issues=issues,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
                duration_ms=duration
            )
        except subprocess.TimeoutExpired:
            return LintResult(
                tool=LintTool.RUFF_FORMAT,
                success=False,
                issues=[LintIssue(LintTool.RUFF_FORMAT, "", 0, 0, Severity.ERROR, "TIMEOUT", "Ruff format timed out")],
                stderr="Timeout",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
        except FileNotFoundError:
            return LintResult(
                tool=LintTool.RUFF_FORMAT,
                success=False,
                issues=[LintIssue(LintTool.RUFF_FORMAT, "", 0, 0, Severity.ERROR, "NOT_FOUND", "Ruff not installed")],
                stderr="Ruff not found",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
    
    @classmethod
    def run_mypy(cls, config: LintGateConfig, cwd: str, files: List[str]) -> LintResult:
        """Run mypy type checker."""
        import time
        start = time.time()
        
        cmd = ["mypy"]
        
        if config.mypy_strict:
            cmd.append("--strict")
        if config.mypy_ignore_missing_imports:
            cmd.append("--ignore-missing-imports")
        if config.mypy_disallow_untyped_defs:
            cmd.append("--disallow-untyped-defs")
        
        if config.mypy_config_file:
            cmd.extend(["--config-file", config.mypy_config_file])
        
        # Output format
        cmd.extend(["--show-error-codes", "--no-error-summary"])
        
        cmd.extend(files)
        
        try:
            result = cls.run_command(cmd, cwd)
            duration = (time.time() - start) * 1000
            
            issues = []
            for line in result.stdout.strip().split("\n"):
                if line and ":" in line:
                    # Parse: file:line:col: severity: message [code]
                    match = re.match(r"(.+):(\d+):(\d+):\s+(\w+):\s+(.+)\s+\[(.+)\]", line)
                    if match:
                        file_path, line_str, col_str, severity, message, code = match.groups()
                        issues.append(LintIssue(
                            tool=LintTool.MYPY,
                            file_path=file_path,
                            line=int(line_str),
                            column=int(col_str),
                            severity=Severity.ERROR if severity == "error" else Severity.WARNING,
                            code=code,
                            message=message
                        ))
            
            return LintResult(
                tool=LintTool.MYPY,
                success=result.returncode == 0,
                issues=issues,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
                duration_ms=duration
            )
        except subprocess.TimeoutExpired:
            return LintResult(
                tool=LintTool.MYPY,
                success=False,
                issues=[LintIssue(LintTool.MYPY, "", 0, 0, Severity.ERROR, "TIMEOUT", "Mypy timed out")],
                stderr="Timeout",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
        except FileNotFoundError:
            return LintResult(
                tool=LintTool.MYPY,
                success=False,
                issues=[LintIssue(LintTool.MYPY, "", 0, 0, Severity.ERROR, "NOT_FOUND", "Mypy not installed")],
                stderr="Mypy not found",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
    
    @classmethod
    def run_pyright(cls, config: LintGateConfig, cwd: str, files: List[str]) -> LintResult:
        """Run pyright type checker."""
        import time
        start = time.time()
        
        cmd = ["pyright"]
        
        if config.pyright_config_file:
            cmd.extend(["-p", config.pyright_config_file])
        
        cmd.extend(["--outputjson"])
        cmd.extend(files)
        
        try:
            result = cls.run_command(cmd, cwd)
            duration = (time.time() - start) * 1000
            
            issues = []
            if result.stdout:
                try:
                    pyright_output = json.loads(result.stdout)
                    for diagnostic in pyright_output.get("generalDiagnostics", []):
                        file_path = diagnostic.get("file", "")
                        severity = Severity.ERROR if diagnostic.get("severity") == 1 else Severity.WARNING
                        issues.append(LintIssue(
                            tool=LintTool.PYRIGHT,
                            file_path=file_path,
                            line=diagnostic.get("range", {}).get("start", {}).get("line", 0) + 1,
                            column=diagnostic.get("range", {}).get("start", {}).get("character", 0) + 1,
                            severity=severity,
                            code=diagnostic.get("code", ""),
                            message=diagnostic.get("message", "")
                        ))
                except json.JSONDecodeError:
                    pass
            
            return LintResult(
                tool=LintTool.PYRIGHT,
                success=result.returncode == 0,
                issues=issues,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
                duration_ms=duration
            )
        except subprocess.TimeoutExpired:
            return LintResult(
                tool=LintTool.PYRIGHT,
                success=False,
                issues=[LintIssue(LintTool.PYRIGHT, "", 0, 0, Severity.ERROR, "TIMEOUT", "Pyright timed out")],
                stderr="Timeout",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
        except FileNotFoundError:
            return LintResult(
                tool=LintTool.PYRIGHT,
                success=False,
                issues=[LintIssue(LintTool.PYRIGHT, "", 0, 0, Severity.ERROR, "NOT_FOUND", "Pyright not installed")],
                stderr="Pyright not found",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
    
    @classmethod
    def run_eslint(cls, config: LintGateConfig, cwd: str, files: List[str], fix: bool = False) -> LintResult:
        """Run ESLint."""
        import time
        start = time.time()
        
        cmd = ["eslint"]
        
        if config.eslint_config_file:
            cmd.extend(["-c", config.eslint_config_file])
        
        if fix:
            cmd.append("--fix")
        
        cmd.extend(["-f", "json"])
        cmd.extend(files)
        
        try:
            result = cls.run_command(cmd, cwd)
            duration = (time.time() - start) * 1000
            
            issues = []
            if result.stdout:
                try:
                    eslint_output = json.loads(result.stdout)
                    for file_result in eslint_output:
                        file_path = file_result.get("filePath", "")
                        for msg in file_result.get("messages", []):
                            severity = Severity.ERROR if msg.get("severity") == 2 else Severity.WARNING
                            issues.append(LintIssue(
                                tool=LintTool.ESLINT,
                                file_path=file_path,
                                line=msg.get("line", 0),
                                column=msg.get("column", 0),
                                severity=severity,
                                code=msg.get("ruleId", ""),
                                message=msg.get("message", ""),
                                fixable=msg.get("fix") is not None
                            ))
                except json.JSONDecodeError:
                    pass
            
            return LintResult(
                tool=LintTool.ESLINT,
                success=result.returncode == 0,
                issues=issues,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
                duration_ms=duration
            )
        except subprocess.TimeoutExpired:
            return LintResult(
                tool=LintTool.ESLINT,
                success=False,
                issues=[LintIssue(LintTool.ESLINT, "", 0, 0, Severity.ERROR, "TIMEOUT", "ESLint timed out")],
                stderr="Timeout",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
        except FileNotFoundError:
            return LintResult(
                tool=LintTool.ESLINT,
                success=False,
                issues=[LintIssue(LintTool.ESLINT, "", 0, 0, Severity.ERROR, "NOT_FOUND", "ESLint not installed")],
                stderr="ESLint not found",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
    
    @classmethod
    def run_prettier(cls, config: LintGateConfig, cwd: str, files: List[str], fix: bool = False) -> LintResult:
        """Run Prettier."""
        import time
        start = time.time()
        
        cmd = ["prettier"]
        
        if config.prettier_config_file:
            cmd.extend(["--config", config.prettier_config_file])
        
        if not fix:
            cmd.append("--check")
        else:
            cmd.append("--write")
        
        cmd.extend(files)
        
        try:
            result = cls.run_command(cmd, cwd)
            duration = (time.time() - start) * 1000
            
            issues = []
            if result.returncode != 0 and result.stdout:
                for line in result.stdout.strip().split("\n"):
                    if line.strip():
                        issues.append(LintIssue(
                            tool=LintTool.PRETTIER,
                            file_path=line.strip(),
                            line=0,
                            column=0,
                            severity=Severity.WARNING,
                            code="FORMAT",
                            message="File needs formatting",
                            fixable=True
                        ))
            
            return LintResult(
                tool=LintTool.PRETTIER,
                success=result.returncode == 0,
                issues=issues,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
                duration_ms=duration
            )
        except subprocess.TimeoutExpired:
            return LintResult(
                tool=LintTool.PRETTIER,
                success=False,
                issues=[LintIssue(LintTool.PRETTIER, "", 0, 0, Severity.ERROR, "TIMEOUT", "Prettier timed out")],
                stderr="Timeout",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )
        except FileNotFoundError:
            return LintResult(
                tool=LintTool.PRETTIER,
                success=False,
                issues=[LintIssue(LintTool.PRETTIER, "", 0, 0, Severity.ERROR, "NOT_FOUND", "Prettier not installed")],
                stderr="Prettier not found",
                exit_code=-1,
                duration_ms=(time.time() - start) * 1000
            )


class LintGate:
    """
    Main lint gate orchestrator.
    Runs multiple lint tools and aggregates results.
    """
    
    def __init__(self, config: Optional[LintGateConfig] = None, project_root: str = "."):
        self.config = config or LintGateConfig()
        self.project_root = Path(project_root).resolve()
        self.results: List[LintResult] = []
    
    def _find_files(self) -> Dict[str, List[str]]:
        """Find files to lint grouped by language."""
        files_by_lang = defaultdict(list)
        
        for pattern in self.config.include_patterns:
            for file_path in self.project_root.rglob(pattern.replace("**/", "")):
                if file_path.is_file() and not self._should_exclude(file_path):
                    rel_path = str(file_path.relative_to(self.project_root))
                    
                    # Determine language
                    ext = file_path.suffix.lower()
                    if ext == ".py":
                        files_by_lang["python"].append(rel_path)
                    elif ext in (".js", ".jsx", ".ts", ".tsx"):
                        files_by_lang["javascript"].append(rel_path)
                    elif ext == ".go":
                        files_by_lang["go"].append(rel_path)
                    elif ext == ".rs":
                        files_by_lang["rust"].append(rel_path)
                    else:
                        files_by_lang["other"].append(rel_path)
        
        return files_by_lang
    
    def _should_exclude(self, path: Path) -> bool:
        """Check if path should be excluded."""
        rel_path = path.relative_to(self.project_root)
        for pattern in self.config.exclude_patterns:
            if rel_path.match(pattern):
                return True
        return False
    
    def run(self, fix: bool = False, tools: Optional[List[LintTool]] = None) -> List[LintResult]:
        """Run all enabled lint tools."""
        self.results = []
        files_by_lang = self._find_files()
        
        # Default to all enabled tools
        if tools is None:
            tools = self.config.get_enabled_tools()
        
        # Python tools
        py_files = files_by_lang.get("python", [])
        if py_files:
            if LintTool.RUFF in tools:
                self.results.append(ToolRunner.run_ruff(self.config, str(self.project_root), py_files, fix))
            if LintTool.RUFF_FORMAT in tools:
                self.results.append(ToolRunner.run_ruff_format(self.config, str(self.project_root), py_files, fix))
            if LintTool.MYPY in tools:
                self.results.append(ToolRunner.run_mypy(self.config, str(self.project_root), py_files))
            if LintTool.PYRIGHT in tools:
                self.results.append(ToolRunner.run_pyright(self.config, str(self.project_root), py_files))
        
        # JavaScript/TypeScript tools
        js_files = files_by_lang.get("javascript", [])
        if js_files:
            if LintTool.ESLINT in tools:
                self.results.append(ToolRunner.run_eslint(self.config, str(self.project_root), js_files, fix))
            if LintTool.PRETTIER in tools:
                self.results.append(ToolRunner.run_prettier(self.config, str(self.project_root), js_files, fix))
        
        # TODO: Add Go, Rust tools
        
        return self.results
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all lint results."""
        total_errors = sum(r.error_count for r in self.results)
        total_warnings = sum(r.warning_count for r in self.results)
        all_success = all(r.success for r in self.results)
        
        return {
            "success": all_success,
            "total_errors": total_errors,
            "total_warnings": total_warnings,
            "tools_run": [r.tool.value for r in self.results],
            "tool_results": [r.to_dict() for r in self.results],
            "thresholds_exceeded": {
                "max_errors": total_errors > self.config.max_errors,
                "max_warnings": total_warnings > self.config.max_warnings
            }
        }
    
    def get_exit_code(self) -> int:
        """Get exit code for CI integration."""
        summary = self.get_summary()
        if not summary["success"]:
            return 1
        if summary["thresholds_exceeded"]["max_errors"]:
            return 2
        if summary["thresholds_exceeded"]["max_warnings"]:
            return 3
        return 0
    
    def print_report(self, verbose: bool = False):
        """Print human-readable report."""
        summary = self.get_summary()
        
        print(f"\n{'='*60}")
        print(f"Lint Gate Report")
        print(f"{'='*60}")
        print(f"Overall: {'PASS' if summary['success'] else 'FAIL'}")
        print(f"Errors: {summary['total_errors']} | Warnings: {summary['total_warnings']}")
        print(f"Tools: {', '.join(summary['tools_run'])}")
        print(f"{'='*60}\n")
        
        for result in self.results:
            status = "✓" if result.success else "✗"
            print(f"{status} {result.tool.value} ({result.duration_ms:.0f}ms) - "
                  f"Errors: {result.error_count}, Warnings: {result.warning_count}")
            
            if verbose or not result.success:
                for issue in result.issues:
                    sev_icon = "🔴" if issue.severity == Severity.ERROR else "🟡"
                    fix_icon = " 🔧" if issue.fixable else ""
                    print(f"  {sev_icon} {issue.file_path}:{issue.line}:{issue.column} "
                          f"[{issue.code}] {issue.message}{fix_icon}")
        
        print(f"\n{'='*60}")
        if summary["thresholds_exceeded"]["max_errors"]:
            print(f"⚠️  Error threshold exceeded (max: {self.config.max_errors})")
        if summary["thresholds_exceeded"]["max_warnings"]:
            print(f"⚠️  Warning threshold exceeded (max: {self.config.max_warnings})")
        print(f"{'='*60}\n")


class PreCommitHookGenerator:
    """Generates pre-commit hook configuration."""
    
    HOOK_TEMPLATE = """# Auto-generated by lint-gate
# DO NOT EDIT MANUALLY - run 'lint-gate generate-hook' to update

repos:
  - repo: local
    hooks:
{hooks}
"""
    
    HOOK_ENTRY = """      - id: {id}
        name: {name}
        entry: {entry}
        language: system
        types: [{file_types}]
        args: {args}
        pass_filenames: true
"""
    
    @classmethod
    def generate(cls, config: LintGateConfig, output_path: str = ".pre-commit-config.yaml"):
        """Generate pre-commit config."""
        hooks = []
        
        if config.enable_ruff:
            hooks.append(cls.HOOK_ENTRY.format(
                id="ruff-check",
                name="Ruff Check",
                entry="ruff check --fix",
                file_types="python",
                args='["--fix"]'
            ))
        
        if config.enable_ruff_format:
            hooks.append(cls.HOOK_ENTRY.format(
                id="ruff-format",
                name="Ruff Format",
                entry="ruff format",
                file_types="python",
                args='[]'
            ))
        
        if config.enable_mypy:
            hooks.append(cls.HOOK_ENTRY.format(
                id="mypy",
                name="Mypy Type Check",
                entry="mypy",
                file_types="python",
                args='["--strict", "--ignore-missing-imports"]'
            ))
        
        if config.enable_eslint:
            hooks.append(cls.HOOK_ENTRY.format(
                id="eslint",
                name="ESLint",
                entry="eslint --fix",
                file_types="javascript",
                args='["--fix"]'
            ))
        
        if config.enable_prettier:
            hooks.append(cls.HOOK_ENTRY.format(
                id="prettier",
                name="Prettier",
                entry="prettier --write",
                file_types="javascript",
                args='["--write"]'
            ))
        
        content = cls.HOOK_TEMPLATE.format(hooks="".join(hooks))
        
        with open(output_path, "w") as f:
            f.write(content)
        
        print(f"Generated pre-commit config at {output_path}")


def load_config(config_path: Optional[str] = None) -> LintGateConfig:
    """Load lint gate config from file or create default."""
    if config_path and Path(config_path).exists():
        return LintGateConfig.from_file(config_path)
    
    # Look for default config files
    for default_path in [".lint-gate.yaml", ".lint-gate.yml", "lint-gate.yaml", "lint-gate.yml"]:
        if Path(default_path).exists():
            return LintGateConfig.from_file(default_path)
    
    return LintGateConfig()


def run_lint_gate(project_root: str = ".", 
                  config_path: Optional[str] = None,
                  fix: bool = False,
                  verbose: bool = False) -> int:
    """Main entry point for lint gate."""
    config = load_config(config_path)
    gate = LintGate(config, project_root)
    
    print("Running lint gate...")
    gate.run(fix=fix)
    gate.print_report(verbose=verbose)
    
    return gate.get_exit_code()


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Lint Gate - Auto-linting and type checking")
    parser.add_argument("path", nargs="?", default=".", help="Project root path")
    parser.add_argument("--config", "-c", help="Config file path")
    parser.add_argument("--fix", "-f", action="store_true", help="Auto-fix issues")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--generate-hook", action="store_true", help="Generate pre-commit hook")
    parser.add_argument("--generate-config", action="store_true", help="Generate default config")
    
    args = parser.parse_args()
    
    if args.generate_config:
        config = LintGateConfig()
        config.to_file(".lint-gate.yaml")
        print("Generated .lint-gate.yaml")
        sys.exit(0)
    
    if args.generate_hook:
        config = load_config(args.config)
        PreCommitHookGenerator.generate(config)
        sys.exit(0)
    
    exit_code = run_lint_gate(args.path, args.config, args.fix, args.verbose)
    sys.exit(exit_code)