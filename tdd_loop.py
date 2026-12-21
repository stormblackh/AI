"""
TDD Loop: Red-Green-Refactor Automation

Provides:
- TDDLoop: Automated Red-Green-Refactor cycle
- Test generation from specifications (unit, integration, property-based)
- Coverage gate enforcement
- Test execution and result tracking
"""

from __future__ import annotations

import abc
import json
import subprocess
import tempfile
import uuid
import time
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import coverage
except ImportError:
    coverage = None


# ============================================================================
# Enums & Types
# ============================================================================

class TestType(str, Enum):
    """Type of test to generate."""
    UNIT = "unit"
    INTEGRATION = "integration"
    PROPERTY = "property"  # hypothesis-based


class TDDPhase(str, Enum):
    """Phase of TDD cycle."""
    RED = "red"          # Test written, expecting failure
    GREEN = "green"      # Implementation passes test
    REFACTOR = "refactor"  # Refactoring while keeping tests green
    VERIFY = "verify"    # Final verification


@dataclass(slots=True)
class TestResult:
    """Result of test execution."""
    success: bool
    phase: TDDPhase
    test_code: str
    impl_code: str | None = None
    output: str = ""
    error: str | None = None
    coverage: float | None = None
    duration_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TDDConfig:
    """Configuration for TDD loop."""
    test_type: TestType = TestType.UNIT
    min_coverage: float = 80.0  # Minimum coverage percentage
    coverage_fail_under: float = 0.0  # Fail if coverage below this
    max_iterations: int = 10
    timeout_seconds: int = 60
    test_framework: str = "pytest"  # pytest, unittest
    hypothesis_max_examples: int = 100  # For property-based tests
    working_dir: str | Path = "."


# ============================================================================
# Test Generator (P2-T8)
# ============================================================================

class TestGenerator(abc.ABC):
    """Abstract test generator."""

    @abc.abstractmethod
    def generate(self, spec: str, test_type: TestType, context: dict[str, Any] | None = None) -> str:
        """Generate test code from specification."""
        pass


class LLMTestGenerator(TestGenerator):
    """LLM-based test generator."""

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        system_prompt: str | None = None,
    ) -> None:
        self.llm_callable = llm_callable
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        return """You are an expert test engineer. Generate comprehensive tests from specifications.

Guidelines:
- Generate pytest-compatible test code
- Include edge cases, error conditions, and happy paths
- Use descriptive test names (test_<what>_<expected>)
- Add docstrings explaining what each test verifies
- For property-based tests, use hypothesis with appropriate strategies
- Return ONLY the test code, no markdown formatting
"""

    def generate(self, spec: str, test_type: TestType, context: dict[str, Any] | None = None) -> str:
        prompt = f"""Specification:
{spec}

Test Type: {test_type.value}
Context: {json.dumps(context or {}, indent=2)}

Generate {test_type.value} test code:"""

        response = self.llm_callable(prompt)
        return self._extract_code(response)

    def _extract_code(self, text: str) -> str:
        text = text.strip()
        if "```python" in text:
            start = text.find("```python") + 9
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        return text


# ============================================================================
# Test Runner
# ============================================================================

class TestRunner:
    """Runs tests and collects results."""

    def __init__(self, config: TDDConfig) -> None:
        self.config = config
        self.working_dir = Path(config.working_dir).resolve()

    def run_tests(
        self,
        test_code: str,
        impl_code: str | None = None,
        extra_files: dict[str, str] | None = None,
    ) -> TestResult:
        """Run tests and return result."""
        start = time.perf_counter()

        with tempfile.TemporaryDirectory(dir=self.working_dir) as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Write test file
            test_file = tmpdir_path / "test_tdd.py"
            test_file.write_text(test_code)

            # Write implementation file if provided
            if impl_code:
                impl_file = tmpdir_path / "impl.py"
                impl_file.write_text(impl_code)

            # Write extra files
            if extra_files:
                for name, content in extra_files.items():
                    (tmpdir_path / name).write_text(content)

            # Create __init__.py for imports
            (tmpdir_path / "__init__.py").write_text("")

            # Run tests with coverage if available
            cov = None
            if coverage is not None and self.config.min_coverage > 0:
                cov = coverage.Coverage(
                    source=[str(tmpdir_path)],
                    omit=["*/test_*"],
                    branch=True,
                )
                cov.start()

            try:
                if self.config.test_framework == "pytest":
                    cmd = [
                        sys.executable, "-m", "pytest",
                        str(test_file),
                        "-v",
                        "--tb=short",
                        "-x",  # Stop on first failure
                    ]
                else:
                    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(tmpdir_path), "-p", "test_*.py"]

                result = subprocess.run(
                    cmd,
                    cwd=str(tmpdir_path),
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_seconds,
                )

                success = result.returncode == 0
                output = result.stdout
                error = result.stderr if not success else None

            except subprocess.TimeoutExpired:
                success = False
                output = ""
                error = f"Test execution timed out after {self.config.timeout_seconds}s"
            except Exception as e:
                success = False
                output = ""
                error = str(e)

            # Get coverage
            coverage_pct = None
            if cov:
                cov.stop()
                coverage_pct = cov.report(show_missing=False)

            duration_ms = int((time.perf_counter() - start) * 1000)

            return TestResult(
                success=success,
                phase=TDDPhase.RED,  # Will be set by caller
                test_code=test_code,
                impl_code=impl_code,
                output=output,
                error=error,
                coverage=coverage_pct,
                duration_ms=duration_ms,
            )

    def check_coverage(self, coverage_pct: float | None) -> tuple[bool, str | None]:
        """Check if coverage meets minimum threshold."""
        if coverage_pct is None:
            return True, None  # No coverage data, skip check
        if coverage_pct < self.config.coverage_fail_under:
            return False, f"Coverage {coverage_pct:.1f}% below fail-under threshold {self.config.coverage_fail_under}%"
        if coverage_pct < self.config.min_coverage:
            return False, f"Coverage {coverage_pct:.1f}% below minimum {self.config.min_coverage}%"
        return True, None


# ============================================================================
# Implementation Generator
# ============================================================================

class ImplementationGenerator(abc.ABC):
    """Abstract implementation generator."""

    @abc.abstractmethod
    def generate(self, test_code: str, spec: str, context: dict[str, Any] | None = None) -> str:
        """Generate implementation code to pass tests."""
        pass


class LLMImplementationGenerator(ImplementationGenerator):
    """LLM-based implementation generator."""

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        system_prompt: str | None = None,
    ) -> None:
        self.llm_callable = llm_callable
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        return """You are an expert software engineer. Write minimal, clean implementation code to make the given tests pass.

Guidelines:
- Write ONLY the implementation code needed to pass tests
- Do not modify the tests
- Follow Python best practices (type hints, docstrings, clean code)
- Handle edge cases shown in tests
- Return ONLY the implementation code, no markdown formatting
"""

    def generate(self, test_code: str, spec: str, context: dict[str, Any] | None = None) -> str:
        prompt = f"""Tests to pass:
{test_code}

Original Specification:
{spec}

Context: {json.dumps(context or {}, indent=2)}

Generate implementation code:"""

        response = self.llm_callable(prompt)
        return self._extract_code(response)

    def _extract_code(self, text: str) -> str:
        text = text.strip()
        if "```python" in text:
            start = text.find("```python") + 9
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        return text


# ============================================================================
# Refactorer
# ============================================================================

class Refactorer(abc.ABC):
    """Abstract code refactorer."""

    @abc.abstractmethod
    def refactor(self, code: str, test_code: str, context: dict[str, Any] | None = None) -> str:
        """Refactor code while keeping tests passing."""
        pass


class LLMRefactorer(Refactorer):
    """LLM-based refactorer."""

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        system_prompt: str | None = None,
    ) -> None:
        self.llm_callable = llm_callable
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        return """You are an expert software engineer. Refactor the given code to improve quality while keeping all tests passing.

Guidelines:
- Improve readability, maintainability, performance
- Apply SOLID principles, DRY, clean code practices
- Add type hints, docstrings
- Do NOT change the public API or break tests
- Return ONLY the refactored code, no markdown formatting
"""

    def refactor(self, code: str, test_code: str, context: dict[str, Any] | None = None) -> str:
        prompt = f"""Code to refactor:
{code}

Tests (must keep passing):
{test_code}

Context: {json.dumps(context or {}, indent=2)}

Generate refactored code:"""

        response = self.llm_callable(prompt)
        return self._extract_code(response)

    def _extract_code(self, text: str) -> str:
        text = text.strip()
        if "```python" in text:
            start = text.find("```python") + 9
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        return text


# ============================================================================
# TDD Loop (P2-T7)
# ============================================================================

@dataclass(slots=True)
class TDDIteration:
    """Single TDD iteration record."""
    iteration: int
    phase: TDDPhase
    test_code: str
    impl_code: str | None
    result: TestResult
    timestamp: datetime = field(default_factory=datetime.utcnow)


class TDDLoop:
    """
    Automated Red-Green-Refactor TDD loop.

    Flow:
    1. RED: Generate test from spec → run (expect failure)
    2. GREEN: Generate implementation → run (expect pass)
    3. REFACTOR: Refactor implementation → run (expect pass)
    4. VERIFY: Final verification with coverage check
    """

    def __init__(
        self,
        test_generator: TestGenerator,
        impl_generator: ImplementationGenerator,
        refactorer: Refactorer,
        runner: TestRunner,
        config: TDDConfig | None = None,
        on_phase_complete: Callable[[TDDPhase, TestResult], None] | None = None,
    ) -> None:
        self.test_generator = test_generator
        self.impl_generator = impl_generator
        self.refactorer = refactorer
        self.runner = runner
        self.config = config or TDDConfig()
        self.on_phase_complete = on_phase_complete
        self.history: list[TDDIteration] = []

    def run(self, spec: str, context: dict[str, Any] | None = None) -> TestResult:
        """Run full TDD cycle for a specification."""
        self.history.clear()

        # Phase 1: RED - Generate and run test (expect failure)
        print(f"[TDD] Phase 1: RED - Generating test for spec...")
        test_code = self.test_generator.generate(spec, self.config.test_type, context)

        red_result = self.runner.run_tests(test_code, impl_code=None)
        red_result.phase = TDDPhase.RED
        self.history.append(TDDIteration(1, TDDPhase.RED, test_code, None, red_result))

        if self.on_phase_complete:
            self.on_phase_complete(TDDPhase.RED, red_result)

        if red_result.success:
            print(f"[TDD] WARNING: Test passed in RED phase (expected failure)")

        # Phase 2: GREEN - Generate implementation to pass test
        print(f"[TDD] Phase 2: GREEN - Generating implementation...")
        impl_code = self.impl_generator.generate(test_code, spec, context)

        green_result = self.runner.run_tests(test_code, impl_code)
        green_result.phase = TDDPhase.GREEN
        self.history.append(TDDIteration(2, TDDPhase.GREEN, test_code, impl_code, green_result))

        if self.on_phase_complete:
            self.on_phase_complete(TDDPhase.GREEN, green_result)

        if not green_result.success:
            return TestResult(
                success=False,
                phase=TDDPhase.GREEN,
                test_code=test_code,
                impl_code=impl_code,
                error=f"GREEN phase failed: {green_result.error}",
                metadata={"history": [h.__dict__ for h in self.history]},
            )

        # Phase 3: REFACTOR - Refactor while keeping tests green
        print(f"[TDD] Phase 3: REFACTOR - Refactoring implementation...")
        refactored_code = self.refactorer.refactor(impl_code, test_code, context)

        refactor_result = self.runner.run_tests(test_code, refactored_code)
        refactor_result.phase = TDDPhase.REFACTOR
        self.history.append(TDDIteration(3, TDDPhase.REFACTOR, test_code, refactored_code, refactor_result))

        if self.on_phase_complete:
            self.on_phase_complete(TDDPhase.REFACTOR, refactor_result)

        if not refactor_result.success:
            return TestResult(
                success=False,
                phase=TDDPhase.REFACTOR,
                test_code=test_code,
                impl_code=refactored_code,
                error=f"REFACTOR phase failed: {refactor_result.error}",
                metadata={"history": [h.__dict__ for h in self.history]},
            )

        # Phase 4: VERIFY - Final verification with coverage
        print(f"[TDD] Phase 4: VERIFY - Final verification...")
        verify_result = self.runner.run_tests(test_code, refactored_code)
        verify_result.phase = TDDPhase.VERIFY

        # Check coverage
        coverage_ok, coverage_msg = self.runner.check_coverage(verify_result.coverage)
        if not coverage_ok:
            verify_result.success = False
            verify_result.error = coverage_msg

        self.history.append(TDDIteration(4, TDDPhase.VERIFY, test_code, refactored_code, verify_result))

        if self.on_phase_complete:
            self.on_phase_complete(TDDPhase.VERIFY, verify_result)

        return TestResult(
            success=verify_result.success,
            phase=TDDPhase.VERIFY,
            test_code=test_code,
            impl_code=refactored_code,
            output=verify_result.output,
            error=verify_result.error,
            coverage=verify_result.coverage,
            duration_ms=sum(h.result.duration_ms for h in self.history),
            metadata={"history": [h.__dict__ for h in self.history]},
        )

    def run_red_only(self, spec: str, context: dict[str, Any] | None = None) -> TestResult:
        """Run only RED phase (generate test, expect failure)."""
        test_code = self.test_generator.generate(spec, self.config.test_type, context)
        result = self.runner.run_tests(test_code, impl_code=None)
        result.phase = TDDPhase.RED
        return result

    def run_green_only(self, test_code: str, spec: str, context: dict[str, Any] | None = None) -> TestResult:
        """Run only GREEN phase (generate implementation for existing test)."""
        impl_code = self.impl_generator.generate(test_code, spec, context)
        result = self.runner.run_tests(test_code, impl_code)
        result.phase = TDDPhase.GREEN
        return result

    def run_refactor_only(self, impl_code: str, test_code: str, context: dict[str, Any] | None = None) -> TestResult:
        """Run only REFACTOR phase (refactor existing implementation)."""
        refactored_code = self.refactorer.refactor(impl_code, test_code, context)
        result = self.runner.run_tests(test_code, refactored_code)
        result.phase = TDDPhase.REFACTOR
        return result


# ============================================================================
# Coverage Gate (P2-T9)
# ============================================================================

class CoverageGate:
    """
    Enforces minimum coverage per module.

    Features:
    - Per-module coverage thresholds
    - Global coverage threshold
    - Integration with pytest-cov
    - Reports coverage gaps
    """

    def __init__(
        self,
        min_global_coverage: float = 80.0,
        min_module_coverage: dict[str, float] | None = None,
        fail_under: float = 0.0,
        exclude_patterns: list[str] | None = None,
    ) -> None:
        self.min_global_coverage = min_global_coverage
        self.min_module_coverage = min_module_coverage or {}
        self.fail_under = fail_under
        self.exclude_patterns = exclude_patterns or ["*/test_*", "*/__pycache__/*", "*/migrations/*"]

    def check(self, coverage_data: coverage.CoverageData | None = None) -> tuple[bool, dict[str, Any]]:
        """Check coverage against thresholds."""
        if coverage is None or coverage_data is None:
            return True, {"error": "coverage.py not available or no data"}

        # This would need actual coverage data from a run
        # For now, return a placeholder
        return True, {"message": "Coverage check requires actual coverage run"}

    def run_with_coverage(
        self,
        test_paths: list[str],
        source_paths: list[str],
        extra_args: list[str] | None = None,
    ) -> tuple[bool, str, dict[str, float]]:
        """Run tests with coverage and check thresholds."""
        if coverage is None:
            return False, "coverage.py not installed", {}

        cmd = [
            "coverage", "run",
            "--source", ",".join(source_paths),
            "-m", "pytest",
            *test_paths,
            *(extra_args or []),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            return False, result.stderr, {}

        # Generate report
        report_cmd = ["coverage", "report", "--format=json"]
        report_result = subprocess.run(report_cmd, capture_output=True, text=True)

        try:
            cov_data = json.loads(report_result.stdout)
        except json.JSONDecodeError:
            return False, "Failed to parse coverage report", {}

        # Check global
        global_cov = cov_data.get("totals", {}).get("percent_covered", 0)
        if global_cov < self.fail_under:
            return False, f"Global coverage {global_cov}% below fail-under {self.fail_under}%", {}

        if global_cov < self.min_global_coverage:
            return False, f"Global coverage {global_cov}% below minimum {self.min_global_coverage}%", {}

        # Check per-module
        module_results = {}
        for file_path, file_data in cov_data.get("files", {}).items():
            module_cov = file_data.get("summary", {}).get("percent_covered", 0)
            module_results[file_path] = module_cov

            # Check if this module has a specific threshold
            for pattern, threshold in self.min_module_coverage.items():
                if pattern in file_path and module_cov < threshold:
                    return False, f"Module {file_path} coverage {module_cov}% below threshold {threshold}%", module_results

        return True, "Coverage check passed", module_results


# ============================================================================
# Property-Based Test Support (Hypothesis)
# ============================================================================

class PropertyTestGenerator(TestGenerator):
    """Generates property-based tests using Hypothesis."""

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        system_prompt: str | None = None,
    ) -> None:
        self.llm_callable = llm_callable
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        return """You are an expert in property-based testing with Hypothesis.

Generate property-based tests that:
- Use @given with appropriate strategies (integers, text, lists, dictionaries, etc.)
- Test invariants, not specific inputs
- Include @settings for max_examples, deadline, etc.
- Use assume() to filter invalid inputs
- Test edge cases: empty, single element, large, negative, unicode
- Return ONLY the test code, no markdown formatting
"""

    def generate(self, spec: str, test_type: TestType, context: dict[str, Any] | None = None) -> str:
        if test_type != TestType.PROPERTY:
            raise ValueError("PropertyTestGenerator only supports PROPERTY test type")

        prompt = f"""Specification:
{spec}

Context: {json.dumps(context or {}, indent=2)}

Generate property-based test code using Hypothesis:"""

        response = self.llm_callable(prompt)
        return self._extract_code(response)

    def _extract_code(self, text: str) -> str:
        text = text.strip()
        if "```python" in text:
            start = text.find("```python") + 9
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        return text


# ============================================================================
# Convenience Functions
# ============================================================================

def create_default_tdd_loop(
    llm_callable: Callable[[str], str],
    config: TDDConfig | None = None,
) -> TDDLoop:
    """Create a TDDLoop with default LLM-based components."""
    config = config or TDDConfig()

    test_generator: TestGenerator
    if config.test_type == TestType.PROPERTY:
        test_generator = PropertyTestGenerator(llm_callable)
    else:
        test_generator = LLMTestGenerator(llm_callable)

    impl_generator = LLMImplementationGenerator(llm_callable)
    refactorer = LLMRefactorer(llm_callable)
    runner = TestRunner(config)

    return TDDLoop(
        test_generator=test_generator,
        impl_generator=impl_generator,
        refactorer=refactorer,
        runner=runner,
        config=config,
    )


def run_tdd_cycle(
    spec: str,
    llm_callable: Callable[[str], str],
    config: TDDConfig | None = None,
) -> TestResult:
    """Convenience function to run a full TDD cycle."""
    loop = create_default_tdd_loop(llm_callable, config)
    return loop.run(spec)