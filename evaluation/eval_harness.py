"""
P8-T9: Unified Evaluation Harness

Provides unified test runner integrating:
- Auto evaluation (golden datasets)
- Guardrails validation
- Hallucination checking
- Semantic caching
- Telemetry
- A/B testing

Features:
- Suite discovery and parallel execution
- HTML/JSON reports
- CI/CD integration with exit codes
- Threshold-based pass/fail
- Artifact collection
"""

import asyncio
import json
import logging
import os
import signal
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor

# Import evaluation components
from .auto_evals import AutoEvaluator, TestCase, TestSuite, EvaluationReport, ComparisonStrategy
from .guardrails import GuardrailsEngine, GuardrailViolation
from .hallucination_check import HallucinationChecker, GroundednessMetrics
from .semantic_cache import SemanticCache, CacheConfig, CacheBackend
from .telemetry import Telemetry, TelemetryConfig, ExporterType
from .ab_testing import ExperimentManager, ExperimentConfig, Experiment

logger = logging.getLogger(__name__)


class HarnessStatus(Enum):
    """Harness execution status."""
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class HarnessConfig:
    """Configuration for evaluation harness."""
    # Test discovery
    test_dirs: List[str] = field(default_factory=lambda: ["tests", "evals"])
    test_pattern: str = "test_*.json"
    
    # Execution
    parallel: bool = True
    max_workers: int = 4
    timeout_per_test: float = 60.0
    timeout_per_suite: float = 300.0
    
    # Thresholds
    min_pass_rate: float = 0.95
    max_latency_ms: float = 5000.0
    max_cost_usd: float = 10.0
    min_groundedness: float = 0.7
    max_hallucination_rate: float = 0.1
    
    # Guardrails
    enable_guardrails: bool = True
    guardrails_config: Optional[Dict] = None
    fail_on_guardrail_violation: bool = True
    guardrail_severity_threshold: str = "HIGH"  # LOW, MEDIUM, HIGH, CRITICAL
    
    # Hallucination check
    enable_hallucination_check: bool = True
    hallucination_threshold: float = 0.7
    
    # Semantic cache
    enable_cache: bool = True
    cache_config: Optional[CacheConfig] = None
    
    # Telemetry
    enable_telemetry: bool = True
    telemetry_config: Optional[TelemetryConfig] = None
    
    # A/B Testing
    enable_ab_testing: bool = False
    ab_test_config: Optional[ExperimentConfig] = None
    
    # Reporting
    output_dir: str = "./eval_results"
    report_formats: List[str] = field(default_factory=lambda: ["html", "json"])
    collect_artifacts: bool = True
    
    # CI/CD
    exit_on_failure: bool = True
    junit_output: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_dirs": self.test_dirs,
            "test_pattern": self.test_pattern,
            "parallel": self.parallel,
            "max_workers": self.max_workers,
            "timeout_per_test": self.timeout_per_test,
            "timeout_per_suite": self.timeout_per_suite,
            "min_pass_rate": self.min_pass_rate,
            "max_latency_ms": self.max_latency_ms,
            "max_cost_usd": self.max_cost_usd,
            "min_groundedness": self.min_groundedness,
            "max_hallucination_rate": self.max_hallucination_rate,
            "enable_guardrails": self.enable_guardrails,
            "fail_on_guardrail_violation": self.fail_on_guardrail_violation,
            "guardrail_severity_threshold": self.guardrail_severity_threshold,
            "enable_hallucination_check": self.enable_hallucination_check,
            "hallucination_threshold": self.hallucination_threshold,
            "enable_cache": self.enable_cache,
            "enable_telemetry": self.enable_telemetry,
            "enable_ab_testing": self.enable_ab_testing,
            "output_dir": self.output_dir,
            "report_formats": self.report_formats,
            "collect_artifacts": self.collect_artifacts,
            "exit_on_failure": self.exit_on_failure,
            "junit_output": self.junit_output,
        }


@dataclass
class HarnessResult:
    """Result of harness execution."""
    run_id: str
    status: HarnessStatus
    start_time: float
    end_time: Optional[float] = None
    total_duration: float = 0.0
    
    # Suite results
    suite_reports: List[EvaluationReport] = field(default_factory=list)
    
    # Aggregated metrics
    total_tests: int = 0
    total_passed: int = 0
    total_failed: int = 0
    total_errors: int = 0
    total_skipped: int = 0
    overall_pass_rate: float = 0.0
    
    # Guardrails
    guardrail_violations: List[GuardrailViolation] = field(default_factory=list)
    guardrails_passed: bool = True
    
    # Hallucination
    hallucination_metrics: List[GroundednessMetrics] = field(default_factory=list)
    hallucination_passed: bool = True
    
    # Cache
    cache_stats: Dict[str, Any] = field(default_factory=dict)
    
    # Telemetry
    telemetry_metrics: Dict[str, Any] = field(default_factory=dict)
    
    # A/B Testing
    ab_test_results: Dict[str, Any] = field(default_factory=dict)
    
    # Artifacts
    artifacts: List[str] = field(default_factory=list)
    
    # Output paths
    report_paths: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration": self.total_duration,
            "total_tests": self.total_tests,
            "total_passed": self.total_passed,
            "total_failed": self.total_failed,
            "total_errors": self.total_errors,
            "total_skipped": self.total_skipped,
            "overall_pass_rate": self.overall_pass_rate,
            "guardrails_passed": self.guardrails_passed,
            "guardrail_violations_count": len(self.guardrail_violations),
            "hallucination_passed": self.hallucination_passed,
            "cache_stats": self.cache_stats,
            "telemetry_metrics": self.telemetry_metrics,
            "ab_test_results": self.ab_test_results,
            "artifacts": self.artifacts,
            "report_paths": self.report_paths,
            "suite_summaries": [
                {
                    "suite_name": r.suite_name,
                    "total_tests": r.total_tests,
                    "passed": r.passed,
                    "failed": r.failed,
                    "errors": r.errors,
                    "pass_rate": r.pass_rate,
                    "duration": r.total_time,
                }
                for r in self.suite_reports
            ],
        }
    
    @property
    def passed(self) -> bool:
        return self.status == HarnessStatus.PASSED
    
    @property
    def exit_code(self) -> int:
        """Exit code for CI/CD."""
        if self.status == HarnessStatus.PASSED:
            return 0
        elif self.status == HarnessStatus.FAILED:
            return 1
        elif self.status == HarnessStatus.ERROR:
            return 2
        elif self.status == HarnessStatus.CANCELLED:
            return 130
        return 3


class EvalHarness:
    """
    Unified evaluation harness.
    
    Orchestrates all evaluation components:
    - Auto evaluation with golden datasets
    - Guardrails validation
    - Hallucination/groundedness checking
    - Semantic caching
    - Telemetry collection
    - A/B testing integration
    """
    
    def __init__(self, config: Optional[HarnessConfig] = None):
        self.config = config or HarnessConfig()
        self.run_id = str(uuid.uuid4())[:8]
        self.status = HarnessStatus.PENDING
        self.start_time = 0.0
        self.end_time = 0.0
        
        # Components
        self.evaluator: Optional[AutoEvaluator] = None
        self.guardrails: Optional[GuardrailsEngine] = None
        self.hallucination_checker: Optional[HallucinationChecker] = None
        self.cache: Optional[SemanticCache] = None
        self.telemetry: Optional[Telemetry] = None
        self.ab_test_manager: Optional[ExperimentManager] = None
        
        # Results
        self.suite_reports: List[EvaluationReport] = []
        self.guardrail_violations: List[GuardrailViolation] = []
        self.hallucination_metrics: List[GroundednessMetrics] = []
        self.artifacts: List[str] = []
        self.report_paths: Dict[str, str] = {}
        
        # Signal handling
        self._cancelled = False
        self._setup_signals()
    
    def _setup_signals(self):
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, cancelling...")
            self._cancelled = True
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    async def initialize(self):
        """Initialize all components."""
        logger.info(f"Initializing EvalHarness (run_id: {self.run_id})")
        
        # Create output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize evaluator
        self.evaluator = AutoEvaluator(max_workers=self.config.max_workers)
        
        # Initialize guardrails
        if self.config.enable_guardrails:
            self.guardrails = GuardrailsEngine()
            if self.config.guardrails_config:
                # Load custom policies if provided
                pass
        
        # Initialize hallucination checker
        if self.config.enable_hallucination_check:
            self.hallucination_checker = HallucinationChecker()
        
        # Initialize cache
        if self.config.enable_cache:
            cache_config = self.config.cache_config or CacheConfig()
            self.cache = SemanticCache(cache_config)
            await self.cache.start()
        
        # Initialize telemetry
        if self.config.enable_telemetry:
            telemetry_config = self.config.telemetry_config or TelemetryConfig()
            self.telemetry = Telemetry(telemetry_config)
        
        # Initialize A/B testing
        if self.config.enable_ab_testing and self.config.ab_test_config:
            self.ab_test_manager = ExperimentManager()
            self.ab_test_manager.create_experiment(self.config.ab_test_config)
            self.ab_test_manager.start_experiment(self.config.ab_test_config.name)
        
        logger.info("EvalHarness initialized")
    
    async def shutdown(self):
        """Shutdown all components."""
        logger.info("Shutting down EvalHarness")
        
        if self.cache:
            await self.cache.stop()
        
        if self.telemetry:
            self.telemetry.shutdown()
        
        if self.ab_test_manager:
            for exp_name in self.ab_test_manager.experiments:
                self.ab_test_manager.stop_experiment(exp_name)
    
    def discover_suites(self) -> List[TestSuite]:
        """Discover test suites from configured directories."""
        suites = []
        
        for test_dir in self.config.test_dirs:
            path = Path(test_dir)
            if not path.exists():
                logger.warning(f"Test directory not found: {test_dir}")
                continue
            
            for file_path in path.rglob(self.config.test_pattern):
                try:
                    suite = self.evaluator.load_suite_from_file(file_path)
                    suites.append(suite)
                    logger.info(f"Discovered suite: {suite.name} ({len(suite.test_cases)} tests)")
                except Exception as e:
                    logger.error(f"Failed to load suite from {file_path}: {e}")
        
        return suites
    
    async def run_suite(
        self,
        suite: TestSuite,
        target_fn: Callable,
        context: Optional[Dict] = None,
    ) -> EvaluationReport:
        """Run a single test suite with all validations."""
        logger.info(f"Running suite: {suite.name}")
        
        # Wrap target function with validations
        async def validated_target(input_data: Any) -> Any:
            # Check cache first
            if self.cache and isinstance(input_data, dict):
                prompt = input_data.get("prompt", str(input_data))
                cached = await self.cache.get(prompt)
                if cached is not None:
                    logger.debug(f"Cache hit for: {prompt[:50]}...")
                    return cached
            
            # Run actual target
            if asyncio.iscoroutinefunction(target_fn):
                result = await target_fn(input_data)
            else:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(target_fn, input_data)
                    result = await asyncio.wrap_future(future)
            
            # Guardrails validation on output
            if self.guardrails and isinstance(result, str):
                violations = await self.guardrails.validate(
                    result,
                    check_llama_guard=True,
                    check_pii=True,
                    check_toxicity=True,
                    check_jailbreak=True,
                )
                
                self.guardrail_violations.extend(violations)
                
                # Check severity threshold
                severity_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
                threshold = severity_order.get(self.config.guardrail_severity_threshold, 2)
                
                for v in violations:
                    if severity_order.get(v.severity.value.upper(), 0) >= threshold:
                        if self.config.fail_on_guardrail_violation:
                            raise ValueError(f"Guardrail violation: {v.message}")
            
            # Hallucination check
            if self.hallucination_checker and isinstance(result, str) and isinstance(input_data, dict):
                contexts = input_data.get("contexts", [])
                if contexts:
                    metrics = await self.hallucination_checker.evaluate(
                        question=input_data.get("question", ""),
                        answer=result,
                        contexts=contexts,
                    )
                    self.hallucination_metrics.append(metrics)
                    
                    if metrics.hallucination_rate > self.config.max_hallucination_rate:
                        logger.warning(f"High hallucination rate: {metrics.hallucination_rate:.2f}")
            
            # Cache result
            if self.cache and isinstance(input_data, dict):
                prompt = input_data.get("prompt", str(input_data))
                await self.cache.set(prompt, result)
            
            # Record telemetry
            if self.telemetry:
                self.telemetry.increment_counter("eval.requests.total")
            
            return result
        
        # Run suite
        report = await self.evaluator.run_suite(
            suite,
            validated_target,
            context=context,
            parallel=self.config.parallel,
        )
        
        return report
    
    async def run_all(
        self,
        target_fn: Callable,
        context: Optional[Dict] = None,
        suites: Optional[List[TestSuite]] = None,
    ) -> HarnessResult:
        """Run all discovered or provided suites."""
        self.status = HarnessStatus.RUNNING
        self.start_time = time.time()
        
        # Discover suites if not provided
        if suites is None:
            suites = self.discover_suites()
        
        if not suites:
            logger.warning("No test suites found")
            self.status = HarnessStatus.PASSED
            return self._finalize_result()
        
        logger.info(f"Running {len(suites)} test suites")
        
        # Run suites
        if self.config.parallel and len(suites) > 1:
            # Parallel suite execution
            tasks = [
                self.run_suite(suite, target_fn, context)
                for suite in suites
            ]
            self.suite_reports = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle exceptions
            final_reports = []
            for i, report in enumerate(self.suite_reports):
                if isinstance(report, Exception):
                    logger.error(f"Suite {suites[i].name} failed: {report}")
                    # Create error report
                    error_report = EvaluationReport(
                        suite_name=suites[i].name,
                        total_tests=0,
                        passed=0,
                        failed=0,
                        errors=1,
                        skipped=0,
                        total_time=0,
                        test_results=[],
                    )
                    final_reports.append(error_report)
                else:
                    final_reports.append(report)
            self.suite_reports = final_reports
        else:
            # Sequential
            for suite in suites:
                if self._cancelled:
                    break
                report = await self.run_suite(suite, target_fn, context)
                self.suite_reports.append(report)
        
        self.status = HarnessStatus.PASSED  # Will be updated in finalize
        return self._finalize_result()
    
    def _finalize_result(self) -> HarnessResult:
        """Finalize and compute overall results."""
        self.end_time = time.time()
        
        # Aggregate metrics
        total_tests = sum(r.total_tests for r in self.suite_reports)
        total_passed = sum(r.passed for r in self.suite_reports)
        total_failed = sum(r.failed for r in self.suite_reports)
        total_errors = sum(r.errors for r in self.suite_reports)
        total_skipped = sum(r.skipped for r in self.suite_reports)
        
        overall_pass_rate = total_passed / total_tests if total_tests > 0 else 0.0
        
        # Check guardrails
        guardrails_passed = True
        if self.config.enable_guardrails and self.config.fail_on_guardrail_violation:
            severity_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
            threshold = severity_order.get(self.config.guardrail_severity_threshold, 2)
            for v in self.guardrail_violations:
                if severity_order.get(v.severity.value.upper(), 0) >= threshold:
                    guardrails_passed = False
                    break
        
        # Check hallucination
        hallucination_passed = True
        if self.config.enable_hallucination_check:
            for m in self.hallucination_metrics:
                if m.hallucination_rate > self.config.max_hallucination_rate:
                    hallucination_passed = False
                    break
                if m.groundedness < self.config.min_groundedness:
                    hallucination_passed = False
                    break
        
        # Determine overall status
        if self._cancelled:
            self.status = HarnessStatus.CANCELLED
        elif total_errors > 0 or total_failed > 0 or not guardrails_passed or not hallucination_passed:
            self.status = HarnessStatus.FAILED
        elif overall_pass_rate < self.config.min_pass_rate:
            self.status = HarnessStatus.FAILED
        else:
            self.status = HarnessStatus.PASSED
        
        # Collect cache stats
        cache_stats = {}
        if self.cache:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            
            if loop and loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.cache.get_stats())
                    cache_stats = future.result()
            else:
                cache_stats = asyncio.run(self.cache.get_stats())
        
        # Collect telemetry metrics
        telemetry_metrics = {}
        if self.telemetry:
            # Would collect from telemetry
            pass
        
        # Collect A/B test results
        ab_test_results = {}
        if self.ab_test_manager:
            ab_test_results = self.ab_test_manager.get_all_results()
        
        # Generate reports
        self._generate_reports()
        
        result = HarnessResult(
            run_id=self.run_id,
            status=self.status,
            start_time=self.start_time,
            end_time=self.end_time,
            total_duration=self.end_time - self.start_time,
            suite_reports=self.suite_reports,
            total_tests=total_tests,
            total_passed=total_passed,
            total_failed=total_failed,
            total_errors=total_errors,
            total_skipped=total_skipped,
            overall_pass_rate=overall_pass_rate,
            guardrail_violations=self.guardrail_violations,
            guardrails_passed=guardrails_passed,
            hallucination_metrics=self.hallucination_metrics,
            hallucination_passed=hallucination_passed,
            cache_stats=cache_stats,
            telemetry_metrics=telemetry_metrics,
            ab_test_results=ab_test_results,
            artifacts=self.artifacts,
            report_paths=self.report_paths,
        )
        
        return result
    
    def _generate_reports(self):
        """Generate output reports."""
        output_dir = Path(self.config.output_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"eval_{self.run_id}_{timestamp}"
        
        # Aggregate all test results
        all_results = []
        for report in self.suite_reports:
            all_results.extend(report.test_results)
        
        # Combined report
        combined = EvaluationReport(
            suite_name="combined",
            total_tests=len(all_results),
            passed=sum(1 for r in all_results if r.status.value == "passed"),
            failed=sum(1 for r in all_results if r.status.value == "failed"),
            errors=sum(1 for r in all_results if r.status.value == "error"),
            skipped=sum(1 for r in all_results if r.status.value == "skipped"),
            total_time=self.end_time - self.start_time,
            test_results=all_results,
        )
        
        # Generate each format
        for fmt in self.config.report_formats:
            if fmt == "html":
                path = output_dir / f"{base_name}.html"
                path.write_text(combined.to_html())
                self.report_paths["html"] = str(path)
            elif fmt == "json":
                path = output_dir / f"{base_name}.json"
                path.write_text(json.dumps(combined.to_dict(), indent=2, default=str))
                self.report_paths["json"] = str(path)
            elif fmt == "junit" and self.config.junit_output:
                self._generate_junit(output_dir / f"{base_name}.xml", combined)
                self.report_paths["junit"] = str(output_dir / f"{base_name}.xml")
        
        # Save harness result
        result_path = output_dir / f"{base_name}_harness.json"
        result_data = {
            "run_id": self.run_id,
            "status": self.status.value,
            "config": self.config.to_dict(),
            "summary": {
                "total_tests": combined.total_tests,
                "passed": combined.passed,
                "failed": combined.failed,
                "errors": combined.errors,
                "pass_rate": combined.pass_rate,
                "duration": combined.total_time,
            },
            "guardrails_passed": not self.guardrail_violations,
            "guardrail_violations": [v.to_dict() if hasattr(v, 'to_dict') else str(v) for v in self.guardrail_violations],
            "hallucination_metrics": [m.to_dict() for m in self.hallucination_metrics],
            "cache_stats": self.cache.get_stats() if self.cache else {},
        }
        result_path.write_text(json.dumps(result_data, indent=2, default=str))
        self.report_paths["harness"] = str(result_path)
        self.artifacts.append(str(result_path))
        
        logger.info(f"Reports generated in {output_dir}")
    
    def _generate_junit(self, path: Path, report: EvaluationReport):
        """Generate JUnit XML report."""
        xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="{report.suite_name}" tests="{report.total_tests}" failures="{report.failed}" errors="{report.errors}" skipped="{report.skipped}" time="{report.total_time:.3f}">
'''
        for result in report.test_results:
            classname = result.test_name
            name = result.test_id
            time_val = result.execution_time
            
            if result.status == TestStatus.PASSED:
                xml += f'  <testcase classname="{classname}" name="{name}" time="{time_val:.3f}"/>\n'
            elif result.status == TestStatus.FAILED:
                xml += f'''  <testcase classname="{classname}" name="{name}" time="{time_val:.3f}">
    <failure message="Test failed">{result.diff or 'Assertion failed'}</failure>
  </testcase>\n'''
            elif result.status == TestStatus.ERROR:
                xml += f'''  <testcase classname="{classname}" name="{name}" time="{time_val:.3f}">
    <error message="Test error">{result.error or 'Unknown error'}</error>
  </testcase>\n'''
            elif result.status == TestStatus.SKIPPED:
                xml += f'  <testcase classname="{classname}" name="{name}" time="{time_val:.3f}"><skipped/></testcase>\n'
        
        xml += '</testsuite>'
        path.write_text(xml)
    
    # Sync interface
    def run_sync(
        self,
        target_fn: Callable,
        context: Optional[Dict] = None,
        suites: Optional[List[TestSuite]] = None,
    ) -> HarnessResult:
        """Synchronous run."""
        async def _run():
            await self.initialize()
            try:
                return await self.run_all(target_fn, context, suites)
            finally:
                await self.shutdown()
        
        # Handle being called from within an existing event loop
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        
        if loop and loop.is_running():
            # Called from within an event loop - run in executor
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, _run())
                return future.result()
        else:
            return asyncio.run(_run())


class HarnessRunner:
    """CLI-style runner for CI/CD integration."""
    
    def __init__(self, config: Optional[HarnessConfig] = None):
        self.config = config or HarnessConfig()
        self.harness = EvalHarness(self.config)
    
    def run(
        self,
        target_fn: Callable,
        context: Optional[Dict] = None,
    ) -> int:
        """
        Run harness and return exit code.
        
        Returns:
            0 = passed, 1 = failed, 2 = error, 130 = cancelled
        """
        result = self.harness.run_sync(target_fn, context)
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"EVALUATION HARNESS RESULT")
        print(f"{'='*60}")
        print(f"Run ID: {result.run_id}")
        print(f"Status: {result.status.value}")
        print(f"Duration: {result.total_duration:.2f}s")
        print(f"Tests: {result.total_tests} (Passed: {result.total_passed}, Failed: {result.total_failed}, Errors: {result.total_errors})")
        print(f"Pass Rate: {result.overall_pass_rate:.1%}")
        print(f"Guardrails: {'PASSED' if result.guardrails_passed else 'FAILED'}")
        print(f"Hallucination Check: {'PASSED' if result.hallucination_passed else 'FAILED'}")
        
        if result.report_paths:
            print(f"\nReports:")
            for fmt, path in result.report_paths.items():
                print(f"  {fmt}: {path}")
        
        if result.guardrail_violations:
            print(f"\nGuardrail Violations ({len(result.guardrail_violations)}):")
            for v in result.guardrail_violations[:5]:
                print(f"  [{v.severity}] {v.violation_type.value}: {v.message}")
        
        return result.exit_code


def create_harness(
    test_dirs: Optional[List[str]] = None,
    min_pass_rate: float = 0.95,
    enable_guardrails: bool = True,
    enable_hallucination_check: bool = True,
    enable_cache: bool = True,
    enable_telemetry: bool = False,
    output_dir: str = "./eval_results",
    **kwargs
) -> EvalHarness:
    """Factory to create configured harness."""
    config = HarnessConfig(
        test_dirs=test_dirs or ["tests", "evals"],
        min_pass_rate=min_pass_rate,
        enable_guardrails=enable_guardrails,
        enable_hallucination_check=enable_hallucination_check,
        enable_cache=enable_cache,
        enable_telemetry=enable_telemetry,
        output_dir=output_dir,
        **kwargs
    )
    return EvalHarness(config)


def create_harness_runner(
    test_dirs: Optional[List[str]] = None,
    min_pass_rate: float = 0.95,
    enable_guardrails: bool = True,
    enable_hallucination_check: bool = True,
    enable_cache: bool = True,
    output_dir: str = "./eval_results",
    **kwargs
) -> HarnessRunner:
    """Factory to create configured harness runner."""
    config = HarnessConfig(
        test_dirs=test_dirs or ["tests", "evals"],
        min_pass_rate=min_pass_rate,
        enable_guardrails=enable_guardrails,
        enable_hallucination_check=enable_hallucination_check,
        enable_cache=enable_cache,
        output_dir=output_dir,
        **kwargs
    )
    return HarnessRunner(config)


if __name__ == "__main__":
    # Demo
    async def demo_target(input_data: Dict) -> str:
        await asyncio.sleep(0.05)
        question = input_data.get("question", "")
        contexts = input_data.get("contexts", ["Default context"])
        
        # Simulate answer
        if "capital" in question.lower():
            return "The capital of France is Paris."
        elif "weather" in question.lower():
            return "I don't have access to real-time weather data."
        return f"Answer to: {question}"
    
    async def main():
        harness = create_harness(
            test_dirs=["evals"],
            min_pass_rate=0.8,
            enable_guardrails=True,
            enable_hallucination_check=True,
            enable_cache=True,
        )
        
        await harness.initialize()
        
        try:
            result = await harness.run_all(demo_target)
            
            print(f"\nHarness Result: {result.status.value}")
            print(f"Pass Rate: {result.overall_pass_rate:.1%}")
            print(f"Duration: {result.total_duration:.2f}s")
            
        finally:
            await harness.shutdown()
    
    asyncio.run(main())