"""
P8-T1: Auto Evaluator - Golden Dataset Regression Testing

Provides automated evaluation framework with:
- Test case management with expected outputs
- Multiple comparison strategies (exact, semantic, code execution, custom judges)
- Suite discovery and parallel execution
- HTML/JSON reporting
"""

import asyncio
import json
import time
import hashlib
import difflib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union, Type
from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class ComparisonStrategy(Enum):
    """Strategy for comparing actual vs expected output."""
    EXACT = "exact"
    SEMANTIC = "semantic"
    CODE_EXECUTION = "code_execution"
    CUSTOM = "custom"
    REGEX = "regex"
    CONTAINS = "contains"
    JSON_EQUAL = "json_equal"


class TestStatus(Enum):
    """Test execution status."""
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"
    RUNNING = "running"


@dataclass
class TestCase:
    """Individual test case with input, expected output, and metadata."""
    id: str
    name: str
    input_data: Any
    expected_output: Any
    comparison_strategy: ComparisonStrategy = ComparisonStrategy.EXACT
    comparison_threshold: float = 0.95
    custom_judge: Optional[str] = None  # Name of custom judge function
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timeout: float = 30.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "input_data": self.input_data,
            "expected_output": self.expected_output,
            "comparison_strategy": self.comparison_strategy.value,
            "comparison_threshold": self.comparison_threshold,
            "custom_judge": self.custom_judge,
            "tags": self.tags,
            "metadata": self.metadata,
            "timeout": self.timeout,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TestCase":
        data = data.copy()
        data["comparison_strategy"] = ComparisonStrategy(data["comparison_strategy"])
        return cls(**data)


@dataclass
class TestResult:
    """Result of a single test execution."""
    test_id: str
    test_name: str
    status: TestStatus
    actual_output: Any = None
    expected_output: Any = None
    score: float = 0.0
    diff: Optional[str] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "test_name": self.test_name,
            "status": self.status.value,
            "actual_output": self.actual_output,
            "expected_output": self.expected_output,
            "score": self.score,
            "diff": self.diff,
            "error": self.error,
            "execution_time": self.execution_time,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }
    
    @property
    def passed(self) -> bool:
        return self.status == TestStatus.PASSED


@dataclass
class TestSuite:
    """Collection of test cases with shared configuration."""
    name: str
    test_cases: List[TestCase] = field(default_factory=list)
    description: str = ""
    tags: List[str] = field(default_factory=list)
    setup_fn: Optional[Callable] = None
    teardown_fn: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_test(self, test_case: TestCase) -> "TestSuite":
        self.test_cases.append(test_case)
        return self
    
    def filter_by_tags(self, tags: List[str]) -> "TestSuite":
        filtered = [tc for tc in self.test_cases if any(t in tc.tags for t in tags)]
        return TestSuite(
            name=f"{self.name}_filtered",
            test_cases=filtered,
            description=self.description,
            tags=tags,
            setup_fn=self.setup_fn,
            teardown_fn=self.teardown_fn,
            metadata=self.metadata,
        )


@dataclass
class EvaluationReport:
    """Comprehensive evaluation report."""
    suite_name: str
    total_tests: int
    passed: int
    failed: int
    errors: int
    skipped: int
    total_time: float
    test_results: List[TestResult]
    summary: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    
    @property
    def pass_rate(self) -> float:
        if self.total_tests == 0:
            return 0.0
        return self.passed / self.total_tests
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "total_tests": self.total_tests,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "skipped": self.skipped,
            "total_time": self.total_time,
            "pass_rate": self.pass_rate,
            "test_results": [r.to_dict() for r in self.test_results],
            "summary": self.summary,
            "timestamp": self.timestamp,
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)
    
    def to_html(self) -> str:
        """Generate HTML report."""
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Evaluation Report: {self.suite_name}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .summary {{ background: #f5f5f5; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .pass {{ color: green; }}
        .fail {{ color: red; }}
        .error {{ color: orange; }}
        .skip {{ color: gray; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #f0f0f0; }}
        .diff {{ background: #fff3cd; padding: 10px; border-radius: 4px; font-family: monospace; white-space: pre-wrap; max-height: 200px; overflow: auto; }}
        .passed-row {{ background: #d4edda; }}
        .failed-row {{ background: #f8d7da; }}
        .error-row {{ background: #fff3cd; }}
    </style>
</head>
<body>
    <h1>Evaluation Report: {self.suite_name}</h1>
    <div class="summary">
        <h2>Summary</h2>
        <p>Total Tests: {self.total_tests} | 
           <span class="pass">Passed: {self.passed}</span> | 
           <span class="fail">Failed: {self.failed}</span> | 
           <span class="error">Errors: {self.errors}</span> | 
           <span class="skip">Skipped: {self.skipped}</span></p>
        <p>Pass Rate: {self.pass_rate:.1%} | Total Time: {self.total_time:.2f}s</p>
    </div>
    <table>
        <thead>
            <tr><th>Test</th><th>Status</th><th>Score</th><th>Time (s)</th><th>Details</th></tr>
        </thead>
        <tbody>
"""
        for result in self.test_results:
            status_class = f"{result.status.value}-row"
            diff_html = f'<div class="diff">{result.diff}</div>' if result.diff else ""
            error_html = f'<div class="diff" style="background:#f8d7da;">{result.error}</div>' if result.error else ""
            html += f"""
            <tr class="{status_class}">
                <td>{result.test_name}</td>
                <td class="{result.status.value}">{result.status.value.upper()}</td>
                <td>{result.score:.2f}</td>
                <td>{result.execution_time:.3f}</td>
                <td>{diff_html}{error_html}</td>
            </tr>
"""
        html += """
        </tbody>
    </table>
</body>
</html>
"""
        return html


class Judge(ABC):
    """Abstract base class for custom judges."""
    
    @abstractmethod
    def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
        """Return (score, diff_message)."""
        pass


class ExactMatchJudge(Judge):
    """Exact string/value matching."""
    
    def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
        if actual == expected:
            return 1.0, ""
        diff = "\n".join(difflib.unified_diff(
            str(expected).splitlines(),
            str(actual).splitlines(),
            fromfile="expected",
            tofile="actual",
            lineterm=""
        ))
        return 0.0, diff


class SemanticSimilarityJudge(Judge):
    """Semantic similarity using sentence embeddings."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.95):
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError("sentence-transformers required for semantic similarity")
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold
    
    def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
        actual_str = str(actual)
        expected_str = str(expected)
        
        embeddings = self.model.encode([actual_str, expected_str])
        if HAS_NUMPY:
            similarity = float(np.dot(embeddings[0], embeddings[1]) / 
                             (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])))
        else:
            # Fallback cosine similarity
            dot = sum(a * b for a, b in zip(embeddings[0], embeddings[1]))
            norm_a = sum(a * a for a in embeddings[0]) ** 0.5
            norm_b = sum(b * b for b in embeddings[1]) ** 0.5
            similarity = dot / (norm_a * norm_b) if norm_a * norm_b > 0 else 0.0
        
        score = max(0.0, min(1.0, similarity))
        passed = score >= self.threshold
        
        if passed:
            return score, ""
        diff = f"Semantic similarity: {score:.3f} (threshold: {self.threshold})"
        return score, diff


class CodeExecutionJudge(Judge):
    """Execute code and compare outputs."""
    
    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
    
    def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
        # Expected is a dict with 'code' and 'expected_output'
        if not isinstance(expected, dict) or 'code' not in expected:
            return 0.0, "Expected format: {'code': '...', 'expected_output': ...}"
        
        code = expected['code']
        expected_output = expected.get('expected_output')
        
        try:
            # Execute in isolated namespace
            namespace = {}
            exec(code, namespace, namespace)
            
            # Get result - check for specific variable or last expression
            actual_output = namespace.get('result', None)
            if actual_output is None and 'main' in namespace:
                actual_output = namespace['main']()
            
            if actual_output == expected_output:
                return 1.0, ""
            
            diff = "\n".join(difflib.unified_diff(
                str(expected_output).splitlines(),
                str(actual_output).splitlines(),
                fromfile="expected",
                tofile="actual",
                lineterm=""
            ))
            return 0.0, diff
            
        except Exception as e:
            return 0.0, f"Execution error: {str(e)}"


class RegexJudge(Judge):
    """Regex pattern matching."""
    
    def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
        import re
        pattern = str(expected)
        actual_str = str(actual)
        
        if re.search(pattern, actual_str):
            return 1.0, ""
        return 0.0, f"Pattern '{pattern}' not found in output"


class ContainsJudge(Judge):
    """Substring containment check."""
    
    def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
        actual_str = str(actual)
        expected_str = str(expected)
        
        if expected_str in actual_str:
            return 1.0, ""
        return 0.0, f"Expected substring '{expected_str}' not found"


class JSONEqualJudge(Judge):
    """Deep JSON equality comparison."""
    
    def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
        import json
        try:
            actual_json = json.loads(actual) if isinstance(actual, str) else actual
            expected_json = json.loads(expected) if isinstance(expected, str) else expected
            
            if actual_json == expected_json:
                return 1.0, ""
            
            diff = "\n".join(difflib.unified_diff(
                json.dumps(expected_json, indent=2).splitlines(),
                json.dumps(actual_json, indent=2).splitlines(),
                fromfile="expected",
                tofile="actual",
                lineterm=""
            ))
            return 0.0, diff
        except json.JSONDecodeError as e:
            return 0.0, f"Invalid JSON: {str(e)}"


class AutoEvaluator:
    """
    Main auto-evaluation engine.
    
    Features:
    - Multiple comparison strategies
    - Custom judge registration
    - Suite discovery from files/directories
    - Parallel execution
    - HTML/JSON reporting
    """
    
    def _create_default_judges(self) -> Dict[ComparisonStrategy, Judge]:
        """Create default judges with graceful fallbacks."""
        judges = {
            ComparisonStrategy.EXACT: ExactMatchJudge(),
            ComparisonStrategy.CODE_EXECUTION: CodeExecutionJudge(),
            ComparisonStrategy.REGEX: RegexJudge(),
            ComparisonStrategy.CONTAINS: ContainsJudge(),
            ComparisonStrategy.JSON_EQUAL: JSONEqualJudge(),
        }
        
        # Try to create semantic judge, fallback to exact match if not available
        if HAS_SENTENCE_TRANSFORMERS:
            judges[ComparisonStrategy.SEMANTIC] = SemanticSimilarityJudge()
        else:
            # Use exact match as fallback for semantic
            class SemanticFallbackJudge(ExactMatchJudge):
                def evaluate(self, actual: Any, expected: Any, **kwargs) -> tuple[float, str]:
                    # Use keyword overlap as simple semantic similarity
                    actual_str = str(actual).lower()
                    expected_str = str(expected).lower()
                    
                    actual_words = set(actual_str.split())
                    expected_words = set(expected_str.split())
                    
                    stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did"}
                    
                    actual_keys = actual_words - stopwords
                    expected_keys = expected_words - stopwords
                    
                    if not expected_keys:
                        return 1.0, ""
                    
                    overlap = actual_keys & expected_keys
                    score = len(overlap) / len(expected_keys)
                    
                    threshold = kwargs.get('threshold', 0.95)
                    if score >= threshold:
                        return score, ""
                    
                    diff = f"Semantic similarity (fallback): {score:.3f} (threshold: {threshold})"
                    return score, diff
            
            judges[ComparisonStrategy.SEMANTIC] = SemanticFallbackJudge()
        
        return judges
    
    DEFAULT_JUDGES = None  # Will be set in __init__
    
    def __init__(
        self,
        judges: Optional[Dict[ComparisonStrategy, Judge]] = None,
        custom_judges: Optional[Dict[str, Judge]] = None,
        max_workers: int = 4,
        default_timeout: float = 30.0,
    ):
        self.judges = {**self._create_default_judges(), **(judges or {})}
        self.custom_judges = custom_judges or {}
        self.max_workers = max_workers
        self.default_timeout = default_timeout
        self._test_suites: Dict[str, TestSuite] = {}
    
    def register_judge(self, strategy: ComparisonStrategy, judge: Judge):
        """Register a custom judge for a strategy."""
        self.judges[strategy] = judge
    
    def register_custom_judge(self, name: str, judge: Judge):
        """Register a named custom judge."""
        self.custom_judges[name] = judge
    
    def add_suite(self, suite: TestSuite):
        """Add a test suite."""
        self._test_suites[suite.name] = suite
    
    def discover_suites(self, path: Union[str, Path], pattern: str = "test_*.json") -> List[TestSuite]:
        """Discover test suites from JSON files."""
        path = Path(path)
        suites = []
        
        for file_path in path.rglob(pattern):
            try:
                with open(file_path) as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    # Array of test cases
                    test_cases = [TestCase.from_dict(tc) for tc in data]
                    suite = TestSuite(
                        name=file_path.stem,
                        test_cases=test_cases,
                        description=f"Discovered from {file_path}",
                    )
                elif isinstance(data, dict):
                    # Full suite definition
                    test_cases = [TestCase.from_dict(tc) for tc in data.get("test_cases", [])]
                    suite = TestSuite(
                        name=data.get("name", file_path.stem),
                        test_cases=test_cases,
                        description=data.get("description", ""),
                        tags=data.get("tags", []),
                        metadata=data.get("metadata", {}),
                    )
                else:
                    continue
                
                suites.append(suite)
                self.add_suite(suite)
                
            except Exception as e:
                print(f"Failed to load {file_path}: {e}")
        
        return suites
    
    def load_suite_from_file(self, file_path: Union[str, Path]) -> TestSuite:
        """Load a single test suite from file."""
        file_path = Path(file_path)
        with open(file_path) as f:
            data = json.load(f)
        
        test_cases = [TestCase.from_dict(tc) for tc in data.get("test_cases", [])]
        suite = TestSuite(
            name=data.get("name", file_path.stem),
            test_cases=test_cases,
            description=data.get("description", ""),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
        )
        self.add_suite(suite)
        return suite
    
    async def run_test_case(
        self,
        test_case: TestCase,
        target_fn: Callable,
        context: Optional[Dict[str, Any]] = None,
    ) -> TestResult:
        """Run a single test case."""
        start_time = time.time()
        
        try:
            # Prepare input
            input_data = test_case.input_data
            if context:
                input_data = {**input_data, **context} if isinstance(input_data, dict) else input_data
            
            # Execute target function
            if asyncio.iscoroutinefunction(target_fn):
                actual_output = await asyncio.wait_for(
                    target_fn(input_data),
                    timeout=test_case.timeout
                )
            else:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(target_fn, input_data)
                    actual_output = await asyncio.wait_for(
                        asyncio.wrap_future(future),
                        timeout=test_case.timeout
                    )
            
            # Evaluate
            score, diff = self._evaluate_output(
                actual_output,
                test_case.expected_output,
                test_case.comparison_strategy,
                test_case.comparison_threshold,
                test_case.custom_judge,
            )
            
            status = TestStatus.PASSED if score >= test_case.comparison_threshold else TestStatus.FAILED
            
            return TestResult(
                test_id=test_case.id,
                test_name=test_case.name,
                status=status,
                actual_output=actual_output,
                expected_output=test_case.expected_output,
                score=score,
                diff=diff if not diff == "" else None,
                execution_time=time.time() - start_time,
                metadata=test_case.metadata,
            )
            
        except asyncio.TimeoutError:
            return TestResult(
                test_id=test_case.id,
                test_name=test_case.name,
                status=TestStatus.ERROR,
                error=f"Timeout after {test_case.timeout}s",
                execution_time=time.time() - start_time,
            )
        except Exception as e:
            return TestResult(
                test_id=test_case.id,
                test_name=test_case.name,
                status=TestStatus.ERROR,
                error=str(e),
                execution_time=time.time() - start_time,
            )
    
    def _evaluate_output(
        self,
        actual: Any,
        expected: Any,
        strategy: ComparisonStrategy,
        threshold: float,
        custom_judge_name: Optional[str],
    ) -> tuple[float, str]:
        """Evaluate output using the specified strategy."""
        
        # Custom judge takes precedence
        if custom_judge_name and custom_judge_name in self.custom_judges:
            judge = self.custom_judges[custom_judge_name]
            return judge.evaluate(actual, expected)
        
        # Use strategy judge
        if strategy in self.judges:
            judge = self.judges[strategy]
            # For semantic, update threshold
            if strategy == ComparisonStrategy.SEMANTIC and isinstance(judge, SemanticSimilarityJudge):
                judge.threshold = threshold
            return judge.evaluate(actual, expected)
        
        # Fallback to exact match
        return self.judges[ComparisonStrategy.EXACT].evaluate(actual, expected)
    
    async def run_suite(
        self,
        suite: TestSuite,
        target_fn: Callable,
        context: Optional[Dict[str, Any]] = None,
        parallel: bool = True,
    ) -> EvaluationReport:
        """Run a complete test suite."""
        start_time = time.time()
        
        # Run setup
        if suite.setup_fn:
            if asyncio.iscoroutinefunction(suite.setup_fn):
                await suite.setup_fn()
            else:
                suite.setup_fn()
        
        results = []
        
        if parallel and len(suite.test_cases) > 1:
            # Parallel execution
            tasks = [
                self.run_test_case(tc, target_fn, context)
                for tc in suite.test_cases
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle exceptions
            final_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    final_results.append(TestResult(
                        test_id=suite.test_cases[i].id,
                        test_name=suite.test_cases[i].name,
                        status=TestStatus.ERROR,
                        error=str(result),
                    ))
                else:
                    final_results.append(result)
            results = final_results
        else:
            # Sequential execution
            for tc in suite.test_cases:
                result = await self.run_test_case(tc, target_fn, context)
                results.append(result)
        
        # Run teardown
        if suite.teardown_fn:
            if asyncio.iscoroutinefunction(suite.teardown_fn):
                await suite.teardown_fn()
            else:
                suite.teardown_fn()
        
        total_time = time.time() - start_time
        
        # Count results
        passed = sum(1 for r in results if r.status == TestStatus.PASSED)
        failed = sum(1 for r in results if r.status == TestStatus.FAILED)
        errors = sum(1 for r in results if r.status == TestStatus.ERROR)
        skipped = sum(1 for r in results if r.status == TestStatus.SKIPPED)
        
        return EvaluationReport(
            suite_name=suite.name,
            total_tests=len(results),
            passed=passed,
            failed=failed,
            errors=errors,
            skipped=skipped,
            total_time=total_time,
            test_results=results,
            summary={
                "tags": suite.tags,
                "description": suite.description,
            },
        )
    
    def run_suite_sync(
        self,
        suite: TestSuite,
        target_fn: Callable,
        context: Optional[Dict[str, Any]] = None,
        parallel: bool = True,
    ) -> EvaluationReport:
        """Synchronous wrapper for run_suite."""
        return asyncio.run(self.run_suite(suite, target_fn, context, parallel))
    
    def generate_report(self, report: EvaluationReport, output_path: Union[str, Path], format: str = "html") -> Path:
        """Save report to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "html":
            content = report.to_html()
            output_path.write_text(content)
        elif format == "json":
            content = report.to_json()
            output_path.write_text(content)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        return output_path
    
    def get_suite(self, name: str) -> Optional[TestSuite]:
        """Get a registered test suite by name."""
        return self._test_suites.get(name)
    
    def list_suites(self) -> List[str]:
        """List all registered suite names."""
        return list(self._test_suites.keys())


def create_evaluator(
    judges: Optional[Dict[ComparisonStrategy, Judge]] = None,
    custom_judges: Optional[Dict[str, Judge]] = None,
    max_workers: int = 4,
) -> AutoEvaluator:
    """Factory function to create an AutoEvaluator with defaults."""
    return AutoEvaluator(judges=judges, custom_judges=custom_judges, max_workers=max_workers)


if __name__ == "__main__":
    # Demo
    async def demo_target(input_data: Dict) -> str:
        await asyncio.sleep(0.1)
        return f"Processed: {input_data.get('text', '')}"
    
    async def main():
        evaluator = create_evaluator()
        
        # Create test cases
        suite = TestSuite(name="demo_suite", description="Demo test suite")
        suite.add_test(TestCase(
            id="test_1",
            name="Basic processing",
            input_data={"text": "hello world"},
            expected_output="Processed: hello world",
            comparison_strategy=ComparisonStrategy.EXACT,
        ))
        suite.add_test(TestCase(
            id="test_2",
            name="Semantic similarity",
            input_data={"text": "The quick brown fox"},
            expected_output="A fast brown fox jumps",
            comparison_strategy=ComparisonStrategy.SEMANTIC,
            comparison_threshold=0.7,
        ))
        suite.add_test(TestCase(
            id="test_3",
            name="Contains check",
            input_data={"text": "important data here"},
            expected_output="important",
            comparison_strategy=ComparisonStrategy.CONTAINS,
        ))
        
        # Run
        report = await evaluator.run_suite(suite, demo_target)
        
        # Print results
        print(f"Suite: {report.suite_name}")
        print(f"Pass Rate: {report.pass_rate:.1%}")
        print(f"Total Time: {report.total_time:.2f}s")
        print()
        for result in report.test_results:
            print(f"  {result.test_name}: {result.status.value} (score: {result.score:.2f})")
        
        # Save reports
        evaluator.generate_report(report, "eval_report.html", "html")
        evaluator.generate_report(report, "eval_report.json", "json")
        print("\nReports saved to eval_report.html and eval_report.json")
    
    asyncio.run(main())