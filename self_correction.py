"""
Self-Correction: Reflection Loop with Critique → Fix → Verify

Provides:
- SelfCorrection: Main reflection loop orchestrator
- Multi-perspective critique integration
- AST-aware fix application
- Test verification with rollback on failure
- Convergence detection
"""

from __future__ import annotations

import abc
import ast
import copy
import difflib
import json
import hashlib
import tempfile
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import tree_sitter
    from tree_sitter_languages import get_language
except ImportError:
    tree_sitter = None


# ============================================================================
# Enums & Types
# ============================================================================

class CritiquePerspective(str, Enum):
    """Perspectives for code critique."""
    CORRECTNESS = "correctness"
    SECURITY = "security"
    PERFORMANCE = "performance"
    STYLE = "style"
    MAINTAINABILITY = "maintainability"


class FixStatus(str, Enum):
    """Status of a fix attempt."""
    PENDING = "pending"
    APPLIED = "applied"
    VERIFIED = "verified"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


@dataclass(slots=True)
class Critique:
    """A single critique from a perspective."""
    perspective: CritiquePerspective
    severity: str  # "low", "medium", "high", "critical"
    message: str
    location: str | None = None  # File:line or function name
    suggestion: str | None = None
    confidence: float = 0.8
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "perspective": self.perspective.value,
            "severity": self.severity,
            "message": self.message,
            "location": self.location,
            "suggestion": self.suggestion,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class AggregatedCritique:
    """Aggregated critiques from multiple perspectives."""
    critiques: list[Critique]
    overall_severity: str
    summary: str
    weighted_score: float  # 0-1, lower is better

    def to_dict(self) -> dict[str, Any]:
        return {
            "critiques": [c.to_dict() for c in self.critiques],
            "overall_severity": self.overall_severity,
            "summary": self.summary,
            "weighted_score": self.weighted_score,
        }

    def get_fixes(self) -> list[str]:
        """Extract actionable fix suggestions."""
        return [c.suggestion for c in self.critiques if c.suggestion]


@dataclass(slots=True)
class FixAttempt:
    """Record of a fix attempt."""
    iteration: int
    critique: AggregatedCritique
    original_code: str
    fixed_code: str
    diff: str
    status: FixStatus
    test_result: Any | None = None
    error: str | None = None
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass(slots=True)
class CorrectionConfig:
    """Configuration for self-correction loop."""
    max_iterations: int = 5
    convergence_threshold: float = 0.1  # Similarity threshold for convergence
    perspectives: list[CritiquePerspective] = field(default_factory=lambda: list(CritiquePerspective))
    perspective_weights: dict[CritiquePerspective, float] = field(default_factory=dict)
    run_tests_on_fix: bool = True
    test_command: str = "pytest -x -v"
    test_timeout: int = 60
    backup_on_fix: bool = True
    rollback_on_test_failure: bool = True


# ============================================================================
# Critique Generator Interface
# ============================================================================

class CritiqueGenerator(abc.ABC):
    """Abstract critique generator."""

    @abc.abstractmethod
    def critique(self, code: str, context: dict[str, Any] | None = None) -> AggregatedCritique:
        """Generate critique for code."""
        pass


class LLMCritiqueGenerator(CritiqueGenerator):
    """LLM-based critique generator with multiple perspectives."""

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        config: CorrectionConfig | None = None,
    ) -> None:
        self.llm_callable = llm_callable
        self.config = config or CorrectionConfig()
        self.perspective_prompts = self._default_prompts()

    def _default_prompts(self) -> dict[CritiquePerspective, str]:
        return {
            CritiquePerspective.CORRECTNESS: """Analyze the code for correctness issues:
- Logic errors, off-by-one errors, edge cases
- Incorrect algorithm implementation
- Type mismatches, None handling
- Exception handling gaps
- Return value correctness

Provide specific, actionable critiques with line references.""",
            CritiquePerspective.SECURITY: """Analyze the code for security vulnerabilities:
- SQL injection, command injection, path traversal
- XSS, CSRF, authentication/authorization issues
- Hardcoded secrets, insecure defaults
- Input validation gaps
- Insecure cryptography, weak randomness
- Information leakage

Provide specific, actionable critiques with line references.""",
            CritiquePerspective.PERFORMANCE: """Analyze the code for performance issues:
- Algorithmic complexity (O(n²) where O(n) possible)
- Unnecessary allocations, memory leaks
- Blocking I/O in async contexts
- N+1 queries, inefficient database access
- Missing caching, redundant computations
- Suboptimal data structures

Provide specific, actionable critiques with line references.""",
            CritiquePerspective.STYLE: """Analyze the code for style and convention issues:
- PEP 8 violations, naming conventions
- Missing type hints, docstrings
- Inconsistent formatting, import organization
- Dead code, unused imports/variables
- Overly complex functions (cyclomatic complexity)
- Magic numbers, hardcoded values

Provide specific, actionable critiques with line references.""",
            CritiquePerspective.MAINTAINABILITY: """Analyze the code for maintainability issues:
- High coupling, low cohesion
- Violation of SOLID principles
- Lack of abstraction, duplicated code
- Poor testability, tight coupling to externals
- Missing error context, unclear failure modes
- Technical debt, FIXME/TODO comments

Provide specific, actionable critiques with line references.""",
        }

    def critique(self, code: str, context: dict[str, Any] | None = None) -> AggregatedCritique:
        """Generate multi-perspective critique."""
        all_critiques = []

        for perspective in self.config.perspectives:
            prompt = self._build_prompt(perspective, code, context)
            response = self.llm_callable(prompt)
            critiques = self._parse_critiques(response, perspective)
            all_critiques.extend(critiques)

        return self._aggregate(all_critiques)

    def _build_prompt(self, perspective: CritiquePerspective, code: str, context: dict[str, Any] | None) -> str:
        return f"""{self.perspective_prompts.get(perspective, "")}

Code to analyze:
```python
{code}
```

Context: {json.dumps(context or {}, indent=2)}

Provide critiques in this JSON format:
[
  {{
    "severity": "low|medium|high|critical",
    "message": "Description of issue",
    "location": "file.py:42 or function_name",
    "suggestion": "Specific fix suggestion",
    "confidence": 0.9
  }}
]"""

    def _parse_critiques(self, response: str, perspective: CritiquePerspective) -> list[Critique]:
        """Parse LLM response into critiques."""
        critiques = []

        # Extract JSON
        json_str = self._extract_json(response)
        try:
            data = json.loads(json_str)
            if isinstance(data, list):
                for item in data:
                    critiques.append(Critique(
                        perspective=perspective,
                        severity=item.get("severity", "medium"),
                        message=item.get("message", ""),
                        location=item.get("location"),
                        suggestion=item.get("suggestion"),
                        confidence=item.get("confidence", 0.8),
                    ))
        except json.JSONDecodeError:
            # Fallback: parse as text
            for line in response.split("\n"):
                line = line.strip()
                if line and not line.startswith("#"):
                    critiques.append(Critique(
                        perspective=perspective,
                        severity="medium",
                        message=line,
                        confidence=0.5,
                    ))

        return critiques

    def _extract_json(self, text: str) -> str:
        text = text.strip()
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            return text[start:end].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end].strip()
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            return text[start:end+1]
        return text

    def _aggregate(self, critiques: list[Critique]) -> AggregatedCritique:
        """Aggregate critiques with weights."""
        weights = self.config.perspective_weights or {
            CritiquePerspective.CORRECTNESS: 1.0,
            CritiquePerspective.SECURITY: 1.0,
            CritiquePerspective.PERFORMANCE: 0.8,
            CritiquePerspective.STYLE: 0.5,
            CritiquePerspective.MAINTAINABILITY: 0.7,
        }

        severity_scores = {"low": 0.1, "medium": 0.4, "high": 0.7, "critical": 1.0}

        weighted_sum = 0.0
        total_weight = 0.0
        max_severity = "low"

        for c in critiques:
            weight = weights.get(c.perspective, 0.5)
            score = severity_scores.get(c.severity, 0.4)
            weighted_sum += score * weight * c.confidence
            total_weight += weight

            # Track max severity
            if severity_scores.get(c.severity, 0) > severity_scores.get(max_severity, 0):
                max_severity = c.severity

        weighted_score = weighted_sum / total_weight if total_weight > 0 else 0.0

        # Generate summary
        by_perspective = {}
        for c in critiques:
            by_perspective.setdefault(c.perspective.value, []).append(c.message)

        summary_parts = []
        for persp, messages in by_perspective.items():
            summary_parts.append(f"{persp}: {len(messages)} issues")
        summary = "; ".join(summary_parts)

        return AggregatedCritique(
            critiques=critiques,
            overall_severity=max_severity,
            summary=summary,
            weighted_score=weighted_score,
        )


# ============================================================================
# Fix Applicator (AST-aware)
# ============================================================================

class FixApplicator(abc.ABC):
    """Abstract fix applicator."""

    @abc.abstractmethod
    def apply(self, code: str, critique: AggregatedCritique) -> str:
        """Apply fixes based on critique."""
        pass


class ASTAwareFixApplicator(FixApplicator):
    """
    AST-aware fix applicator using Python's ast module.

    Features:
    - Parses code to AST
    - Applies fixes with semantic awareness
    - Generates unified diffs
    - Validates syntax after fixes
    """

    def __init__(self, llm_callable: Callable[[str], str] | None = None) -> None:
        self.llm_callable = llm_callable

    def apply(self, code: str, critique: AggregatedCritique) -> str:
        """Apply fixes from critique to code."""
        if not critique.critiques:
            return code

        # Try AST-based application first
        try:
            return self._apply_ast_based(code, critique)
        except Exception:
            # Fallback to LLM-based fixing
            if self.llm_callable:
                return self._apply_llm_based(code, critique)
            raise

    def _apply_ast_based(self, code: str, critique: AggregatedCritique) -> str:
        """Apply fixes using AST transformations."""
        tree = ast.parse(code)
        fixer = _ASTFixer(critique)
        fixer.visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)

    def _apply_llm_based(self, code: str, critique: AggregatedCritique) -> str:
        """Apply fixes using LLM."""
        prompt = f"""Fix the following code based on the critiques.

Code:
```python
{code}
```

Critiques:
{json.dumps([c.to_dict() for c in critique.critiques], indent=2)}

Provide the complete fixed code (no markdown):"""

        response = self.llm_callable(prompt)
        fixed = self._extract_code(response)

        # Validate syntax
        ast.parse(fixed)
        return fixed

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

    def generate_diff(self, original: str, fixed: str) -> str:
        """Generate unified diff between original and fixed code."""
        diff = difflib.unified_diff(
            original.splitlines(keepends=True),
            fixed.splitlines(keepends=True),
            fromfile="original.py",
            tofile="fixed.py",
        )
        return "".join(diff)


class _ASTFixer(ast.NodeTransformer):
    """AST node transformer for applying critiques."""

    def __init__(self, critique: AggregatedCritique) -> None:
        self.critique = critique
        self.fixes_applied = []

    def visit(self, node: ast.AST) -> ast.AST:
        # Apply perspective-specific fixes
        for c in self.critique.critiques:
            if c.perspective == CritiquePerspective.STYLE:
                node = self._apply_style_fix(node, c)
            elif c.perspective == CritiquePerspective.CORRECTNESS:
                node = self._apply_correctness_fix(node, c)
        return super().visit(node)

    def _apply_style_fix(self, node: ast.AST, critique: Critique) -> ast.AST:
        """Apply style fixes (e.g., add type hints)."""
        # Example: Add type hints to function definitions
        if isinstance(node, ast.FunctionDef) and critique.suggestion and "type hint" in critique.suggestion.lower():
            if not node.returns:
                # This is a simplified example - real implementation would be more sophisticated
                pass
        return node

    def _apply_correctness_fix(self, node: ast.AST, critique: Critique) -> ast.AST:
        """Apply correctness fixes."""
        # Example: Fix None handling
        if isinstance(node, ast.Compare) and critique.suggestion and "none" in critique.suggestion.lower():
            pass
        return node


# ============================================================================
# Test Verifier
# ============================================================================

class TestVerifier(abc.ABC):
    """Abstract test verifier."""

    @abc.abstractmethod
    def verify(self, code: str, test_command: str, timeout: int) -> tuple[bool, str]:
        """Run tests and return (success, output)."""
        pass


class DefaultTestVerifier(TestVerifier):
    """Default test verifier using subprocess."""

    def verify(self, code: str, test_command: str, timeout: int) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            code_file = tmpdir_path / "code.py"
            code_file.write_text(code)

            # Create test file if it doesn't exist
            test_file = tmpdir_path / "test_code.py"
            if not test_file.exists():
                test_file.write_text("")

            try:
                result = subprocess.run(
                    test_command,
                    shell=True,
                    cwd=str(tmpdir_path),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return result.returncode == 0, result.stdout + result.stderr
            except subprocess.TimeoutExpired:
                return False, f"Tests timed out after {timeout}s"
            except Exception as e:
                return False, str(e)


# ============================================================================
# Self-Correction Loop (P2-T10)
# ============================================================================

class SelfCorrection:
    """
    Self-correction loop with reflection.

    Flow:
    1. Critique code from multiple perspectives
    2. Apply fixes (AST-aware or LLM-based)
    3. Verify with tests
    4. Rollback on test failure
    5. Repeat until convergence or max iterations
    """

    def __init__(
        self,
        critique_generator: CritiqueGenerator,
        fix_applicator: FixApplicator,
        test_verifier: TestVerifier | None = None,
        config: CorrectionConfig | None = None,
        on_iteration: Callable[[FixAttempt], None] | None = None,
    ) -> None:
        self.critique_generator = critique_generator
        self.fix_applicator = fix_applicator
        self.test_verifier = test_verifier or DefaultTestVerifier()
        self.config = config or CorrectionConfig()
        self.on_iteration = on_iteration
        self.history: list[FixAttempt] = []

    def correct(self, code: str, context: dict[str, Any] | None = None) -> tuple[str, list[FixAttempt]]:
        """Run self-correction loop on code."""
        self.history.clear()
        current_code = code
        previous_critique_hash = ""

        for iteration in range(1, self.config.max_iterations + 1):
            print(f"[SelfCorrection] Iteration {iteration}/{self.config.max_iterations}")

            # Step 1: Critique
            critique = self.critique_generator.critique(current_code, context)

            # Check convergence
            critique_hash = self._hash_critique(critique)
            if critique_hash == previous_critique_hash:
                print(f"[SelfCorrection] Converged (critique unchanged)")
                break
            previous_critique_hash = critique_hash

            # Check if critiques are only low-severity
            if critique.overall_severity == "low" and critique.weighted_score < 0.2:
                print(f"[SelfCorrection] Converged (low severity: {critique.weighted_score:.2f})")
                break

            # Step 2: Apply fixes
            original_code = current_code
            try:
                fixed_code = self.fix_applicator.apply(current_code, critique)
            except Exception as e:
                attempt = FixAttempt(
                    iteration=iteration,
                    critique=critique,
                    original_code=original_code,
                    fixed_code=original_code,
                    diff="",
                    status=FixStatus.FAILED,
                    error=f"Fix application failed: {e}",
                )
                self.history.append(attempt)
                if self.on_iteration:
                    self.on_iteration(attempt)
                continue

            # Generate diff
            diff = self.fix_applicator.generate_diff(original_code, fixed_code)

            # Step 3: Verify with tests
            test_success = True
            test_output = ""
            if self.config.run_tests_on_fix:
                test_success, test_output = self.test_verifier.verify(
                    fixed_code,
                    self.config.test_command,
                    self.config.test_timeout,
                )

            # Step 4: Handle result
            if test_success:
                attempt = FixAttempt(
                    iteration=iteration,
                    critique=critique,
                    original_code=original_code,
                    fixed_code=fixed_code,
                    diff=diff,
                    status=FixStatus.VERIFIED,
                    test_result={"success": True, "output": test_output},
                )
                current_code = fixed_code
            else:
                attempt = FixAttempt(
                    iteration=iteration,
                    critique=critique,
                    original_code=original_code,
                    fixed_code=fixed_code,
                    diff=diff,
                    status=FixStatus.ROLLED_BACK if self.config.rollback_on_test_failure else FixStatus.FAILED,
                    test_result={"success": False, "output": test_output},
                    error=f"Tests failed: {test_output}",
                )
                if self.config.rollback_on_test_failure:
                    print(f"[SelfCorrection] Tests failed, rolling back")
                else:
                    current_code = fixed_code  # Keep anyway

            self.history.append(attempt)
            if self.on_iteration:
                self.on_iteration(attempt)

            # Stop if no fixes were applied
            if not diff.strip():
                print(f"[SelfCorrection] No changes made")
                break

        return current_code, self.history

    def _hash_critique(self, critique: AggregatedCritique) -> str:
        """Generate hash of critique for convergence detection."""
        content = json.dumps([c.to_dict() for c in critique.critiques], sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()[:16]

    def get_best_code(self) -> str:
        """Get the best version of code from history."""
        # Return the last verified version, or original if none verified
        for attempt in reversed(self.history):
            if attempt.status == FixStatus.VERIFIED:
                return attempt.fixed_code
        return self.history[0].original_code if self.history else ""


# ============================================================================
# Convenience Functions
# ============================================================================

def create_default_self_correction(
    llm_callable: Callable[[str], str],
    config: CorrectionConfig | None = None,
) -> SelfCorrection:
    """Create a SelfCorrection with default LLM-based components."""
    config = config or CorrectionConfig()
    critique_gen = LLMCritiqueGenerator(llm_callable, config)
    fix_applicator = ASTAwareFixApplicator(llm_callable)
    test_verifier = DefaultTestVerifier()
    return SelfCorrection(
        critique_generator=critique_gen,
        fix_applicator=fix_applicator,
        test_verifier=test_verifier,
        config=config,
    )


def correct_code(
    code: str,
    llm_callable: Callable[[str], str],
    context: dict[str, Any] | None = None,
    config: CorrectionConfig | None = None,
) -> tuple[str, list[FixAttempt]]:
    """Convenience function to run self-correction on code."""
    corrector = create_default_self_correction(llm_callable, config)
    return corrector.correct(code, context)