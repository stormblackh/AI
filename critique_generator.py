"""
Critique Generator: Multi-Perspective Code Critique

Provides:
- CritiqueGenerator: Base class for generating critiques
- Perspective-specific critique generators
- Weighted critique aggregation
- Integration with self-correction loop
"""

from __future__ import annotations

import abc
import json
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional

# Re-export enums from self_correction for convenience
from self_correction import CritiquePerspective, Critique, AggregatedCritique


# ============================================================================
# Perspective-Specific Prompts
# ============================================================================

PERSPECTIVE_PROMPTS: dict[CritiquePerspective, str] = {
    CritiquePerspective.CORRECTNESS: """You are a senior software engineer performing a correctness review.

Analyze the code for:
1. **Logic Errors**: Off-by-one, incorrect conditions, wrong algorithms
2. **Edge Cases**: Empty inputs, None/null handling, boundary values, overflow
3. **Type Safety**: Type mismatches, missing annotations, incorrect casts
4. **Exception Handling**: Uncaught exceptions, bare except, incorrect exception types
5. **Return Values**: Wrong return types, missing returns, inconsistent returns
6. **Concurrency**: Race conditions, deadlocks, improper locking
7. **Resource Management**: Leaks (files, connections, memory), improper cleanup

For each issue, provide:
- Severity: critical/high/medium/low
- Location: file:line or function/class name
- Message: Clear description of the problem
- Suggestion: Specific fix with code example if helpful
- Confidence: 0.0-1.0""",

    CritiquePerspective.SECURITY: """You are a security engineer performing a security audit.

Analyze the code for:
1. **Injection Vulnerabilities**: SQL injection, command injection, LDAP injection, XPath injection
2. **Path Traversal**: Directory traversal, file inclusion, archive slip
3. **Authentication/Authorization**: Weak auth, missing authz, privilege escalation
4. **Cryptography**: Weak algorithms, hardcoded keys, improper key management, IV reuse
5. **Input Validation**: Missing validation, insufficient sanitization, XSS, CSRF
6. **Secrets Management**: Hardcoded passwords, API keys, tokens, certificates
7. **Information Disclosure**: Error messages, stack traces, debug endpoints, logging
8. **Insecure Defaults**: Default passwords, open permissions, disabled security features
9. **Supply Chain**: Unpinned dependencies, typosquatting, malicious packages
10. **OWASP Top 10**: All relevant categories

For each issue, provide:
- Severity: critical/high/medium/low (CVSS-aligned)
- Location: file:line or function/class name
- Message: Clear description with CWE reference if applicable
- Suggestion: Specific remediation
- Confidence: 0.0-1.0""",

    CritiquePerspective.PERFORMANCE: """You are a performance engineer analyzing code for optimization opportunities.

Analyze the code for:
1. **Algorithmic Complexity**: O(n²) vs O(n log n), unnecessary nested loops
2. **Data Structures**: Wrong choice (list vs set vs dict), missing indexing
3. **I/O Operations**: Blocking I/O in async, N+1 queries, unbatched requests
4. **Memory**: Leaks, excessive allocations, large object retention, gc pressure
5. **Caching**: Missing memoization, redundant computations, cache invalidation
6. **Concurrency**: Thread contention, lock contention, improper pool sizing
7. **Database**: Missing indexes, full table scans, inefficient queries, connection pooling
8. **Network**: Uncompressed responses, missing keep-alive, chatty protocols
9. **Profiling Hotspots**: Functions that would benefit from optimization

For each issue, provide:
- Severity: high/medium/low (based on impact)
- Location: file:line or function/class name
- Message: Description with complexity analysis
- Suggestion: Specific optimization with expected improvement
- Confidence: 0.0-1.0""",

    CritiquePerspective.STYLE: """You are a code quality engineer enforcing style guides and conventions.

Analyze the code for:
1. **PEP 8 / Style Guide**: Naming, spacing, line length, imports organization
2. **Type Hints**: Missing annotations, incorrect types, overly broad types (Any)
3. **Documentation**: Missing docstrings, incomplete docstrings, outdated comments
4. **Code Organization**: Import order, module structure, circular imports
5. **Complexity**: High cyclomatic complexity, deep nesting, long functions
6. **Naming**: Descriptive names, consistent conventions, no abbreviations
7. **Dead Code**: Unused imports, variables, functions, unreachable code
8. **Magic Values**: Hardcoded strings/numbers that should be constants
9. **Error Messages**: Clear, actionable error messages
10. **Formatting**: Consistent with black/ruff/prettier

For each issue, provide:
- Severity: medium/low (style issues rarely critical)
- Location: file:line or function/class name
- Message: Specific style violation
- Suggestion: Corrected code snippet
- Confidence: 0.0-1.0""",

    CritiquePerspective.MAINTAINABILITY: """You are a software architect assessing long-term maintainability.

Analyze the code for:
1. **SOLID Principles**: SRP, OCP, LSP, ISP, DIP violations
2. **Coupling/Cohesion**: High coupling, low cohesion, god classes
3. **Abstraction Levels**: Leaky abstractions, missing abstractions, over-abstraction
4. **Duplication**: DRY violations, copy-paste code, template patterns
5. **Testability**: Hard to test, tight coupling to externals, missing seams
6. **Configuration**: Hardcoded values, missing configuration, env handling
7. **Error Handling**: Consistent error strategy, proper error context, retry logic
8. **Observability**: Logging, metrics, tracing, health checks
9. **Technical Debt**: FIXME/TODO comments, deprecated APIs, migration needs
10. **Architecture**: Layer violations, circular dependencies, module boundaries

For each issue, provide:
- Severity: high/medium/low (architectural issues tend toward high)
- Location: file:line or module/class name
- Message: Architectural concern with long-term impact
- Suggestion: Refactoring direction or pattern to apply
- Confidence: 0.0-1.0""",
}


# ============================================================================
# Perspective Weights (Default)
# ============================================================================

DEFAULT_PERSPECTIVE_WEIGHTS: dict[CritiquePerspective, float] = {
    CritiquePerspective.CORRECTNESS: 1.0,
    CritiquePerspective.SECURITY: 1.0,
    CritiquePerspective.PERFORMANCE: 0.8,
    CritiquePerspective.STYLE: 0.4,
    CritiquePerspective.MAINTAINABILITY: 0.7,
}

SEVERITY_SCORES: dict[str, float] = {
    "critical": 1.0,
    "high": 0.7,
    "medium": 0.4,
    "low": 0.1,
}


# ============================================================================
# Critique Generator Classes
# ============================================================================

class CritiqueGenerator(abc.ABC):
    """Abstract base class for critique generators."""

    @abc.abstractmethod
    def generate(self, code: str, context: dict[str, Any] | None = None) -> AggregatedCritique:
        """Generate critique for the given code."""
        pass

    def generate_single_perspective(
        self,
        code: str,
        perspective: CritiquePerspective,
        context: dict[str, Any] | None = None,
    ) -> list[Critique]:
        """Generate critique for a single perspective."""
        aggregated = self.generate(code, context)
        return [c for c in aggregated.critiques if c.perspective == perspective]


class LLMCritiqueGenerator(CritiqueGenerator):
    """
    LLM-based multi-perspective critique generator.

    Generates critiques from multiple perspectives and aggregates them
    with configurable weights.
    """

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        perspectives: list[CritiquePerspective] | None = None,
        perspective_weights: dict[CritiquePerspective, float] | None = None,
        custom_prompts: dict[CritiquePerspective, str] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        self.llm_callable = llm_callable
        self.perspectives = perspectives or list(CritiquePerspective)
        self.perspective_weights = perspective_weights or DEFAULT_PERSPECTIVE_WEIGHTS.copy()
        self.custom_prompts = custom_prompts or {}
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.temperature = temperature

    def _default_system_prompt(self) -> str:
        return """You are an expert code reviewer. Provide thorough, specific, and actionable critiques.
Return critiques as a JSON array. Be precise about locations and suggestions."""

    def generate(self, code: str, context: dict[str, Any] | None = None) -> AggregatedCritique:
        """Generate multi-perspective critique."""
        all_critiques = []

        for perspective in self.perspectives:
            critiques = self._generate_perspective(perspective, code, context)
            all_critiques.extend(critiques)

        return self._aggregate(all_critiques)

    def _generate_perspective(
        self,
        perspective: CritiquePerspective,
        code: str,
        context: dict[str, Any] | None,
    ) -> list[Critique]:
        """Generate critique for a single perspective."""
        prompt = self._build_prompt(perspective, code, context)
        response = self.llm_callable(prompt)
        return self._parse_response(response, perspective)

    def _build_prompt(
        self,
        perspective: CritiquePerspective,
        code: str,
        context: dict[str, Any] | None,
    ) -> str:
        """Build prompt for a specific perspective."""
        perspective_prompt = self.custom_prompts.get(perspective, PERSPECTIVE_PROMPTS[perspective])

        return f"""{self.system_prompt}

{perspective_prompt}

Code to review:
```python
{code}
```

Context: {json.dumps(context or {}, indent=2)}

Return critiques as JSON array:
[
  {{
    "severity": "critical|high|medium|low",
    "message": "Clear description of issue",
    "location": "file.py:42 or function_name",
    "suggestion": "Specific fix with code example",
    "confidence": 0.9
  }}
]"""

    def _parse_response(self, response: str, perspective: CritiquePerspective) -> list[Critique]:
        """Parse LLM response into critiques."""
        critiques = []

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
            # Fallback: try to parse line by line
            for line in response.split("\n"):
                line = line.strip()
                if line and not line.startswith(("#", "//", "/*", "*")):
                    critiques.append(Critique(
                        perspective=perspective,
                        severity="medium",
                        message=line,
                        confidence=0.5,
                    ))

        return critiques

    def _extract_json(self, text: str) -> str:
        """Extract JSON from response."""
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
        if not critiques:
            return AggregatedCritique(
                critiques=[],
                overall_severity="low",
                summary="No issues found",
                weighted_score=0.0,
            )

        weighted_sum = 0.0
        total_weight = 0.0
        max_severity_score = 0.0
        overall_severity = "low"

        by_perspective: dict[str, list[str]] = {}

        for c in critiques:
            weight = self.perspective_weights.get(c.perspective, 0.5)
            score = SEVERITY_SCORES.get(c.severity, 0.4)
            weighted_sum += score * weight * c.confidence
            total_weight += weight

            if score > max_severity_score:
                max_severity_score = score
                overall_severity = c.severity

            by_perspective.setdefault(c.perspective.value, []).append(c.message)

        weighted_score = weighted_sum / total_weight if total_weight > 0 else 0.0

        # Generate summary
        summary_parts = []
        for persp, messages in by_perspective.items():
            summary_parts.append(f"{persp}: {len(messages)} issues")
        summary = "; ".join(summary_parts)

        return AggregatedCritique(
            critiques=critiques,
            overall_severity=overall_severity,
            summary=summary,
            weighted_score=weighted_score,
        )


class RuleBasedCritiqueGenerator(CritiqueGenerator):
    """
    Rule-based critique generator using static analysis.

    Uses AST parsing and pattern matching for fast, deterministic critiques.
    Complements LLM-based generation.
    """

    def __init__(self) -> None:
        self.rules: list[Callable[[ast.AST], list[Critique]]] = []
        self._register_default_rules()

    def _register_default_rules(self) -> None:
        """Register default static analysis rules."""
        self.rules.extend([
            self._check_bare_except,
            self._check_hardcoded_secrets,
            self._check_sql_injection_patterns,
            self._check_path_traversal,
            self._check_missing_type_hints,
            self._check_long_functions,
            self._check_unused_imports,
            self._check_todo_comments,
        ])

    def generate(self, code: str, context: dict[str, Any] | None = None) -> AggregatedCritique:
        """Generate critique using static analysis rules."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return AggregatedCritique(
                critiques=[Critique(
                    perspective=CritiquePerspective.CORRECTNESS,
                    severity="critical",
                    message=f"Syntax error: {e.msg}",
                    location=f"line {e.lineno}",
                    suggestion="Fix syntax error",
                    confidence=1.0,
                )],
                overall_severity="critical",
                summary="Syntax error prevents analysis",
                weighted_score=1.0,
            )

        all_critiques = []
        for rule in self.rules:
            try:
                critiques = rule(tree)
                all_critiques.extend(critiques)
            except Exception:
                pass  # Skip failed rules

        return self._aggregate_static(all_critiques)

    def _aggregate_static(self, critiques: list[Critique]) -> AggregatedCritique:
        """Aggregate static analysis critiques."""
        if not critiques:
            return AggregatedCritique(
                critiques=[],
                overall_severity="low",
                summary="No static analysis issues found",
                weighted_score=0.0,
            )

        # Use default weights
        weighted_sum = 0.0
        total_weight = 0.0
        max_severity = "low"
        max_score = 0.0

        by_perspective: dict[str, list[str]] = {}

        for c in critiques:
            weight = DEFAULT_PERSPECTIVE_WEIGHTS.get(c.perspective, 0.5)
            score = SEVERITY_SCORES.get(c.severity, 0.4)
            weighted_sum += score * weight  # Static analysis has high confidence
            total_weight += weight

            if score > max_score:
                max_score = score
                max_severity = c.severity

            by_perspective.setdefault(c.perspective.value, []).append(c.message)

        weighted_score = weighted_sum / total_weight if total_weight > 0 else 0.0

        summary_parts = [f"{p}: {len(m)} issues" for p, m in by_perspective.items()]

        return AggregatedCritique(
            critiques=critiques,
            overall_severity=max_severity,
            summary="; ".join(summary_parts),
            weighted_score=weighted_score,
        )

    # --- Static Analysis Rules ---

    def _check_bare_except(self, tree: ast.AST) -> list[Critique]:
        """Check for bare except clauses."""
        critiques = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                critiques.append(Critique(
                    perspective=CritiquePerspective.CORRECTNESS,
                    severity="medium",
                    message="Bare except clause catches all exceptions including KeyboardInterrupt",
                    location=f"line {node.lineno}",
                    suggestion="Use 'except Exception:' or specific exception types",
                    confidence=0.95,
                ))
        return critiques

    def _check_hardcoded_secrets(self, tree: ast.AST) -> list[Critique]:
        """Check for hardcoded secrets."""
        critiques = []
        secret_patterns = ["password", "secret", "api_key", "token", "private_key", "aws_key"]

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        name_lower = target.id.lower()
                        if any(pattern in name_lower for pattern in secret_patterns):
                            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                                if len(node.value.value) > 8:  # Likely a real secret
                                    critiques.append(Critique(
                                        perspective=CritiquePerspective.SECURITY,
                                        severity="high",
                                        message=f"Potential hardcoded secret in variable '{target.id}'",
                                        location=f"line {node.lineno}",
                                        suggestion="Use environment variables or secret manager",
                                        confidence=0.7,
                                    ))
        return critiques

    def _check_sql_injection_patterns(self, tree: ast.AST) -> list[Critique]:
        """Check for potential SQL injection via string formatting."""
        critiques = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check for .execute() with formatted strings
                if isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                    for arg in node.args:
                        if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mod):
                            critiques.append(Critique(
                                perspective=CritiquePerspective.SECURITY,
                                severity="high",
                                message="Potential SQL injection: string formatting in execute()",
                                location=f"line {node.lineno}",
                                suggestion="Use parameterized queries with placeholders",
                                confidence=0.8,
                            ))
                        elif isinstance(arg, ast.JoinedStr):  # f-string
                            critiques.append(Critique(
                                perspective=CritiquePerspective.SECURITY,
                                severity="high",
                                message="Potential SQL injection: f-string in execute()",
                                location=f"line {node.lineno}",
                                suggestion="Use parameterized queries with placeholders",
                                confidence=0.85,
                            ))
        return critiques

    def _check_path_traversal(self, tree: ast.AST) -> list[Critique]:
        """Check for path traversal vulnerabilities."""
        critiques = []
        dangerous_functions = ["open", "read", "write", "remove", "unlink", "mkdir", "rmdir"]

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = None
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr

                if func_name in dangerous_functions:
                    for arg in node.args:
                        if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
                            # Check for user input concatenation
                            critiques.append(Critique(
                                perspective=CritiquePerspective.SECURITY,
                                severity="medium",
                                message=f"Potential path traversal in {func_name}() with string concatenation",
                                location=f"line {node.lineno}",
                                suggestion="Use pathlib.Path with resolve() and validate input",
                                confidence=0.6,
                            ))
        return critiques

    def _check_missing_type_hints(self, tree: ast.AST) -> list[Critique]:
        """Check for missing type hints on public functions."""
        critiques = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                # Skip private/dunder methods
                if node.name.startswith("_"):
                    continue
                # Check return type
                if node.returns is None:
                    critiques.append(Critique(
                        perspective=CritiquePerspective.STYLE,
                        severity="low",
                        message=f"Public function '{node.name}' missing return type hint",
                        location=f"line {node.lineno}",
                        suggestion="Add return type annotation",
                        confidence=0.8,
                    ))
                # Check argument types
                for arg in node.args.args:
                    if arg.annotation is None and arg.arg not in ("self", "cls"):
                        critiques.append(Critique(
                            perspective=CritiquePerspective.STYLE,
                            severity="low",
                            message=f"Function '{node.name}' argument '{arg.arg}' missing type hint",
                            location=f"line {node.lineno}",
                            suggestion="Add type annotation for argument",
                            confidence=0.8,
                        ))
        return critiques

    def _check_long_functions(self, tree: ast.AST) -> list[Critique]:
        """Check for functions that are too long."""
        critiques = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                # Count lines (rough estimate)
                if hasattr(node, 'end_lineno') and node.end_lineno:
                    length = node.end_lineno - node.lineno
                    if length > 50:
                        critiques.append(Critique(
                            perspective=CritiquePerspective.MAINTAINABILITY,
                            severity="medium",
                            message=f"Function '{node.name}' is {length} lines long (consider splitting)",
                            location=f"line {node.lineno}",
                            suggestion="Extract smaller functions or classes",
                            confidence=0.7,
                        ))
        return critiques

    def _check_unused_imports(self, tree: ast.AST) -> list[Critique]:
        """Check for unused imports."""
        critiques = []
        imported_names = set()
        used_names = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name)
            elif isinstance(node, ast.Name):
                used_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                used_names.add(node.attr)

        # Simple heuristic: imported but not used as name or attribute
        for name in imported_names:
            if name not in used_names:
                critiques.append(Critique(
                    perspective=CritiquePerspective.STYLE,
                    severity="low",
                    message=f"Potentially unused import: {name}",
                    location="imports",
                    suggestion="Remove if truly unused",
                    confidence=0.5,
                ))
        return critiques

    def _check_todo_comments(self, tree: ast.AST) -> list[Critique]:
        """Check for TODO/FIXME comments indicating technical debt."""
        critiques = []
        # This is a simplified check - real implementation would need tokenize
        # For now, we skip this as it requires source text access
        return critiques


class CompositeCritiqueGenerator(CritiqueGenerator):
    """
    Composite generator that combines multiple critique generators.

    Runs multiple generators and merges their critiques with deduplication.
    """

    def __init__(
        self,
        generators: list[CritiqueGenerator],
        deduplicate: bool = True,
        similarity_threshold: float = 0.8,
    ) -> None:
        self.generators = generators
        self.deduplicate = deduplicate
        self.similarity_threshold = similarity_threshold

    def generate(self, code: str, context: dict[str, Any] | None = None) -> AggregatedCritique:
        """Generate critique from all generators and merge."""
        all_critiques = []

        for generator in self.generators:
            try:
                result = generator.generate(code, context)
                all_critiques.extend(result.critiques)
            except Exception as e:
                # Add error as critique
                all_critiques.append(Critique(
                    perspective=CritiquePerspective.CORRECTNESS,
                    severity="low",
                    message=f"Generator {generator.__class__.__name__} failed: {e}",
                    confidence=0.1,
                ))

        if self.deduplicate:
            all_critiques = self._deduplicate(all_critiques)

        return self._aggregate_combined(all_critiques)

    def _deduplicate(self, critiques: list[Critique]) -> list[Critique]:
        """Remove duplicate critiques based on message similarity."""
        unique = []
        for c in critiques:
            is_duplicate = False
            for u in unique:
                if (c.perspective == u.perspective and
                    c.location == u.location and
                    self._similarity(c.message, u.message) > self.similarity_threshold):
                    is_duplicate = True
                    # Keep higher confidence
                    if c.confidence > u.confidence:
                        unique.remove(u)
                        unique.append(c)
                    break
            if not is_duplicate:
                unique.append(c)
        return unique

    def _similarity(self, a: str, b: str) -> float:
        """Calculate string similarity."""
        return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()

    def _aggregate_combined(self, critiques: list[Critique]) -> AggregatedCritique:
        """Aggregate with combined weights."""
        # Use default weights for aggregation
        return LLMCritiqueGenerator(lambda _: "")._aggregate(critiques)


# ============================================================================
# Critique Utilities
# ============================================================================

def format_critique(critique: AggregatedCritique, verbose: bool = False) -> str:
    """Format critique for display."""
    lines = [
        f"=== Critique Summary ===",
        f"Overall Severity: {critique.overall_severity.upper()}",
        f"Weighted Score: {critique.weighted_score:.2f}",
        f"Summary: {critique.summary}",
        f"",
    ]

    by_perspective: dict[str, list[Critique]] = {}
    for c in critique.critiques:
        by_perspective.setdefault(c.perspective.value, []).append(c)

    for perspective, critiques in by_perspective.items():
        lines.append(f"--- {perspective.upper()} ({len(critiques)} issues) ---")
        for c in critiques:
            lines.append(f"  [{c.severity.upper()}] {c.message}")
            if c.location:
                lines.append(f"    Location: {c.location}")
            if c.suggestion and verbose:
                lines.append(f"    Suggestion: {c.suggestion}")
            lines.append(f"    Confidence: {c.confidence:.0%}")
        lines.append("")

    return "\n".join(lines)


def filter_critiques(
    critique: AggregatedCritique,
    min_severity: str = "low",
    perspectives: list[CritiquePerspective] | None = None,
) -> AggregatedCritique:
    """Filter critiques by severity and perspective."""
    severity_order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    min_level = severity_order.get(min_severity, 0)

    filtered = [
        c for c in critique.critiques
        if severity_order.get(c.severity, 0) >= min_level
        and (perspectives is None or c.perspective in perspectives)
    ]

    # Re-aggregate
    return LLMCritiqueGenerator(lambda _: "")._aggregate(filtered)


def critique_to_dict(critique: AggregatedCritique) -> dict[str, Any]:
    """Convert critique to dictionary for serialization."""
    return critique.to_dict()


def critique_from_dict(data: dict[str, Any]) -> AggregatedCritique:
    """Create critique from dictionary."""
    critiques = [Critique(**c) for c in data.get("critiques", [])]
    return AggregatedCritique(
        critiques=critiques,
        overall_severity=data.get("overall_severity", "low"),
        summary=data.get("summary", ""),
        weighted_score=data.get("weighted_score", 0.0),
    )


# ============================================================================
# Convenience Functions
# ============================================================================

def create_default_critique_generator(
    llm_callable: Callable[[str], str],
    include_static: bool = True,
    **kwargs,
) -> CompositeCritiqueGenerator:
    """Create a composite generator with LLM and optional static analysis."""
    generators: list[CritiqueGenerator] = [
        LLMCritiqueGenerator(llm_callable, **kwargs),
    ]
    if include_static:
        generators.append(RuleBasedCritiqueGenerator())
    return CompositeCritiqueGenerator(generators)


def quick_critique(
    code: str,
    llm_callable: Callable[[str], str],
    perspective: CritiquePerspective = CritiquePerspective.CORRECTNESS,
) -> list[Critique]:
    """Quick single-perspective critique."""
    generator = LLMCritiqueGenerator(llm_callable, perspectives=[perspective])
    result = generator.generate(code)
    return [c for c in result.critiques if c.perspective == perspective]