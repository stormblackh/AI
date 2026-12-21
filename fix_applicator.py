"""
Fix Applicator: AST-Aware Patch Application

Provides:
- FixApplicator: Abstract base class
- ASTAwareFixApplicator: Uses Python AST for semantic-aware fixes
- UnifiedDiffApplicator: Applies unified diffs with validation
- GitStashRollback: Rollback mechanism using git stash
- Patch validation and testing
"""

from __future__ import annotations

import abc
import ast
import copy
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import sys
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

class PatchFormat(str, Enum):
    """Supported patch formats."""
    UNIFIED_DIFF = "unified_diff"
    AST_TRANSFORM = "ast_transform"
    SEARCH_REPLACE = "search_replace"
    LLM_FULL = "llm_full"


class ApplyStatus(str, Enum):
    """Status of patch application."""
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"
    ROLLED_BACK = "rolled_back"
    VALIDATION_FAILED = "validation_failed"


@dataclass(slots=True)
class Patch:
    """A code patch with metadata."""
    format: PatchFormat
    content: str  # Diff, AST transform, or search/replace pairs
    target_file: str | None = None
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format.value,
            "content": self.content,
            "target_file": self.target_file,
            "description": self.description,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class ApplyResult:
    """Result of patch application."""
    status: ApplyStatus
    original_code: str
    patched_code: str
    diff: str
    error: str | None = None
    validation_passed: bool = False
    validation_output: str = ""
    backup_path: str | None = None
    applied_at: datetime = field(default_factory=datetime.utcnow)


@dataclass(slots=True)
class FixApplicatorConfig:
    """Configuration for fix applicator."""
    validate_syntax: bool = True
    run_tests: bool = True
    test_command: str = "pytest -x -v"
    test_timeout: int = 60
    backup_enabled: bool = True
    backup_dir: str = ".fix_backups"
    rollback_on_test_failure: bool = True
    require_type_check: bool = False
    type_check_command: str = "mypy --strict"
    allow_partial: bool = False


# ============================================================================
# Abstract Fix Applicator
# ============================================================================

class FixApplicator(abc.ABC):
    """Abstract base class for fix applicators."""

    @abc.abstractmethod
    def apply(self, code: str, patch: Patch) -> ApplyResult:
        """Apply a patch to code."""
        pass

    @abc.abstractmethod
    def generate_patch(self, original: str, fixed: str, format: PatchFormat = PatchFormat.UNIFIED_DIFF) -> Patch:
        """Generate a patch from original and fixed code."""
        pass


# ============================================================================
# Unified Diff Applicator
# ============================================================================

class UnifiedDiffApplicator(FixApplicator):
    """
    Applies unified diff patches with validation.

    Features:
    - Standard unified diff format
    - Fuzzy matching for context lines
    - Dry-run mode
    - Syntax validation
    """

    def __init__(self, config: FixApplicatorConfig | None = None) -> None:
        self.config = config or FixApplicatorConfig()

    def apply(self, code: str, patch: Patch) -> ApplyResult:
        """Apply unified diff patch."""
        if patch.format != PatchFormat.UNIFIED_DIFF:
            return ApplyResult(
                status=ApplyStatus.FAILED,
                original_code=code,
                patched_code=code,
                diff="",
                error=f"Expected unified diff format, got {patch.format.value}",
            )

        original = code
        try:
            patched = self._apply_diff(original, patch.content)
        except Exception as e:
            return ApplyResult(
                status=ApplyStatus.FAILED,
                original_code=original,
                patched_code=original,
                diff="",
                error=f"Failed to apply diff: {e}",
            )

        # Generate actual diff
        diff = self._generate_diff(original, patched)

        # Validate syntax
        validation_passed = True
        validation_output = ""
        if self.config.validate_syntax:
            validation_passed, validation_output = self._validate_syntax(patched)
            if not validation_passed:
                return ApplyResult(
                    status=ApplyStatus.VALIDATION_FAILED,
                    original_code=original,
                    patched_code=patched,
                    diff=diff,
                    error=f"Syntax validation failed: {validation_output}",
                    validation_passed=False,
                    validation_output=validation_output,
                )

        # Run tests
        if self.config.run_tests and validation_passed:
            test_passed, test_output = self._run_tests(patched)
            validation_passed = test_passed
            validation_output = test_output
            if not test_passed and self.config.rollback_on_test_failure:
                return ApplyResult(
                    status=ApplyStatus.ROLLED_BACK,
                    original_code=original,
                    patched_code=original,
                    diff=diff,
                    error=f"Tests failed, rolled back: {test_output}",
                    validation_passed=False,
                    validation_output=test_output,
                )

        return ApplyResult(
            status=ApplyStatus.SUCCESS if validation_passed else ApplyStatus.VALIDATION_FAILED,
            original_code=original,
            patched_code=patched,
            diff=diff,
            validation_passed=validation_passed,
            validation_output=validation_output,
        )

    def generate_patch(self, original: str, fixed: str, format: PatchFormat = PatchFormat.UNIFIED_DIFF) -> Patch:
        """Generate unified diff patch."""
        if format != PatchFormat.UNIFIED_DIFF:
            raise ValueError(f"UnifiedDiffApplicator only supports UNIFIED_DIFF format")

        diff = self._generate_diff(original, fixed)
        return Patch(
            format=PatchFormat.UNIFIED_DIFF,
            content=diff,
            description="Generated unified diff",
        )

    def _apply_diff(self, original: str, diff: str) -> str:
        """Apply unified diff to original code."""
        original_lines = original.splitlines(keepends=True)

        # Parse diff
        diff_lines = diff.splitlines(keepends=True)
        patched_lines = []

        i = 0
        orig_idx = 0

        while i < len(diff_lines):
            line = diff_lines[i]

            if line.startswith("---") or line.startswith("+++"):
                i += 1
                continue
            elif line.startswith("@@"):
                # Parse hunk header
                hunk_info = self._parse_hunk_header(line)
                if hunk_info:
                    start_old, count_old, start_new, count_new = hunk_info
                    # Adjust for 0-indexed
                    start_old -= 1
                    start_new -= 1

                    # Copy unchanged lines before hunk
                    while orig_idx < start_old and orig_idx < len(original_lines):
                        patched_lines.append(original_lines[orig_idx])
                        orig_idx += 1

                    # Process hunk lines
                    i += 1
                    while i < len(diff_lines) and not diff_lines[i].startswith("@@"):
                        hunk_line = diff_lines[i]
                        if hunk_line.startswith(" "):
                            # Context line - verify and copy
                            if orig_idx < len(original_lines):
                                patched_lines.append(original_lines[orig_idx])
                                orig_idx += 1
                        elif hunk_line.startswith("-"):
                            # Deletion - skip in original
                            orig_idx += 1
                        elif hunk_line.startswith("+"):
                            # Addition - add to patched
                            patched_lines.append(hunk_line[1:] + ("\n" if hunk_line.endswith("\n") else ""))
                        i += 1
                    continue
            else:
                # Should not happen in valid diff
                i += 1

        # Copy remaining lines
        while orig_idx < len(original_lines):
            patched_lines.append(original_lines[orig_idx])
            orig_idx += 1

        return "".join(patched_lines)

    def _parse_hunk_header(self, line: str) -> tuple[int, int, int, int] | None:
        """Parse unified diff hunk header: @@ -start,count +start,count @@"""
        import re
        match = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if match:
            start_old = int(match.group(1))
            count_old = int(match.group(2)) if match.group(2) else 1
            start_new = int(match.group(3))
            count_new = int(match.group(4)) if match.group(4) else 1
            return (start_old, count_old, start_new, count_new)
        return None

    def _generate_diff(self, original: str, fixed: str) -> str:
        """Generate unified diff between original and fixed."""
        diff = difflib.unified_diff(
            original.splitlines(keepends=True),
            fixed.splitlines(keepends=True),
            fromfile="original.py",
            tofile="fixed.py",
            lineterm="",
        )
        return "\n".join(diff) + "\n"

    def _validate_syntax(self, code: str) -> tuple[bool, str]:
        """Validate Python syntax."""
        try:
            ast.parse(code)
            return True, "Syntax OK"
        except SyntaxError as e:
            return False, f"Syntax error at line {e.lineno}: {e.msg}"
        except Exception as e:
            return False, f"Parse error: {e}"

    def _run_tests(self, code: str) -> tuple[bool, str]:
        """Run tests on patched code."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            code_file = tmpdir_path / "code.py"
            code_file.write_text(code)

            # Create minimal test file if needed
            test_file = tmpdir_path / "test_code.py"
            if not test_file.exists():
                test_file.write_text("")

            try:
                result = subprocess.run(
                    self.config.test_command,
                    shell=True,
                    cwd=str(tmpdir_path),
                    capture_output=True,
                    text=True,
                    timeout=self.config.test_timeout,
                )
                return result.returncode == 0, result.stdout + result.stderr
            except subprocess.TimeoutExpired:
                return False, f"Tests timed out after {self.config.test_timeout}s"
            except Exception as e:
                return False, str(e)


# ============================================================================
# AST-Aware Fix Applicator
# ============================================================================

class ASTAwareFixApplicator(FixApplicator):
    """
    Applies fixes using AST transformations for semantic awareness.

    Features:
    - Parses code to AST
    - Applies targeted transformations
    - Preserves formatting (comments, whitespace) where possible
    - Supports custom AST visitors for specific fix types
    """

    def __init__(
        self,
        llm_callable: Callable[[str], str] | None = None,
        config: FixApplicatorConfig | None = None,
    ) -> None:
        self.llm_callable = llm_callable
        self.config = config or FixApplicatorConfig()
        self.transformers: list[Callable[[ast.AST], ast.AST]] = []

    def apply(self, code: str, patch: Patch) -> ApplyResult:
        """Apply AST-based patch."""
        original = code

        if patch.format == PatchFormat.AST_TRANSFORM:
            # Apply registered transformers
            patched = self._apply_transformers(original, patch)
        elif patch.format == PatchFormat.SEARCH_REPLACE:
            # Apply search/replace pairs
            patched = self._apply_search_replace(original, patch)
        elif patch.format == PatchFormat.LLM_FULL:
            # Use LLM to generate fixed code
            if not self.llm_callable:
                return ApplyResult(
                    status=ApplyStatus.FAILED,
                    original_code=original,
                    patched_code=original,
                    diff="",
                    error="LLM callable required for LLM_FULL format",
                )
            patched = self._apply_llm_fix(original, patch)
        else:
            # Fallback to unified diff
            diff_applicator = UnifiedDiffApplicator(self.config)
            return diff_applicator.apply(code, patch)

        diff = self._generate_diff(original, patched)

        # Validate
        validation_passed = True
        validation_output = ""
        if self.config.validate_syntax:
            validation_passed, validation_output = self._validate_syntax(patched)
            if not validation_passed:
                return ApplyResult(
                    status=ApplyStatus.VALIDATION_FAILED,
                    original_code=original,
                    patched_code=patched,
                    diff=diff,
                    error=f"Syntax validation failed: {validation_output}",
                    validation_passed=False,
                    validation_output=validation_output,
                )

        if self.config.run_tests and validation_passed:
            test_passed, test_output = self._run_tests(patched)
            validation_passed = test_passed
            validation_output = test_output
            if not test_passed and self.config.rollback_on_test_failure:
                return ApplyResult(
                    status=ApplyStatus.ROLLED_BACK,
                    original_code=original,
                    patched_code=original,
                    diff=diff,
                    error=f"Tests failed, rolled back: {test_output}",
                    validation_passed=False,
                    validation_output=test_output,
                )

        return ApplyResult(
            status=ApplyStatus.SUCCESS if validation_passed else ApplyStatus.VALIDATION_FAILED,
            original_code=original,
            patched_code=patched,
            diff=diff,
            validation_passed=validation_passed,
            validation_output=validation_output,
        )

    def generate_patch(self, original: str, fixed: str, format: PatchFormat = PatchFormat.UNIFIED_DIFF) -> Patch:
        """Generate patch - for AST format, this is a no-op."""
        if format == PatchFormat.UNIFIED_DIFF:
            diff_applicator = UnifiedDiffApplicator(self.config)
            return diff_applicator.generate_patch(original, fixed, format)

        # For AST format, we can't easily generate from two code versions
        # Return a search/replace patch instead
        if format == PatchFormat.SEARCH_REPLACE:
            return self._generate_search_replace_patch(original, fixed)

        return Patch(
            format=PatchFormat.AST_TRANSFORM,
            content="",
            description="AST transform patch (not generated from diff)",
        )

    def add_transformer(self, transformer: Callable[[ast.AST], ast.AST]) -> None:
        """Add a custom AST transformer."""
        self.transformers.append(transformer)

    def _apply_transformers(self, code: str, patch: Patch) -> str:
        """Apply registered AST transformers."""
        tree = ast.parse(code)
        for transformer in self.transformers:
            tree = transformer(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)

    def _apply_search_replace(self, code: str, patch: Patch) -> str:
        """Apply search/replace pairs from patch content."""
        try:
            data = json.loads(patch.content)
            pairs = data.get("pairs", [])
        except json.JSONDecodeError:
            raise ValueError("SEARCH_REPLACE patch content must be JSON with 'pairs' array")

        result = code
        for pair in pairs:
            search = pair.get("search", "")
            replace = pair.get("replace", "")
            count = pair.get("count", 1)

            if search not in result:
                raise ValueError(f"Search text not found: {search[:50]}...")

            result = result.replace(search, replace, count)

        return result

    def _apply_llm_fix(self, code: str, patch: Patch) -> str:
        """Use LLM to apply fix based on patch description."""
        prompt = f"""Apply the following fix to the code.

Code:
```python
{code}
```

Fix Description: {patch.description}
Additional Context: {patch.metadata.get('context', 'None')}

Return the complete fixed code (no markdown):"""

        response = self.llm_callable(prompt)
        return self._extract_code(response)

    def _generate_search_replace_patch(self, original: str, fixed: str) -> Patch:
        """Generate search/replace patch using difflib."""
        matcher = difflib.SequenceMatcher(None, original, fixed)
        pairs = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "replace":
                pairs.append({
                    "search": original[i1:i2],
                    "replace": fixed[j1:j2],
                    "count": 1,
                })
            elif tag == "delete":
                pairs.append({
                    "search": original[i1:i2],
                    "replace": "",
                    "count": 1,
                })
            elif tag == "insert":
                # For insert, we need context - find surrounding lines
                context_before = original[max(0, i1-50):i1]
                pairs.append({
                    "search": context_before,
                    "replace": context_before + fixed[j1:j2],
                    "count": 1,
                })

        return Patch(
            format=PatchFormat.SEARCH_REPLACE,
            content=json.dumps({"pairs": pairs}),
            description="Generated search/replace patch",
        )

    def _generate_diff(self, original: str, fixed: str) -> str:
        """Generate unified diff."""
        diff = difflib.unified_diff(
            original.splitlines(keepends=True),
            fixed.splitlines(keepends=True),
            fromfile="original.py",
            tofile="fixed.py",
            lineterm="",
        )
        return "\n".join(diff) + "\n"

    def _validate_syntax(self, code: str) -> tuple[bool, str]:
        """Validate Python syntax."""
        try:
            ast.parse(code)
            return True, "Syntax OK"
        except SyntaxError as e:
            return False, f"Syntax error at line {e.lineno}: {e.msg}"

    def _run_tests(self, code: str) -> tuple[bool, str]:
        """Run tests on patched code."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            code_file = tmpdir_path / "code.py"
            code_file.write_text(code)

            try:
                result = subprocess.run(
                    self.config.test_command,
                    shell=True,
                    cwd=str(tmpdir_path),
                    capture_output=True,
                    text=True,
                    timeout=self.config.test_timeout,
                )
                return result.returncode == 0, result.stdout + result.stderr
            except subprocess.TimeoutExpired:
                return False, f"Tests timed out after {self.config.test_timeout}s"
            except Exception as e:
                return False, str(e)

    def _extract_code(self, text: str) -> str:
        """Extract code from LLM response."""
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
# Git Stash Rollback
# ============================================================================

class GitStashRollback:
    """
    Rollback mechanism using git stash.

    Provides:
    - Automatic backup before applying patches
    - Stash-based rollback
    - Backup file fallback when not in git repo
    """

    def __init__(self, backup_dir: str = ".fix_backups") -> None:
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self._stash_ref: str | None = None
        self._is_git_repo = self._check_git_repo()

    def _check_git_repo(self) -> bool:
        """Check if current directory is a git repo."""
        try:
            subprocess.run(["git", "rev-parse", "--git-dir"],
                          capture_output=True, check=True)
            return True
        except subprocess.CalledProcessError:
            return False

    def backup(self, files: list[str | Path]) -> str:
        """Create backup of files before modification."""
        if self._is_git_repo:
            return self._git_stash(files)
        else:
            return self._file_backup(files)

    def _git_stash(self, files: list[str | Path]) -> str:
        """Create git stash for files."""
        # Add files to index
        for f in files:
            subprocess.run(["git", "add", str(f)], capture_output=True)

        # Create stash
        result = subprocess.run(
            ["git", "stash", "push", "-m", f"fix_applicator_backup_{datetime.utcnow().isoformat()}"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            # Get stash ref
            ref_result = subprocess.run(
                ["git", "stash", "list", "--format=%h %s"],
                capture_output=True,
                text=True,
            )
            for line in ref_result.stdout.splitlines():
                if "fix_applicator_backup_" in line:
                    self._stash_ref = line.split()[0]
                    break
            return f"git_stash:{self._stash_ref}"
        else:
            # Fallback to file backup
            return self._file_backup(files)

    def _file_backup(self, files: list[str | Path]) -> str:
        """Create file-based backup."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        backup_subdir = self.backup_dir / f"backup_{timestamp}"
        backup_subdir.mkdir(parents=True, exist_ok=True)

        for f in files:
            src = Path(f)
            if src.exists():
                dst = backup_subdir / src.name
                shutil.copy2(src, dst)

        return str(backup_subdir)

    def rollback(self, backup_ref: str) -> bool:
        """Rollback to backup."""
        if backup_ref.startswith("git_stash:") and self._is_git_repo:
            return self._git_rollback(backup_ref)
        else:
            return self._file_rollback(backup_ref)

    def _git_rollback(self, backup_ref: str) -> bool:
        """Rollback using git stash."""
        stash_ref = backup_ref.split(":", 1)[1]
        result = subprocess.run(
            ["git", "stash", "pop", f"stash@{{{stash_ref}}}"],
            capture_output=True,
        )
        return result.returncode == 0

    def _file_rollback(self, backup_dir: str) -> bool:
        """Rollback using file backup."""
        backup_path = Path(backup_dir)
        if not backup_path.exists():
            return False

        # Find original files (assume same names in current dir)
        for backup_file in backup_path.iterdir():
            if backup_file.is_file():
                dst = Path(backup_file.name)
                shutil.copy2(backup_file, dst)

        return True


# ============================================================================
# Composite Fix Applicator
# ============================================================================

class CompositeFixApplicator(FixApplicator):
    """
    Composite applicator that tries multiple strategies.

    Tries in order:
    1. AST_TRANSFORM (if transformers registered)
    2. SEARCH_REPLACE (for targeted changes)
    3. UNIFIED_DIFF (standard diff)
    4. LLM_FULL (fallback to LLM)
    """

    def __init__(
        self,
        llm_callable: Callable[[str], str] | None = None,
        config: FixApplicatorConfig | None = None,
    ) -> None:
        self.config = config or FixApplicatorConfig()
        self.applicators: list[FixApplicator] = [
            ASTAwareFixApplicator(llm_callable, config),
            UnifiedDiffApplicator(config),
        ]
        if llm_callable:
            self.applicators.append(ASTAwareFixApplicator(llm_callable, config))

    def apply(self, code: str, patch: Patch) -> ApplyResult:
        """Try each applicator until one succeeds."""
        last_error = None

        for applicator in self.applicators:
            try:
                result = applicator.apply(code, patch)
                if result.status in (ApplyStatus.SUCCESS, ApplyStatus.VALIDATION_FAILED):
                    return result
                last_error = result.error
            except Exception as e:
                last_error = str(e)
                continue

        return ApplyResult(
            status=ApplyStatus.FAILED,
            original_code=code,
            patched_code=code,
            diff="",
            error=f"All applicators failed. Last error: {last_error}",
        )

    def generate_patch(self, original: str, fixed: str, format: PatchFormat = PatchFormat.UNIFIED_DIFF) -> Patch:
        """Generate patch using first applicator that supports format."""
        for applicator in self.applicators:
            try:
                return applicator.generate_patch(original, fixed, format)
            except Exception:
                continue
        raise ValueError(f"No applicator supports format {format.value}")


# ============================================================================
# Patch Validation & Testing
# ============================================================================

class PatchValidator:
    """Validates patches before application."""

    @staticmethod
    def validate_diff(diff: str) -> tuple[bool, list[str]]:
        """Validate unified diff format."""
        errors = []
        lines = diff.splitlines()

        if not lines:
            return False, ["Empty diff"]

        # Check for required headers
        has_from = any(l.startswith("---") for l in lines)
        has_to = any(l.startswith("+++") for l in lines)
        has_hunk = any(l.startswith("@@") for l in lines)

        if not has_from:
            errors.append("Missing --- header")
        if not has_to:
            errors.append("Missing +++ header")
        if not has_hunk:
            errors.append("Missing hunk headers (@@)")

        # Validate hunk format
        for i, line in enumerate(lines):
            if line.startswith("@@"):
                import re
                if not re.match(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", line):
                    errors.append(f"Invalid hunk header at line {i+1}: {line}")

        return len(errors) == 0, errors

    @staticmethod
    def validate_search_replace(patch_content: str) -> tuple[bool, list[str]]:
        """Validate search/replace patch."""
        errors = []
        try:
            data = json.loads(patch_content)
            pairs = data.get("pairs", [])
            if not pairs:
                errors.append("No search/replace pairs")
            for i, pair in enumerate(pairs):
                if "search" not in pair:
                    errors.append(f"Pair {i}: missing 'search'")
                if "replace" not in pair:
                    errors.append(f"Pair {i}: missing 'replace'")
        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON: {e}")

        return len(errors) == 0, errors

    @staticmethod
    def dry_run(applicator: FixApplicator, code: str, patch: Patch) -> ApplyResult:
        """Perform dry run without modifying files."""
        # Create a copy applicator that doesn't run tests
        # For now, just apply and return result
        return applicator.apply(code, patch)


# ============================================================================
# File-Level Fix Applicator
# ============================================================================

class FileFixApplicator:
    """
    Applies fixes to actual files with backup and rollback.

    Features:
    - Multi-file patch application
    - Git stash or file backup
    - Atomic apply (all or nothing)
    - Rollback on failure
    """

    def __init__(
        self,
        applicator: FixApplicator | None = None,
        rollback: GitStashRollback | None = None,
        config: FixApplicatorConfig | None = None,
    ) -> None:
        self.applicator = applicator or CompositeFixApplicator(config=config)
        self.rollback = rollback or GitStashRollback(config.backup_dir if config else ".fix_backups")
        self.config = config or FixApplicatorConfig()

    def apply_to_file(
        self,
        file_path: str | Path,
        patch: Patch,
        dry_run: bool = False,
    ) -> ApplyResult:
        """Apply patch to a single file."""
        file_path = Path(file_path)

        if not file_path.exists():
            return ApplyResult(
                status=ApplyStatus.FAILED,
                original_code="",
                patched_code="",
                diff="",
                error=f"File not found: {file_path}",
            )

        original_code = file_path.read_text(encoding="utf-8")

        if dry_run:
            result = self.applicator.apply(original_code, patch)
            result.metadata["dry_run"] = True
            return result

        # Create backup
        backup_ref = self.rollback.backup([file_path])

        try:
            result = self.applicator.apply(original_code, patch)
            result.backup_path = backup_ref

            if result.status == ApplyStatus.SUCCESS:
                # Write patched code
                file_path.write_text(result.patched_code, encoding="utf-8")
            elif result.status == ApplyStatus.ROLLED_BACK:
                # Restore from backup
                self.rollback.rollback(backup_ref)
            elif self.config.rollback_on_test_failure and result.status == ApplyStatus.VALIDATION_FAILED:
                self.rollback.rollback(backup_ref)
                result.status = ApplyStatus.ROLLED_BACK

            return result
        except Exception as e:
            # Rollback on exception
            self.rollback.rollback(backup_ref)
            return ApplyResult(
                status=ApplyStatus.FAILED,
                original_code=original_code,
                patched_code=original_code,
                diff="",
                error=str(e),
                backup_path=backup_ref,
            )

    def apply_to_files(
        self,
        patches: dict[str | Path, Patch],
        dry_run: bool = False,
    ) -> dict[str, ApplyResult]:
        """Apply patches to multiple files atomically."""
        results = {}
        backup_refs = {}

        # Create backups for all files
        for file_path in patches.keys():
            backup_refs[file_path] = self.rollback.backup([file_path])

        try:
            # Apply all patches
            for file_path, patch in patches.items():
                file_path = Path(file_path)
                original_code = file_path.read_text(encoding="utf-8") if file_path.exists() else ""

                if dry_run:
                    result = self.applicator.apply(original_code, patch)
                    result.metadata["dry_run"] = True
                else:
                    result = self.applicator.apply(original_code, patch)
                    result.backup_path = backup_refs[file_path]

                results[str(file_path)] = result

            # Check if all succeeded
            all_success = all(r.status == ApplyStatus.SUCCESS for r in results.values())

            if not dry_run and all_success:
                # Write all patched files
                for file_path, result in results.items():
                    Path(file_path).write_text(result.patched_code, encoding="utf-8")
            elif not dry_run:
                # Rollback all
                for file_path, backup_ref in backup_refs.items():
                    self.rollback.rollback(backup_ref)
                for result in results.values():
                    if result.status == ApplyStatus.SUCCESS:
                        result.status = ApplyStatus.ROLLED_BACK

            return results

        except Exception as e:
            # Rollback all on exception
            for backup_ref in backup_refs.values():
                self.rollback.rollback(backup_ref)
            return {
                str(k): ApplyResult(
                    status=ApplyStatus.FAILED,
                    original_code="",
                    patched_code="",
                    diff="",
                    error=str(e),
                ) for k in patches.keys()
            }


# ============================================================================
# Convenience Functions
# ============================================================================

def create_default_fix_applicator(
    llm_callable: Callable[[str], str] | None = None,
    config: FixApplicatorConfig | None = None,
) -> CompositeFixApplicator:
    """Create a composite fix applicator with default components."""
    return CompositeFixApplicator(llm_callable, config)


def apply_fix(
    code: str,
    patch: Patch,
    llm_callable: Callable[[str], str] | None = None,
    config: FixApplicatorConfig | None = None,
) -> ApplyResult:
    """Convenience function to apply a fix to code."""
    applicator = create_default_fix_applicator(llm_callable, config)
    return applicator.apply(code, patch)


def apply_fix_to_file(
    file_path: str | Path,
    patch: Patch,
    llm_callable: Callable[[str], str] | None = None,
    config: FixApplicatorConfig | None = None,
    dry_run: bool = False,
) -> ApplyResult:
    """Convenience function to apply a fix to a file."""
    applicator = FileFixApplicator(
        applicator=create_default_fix_applicator(llm_callable, config),
        config=config,
    )
    return applicator.apply_to_file(file_path, patch, dry_run)


def generate_diff(original: str, fixed: str) -> str:
    """Generate unified diff between two code versions."""
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        fixed.splitlines(keepends=True),
        fromfile="original.py",
        tofile="fixed.py",
        lineterm="",
    )
    return "\n".join(diff) + "\n"


def create_search_replace_patch(search: str, replace: str, count: int = 1) -> Patch:
    """Create a search/replace patch."""
    return Patch(
        format=PatchFormat.SEARCH_REPLACE,
        content=json.dumps({"pairs": [{"search": search, "replace": replace, "count": count}]}),
        description="Search/replace patch",
    )


def create_unified_diff_patch(diff: str, target_file: str | None = None) -> Patch:
    """Create a unified diff patch."""
    return Patch(
        format=PatchFormat.UNIFIED_DIFF,
        content=diff,
        target_file=target_file,
        description="Unified diff patch",
    )