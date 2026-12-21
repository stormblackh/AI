"""
Unified Diff Editor with AST-aware editing capabilities.
Supports Python, JavaScript, TypeScript, Rust, and Go via tree-sitter.
"""

import re
import difflib
import subprocess
import tempfile
import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
from enum import Enum

try:
    import tree_sitter
    from tree_sitter import Language, Parser
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

try:
    import tree_sitter_python
    import tree_sitter_javascript
    import tree_sitter_typescript
    import tree_sitter_rust
    import tree_sitter_go
    TREE_SITTER_LANGS_AVAILABLE = True
except ImportError:
    TREE_SITTER_LANGS_AVAILABLE = False


class LanguageType(Enum):
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    RUST = "rust"
    GO = "go"
    UNKNOWN = "unknown"


@dataclass
class DiffHunk:
    """Represents a single hunk in a unified diff."""
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: List[str]
    
    @property
    def header(self) -> str:
        return f"@@ -{self.old_start},{self.old_count} +{self.new_start},{self.new_count} @@"


@dataclass
class UnifiedDiff:
    """Represents a complete unified diff."""
    old_file: str
    new_file: str
    hunks: List[DiffHunk] = field(default_factory=list)
    
    def to_string(self) -> str:
        lines = [
            f"--- {self.old_file}",
            f"+++ {self.new_file}"
        ]
        for hunk in self.hunks:
            lines.append(hunk.header)
            lines.extend(hunk.lines)
        return "\n".join(lines) + "\n"


@dataclass
class EditResult:
    """Result of an edit operation."""
    success: bool
    new_code: str
    error: Optional[str] = None
    ast_valid: bool = True
    ast_errors: List[str] = field(default_factory=list)


class TreeSitterManager:
    """Manages tree-sitter parsers for different languages."""
    
    _parsers: Dict[LanguageType, Parser] = {}
    _languages: Dict[LanguageType, Language] = {}
    _initialized = False
    
    @classmethod
    def initialize(cls):
        """Initialize tree-sitter parsers for supported languages."""
        if cls._initialized or not TREE_SITTER_AVAILABLE or not TREE_SITTER_LANGS_AVAILABLE:
            return
        
        lang_map = {
            LanguageType.PYTHON: tree_sitter_python.language(),
            LanguageType.JAVASCRIPT: tree_sitter_javascript.language(),
            LanguageType.TYPESCRIPT: tree_sitter_typescript.language_typescript(),
            LanguageType.RUST: tree_sitter_rust.language(),
            LanguageType.GO: tree_sitter_go.language(),
        }
        
        for lang_type, lang in lang_map.items():
            try:
                parser = Parser(Language(lang))
                cls._parsers[lang_type] = parser
                cls._languages[lang_type] = Language(lang)
            except Exception:
                pass
        
        cls._initialized = True
    
    @classmethod
    def get_parser(cls, lang_type: LanguageType) -> Optional[Parser]:
        cls.initialize()
        return cls._parsers.get(lang_type)
    
    @classmethod
    def get_language(cls, lang_type: LanguageType) -> Optional[Language]:
        cls.initialize()
        return cls._languages.get(lang_type)
    
    @classmethod
    def is_supported(cls, lang_type: LanguageType) -> bool:
        cls.initialize()
        return lang_type in cls._parsers


def detect_language(file_path: str, code: str = "") -> LanguageType:
    """Detect language from file extension or code content."""
    ext = Path(file_path).suffix.lower()
    
    ext_map = {
        ".py": LanguageType.PYTHON,
        ".js": LanguageType.JAVASCRIPT,
        ".jsx": LanguageType.JAVASCRIPT,
        ".ts": LanguageType.TYPESCRIPT,
        ".tsx": LanguageType.TYPESCRIPT,
        ".rs": LanguageType.RUST,
        ".go": LanguageType.GO,
    }
    
    if ext in ext_map:
        return ext_map[ext]
    
    # Fallback: try to detect from code content
    if code:
        if re.search(r"^\s*def\s+\w+\s*\(", code, re.MULTILINE) or \
           re.search(r"^\s*class\s+\w+[:\(]", code, re.MULTILINE) or \
           re.search(r"import\s+\w+", code):
            return LanguageType.PYTHON
        elif re.search(r"function\s+\w+\s*\(", code) or \
             re.search(r"const\s+\w+\s*=", code) or \
             re.search(r"import\s+.*\s+from\s+['\"]", code):
            return LanguageType.JAVASCRIPT
        elif re.search(r"interface\s+\w+", code) or \
             re.search(r"type\s+\w+\s*=", code) or \
             re.search(r":\s*\w+\[\]", code):
            return LanguageType.TYPESCRIPT
        elif re.search(r"fn\s+\w+\s*\(", code) or \
             re.search(r"use\s+\w+::", code) or \
             re.search(r"struct\s+\w+", code):
            return LanguageType.RUST
        elif re.search(r"func\s+\w+\s*\(", code) or \
             re.search(r"package\s+\w+", code) or \
             re.search(r"import\s+\(", code):
            return LanguageType.GO
    
    return LanguageType.UNKNOWN


def validate_syntax(code: str, lang_type: LanguageType) -> Tuple[bool, List[str]]:
    """Validate code syntax using tree-sitter."""
    if lang_type == LanguageType.UNKNOWN:
        return True, []
    
    if not TreeSitterManager.is_supported(lang_type):
        # Fallback to basic syntax check
        return _basic_syntax_check(code, lang_type)
    
    parser = TreeSitterManager.get_parser(lang_type)
    if not parser:
        return True, []
    
    try:
        tree = parser.parse(code.encode("utf-8"))
        root = tree.root_node
        
        errors = []
        def collect_errors(node):
            if node.type == "ERROR":
                errors.append(f"Syntax error at line {node.start_point[0] + 1}, "
                            f"column {node.start_point[1] + 1}")
            for child in node.children:
                collect_errors(child)
        
        collect_errors(root)
        return len(errors) == 0, errors
    except Exception as e:
        return False, [f"Parse error: {str(e)}"]


def _basic_syntax_check(code: str, lang_type: LanguageType) -> Tuple[bool, List[str]]:
    """Basic syntax validation without tree-sitter."""
    errors = []
    
    if lang_type == LanguageType.PYTHON:
        try:
            compile(code, "<string>", "exec")
        except SyntaxError as e:
            errors.append(f"Syntax error at line {e.lineno}: {e.msg}")
    elif lang_type in (LanguageType.JAVASCRIPT, LanguageType.TYPESCRIPT):
        # Try node --check
        try:
            result = subprocess.run(
                ["node", "--check", "-"],
                input=code.encode(),
                capture_output=True,
                timeout=5
            )
            if result.returncode != 0:
                errors.append(result.stderr.decode().strip())
        except (subprocess.SubprocessError, FileNotFoundError):
            pass
    elif lang_type == LanguageType.RUST:
        # Try rustc --check
        pass
    elif lang_type == LanguageType.GO:
        # Try go build
        pass
    
    return len(errors) == 0, errors


def parse_unified_diff(diff_text: str) -> UnifiedDiff:
    """Parse a unified diff string into a UnifiedDiff object."""
    lines = diff_text.strip().split("\n")
    
    if len(lines) < 2:
        raise ValueError("Invalid diff: too few lines")
    
    # Parse file headers
    old_file_match = re.match(r"^--- (.+)$", lines[0])
    new_file_match = re.match(r"^\+\+\+ (.+)$", lines[1])
    
    old_file = old_file_match.group(1) if old_file_match else ""
    new_file = new_file_match.group(1) if new_file_match else ""
    
    diff = UnifiedDiff(old_file=old_file, new_file=new_file)
    
    i = 2
    while i < len(lines):
        line = lines[i]
        
        # Parse hunk header
        hunk_match = re.match(r"^@@ -(\d+),?(\d*) \+(\d+),?(\d*) @@", line)
        if not hunk_match:
            i += 1
            continue
        
        old_start = int(hunk_match.group(1))
        old_count = int(hunk_match.group(2)) if hunk_match.group(2) else 1
        new_start = int(hunk_match.group(3))
        new_count = int(hunk_match.group(4)) if hunk_match.group(4) else 1
        
        hunk_lines = []
        i += 1
        while i < len(lines) and not lines[i].startswith("@@"):
            hunk_lines.append(lines[i])
            i += 1
        
        hunk = DiffHunk(
            old_start=old_start,
            old_count=old_count,
            new_start=new_start,
            new_count=new_count,
            lines=hunk_lines
        )
        diff.hunks.append(hunk)
    
    return diff


def apply_unified_diff(code: str, diff: UnifiedDiff) -> str:
    """Apply a unified diff to source code."""
    old_lines = code.split("\n")
    new_lines = []
    
    old_idx = 0
    
    for hunk in diff.hunks:
        # Copy unchanged lines before this hunk
        while old_idx < hunk.old_start - 1 and old_idx < len(old_lines):
            new_lines.append(old_lines[old_idx])
            old_idx += 1
        
        # Process hunk lines
        for line in hunk.lines:
            if line.startswith(" "):
                # Context line - should match
                if old_idx < len(old_lines):
                    new_lines.append(old_lines[old_idx])
                    old_idx += 1
            elif line.startswith("-"):
                # Deleted line - skip in new
                old_idx += 1
            elif line.startswith("+"):
                # Added line
                new_lines.append(line[1:])
            elif line.startswith("\\"):
                # No newline at end of file marker
                pass
    
    # Copy remaining lines
    while old_idx < len(old_lines):
        new_lines.append(old_lines[old_idx])
        old_idx += 1
    
    return "\n".join(new_lines)


def search_replace(code: str, old_str: str, new_str: str, replace_all: bool = False) -> Tuple[str, int]:
    """Perform exact string search and replace."""
    count = 0
    
    if replace_all:
        new_code = code.replace(old_str, new_str)
        count = code.count(old_str)
    else:
        idx = code.find(old_str)
        if idx == -1:
            raise ValueError(f"Search string not found: {old_str[:50]}...")
        new_code = code[:idx] + new_str + code[idx + len(old_str):]
        count = 1
    
    return new_code, count


def generate_unified_diff(old_code: str, new_code: str, 
                         old_file: str = "old", new_file: str = "new",
                         context_lines: int = 3) -> UnifiedDiff:
    """Generate a unified diff between two code strings."""
    old_lines = old_code.split("\n")
    new_lines = new_code.split("\n")
    
    diff = UnifiedDiff(old_file=old_file, new_file=new_file)
    
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        
        # Build hunk with context
        hunk_old_start = max(1, i1 - context_lines + 1)
        hunk_old_end = min(len(old_lines), i2 + context_lines)
        hunk_new_start = max(1, j1 - context_lines + 1)
        hunk_new_end = min(len(new_lines), j2 + context_lines)
        
        hunk_lines = []
        
        # Add context before
        for k in range(hunk_old_start - 1, i1):
            if k < len(old_lines):
                hunk_lines.append(" " + old_lines[k])
        
        # Add changes
        if tag in ("delete", "replace"):
            for k in range(i1, i2):
                if k < len(old_lines):
                    hunk_lines.append("-" + old_lines[k])
        
        if tag in ("insert", "replace"):
            for k in range(j1, j2):
                if k < len(new_lines):
                    hunk_lines.append("+" + new_lines[k])
        
        # Add context after
        for k in range(i2, hunk_old_end):
            if k < len(old_lines):
                hunk_lines.append(" " + old_lines[k])
        
        if hunk_lines:
            hunk = DiffHunk(
                old_start=hunk_old_start,
                old_count=hunk_old_end - hunk_old_start + 1,
                new_start=hunk_new_start,
                new_count=hunk_new_end - hunk_new_start + 1,
                lines=hunk_lines
            )
            diff.hunks.append(hunk)
    
    return diff


class DiffEditor:
    """
    Unified diff editor with AST-aware validation.
    
    Supports:
    - Applying unified diffs
    - Search/replace editing
    - AST-aware syntax validation (Python, JS, TS, Rust, Go)
    - Diff generation
    """
    
    def __init__(self, validate_ast: bool = True):
        self.validate_ast = validate_ast
        TreeSitterManager.initialize()
    
    def apply_diff(self, code: str, diff: UnifiedDiff, 
                   file_path: str = "", lang_type: Optional[LanguageType] = None) -> EditResult:
        """Apply a unified diff to code with optional AST validation."""
        try:
            new_code = apply_unified_diff(code, diff)
            
            # Validate syntax if requested
            ast_valid = True
            ast_errors = []
            
            if self.validate_ast:
                if lang_type is None:
                    lang_type = detect_language(file_path, new_code)
                
                ast_valid, ast_errors = validate_syntax(new_code, lang_type)
            
            return EditResult(
                success=True,
                new_code=new_code,
                ast_valid=ast_valid,
                ast_errors=ast_errors
            )
        except Exception as e:
            return EditResult(
                success=False,
                new_code=code,
                error=str(e)
            )
    
    def apply_diff_text(self, code: str, diff_text: str,
                        file_path: str = "", lang_type: Optional[LanguageType] = None) -> EditResult:
        """Apply a unified diff from text string."""
        try:
            diff = parse_unified_diff(diff_text)
            return self.apply_diff(code, diff, file_path, lang_type)
        except Exception as e:
            return EditResult(
                success=False,
                new_code=code,
                error=f"Failed to parse diff: {str(e)}"
            )
    
    def search_replace(self, code: str, old_str: str, new_str: str,
                       replace_all: bool = False,
                       file_path: str = "", lang_type: Optional[LanguageType] = None) -> EditResult:
        """Perform exact search and replace with AST validation."""
        try:
            new_code, count = search_replace(code, old_str, new_str, replace_all)
            
            if count == 0:
                return EditResult(
                    success=False,
                    new_code=code,
                    error="Search string not found"
                )
            
            # Validate syntax if requested
            ast_valid = True
            ast_errors = []
            
            if self.validate_ast:
                if lang_type is None:
                    lang_type = detect_language(file_path, new_code)
                
                ast_valid, ast_errors = validate_syntax(new_code, lang_type)
            
            return EditResult(
                success=True,
                new_code=new_code,
                ast_valid=ast_valid,
                ast_errors=ast_errors
            )
        except Exception as e:
            return EditResult(
                success=False,
                new_code=code,
                error=str(e)
            )
    
    def generate_diff(self, old_code: str, new_code: str,
                      old_file: str = "old", new_file: str = "new") -> UnifiedDiff:
        """Generate a unified diff between two code versions."""
        return generate_unified_diff(old_code, new_code, old_file, new_file)
    
    def generate_diff_text(self, old_code: str, new_code: str,
                           old_file: str = "old", new_file: str = "new") -> str:
        """Generate a unified diff as text string."""
        diff = self.generate_diff(old_code, new_code, old_file, new_file)
        return diff.to_string()


# Convenience functions
def apply_diff(code: str, diff: UnifiedDiff, validate_ast: bool = True) -> EditResult:
    """Apply a unified diff (convenience function)."""
    editor = DiffEditor(validate_ast=validate_ast)
    return editor.apply_diff(code, diff)


def apply_diff_text(code: str, diff_text: str, validate_ast: bool = True) -> EditResult:
    """Apply a unified diff from text (convenience function)."""
    editor = DiffEditor(validate_ast=validate_ast)
    return editor.apply_diff_text(code, diff_text)


def search_replace_code(code: str, old_str: str, new_str: str, 
                        replace_all: bool = False, validate_ast: bool = True) -> EditResult:
    """Search and replace code (convenience function)."""
    editor = DiffEditor(validate_ast=validate_ast)
    return editor.search_replace(code, old_str, new_str, replace_all)


def generate_diff(old_code: str, new_code: str) -> str:
    """Generate unified diff text (convenience function)."""
    editor = DiffEditor()
    return editor.generate_diff_text(old_code, new_code)


if __name__ == "__main__":
    # Simple test
    old_code = """def hello():
    print("Hello, World!")

def goodbye():
    print("Goodbye!")
"""
    
    new_code = """def hello():
    print("Hello, World!")
    print("Welcome!")

def goodbye():
    print("Goodbye!")
"""
    
    editor = DiffEditor()
    diff = editor.generate_diff(old_code, new_code)
    print("Generated diff:")
    print(diff.to_string())
    
    result = editor.apply_diff(old_code, diff)
    print("\nApplied diff successfully:", result.success)
    print("AST valid:", result.ast_valid)
    print("\nNew code:")
    print(result.new_code)