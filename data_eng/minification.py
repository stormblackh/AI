"""
P14-T2: Code Minification

AST-preserving, reversible minification for Python, JavaScript/TypeScript, JSON, YAML.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import yaml

try:
    import esprima
    ESPRIMA_AVAILABLE = True
except ImportError:
    ESPRIMA_AVAILABLE = False


class Language(Enum):
    """Supported languages for minification."""
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JSON = "json"
    YAML = "yaml"


@dataclass
class MinificationMap:
    """Mapping information for reversible minification."""
    # For Python: maps minified names -> original names
    name_mapping: dict[str, str] = field(default_factory=dict)
    # For all: original source lines for reference
    original_lines: list[str] = field(default_factory=list)
    # Whitespace/format info for restoration
    format_info: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize map to JSON."""
        return json.dumps({
            "name_mapping": self.name_mapping,
            "original_lines": self.original_lines,
            "format_info": self.format_info,
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> MinificationMap:
        """Deserialize map from JSON."""
        data = json.loads(json_str)
        return cls(
            name_mapping=data.get("name_mapping", {}),
            original_lines=data.get("original_lines", []),
            format_info=data.get("format_info", {}),
        )


class PythonMinifier(ast.NodeTransformer):
    """AST-based Python minifier with reversible name mangling."""

    def __init__(self):
        self.name_counter = 0
        self.name_mapping: dict[str, str] = {}  # minified -> original
        self.reverse_mapping: dict[str, str] = {}  # original -> minified
        self.preserved_names: set[str] = {
            # Builtins and common names to preserve
            "print", "len", "str", "int", "float", "bool", "list", "dict", "set", "tuple",
            "range", "enumerate", "zip", "map", "filter", "sum", "min", "max", "abs",
            "open", "input", "isinstance", "issubclass", "hasattr", "getattr", "setattr",
            "super", "property", "classmethod", "staticmethod", "object", "type", "Exception",
            "ValueError", "TypeError", "KeyError", "IndexError", "AttributeError", "RuntimeError",
            "__init__", "__str__", "__repr__", "__len__", "__getitem__", "__setitem__",
            "__iter__", "__next__", "__enter__", "__exit__", "__call__", "__name__",
            "__module__", "__qualname__", "__annotations__", "__doc__", "__file__",
            "main", "if", "__name__", "__main__",
        }

    def _get_minified_name(self, original: str) -> str:
        """Generate a short minified name."""
        if original in self.reverse_mapping:
            return self.reverse_mapping[original]

        # Skip if it's a preserved name
        if original in self.preserved_names:
            return original

        # Generate short name: _a, _b, _c... _aa, _ab...
        def gen_name(n: int) -> str:
            if n < 26:
                return f"_{chr(ord('a') + n)}"
            else:
                return f"_{chr(ord('a') + (n // 26) - 1)}{chr(ord('a') + (n % 26))}"

        minified = gen_name(self.name_counter)
        while minified in self.name_mapping:
            self.name_counter += 1
            minified = gen_name(self.name_counter)

        self.name_counter += 1
        self.name_mapping[minified] = original
        self.reverse_mapping[original] = minified
        return minified

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.name = self._get_minified_name(node.name)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.name = self._get_minified_name(node.name)
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.name = self._get_minified_name(node.name)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if isinstance(node.ctx, (ast.Store, ast.Param)):
            node.id = self._get_minified_name(node.id)
        elif isinstance(node.ctx, ast.Load):
            if node.id in self.reverse_mapping:
                node.id = self.reverse_mapping[node.id]
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.arg = self._get_minified_name(node.arg)
        return node


class CodeMinifier:
    """
    AST-preserving, reversible code minifier.

    Supports: Python, JavaScript/TypeScript, JSON, YAML
    """

    def __init__(self):
        self._python_minifier = PythonMinifier()

    def minify(self, code: str, lang: Language | str) -> tuple[str, MinificationMap]:
        """
        Minify code and return minified code + restoration map.

        Args:
            code: Source code to minify
            lang: Target language

        Returns:
            Tuple of (minified_code, minification_map)
        """
        if isinstance(lang, str):
            lang = Language(lang.lower())

        if lang == Language.PYTHON:
            return self._minify_python(code)
        elif lang in (Language.JAVASCRIPT, Language.TYPESCRIPT):
            return self._minify_js_ts(code, lang)
        elif lang == Language.JSON:
            return self._minify_json(code)
        elif lang == Language.YAML:
            return self._minify_yaml(code)
        else:
            raise ValueError(f"Unsupported language: {lang}")

    def _minify_python(self, code: str) -> tuple[str, MinificationMap]:
        """Minify Python code using AST."""
        # Parse and store original lines
        original_lines = code.splitlines(keepends=True)

        # Parse AST
        tree = ast.parse(code)

        # Apply minifier
        minifier = PythonMinifier()
        minified_tree = minifier.visit(tree)
        ast.fix_missing_locations(minified_tree)

        # Generate minified code
        minified = ast.unparse(minified_tree)

        # Create map
        minification_map = MinificationMap(
            name_mapping=minifier.name_mapping,
            original_lines=original_lines,
            format_info={"type": "python", "has_type_hints": self._has_type_hints(tree)},
        )

        return minified, minification_map

    def _has_type_hints(self, tree: ast.AST) -> bool:
        """Check if code has type hints."""
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.returns or any(arg.annotation for arg in node.args.args):
                    return True
            elif isinstance(node, ast.AnnAssign):
                return True
        return False

    def _minify_js_ts(self, code: str, lang: Language) -> tuple[str, MinificationMap]:
        """Minify JavaScript/TypeScript using esprima + escodegen."""
        if not ESPRIMA_AVAILABLE:
            # Fallback: basic whitespace removal
            return self._basic_js_minify(code), MinificationMap(
                format_info={"type": lang.value, "fallback": True}
            )

        try:
            import escodegen
        except ImportError:
            return self._basic_js_minify(code), MinificationMap(
                format_info={"type": lang.value, "fallback": True}
            )

        original_lines = code.splitlines(keepends=True)

        # Parse
        ast_tree = esprima.parseModule(code, {
            "jsx": True,
            "typescript": lang == Language.TYPESCRIPT,
            "range": True,
            "loc": True,
        })

        # Generate minified
        minified = escodegen.generate(ast_tree, {
            "format": {
                "compact": True,
                "semicolons": True,
                "parentheses": False,
            }
        })

        minification_map = MinificationMap(
            original_lines=original_lines,
            format_info={"type": lang.value, "fallback": False},
        )

        return minified, minification_map

    def _basic_js_minify(self, code: str) -> str:
        """Basic JS minification: remove comments, extra whitespace."""
        # Remove single-line comments
        code = re.sub(r"//.*$", "", code, flags=re.MULTILINE)
        # Remove multi-line comments
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        # Collapse whitespace
        code = re.sub(r"\s+", " ", code)
        # Remove spaces around operators
        code = re.sub(r"\s*([=+\-*/%,<>!&|^~?:;{}()\[\]])\s*", r"\1", code)
        return code.strip()

    def _minify_json(self, code: str) -> tuple[str, MinificationMap]:
        """Minify JSON: compact representation."""
        original_lines = code.splitlines(keepends=True)
        parsed = json.loads(code)
        minified = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)

        minification_map = MinificationMap(
            original_lines=original_lines,
            format_info={"type": "json"},
        )

        return minified, minification_map

    def _minify_yaml(self, code: str) -> tuple[str, MinificationMap]:
        """Minify YAML: compact flow style."""
        original_lines = code.splitlines(keepends=True)
        parsed = yaml.safe_load(code)
        minified = yaml.dump(parsed, default_flow_style=True, allow_unicode=True, sort_keys=False)

        minification_map = MinificationMap(
            original_lines=original_lines,
            format_info={"type": "yaml"},
        )

        return minified, minification_map

    def restore(self, minified: str, minification_map: MinificationMap) -> str:
        """
        Restore original code from minified version and map.

        Note: For Python, this restores names but not exact formatting.
        For JSON/YAML, it returns the original parsed structure.
        """
        fmt = minification_map.format_info.get("type", "unknown")

        if fmt == "python":
            return self._restore_python(minified, minification_map)
        elif fmt in ("javascript", "typescript"):
            return self._restore_js_ts(minified, minification_map)
        elif fmt == "json":
            return self._restore_json(minified, minification_map)
        elif fmt == "yaml":
            return self._restore_yaml(minified, minification_map)
        else:
            # Fallback: return original lines joined
            return "".join(minification_map.original_lines)

    def _restore_python(self, minified: str, minification_map: MinificationMap) -> str:
        """Restore Python code by reversing name mapping."""
        # Parse minified
        tree = ast.parse(minified)

        # Build reverse mapping (minified -> original)
        reverse_map = minification_map.name_mapping

        class NameRestorer(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.Name:
                if node.id in reverse_map:
                    node.id = reverse_map[node.id]
                return node

            def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
                if node.name in reverse_map:
                    node.name = reverse_map[node.name]
                return self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
                if node.name in reverse_map:
                    node.name = reverse_map[node.name]
                return self.generic_visit(node)

            def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
                if node.name in reverse_map:
                    node.name = reverse_map[node.name]
                return self.generic_visit(node)

            def visit_arg(self, node: ast.arg) -> ast.arg:
                if node.arg in reverse_map:
                    node.arg = reverse_map[node.arg]
                return node

        restorer = NameRestorer()
        restored_tree = restorer.visit(tree)
        ast.fix_missing_locations(restored_tree)

        return ast.unparse(restored_tree)

    def _restore_js_ts(self, minified: str, minification_map: MinificationMap) -> str:
        """Restore JS/TS - returns original if available, else formatted minified."""
        if minification_map.original_lines:
            return "".join(minification_map.original_lines)
        # Try to pretty-print
        if ESPRIMA_AVAILABLE:
            try:
                import escodegen
                ast_tree = esprima.parseModule(minified)
                return escodegen.generate(ast_tree, {"format": {"indent": {"style": "  "}}})
            except Exception:
                pass
        return minified

    def _restore_json(self, minified: str, minification_map: MinificationMap) -> str:
        """Restore JSON - pretty print."""
        if minification_map.original_lines:
            return "".join(minification_map.original_lines)
        parsed = json.loads(minified)
        return json.dumps(parsed, indent=2, ensure_ascii=False)

    def _restore_yaml(self, minified: str, minification_map: MinificationMap) -> str:
        """Restore YAML - pretty print."""
        if minification_map.original_lines:
            return "".join(minification_map.original_lines)
        parsed = yaml.safe_load(minified)
        return yaml.dump(parsed, default_flow_style=False, allow_unicode=True, sort_keys=False)


def minify(code: str, lang: Language | str) -> tuple[str, MinificationMap]:
    """
    Convenience function for minification.

    Args:
        code: Source code
        lang: Language

    Returns:
        Tuple of (minified_code, minification_map)
    """
    minifier = CodeMinifier()
    return minifier.minify(code, lang)


def restore(minified: str, minification_map: MinificationMap) -> str:
    """
    Convenience function for restoration.

    Args:
        minified: Minified code
        minification_map: Map from minification

    Returns:
        Restored code
    """
    minifier = CodeMinifier()
    return minifier.restore(minified, minification_map)