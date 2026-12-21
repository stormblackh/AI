"""
Repository Map Generator using tree-sitter.
Extracts symbols, dependencies, call graphs, and entry points from code repositories.
"""

import os
import json
import hashlib
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Set, Optional, Any, Callable
from pathlib import Path
from enum import Enum
from collections import defaultdict
import threading
import time

try:
    import tree_sitter
    from tree_sitter import Language, Parser, Node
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


class SymbolKind(Enum):
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    INTERFACE = "interface"
    STRUCT = "struct"
    ENUM = "enum"
    TRAIT = "trait"
    IMPL = "impl"
    CONSTANT = "constant"
    VARIABLE = "variable"
    MODULE = "module"
    IMPORT = "import"
    EXPORT = "export"


class EdgeType(Enum):
    CALLS = "calls"
    IMPORTS = "imports"
    EXTENDS = "extends"
    IMPLEMENTS = "implements"
    USES = "uses"
    DEFINES = "defines"
    CONTAINS = "contains"


@dataclass
class Symbol:
    """Represents a code symbol (function, class, variable, etc.)."""
    name: str
    kind: SymbolKind
    file_path: str
    line_start: int
    line_end: int
    column_start: int = 0
    column_end: int = 0
    signature: str = ""
    docstring: str = ""
    parent: Optional[str] = None  # Parent symbol name (e.g., class for method)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def qualified_name(self) -> str:
        """Fully qualified name including parent."""
        if self.parent:
            return f"{self.parent}.{self.name}"
        return self.name
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "column_start": self.column_start,
            "column_end": self.column_end,
            "signature": self.signature,
            "docstring": self.docstring,
            "parent": self.parent,
            "metadata": self.metadata,
            "qualified_name": self.qualified_name
        }


@dataclass
class Edge:
    """Represents a relationship between symbols."""
    source: str  # Qualified name of source symbol
    target: str  # Qualified name of target symbol
    edge_type: EdgeType
    file_path: str
    line: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type.value,
            "file_path": self.file_path,
            "line": self.line,
            "metadata": self.metadata
        }


@dataclass
class FileInfo:
    """Information about a source file."""
    path: str
    language: str
    symbols: List[Symbol] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    exports: List[str] = field(default_factory=list)
    hash: str = ""
    size: int = 0
    mtime: float = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "language": self.language,
            "symbols": [s.to_dict() for s in self.symbols],
            "imports": self.imports,
            "exports": self.exports,
            "hash": self.hash,
            "size": self.size,
            "mtime": self.mtime
        }


@dataclass
class RepoMap:
    """Complete repository map with symbols, edges, and entry points."""
    files: Dict[str, FileInfo] = field(default_factory=dict)
    symbols: Dict[str, Symbol] = field(default_factory=dict)  # qualified_name -> Symbol
    edges: List[Edge] = field(default_factory=list)
    entry_points: List[str] = field(default_factory=list)  # Qualified names
    call_graph: Dict[str, List[str]] = field(default_factory=dict)  # caller -> [callees]
    reverse_call_graph: Dict[str, List[str]] = field(default_factory=dict)  # callee -> [callers]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "files": {k: v.to_dict() for k, v in self.files.items()},
            "symbols": {k: v.to_dict() for k, v in self.symbols.items()},
            "edges": [e.to_dict() for e in self.edges],
            "entry_points": self.entry_points,
            "call_graph": self.call_graph,
            "reverse_call_graph": self.reverse_call_graph,
            "metadata": self.metadata
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
    
    @classmethod
    def from_json(cls, json_str: str) -> "RepoMap":
        data = json.loads(json_str)
        repo_map = cls()
        
        # Reconstruct files
        for path, file_data in data.get("files", {}).items():
            file_info = FileInfo(
                path=file_data["path"],
                language=file_data["language"],
                imports=file_data.get("imports", []),
                exports=file_data.get("exports", []),
                hash=file_data.get("hash", ""),
                size=file_data.get("size", 0),
                mtime=file_data.get("mtime", 0)
            )
            file_info.symbols = [Symbol(**s) for s in file_data.get("symbols", [])]
            repo_map.files[path] = file_info
        
        # Reconstruct symbols
        for name, sym_data in data.get("symbols", {}).items():
            repo_map.symbols[name] = Symbol(**sym_data)
        
        # Reconstruct edges
        repo_map.edges = [Edge(**e) for e in data.get("edges", [])]
        
        # Reconstruct graphs
        repo_map.entry_points = data.get("entry_points", [])
        repo_map.call_graph = data.get("call_graph", {})
        repo_map.reverse_call_graph = data.get("reverse_call_graph", {})
        repo_map.metadata = data.get("metadata", {})
        
        return repo_map


class TreeSitterManager:
    """Manages tree-sitter parsers for different languages."""
    
    _parsers: Dict[str, Parser] = {}
    _languages: Dict[str, Language] = {}
    _initialized = False
    _lock = threading.Lock()
    
    LANGUAGE_CONFIGS = {
        "python": {
            "extensions": [".py"],
            "module": "tree_sitter_python",
            "lang_attr": "language",
        },
        "javascript": {
            "extensions": [".js", ".jsx", ".mjs", ".cjs"],
            "module": "tree_sitter_javascript",
            "lang_attr": "language",
        },
        "typescript": {
            "extensions": [".ts", ".tsx"],
            "module": "tree_sitter_typescript",
            "lang_attr": "language_typescript",
        },
        "rust": {
            "extensions": [".rs"],
            "module": "tree_sitter_rust",
            "lang_attr": "language",
        },
        "go": {
            "extensions": [".go"],
            "module": "tree_sitter_go",
            "lang_attr": "language",
        },
    }
    
    @classmethod
    def initialize(cls):
        """Initialize tree-sitter parsers for supported languages."""
        with cls._lock:
            if cls._initialized or not TREE_SITTER_AVAILABLE or not TREE_SITTER_LANGS_AVAILABLE:
                return
            
            for lang_name, config in cls.LANGUAGE_CONFIGS.items():
                try:
                    module = __import__(config["module"])
                    lang_fn = getattr(module, config["lang_attr"])
                    lang = Language(lang_fn())
                    parser = Parser(lang)
                    cls._parsers[lang_name] = parser
                    cls._languages[lang_name] = lang
                except Exception as e:
                    print(f"Warning: Failed to initialize {lang_name} parser: {e}")
            
            cls._initialized = True
    
    @classmethod
    def get_parser(cls, language: str) -> Optional[Parser]:
        cls.initialize()
        return cls._parsers.get(language)
    
    @classmethod
    def get_language(cls, language: str) -> Optional[Language]:
        cls.initialize()
        return cls._languages.get(language)
    
    @classmethod
    def detect_language(cls, file_path: str) -> Optional[str]:
        cls.initialize()
        ext = Path(file_path).suffix.lower()
        for lang_name, config in cls.LANGUAGE_CONFIGS.items():
            if ext in config["extensions"]:
                return lang_name
        return None
    
    @classmethod
    def is_supported(cls, language: str) -> bool:
        cls.initialize()
        return language in cls._parsers


# Query patterns for different languages
QUERIES = {
    "python": {
        "functions": """
            (function_definition
                name: (identifier) @name
                parameters: (parameters) @params
                body: (block) @body) @function
        """,
        "classes": """
            (class_definition
                name: (identifier) @name
                body: (block) @body) @class
        """,
        "methods": """
            (function_definition
                name: (identifier) @name
                parameters: (parameters) @params
                body: (block) @body) @method
        """,
        "imports": """
            (import_statement
                name: (dotted_name) @name) @import
            (import_from_statement
                module_name: (dotted_name) @name) @import
        """,
        "calls": """
            (call
                function: (identifier) @name
                arguments: (argument_list) @args) @call
        """,
        "decorators": """
            (decorator
                name: (identifier) @name) @decorator
        """
    },
    "javascript": {
        "functions": """
            (function_declaration
                name: (identifier) @name
                parameters: (formal_parameters) @params
                body: (statement_block) @body) @function
            (arrow_function
                parameters: (formal_parameters) @params
                body: (statement_block) @body) @function
        """,
        "classes": """
            (class_declaration
                name: (identifier) @name
                body: (class_body) @body) @class
        """,
        "methods": """
            (method_definition
                name: (property_identifier) @name
                parameters: (formal_parameters) @params
                body: (statement_block) @body) @method
        """,
        "imports": """
            (import_statement
                source: (string) @source) @import
            (import_specifier
                name: (identifier) @name) @import_spec
        """,
        "calls": """
            (call_expression
                function: (identifier) @name
                arguments: (arguments) @args) @call
        """,
        "exports": """
            (export_statement
                declaration: (_) @decl) @export
        """
    },
    "typescript": {
        "functions": """
            (function_declaration
                name: (identifier) @name
                type_parameters: (type_parameters)? @type_params
                parameters: (formal_parameters) @params
                return_type: (type_annotation)? @return_type
                body: (statement_block) @body) @function
        """,
        "classes": """
            (class_declaration
                name: (type_identifier) @name
                type_parameters: (type_parameters)? @type_params
                heritage: (class_heritage)? @heritage
                body: (class_body) @body) @class
        """,
        "interfaces": """
            (interface_declaration
                name: (type_identifier) @name
                type_parameters: (type_parameters)? @type_params
                heritage: (extends_type_clause)? @heritage
                body: (interface_body) @body) @interface
        """,
        "imports": """
            (import_statement
                source: (string) @source) @import
        """,
        "calls": """
            (call_expression
                function: (identifier) @name
                arguments: (arguments) @args) @call
        """
    },
    "rust": {
        "functions": """
            (function_item
                name: (identifier) @name
                parameters: (parameters) @params
                return_type: (type)? @return_type
                body: (block) @body) @function
        """,
        "structs": """
            (struct_item
                name: (type_identifier) @name
                fields: (field_declaration_list) @fields) @struct
        """,
        "enums": """
            (enum_item
                name: (type_identifier) @name
                variants: (enum_variants) @variants) @enum
        """,
        "traits": """
            (trait_item
                name: (type_identifier) @name
                body: (trait_body) @body) @trait
        """,
        "impls": """
            (impl_item
                trait: (type_identifier)? @trait
                type: (type_identifier) @type
                body: (impl_body) @body) @impl
        """,
        "imports": """
            (use_declaration
                argument: (use_tree) @tree) @import
        """,
        "calls": """
            (call_expression
                function: (identifier) @name
                arguments: (arguments) @args) @call
        """
    },
    "go": {
        "functions": """
            (function_declaration
                name: (identifier) @name
                parameters: (parameter_list) @params
                result: (parameter_list)? @result
                body: (block) @body) @function
        """,
        "methods": """
            (method_declaration
                receiver: (parameter_list) @receiver
                name: (identifier) @name
                parameters: (parameter_list) @params
                result: (parameter_list)? @result
                body: (block) @body) @method
        """,
        "structs": """
            (type_declaration
                (type_spec
                    name: (type_identifier) @name
                    type: (struct_type) @struct)) @struct_decl
        """,
        "interfaces": """
            (type_declaration
                (type_spec
                    name: (type_identifier) @name
                    type: (interface_type) @interface)) @interface_decl
        """,
        "imports": """
            (import_declaration
                (import_spec
                    path: (interpreted_string_literal) @path)) @import
        """,
        "calls": """
            (call_expression
                function: (identifier) @name
                arguments: (argument_list) @args) @call
        """
    }
}


class RepoMapBuilder:
    """Builds repository map from source files."""
    
    def __init__(self, root_path: str, exclude_patterns: Optional[List[str]] = None):
        self.root_path = Path(root_path).resolve()
        self.exclude_patterns = exclude_patterns or [
            "**/__pycache__/**",
            "**/.git/**",
            "**/node_modules/**",
            "**/target/**",
            "**/build/**",
            "**/dist/**",
            "**/*.pyc",
            "**/*.min.js",
        ]
        self.repo_map = RepoMap()
        self._file_hashes: Dict[str, str] = {}
    
    def _should_exclude(self, path: Path) -> bool:
        """Check if path should be excluded."""
        rel_path = path.relative_to(self.root_path)
        for pattern in self.exclude_patterns:
            if rel_path.match(pattern):
                return True
        return False
    
    def _compute_hash(self, content: str) -> str:
        """Compute SHA256 hash of content."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _get_node_text(self, node: Node, source: bytes) -> str:
        """Get text content of a node."""
        return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
    
    def _extract_signature(self, node: Node, source: bytes, language: str) -> str:
        """Extract function/method signature."""
        try:
            if language == "python":
                # Get from def to colon
                start = node.start_byte
                end = source.find(b":", start)
                if end != -1:
                    return source[start:end+1].decode("utf-8", errors="replace")
            elif language in ("javascript", "typescript"):
                # Get function signature
                start = node.start_byte
                end = source.find(b"{", start)
                if end != -1:
                    return source[start:end].decode("utf-8", errors="replace").strip()
            elif language == "rust":
                start = node.start_byte
                end = source.find(b"{", start)
                if end != -1:
                    return source[start:end].decode("utf-8", errors="replace").strip()
            elif language == "go":
                start = node.start_byte
                end = source.find(b"{", start)
                if end != -1:
                    return source[start:end].decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        return ""
    
    def _extract_docstring(self, node: Node, source: bytes, language: str) -> str:
        """Extract docstring/comment for a node."""
        try:
            if language == "python":
                # Look for string literal as first statement in body
                for child in node.children:
                    if child.type == "block":
                        for stmt in child.children:
                            if stmt.type == "expression_statement":
                                for expr_child in stmt.children:
                                    if expr_child.type == "string":
                                        return self._get_node_text(expr_child, source).strip('"\'')
            elif language in ("javascript", "typescript"):
                # Look for JSDoc comment before function
                prev = node.prev_sibling
                if prev and prev.type == "comment":
                    return self._get_node_text(prev, source).strip()
            elif language == "rust":
                # Look for doc comment before item
                prev = node.prev_sibling
                while prev and prev.type in ("line_comment", "block_comment"):
                    text = self._get_node_text(prev, source)
                    if text.startswith("///") or text.startswith("//!"):
                        return text.strip()
                    prev = prev.prev_sibling
            elif language == "go":
                # Look for comment before declaration
                prev = node.prev_sibling
                if prev and prev.type == "comment":
                    return self._get_node_text(prev, source).strip()
        except Exception:
            pass
        return ""
    
    def _parse_file(self, file_path: Path) -> Optional[FileInfo]:
        """Parse a single file and extract symbols and edges."""
        language = TreeSitterManager.detect_language(str(file_path))
        if not language or not TreeSitterManager.is_supported(language):
            return None
        
        parser = TreeSitterManager.get_parser(language)
        if not parser:
            return None
        
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return None
        
        file_hash = self._compute_hash(content)
        rel_path = str(file_path.relative_to(self.root_path))
        
        # Check if file changed
        if rel_path in self._file_hashes and self._file_hashes[rel_path] == file_hash:
            return None  # Unchanged
        
        self._file_hashes[rel_path] = file_hash
        
        source_bytes = content.encode("utf-8")
        tree = parser.parse(source_bytes)
        
        file_info = FileInfo(
            path=rel_path,
            language=language,
            hash=file_hash,
            size=len(content),
            mtime=file_path.stat().st_mtime
        )
        
        # Extract symbols using queries
        queries = QUERIES.get(language, {})
        
        # Track current class for methods
        current_class = None
        
        def visit_node(node: Node, parent_symbol: Optional[str] = None):
            nonlocal current_class
            
            # Handle class/struct/interface definitions
            if node.type in ("class_definition", "class_declaration", "struct_item", 
                           "enum_item", "trait_item", "impl_item", "interface_declaration",
                           "type_declaration"):
                name_node = None
                for child in node.children:
                    if child.type in ("identifier", "type_identifier"):
                        name_node = child
                        break
                
                if name_node:
                    name = self._get_node_text(name_node, source_bytes)
                    kind_map = {
                        "class_definition": SymbolKind.CLASS,
                        "class_declaration": SymbolKind.CLASS,
                        "struct_item": SymbolKind.STRUCT,
                        "enum_item": SymbolKind.ENUM,
                        "trait_item": SymbolKind.TRAIT,
                        "impl_item": SymbolKind.IMPL,
                        "interface_declaration": SymbolKind.INTERFACE,
                    }
                    kind = kind_map.get(node.type, SymbolKind.CLASS)
                    
                    # For Go type_declaration, check if struct or interface
                    if node.type == "type_declaration":
                        for child in node.children:
                            if child.type == "type_spec":
                                for spec_child in child.children:
                                    if spec_child.type == "struct_type":
                                        kind = SymbolKind.STRUCT
                                    elif spec_child.type == "interface_type":
                                        kind = SymbolKind.INTERFACE
                    
                    symbol = Symbol(
                        name=name,
                        kind=kind,
                        file_path=rel_path,
                        line_start=node.start_point[0] + 1,
                        line_end=node.end_point[0] + 1,
                        column_start=node.start_point[1],
                        column_end=node.end_point[1],
                        signature=self._extract_signature(node, source_bytes, language),
                        docstring=self._extract_docstring(node, source_bytes, language),
                        parent=parent_symbol
                    )
                    file_info.symbols.append(symbol)
                    self.repo_map.symbols[symbol.qualified_name] = symbol
                    
                    # Set as current class for methods
                    old_class = current_class
                    if kind in (SymbolKind.CLASS, SymbolKind.STRUCT, SymbolKind.TRAIT, SymbolKind.INTERFACE):
                        current_class = symbol.qualified_name
                    
                    # Visit children with this as parent
                    for child in node.children:
                        visit_node(child, symbol.qualified_name)
                    
                    current_class = old_class
                    return
            
            # Handle functions/methods
            if node.type in ("function_definition", "function_declaration", 
                           "function_item", "method_definition", "method_declaration",
                           "arrow_function"):
                name_node = None
                for child in node.children:
                    if child.type in ("identifier", "property_identifier"):
                        name_node = child
                        break
                
                if name_node:
                    name = self._get_node_text(name_node, source_bytes)
                    
                    # Determine if method or function
                    is_method = node.type in ("method_definition", "method_declaration")
                    if not is_method and current_class:
                        # Check if function is inside a class
                        is_method = True
                    
                    kind = SymbolKind.METHOD if is_method else SymbolKind.FUNCTION
                    
                    symbol = Symbol(
                        name=name,
                        kind=kind,
                        file_path=rel_path,
                        line_start=node.start_point[0] + 1,
                        line_end=node.end_point[0] + 1,
                        column_start=node.start_point[1],
                        column_end=node.end_point[1],
                        signature=self._extract_signature(node, source_bytes, language),
                        docstring=self._extract_docstring(node, source_bytes, language),
                        parent=current_class
                    )
                    file_info.symbols.append(symbol)
                    self.repo_map.symbols[symbol.qualified_name] = symbol
            
            # Handle imports
            if node.type in ("import_statement", "import_from_statement", 
                           "import_declaration", "use_declaration"):
                # Extract import path
                import_text = self._get_node_text(node, source_bytes)
                file_info.imports.append(import_text.strip())
                
                # Create import symbol
                # Try to extract module name
                import_name = import_text.strip().split()[0] if import_text.strip() else "unknown"
                symbol = Symbol(
                    name=import_name,
                    kind=SymbolKind.IMPORT,
                    file_path=rel_path,
                    line_start=node.start_point[0] + 1,
                    line_end=node.end_point[0] + 1,
                    signature=import_text.strip(),
                    metadata={"full_import": import_text.strip()}
                )
                file_info.symbols.append(symbol)
            
            # Handle exports
            if node.type in ("export_statement",):
                export_text = self._get_node_text(node, source_bytes)
                file_info.exports.append(export_text.strip())
            
            # Visit children
            for child in node.children:
                visit_node(child, parent_symbol)
        
        visit_node(tree.root_node)
        
        return file_info
    
    def _build_edges(self):
        """Build edges between symbols (calls, imports, etc.)."""
        edges = []
        
        for file_path, file_info in self.repo_map.files.items():
            language = file_info.language
            parser = TreeSitterManager.get_parser(language)
            if not parser:
                continue
            
            try:
                content = (self.root_path / file_path).read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            
            source_bytes = content.encode("utf-8")
            tree = parser.parse(source_bytes)
            
            # Find calls
            call_query_str = QUERIES.get(language, {}).get("calls", "")
            if call_query_str:
                try:
                    query = TreeSitterManager.get_language(language).query(call_query_str)
                    captures = query.captures(tree.root_node)
                    
                    for node, capture_name in captures:
                        if capture_name == "name":
                            called_name = self._get_node_text(node, source_bytes)
                            # Find caller (function containing this call)
                            caller = self._find_containing_function(node, source_bytes, language)
                            if caller and caller in self.repo_map.symbols:
                                # Try to resolve called function
                                target = self._resolve_call(called_name, caller, language)
                                if target:
                                    edge = Edge(
                                        source=caller,
                                        target=target,
                                        edge_type=EdgeType.CALLS,
                                        file_path=file_path,
                                        line=node.start_point[0] + 1
                                    )
                                    edges.append(edge)
                except Exception:
                    pass
            
            # Find imports
            import_query_str = QUERIES.get(language, {}).get("imports", "")
            if import_query_str:
                try:
                    query = TreeSitterManager.get_language(language).query(import_query_str)
                    captures = query.captures(tree.root_node)
                    
                    for node, capture_name in captures:
                        if capture_name in ("name", "source", "path", "tree"):
                            import_text = self._get_node_text(node, source_bytes)
                            # Create import edge from file to imported module
                            pass  # Imports handled at file level
                except Exception:
                    pass
        
        self.repo_map.edges = edges
        self._build_call_graphs()
    
    def _find_containing_function(self, node: Node, source: bytes, language: str) -> Optional[str]:
        """Find the function that contains a given node."""
        current = node.parent
        while current:
            if current.type in ("function_definition", "function_declaration", 
                              "function_item", "method_definition", "method_declaration",
                              "arrow_function"):
                name_node = None
                for child in current.children:
                    if child.type in ("identifier", "property_identifier", "type_identifier"):
                        name_node = child
                        break
                if name_node:
                    name = self._get_node_text(name_node, source)
                    # Find qualified name
                    for sym_name, sym in self.repo_map.symbols.items():
                        if sym.name == name and sym.file_path == node.tree._file_path:
                            return sym_name
            current = current.parent
        return None
    
    def _resolve_call(self, called_name: str, caller: str, language: str) -> Optional[str]:
        """Resolve a called function name to a qualified symbol name."""
        # Simple resolution: look for matching symbol
        caller_sym = self.repo_map.symbols.get(caller)
        if not caller_sym:
            return None
        
        # Check same file first
        for sym_name, sym in self.repo_map.symbols.items():
            if sym.name == called_name and sym.file_path == caller_sym.file_path:
                return sym_name
        
        # Check imports in caller's file
        file_info = self.repo_map.files.get(caller_sym.file_path)
        if file_info:
            for imp in file_info.imports:
                if called_name in imp:
                    # Try to find in imported module
                    for sym_name, sym in self.repo_map.symbols.items():
                        if sym.name == called_name and sym.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD):
                            return sym_name
        
        return None
    
    def _build_call_graphs(self):
        """Build call graph and reverse call graph from edges."""
        call_graph = defaultdict(list)
        reverse_call_graph = defaultdict(list)
        
        for edge in self.repo_map.edges:
            if edge.edge_type == EdgeType.CALLS:
                call_graph[edge.source].append(edge.target)
                reverse_call_graph[edge.target].append(edge.source)
        
        self.repo_map.call_graph = dict(call_graph)
        self.repo_map.reverse_call_graph = dict(reverse_call_graph)
    
    def _detect_entry_points(self):
        """Detect entry points (main functions, exported functions, etc.)."""
        entry_points = []
        
        for sym_name, sym in self.repo_map.symbols.items():
            # Python: __main__ or if __name__ == "__main__"
            if sym.language == "python" and sym.name == "__main__":
                entry_points.append(sym_name)
            
            # JavaScript/TypeScript: exported functions
            if sym.kind == SymbolKind.FUNCTION and sym_name in self.repo_map.files.get(sym.file_path, FileInfo("", "")).exports:
                entry_points.append(sym_name)
            
            # Rust: main function
            if sym.language == "rust" and sym.name == "main":
                entry_points.append(sym_name)
            
            # Go: main.main
            if sym.language == "go" and sym.qualified_name == "main.main":
                entry_points.append(sym_name)
            
            # Public API: exported/public functions without callers (potential entry points)
            if sym.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD) and not self.repo_map.reverse_call_graph.get(sym_name):
                # Check if exported/public
                file_info = self.repo_map.files.get(sym.file_path)
                if file_info and sym_name in file_info.exports:
                    entry_points.append(sym_name)
        
        self.repo_map.entry_points = list(set(entry_points))
    
    def build(self, incremental: bool = False) -> RepoMap:
        """Build the complete repository map."""
        if not incremental:
            self.repo_map = RepoMap()
            self._file_hashes = {}
        
        # Scan files
        for file_path in self.root_path.rglob("*"):
            if file_path.is_file() and not self._should_exclude(file_path):
                file_info = self._parse_file(file_path)
                if file_info:
                    self.repo_map.files[file_info.path] = file_info
        
        # Build edges and graphs
        self._build_edges()
        self._detect_entry_points()
        
        # Add metadata
        self.repo_map.metadata = {
            "root_path": str(self.root_path),
            "file_count": len(self.repo_map.files),
            "symbol_count": len(self.repo_map.symbols),
            "edge_count": len(self.repo_map.edges),
            "languages": list(set(f.language for f in self.repo_map.files.values())),
            "built_at": time.time()
        }
        
        return self.repo_map
    
    def update_file(self, file_path: str) -> Optional[FileInfo]:
        """Incrementally update a single file."""
        full_path = self.root_path / file_path
        if not full_path.exists() or self._should_exclude(full_path):
            # File deleted
            if file_path in self.repo_map.files:
                del self.repo_map.files[file_path]
                # Remove symbols from this file
                symbols_to_remove = [
                    name for name, sym in self.repo_map.symbols.items()
                    if sym.file_path == file_path
                ]
                for name in symbols_to_remove:
                    del self.repo_map.symbols[name]
                # Remove edges involving this file
                self.repo_map.edges = [
                    e for e in self.repo_map.edges
                    if e.file_path != file_path
                ]
                self._build_call_graphs()
                self._detect_entry_points()
            return None
        
        # Re-parse file
        file_info = self._parse_file(full_path)
        if file_info:
            self.repo_map.files[file_path] = file_info
            self._build_edges()
            self._detect_entry_points()
        
        return file_info


class RepoMapQuery:
    """Query interface for repository map."""
    
    def __init__(self, repo_map: RepoMap):
        self.repo_map = repo_map
    
    def find_symbol(self, name: str, exact: bool = False) -> List[Symbol]:
        """Find symbols by name."""
        results = []
        for sym_name, sym in self.repo_map.symbols.items():
            if exact:
                if sym.name == name or sym.qualified_name == name:
                    results.append(sym)
            else:
                if name.lower() in sym.name.lower() or name.lower() in sym.qualified_name.lower():
                    results.append(sym)
        return results
    
    def get_callers(self, symbol_name: str) -> List[Symbol]:
        """Get all callers of a symbol."""
        callers = self.repo_map.reverse_call_graph.get(symbol_name, [])
        return [self.repo_map.symbols[c] for c in callers if c in self.repo_map.symbols]
    
    def get_callees(self, symbol_name: str) -> List[Symbol]:
        """Get all callees of a symbol."""
        callees = self.repo_map.call_graph.get(symbol_name, [])
        return [self.repo_map.symbols[c] for c in callees if c in self.repo_map.symbols]
    
    def get_dependencies(self, file_path: str) -> List[str]:
        """Get all dependencies (imports) of a file."""
        file_info = self.repo_map.files.get(file_path)
        if file_info:
            return file_info.imports
        return []
    
    def get_dependents(self, file_path: str) -> List[str]:
        """Get all files that depend on this file."""
        dependents = []
        for path, info in self.repo_map.files.items():
            if file_path in info.imports:
                dependents.append(path)
        return dependents
    
    def get_symbols_in_file(self, file_path: str) -> List[Symbol]:
        """Get all symbols defined in a file."""
        file_info = self.repo_map.files.get(file_path)
        if file_info:
            return file_info.symbols
        return []
    
    def get_call_chain(self, from_symbol: str, to_symbol: str, max_depth: int = 10) -> List[List[str]]:
        """Find call chains between two symbols."""
        chains = []
        
        def dfs(current: str, target: str, path: List[str], depth: int):
            if depth > max_depth:
                return
            if current == target:
                chains.append(path.copy())
                return
            for callee in self.repo_map.call_graph.get(current, []):
                if callee not in path:  # Avoid cycles
                    path.append(callee)
                    dfs(callee, target, path, depth + 1)
                    path.pop()
        
        dfs(from_symbol, to_symbol, [from_symbol], 0)
        return chains
    
    def get_complexity_metrics(self) -> Dict[str, Any]:
        """Get repository complexity metrics."""
        total_symbols = len(self.repo_map.symbols)
        total_files = len(self.repo_map.files)
        total_edges = len(self.repo_map.edges)
        
        # Function count
        func_count = sum(1 for s in self.repo_map.symbols.values() 
                        if s.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD))
        
        # Class count
        class_count = sum(1 for s in self.repo_map.symbols.values() 
                         if s.kind in (SymbolKind.CLASS, SymbolKind.STRUCT, SymbolKind.INTERFACE))
        
        # Average function length (lines)
        func_lengths = [
            s.line_end - s.line_start + 1
            for s in self.repo_map.symbols.values()
            if s.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD)
        ]
        avg_func_length = sum(func_lengths) / len(func_lengths) if func_lengths else 0
        
        # Max call depth
        max_depth = 0
        for ep in self.repo_map.entry_points:
            depth = self._max_call_depth(ep)
            max_depth = max(max_depth, depth)
        
        return {
            "total_files": total_files,
            "total_symbols": total_symbols,
            "total_edges": total_edges,
            "function_count": func_count,
            "class_count": class_count,
            "avg_function_length": avg_func_length,
            "max_call_depth": max_depth,
            "entry_points": len(self.repo_map.entry_points),
            "languages": list(set(f.language for f in self.repo_map.files.values()))
        }
    
    def _max_call_depth(self, symbol: str, visited: Optional[Set[str]] = None) -> int:
        """Calculate maximum call depth from a symbol."""
        if visited is None:
            visited = set()
        if symbol in visited:
            return 0
        visited.add(symbol)
        
        max_d = 0
        for callee in self.repo_map.call_graph.get(symbol, []):
            max_d = max(max_d, 1 + self._max_call_depth(callee, visited))
        return max_d


def create_repo_map(root_path: str, 
                    exclude_patterns: Optional[List[str]] = None,
                    incremental: bool = False,
                    cache_file: Optional[str] = None) -> RepoMap:
    """Create a repository map from a root directory."""
    builder = RepoMapBuilder(root_path, exclude_patterns)
    
    # Try to load from cache
    if cache_file and Path(cache_file).exists() and incremental:
        try:
            with open(cache_file, "r") as f:
                cached = RepoMap.from_json(f.read())
                # Merge cached data
                builder.repo_map = cached
                builder._file_hashes = {
                    path: info.hash 
                    for path, info in cached.files.items()
                }
        except Exception:
            pass
    
    repo_map = builder.build(incremental=incremental)
    
    # Save to cache
    if cache_file:
        try:
            with open(cache_file, "w") as f:
                f.write(repo_map.to_json())
        except Exception:
            pass
    
    return repo_map


if __name__ == "__main__":
    # Test with current directory
    import sys
    test_path = sys.argv[1] if len(sys.argv) > 1 else "."
    
    print(f"Building repo map for: {test_path}")
    repo_map = create_repo_map(test_path)
    
    print(f"\nFiles: {len(repo_map.files)}")
    print(f"Symbols: {len(repo_map.symbols)}")
    print(f"Edges: {len(repo_map.edges)}")
    print(f"Entry points: {repo_map.entry_points}")
    
    # Query
    query = RepoMapQuery(repo_map)
    metrics = query.get_complexity_metrics()
    print(f"\nMetrics: {json.dumps(metrics, indent=2)}")
    
    # Find symbols
    symbols = query.find_symbol("main")
    print(f"\nSymbols matching 'main': {len(symbols)}")
    for s in symbols[:5]:
        print(f"  {s.qualified_name} ({s.kind.value}) at {s.file_path}:{s.line_start}")