"""
P4-T4: AST-Aware Code Chunking with tree-sitter

Chunks code by semantic units (functions, classes, modules, logical blocks)
while preserving context (parent signatures, imports, docstrings).

Supports: Python, JavaScript/TypeScript, Rust, Go, Java
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ChunkType(Enum):
    """Types of code chunks."""

    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    MODULE = "module"
    IMPORT_BLOCK = "import_block"
    DOCSTRING = "docstring"
    COMMENT_BLOCK = "comment_block"
    LOGICAL_BLOCK = "logical_block"  # if/for/while/try blocks


class Language(Enum):
    """Supported languages."""

    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    RUST = "rust"
    GO = "go"
    JAVA = "java"


@dataclass
class ChunkConfig:
    """Configuration for ASTChunker."""

    # Target languages
    languages: list[Language] = field(
        default_factory=lambda: [
            Language.PYTHON,
            Language.JAVASCRIPT,
            Language.TYPESCRIPT,
            Language.RUST,
            Language.GO,
            Language.JAVA,
        ]
    )

    # Chunking strategy
    chunk_by: list[ChunkType] = field(
        default_factory=lambda: [
            ChunkType.FUNCTION,
            ChunkType.CLASS,
            ChunkType.METHOD,
            ChunkType.MODULE,
        ]
    )

    # Size limits
    max_chunk_size: int = 1500  # characters
    min_chunk_size: int = 50
    overlap_size: int = 100  # characters of context overlap

    # Context preservation
    include_parent_context: bool = True  # Include class/function signature
    include_imports: bool = True  # Include relevant imports
    include_docstrings: bool = True  # Include docstrings
    context_lines: int = 5  # Lines of surrounding context

    # Tree-sitter settings
    tree_sitter_lib_path: str | None = None  # Custom .so path

    # Fallback
    fallback_to_regex: bool = True  # Use regex if tree-sitter fails


@dataclass
class CodeChunk:
    """A semantic code chunk with metadata."""

    id: str
    content: str
    file_path: str
    language: Language
    chunk_type: ChunkType
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    parent_context: str | None = None  # Parent class/function signature
    imports: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # For embedding
    embedding_text: str | None = None  # Text used for embedding (content + context)

    def __post_init__(self):
        if self.embedding_text is None:
            self.embedding_text = self._build_embedding_text()

    def _build_embedding_text(self) -> str:
        """Build text for embedding with context."""
        parts = []

        if self.parent_context:
            parts.append(f"# Context: {self.parent_context}")

        if self.imports:
            parts.append("\n".join(self.imports))

        parts.append(self.content)
        return "\n\n".join(parts)


# Tree-sitter node type mappings for each language
NODE_TYPES = {
    Language.PYTHON: {
        ChunkType.FUNCTION: ["function_definition", "async_function_definition"],
        ChunkType.CLASS: ["class_definition"],
        ChunkType.METHOD: ["function_definition"],  # Inside class
        ChunkType.IMPORT_BLOCK: ["import_statement", "import_from_statement"],
        ChunkType.DOCSTRING: ["expression_statement"],  # string at module/class/function level
    },
    Language.JAVASCRIPT: {
        ChunkType.FUNCTION: ["function_declaration", "function_expression", "arrow_function"],
        ChunkType.CLASS: ["class_declaration"],
        ChunkType.METHOD: ["method_definition"],
        ChunkType.IMPORT_BLOCK: ["import_statement"],
    },
    Language.TYPESCRIPT: {
        ChunkType.FUNCTION: ["function_declaration", "function_expression", "arrow_function"],
        ChunkType.CLASS: ["class_declaration"],
        ChunkType.METHOD: ["method_definition"],
        ChunkType.IMPORT_BLOCK: ["import_statement"],
    },
    Language.RUST: {
        ChunkType.FUNCTION: ["function_item"],
        ChunkType.CLASS: ["struct_item", "enum_item", "trait_item", "impl_item"],
        ChunkType.METHOD: ["function_item"],  # Inside impl
        ChunkType.IMPORT_BLOCK: ["use_declaration"],
    },
    Language.GO: {
        ChunkType.FUNCTION: ["function_declaration", "method_declaration"],
        ChunkType.CLASS: ["type_declaration"],  # struct/interface
        ChunkType.IMPORT_BLOCK: ["import_declaration"],
    },
    Language.JAVA: {
        ChunkType.FUNCTION: ["method_declaration"],
        ChunkType.CLASS: ["class_declaration", "interface_declaration", "enum_declaration"],
        ChunkType.METHOD: ["method_declaration"],
        ChunkType.IMPORT_BLOCK: ["import_declaration"],
    },
}


class ASTChunker:
    """
    AST-aware code chunker using tree-sitter.

    Usage:
        config = ChunkConfig(languages=[Language.PYTHON, Language.JAVASCRIPT])
        chunker = ASTChunker(config)
        chunks = chunker.chunk_file("path/to/file.py")
        chunks = chunker.chunk_code(code, language=Language.PYTHON, file_path="file.py")
    """

    def __init__(self, config: ChunkConfig | None = None):
        self.config = config or ChunkConfig()
        self._parsers: dict[Language, Any] = {}
        self._languages: dict[Language, Any] = {}
        self._init_tree_sitter()

    def _init_tree_sitter(self) -> None:
        """Initialize tree-sitter parsers for configured languages."""
        try:
            import tree_sitter
            from tree_sitter_languages import get_language, get_parser
        except ImportError:
            logger.warning("tree-sitter-languages not installed. Install with: pip install tree-sitter-languages")
            if not self.config.fallback_to_regex:
                raise
            return

        lang_mapping = {
            Language.PYTHON: "python",
            Language.JAVASCRIPT: "javascript",
            Language.TYPESCRIPT: "typescript",
            Language.RUST: "rust",
            Language.GO: "go",
            Language.JAVA: "java",
        }

        for lang in self.config.languages:
            try:
                ts_lang = get_language(lang_mapping[lang])
                parser = get_parser(lang_mapping[lang])
                self._languages[lang] = ts_lang
                self._parsers[lang] = parser
                logger.debug(f"Initialized tree-sitter for {lang.value}")
            except Exception as e:
                logger.warning(f"Failed to initialize tree-sitter for {lang.value}: {e}")

    def _get_parser(self, language: Language):
        """Get parser for language."""
        if language in self._parsers:
            return self._parsers[language]
        if self.config.fallback_to_regex:
            return None
        raise ValueError(f"No parser for language: {language}")

    def chunk_file(self, file_path: str | Path) -> list[CodeChunk]:
        """Chunk a code file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        code = path.read_text(encoding="utf-8")
        language = self._detect_language(path)
        return self.chunk_code(code, language, str(file_path))

    def _detect_language(self, path: Path) -> Language:
        """Detect language from file extension."""
        suffix_map = {
            ".py": Language.PYTHON,
            ".js": Language.JAVASCRIPT,
            ".jsx": Language.JAVASCRIPT,
            ".ts": Language.TYPESCRIPT,
            ".tsx": Language.TYPESCRIPT,
            ".rs": Language.RUST,
            ".go": Language.GO,
            ".java": Language.JAVA,
        }
        return suffix_map.get(path.suffix.lower(), Language.PYTHON)

    def chunk_code(
        self, code: str, language: Language, file_path: str = "unknown"
    ) -> list[CodeChunk]:
        """Chunk code string."""
        parser = self._get_parser(language)
        if parser is None:
            return self._fallback_chunk(code, language, file_path)

        tree = parser.parse(bytes(code, "utf-8"))
        root_node = tree.root_node

        # Extract imports first
        imports = self._extract_imports(root_node, code, language)

        # Find all chunkable nodes
        chunks = []
        self._traverse_and_chunk(root_node, code, language, file_path, imports, chunks)

        # Post-process: merge small chunks, split large chunks
        chunks = self._post_process_chunks(chunks, code)

        return chunks

    def _extract_imports(self, root_node: Any, code: str, language: Language) -> list[str]:
        """Extract import statements from AST."""
        imports = []
        import_types = NODE_TYPES.get(language, {}).get(ChunkType.IMPORT_BLOCK, [])

        def find_imports(node: Any):
            if node.type in import_types:
                imports.append(code[node.start_byte : node.end_byte])
            for child in node.children:
                find_imports(child)

        find_imports(root_node)
        return imports

    def _traverse_and_chunk(
        self,
        node: Any,
        code: str,
        language: Language,
        file_path: str,
        imports: list[str],
        chunks: list[CodeChunk],
        parent_context: str | None = None,
        depth: int = 0,
    ) -> None:
        """Recursively traverse AST and create chunks."""
        node_type_map = NODE_TYPES.get(language, {})

        # Check if this node should be a chunk
        chunk_type = self._match_chunk_type(node.type, language, node, code)
        if chunk_type and chunk_type in self.config.chunk_by:
            chunk = self._create_chunk(
                node, code, language, file_path, imports, chunk_type, parent_context
            )
            if chunk and len(chunk.content) >= self.config.min_chunk_size:
                chunks.append(chunk)
                # Update parent context for children
                new_parent_context = self._get_node_signature(node, code, language)
                parent_context = new_parent_context

        # Traverse children
        for child in node.children:
            self._traverse_and_chunk(
                child, code, language, file_path, imports, chunks, parent_context, depth + 1
            )

    def _match_chunk_type(self, node_type: str, language: Language, node: Any, code: str) -> ChunkType | None:
        """Match node type to chunk type."""
        node_type_map = NODE_TYPES.get(language, {})

        for chunk_type, types in node_type_map.items():
            if node_type in types:
                # For methods, check if inside a class
                if chunk_type == ChunkType.METHOD:
                    parent = node.parent
                    while parent:
                        if parent.type in node_type_map.get(ChunkType.CLASS, []):
                            return ChunkType.METHOD
                        parent = parent.parent
                    return ChunkType.FUNCTION
                return chunk_type

        return None

    def _create_chunk(
        self,
        node: Any,
        code: str,
        language: Language,
        file_path: str,
        imports: list[str],
        chunk_type: ChunkType,
        parent_context: str | None,
    ) -> CodeChunk | None:
        """Create a CodeChunk from AST node."""
        content = code[node.start_byte : node.end_byte]

        # Skip if too large (will be split in post-process)
        if len(content) > self.config.max_chunk_size * 2:
            return None

        # Get relevant imports (those before this node)
        relevant_imports = [
            imp for imp in imports if code.find(imp) < node.start_byte
        ][-10:]  # Last 10 imports before this node

        # Build parent context
        context = None
        if self.config.include_parent_context and parent_context:
            context = parent_context

        # Generate chunk ID
        chunk_id = f"{file_path}:{node.start_line}-{node.end_line}:{chunk_type.value}"

        return CodeChunk(
            id=chunk_id,
            content=content,
            file_path=file_path,
            language=language,
            chunk_type=chunk_type,
            start_line=node.start_point[0] + 1,  # 1-indexed
            end_line=node.end_point[0] + 1,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            parent_context=context,
            imports=relevant_imports if self.config.include_imports else [],
            metadata={
                "node_type": node.type,
                "depth": 0,  # Could track depth
            },
        )

    def _get_node_signature(self, node: Any, code: str, language: Language) -> str:
        """Extract signature (name + params) from node."""
        # Find the name node
        for child in node.children:
            if child.type in ("identifier", "name", "function_name", "class_name", "type_identifier"):
                name = code[child.start_byte : child.end_byte]
                # Get parameters if function
                if "function" in node.type or "method" in node.type:
                    for c in node.children:
                        if c.type in ("parameters", "parameter_list", "formal_parameters"):
                            params = code[c.start_byte : c.end_byte]
                            return f"{name}{params}"
                return name
        return ""

    def _post_process_chunks(self, chunks: list[CodeChunk], code: str) -> list[CodeChunk]:
        """Post-process chunks: split large, merge small, add overlap."""
        processed = []

        for chunk in chunks:
            if len(chunk.content) > self.config.max_chunk_size:
                # Split large chunk
                split_chunks = self._split_large_chunk(chunk, code)
                processed.extend(split_chunks)
            else:
                processed.append(chunk)

        # Merge adjacent small chunks of same type
        processed = self._merge_small_chunks(processed)

        # Add overlap context
        if self.config.overlap_size > 0:
            processed = self._add_overlap(processed, code)

        return processed

    def _split_large_chunk(self, chunk: CodeChunk, code: str) -> list[CodeChunk]:
        """Split a large chunk into smaller pieces."""
        lines = chunk.content.split("\n")
        chunks = []
        current_lines = []
        current_size = 0

        for line in lines:
            line_size = len(line) + 1
            if current_size + line_size > self.config.max_chunk_size and current_lines:
                # Create chunk
                sub_content = "\n".join(current_lines)
                sub_chunk = CodeChunk(
                    id=f"{chunk.id}_part{len(chunks)}",
                    content=sub_content,
                    file_path=chunk.file_path,
                    language=chunk.language,
                    chunk_type=chunk.chunk_type,
                    start_line=chunk.start_line,
                    end_line=chunk.start_line + len(current_lines) - 1,
                    start_byte=chunk.start_byte,
                    end_byte=chunk.start_byte + len(sub_content),
                    parent_context=chunk.parent_context,
                    imports=chunk.imports,
                    metadata={**chunk.metadata, "split_part": len(chunks)},
                )
                chunks.append(sub_chunk)
                current_lines = [line]
                current_size = line_size
            else:
                current_lines.append(line)
                current_size += line_size

        if current_lines:
            sub_content = "\n".join(current_lines)
            sub_chunk = CodeChunk(
                id=f"{chunk.id}_part{len(chunks)}",
                content=sub_content,
                file_path=chunk.file_path,
                language=chunk.language,
                chunk_type=chunk.chunk_type,
                start_line=chunk.start_line,
                end_line=chunk.start_line + len(current_lines) - 1,
                start_byte=chunk.start_byte,
                end_byte=chunk.start_byte + len(sub_content),
                parent_context=chunk.parent_context,
                imports=chunk.imports,
                metadata={**chunk.metadata, "split_part": len(chunks)},
            )
            chunks.append(sub_chunk)

        return chunks

    def _merge_small_chunks(self, chunks: list[CodeChunk]) -> list[CodeChunk]:
        """Merge adjacent small chunks of same type."""
        if not chunks:
            return chunks

        merged = [chunks[0]]
        for chunk in chunks[1:]:
            last = merged[-1]
            # Merge if same file, type, and combined size is reasonable
            if (
                chunk.file_path == last.file_path
                and chunk.chunk_type == last.chunk_type
                and len(chunk.content) + len(last.content) <= self.config.max_chunk_size
                and chunk.start_line == last.end_line + 1
            ):
                # Merge
                last.content += "\n" + chunk.content
                last.end_line = chunk.end_line
                last.end_byte = chunk.end_byte
                last.metadata["merged_count"] = last.metadata.get("merged_count", 1) + 1
            else:
                merged.append(chunk)

        return merged

    def _add_overlap(self, chunks: list[CodeChunk], code: str) -> list[CodeChunk]:
        """Add overlap context between adjacent chunks."""
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            curr = chunks[i]

            if prev.file_path != curr.file_path:
                continue

            # Get overlap from end of previous chunk
            overlap_start = max(prev.end_byte - self.config.overlap_size, prev.start_byte)
            overlap_text = code[overlap_start : prev.end_byte]

            if overlap_text.strip():
                curr.content = overlap_text + "\n\n" + curr.content
                curr.embedding_text = curr._build_embedding_text()

        return chunks

    def _fallback_chunk(
        self, code: str, language: Language, file_path: str
    ) -> list[CodeChunk]:
        """Fallback regex-based chunking when tree-sitter unavailable."""
        logger.info(f"Using fallback regex chunking for {language.value}")

        # Simple regex patterns for common constructs
        import re

        patterns = {
            Language.PYTHON: [
                (r"^(class\s+\w+.*?)(?=\nclass|\n\S|\Z)", ChunkType.CLASS),
                (r"^(def\s+\w+.*?)(?=\ndef|\nclass|\n\S|\Z)", ChunkType.FUNCTION),
                (r"^(async\s+def\s+\w+.*?)(?=\nasync\s+def|\ndef|\nclass|\n\S|\Z)", ChunkType.FUNCTION),
            ],
            Language.JAVASCRIPT: [
                (r"(class\s+\w+.*?)(?=\nclass|\n\S|\Z)", ChunkType.CLASS),
                (r"(function\s+\w+.*?)(?=\nfunction|\nclass|\n\S|\Z)", ChunkType.FUNCTION),
                (r"(const\s+\w+\s*=\s*\(.*?\)\s*=>.*?)(?=\nconst|\nfunction|\nclass|\n\S|\Z)", ChunkType.FUNCTION),
            ],
        }

        lang_patterns = patterns.get(language, patterns[Language.PYTHON])
        chunks = []

        for pattern, chunk_type in lang_patterns:
            for match in re.finditer(pattern, code, re.MULTILINE | re.DOTALL):
                content = match.group(1).strip()
                if len(content) >= self.config.min_chunk_size:
                    start_line = code[: match.start()].count("\n") + 1
                    end_line = start_line + content.count("\n")
                    chunk_id = f"{file_path}:{start_line}-{end_line}:{chunk_type.value}"

                    chunks.append(
                        CodeChunk(
                            id=chunk_id,
                            content=content,
                            file_path=file_path,
                            language=language,
                            chunk_type=chunk_type,
                            start_line=start_line,
                            end_line=end_line,
                            start_byte=match.start(),
                            end_byte=match.end(),
                        )
                    )

        return chunks

    def chunk_directory(
        self, dir_path: str | Path, extensions: list[str] | None = None
    ) -> list[CodeChunk]:
        """Chunk all code files in a directory."""
        path = Path(dir_path)
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        if extensions is None:
            extensions = [".py", ".js", ".jsx", ".ts", ".tsx", ".rs", ".go", ".java"]

        all_chunks = []
        for ext in extensions:
            for file_path in path.rglob(f"*{ext}"):
                try:
                    chunks = self.chunk_file(file_path)
                    all_chunks.extend(chunks)
                except Exception as e:
                    logger.warning(f"Failed to chunk {file_path}: {e}")

        return all_chunks