"""
P12-T3: Dynamic tool discovery with semantic search (tool descriptions -> embeddings -> retrieve).
"""

import asyncio
import json
import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional
from pathlib import Path
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class ToolInfo:
    """Information about a registered tool."""
    name: str
    description: str
    args_schema: dict[str, Any]
    returns_schema: Optional[dict[str, Any]] = None
    category: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    version: str = "1.0"
    source: str = "custom"  # "mcp", "custom", "builtin"

    def to_text(self) -> str:
        """Convert tool info to searchable text."""
        parts = [
            f"Tool: {self.name}",
            f"Description: {self.description}",
            f"Category: {self.category or 'general'}",
            f"Tags: {', '.join(self.tags)}",
        ]
        if self.examples:
            parts.append(f"Examples: {'; '.join(self.examples)}")
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "args_schema": self.args_schema,
            "returns_schema": self.returns_schema,
            "category": self.category,
            "tags": self.tags,
            "examples": self.examples,
            "version": self.version,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ToolInfo":
        return cls(**data)


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        pass

    @abstractmethod
    async def embed_single(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        pass


class DummyEmbeddingProvider(EmbeddingProvider):
    """Dummy embedding provider for testing (uses hash-based vectors)."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed_single(t) for t in texts]

    async def embed_single(self, text: str) -> list[float]:
        # Simple deterministic hash-based embedding
        hash_obj = hashlib.md5(text.encode())
        hash_bytes = hash_obj.digest()
        # Expand to desired dimension
        vec = []
        for i in range(self.dim):
            vec.append((hash_bytes[i % len(hash_bytes)] - 128) / 128.0)
        return vec


class ToolRAG:
    """
    Dynamic tool discovery using semantic search.
    Indexes tool descriptions and retrieves relevant tools for queries.
    """

    def __init__(
        self,
        embedding_provider: Optional[EmbeddingProvider] = None,
        index_path: Optional[str] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.3,
    ):
        self.embedding_provider = embedding_provider or DummyEmbeddingProvider()
        self.index_path = Path(index_path) if index_path else None
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        self._tools: dict[str, ToolInfo] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._index_version = 0

    def register_tool(self, tool: ToolInfo) -> None:
        """Register a tool in the index."""
        self._tools[tool.name] = tool
        self._index_version += 1

    def register_tools(self, tools: list[ToolInfo]) -> None:
        """Register multiple tools."""
        for tool in tools:
            self.register_tool(tool)

    def unregister_tool(self, name: str) -> bool:
        """Remove a tool from the index."""
        if name in self._tools:
            del self._tools[name]
            if name in self._embeddings:
                del self._embeddings[name]
            self._index_version += 1
            return True
        return False

    def get_tool(self, name: str) -> Optional[ToolInfo]:
        """Get tool info by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[ToolInfo]:
        """List all registered tools."""
        return list(self._tools.values())

    async def build_index(self) -> None:
        """Build or rebuild the embedding index."""
        if not self._tools:
            return

        texts = [tool.to_text() for tool in self._tools.values()]
        names = list(self._tools.keys())

        embeddings = await self.embedding_provider.embed(texts)

        self._embeddings = dict(zip(names, embeddings))
        logger.info(f"Built index with {len(self._embeddings)} tools")

        if self.index_path:
            await self._save_index()

    async def _save_index(self) -> None:
        """Save index to disk."""
        if not self.index_path:
            return

        data = {
            "version": self._index_version,
            "tools": {name: tool.to_dict() for name, tool in self._tools.items()},
            "embeddings": self._embeddings,
        }

        # Write atomically
        temp_path = self.index_path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(data, f)
        temp_path.replace(self.index_path)

    async def load_index(self) -> bool:
        """Load index from disk."""
        if not self.index_path or not self.index_path.exists():
            return False

        try:
            with open(self.index_path) as f:
                data = json.load(f)

            self._tools = {name: ToolInfo.from_dict(t) for name, t in data.get("tools", {}).items()}
            self._embeddings = data.get("embeddings", {})
            self._index_version = data.get("version", 0)

            logger.info(f"Loaded index with {len(self._tools)} tools")
            return True
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            return False

    async def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        category: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> list[tuple[ToolInfo, float]]:
        """
        Search for tools matching the query.

        Returns:
            List of (ToolInfo, similarity_score) tuples, sorted by relevance.
        """
        if not self._tools:
            return []

        # Ensure index is built
        if not self._embeddings:
            await self.build_index()

        k = top_k or self.top_k
        thresh = threshold or self.similarity_threshold

        # Get query embedding
        query_embedding = await self.embedding_provider.embed_single(query)

        # Compute similarities
        results = []
        for name, tool in self._tools.items():
            # Filter by category
            if category and tool.category != category:
                continue
            # Filter by tags
            if tags and not any(tag in tool.tags for tag in tags):
                continue

            tool_embedding = self._embeddings.get(name)
            if tool_embedding is None:
                continue

            similarity = self._cosine_similarity(query_embedding, tool_embedding)
            if similarity >= thresh:
                results.append((tool, similarity))

        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b):
            return 0.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    async def find_tool_for_task(self, task: str) -> Optional[ToolInfo]:
        """Find the single best tool for a task description."""
        results = await self.search(task, top_k=1)
        return results[0][0] if results else None

    async def find_tools_for_workflow(self, steps: list[str]) -> list[ToolInfo]:
        """Find tools for each step in a workflow."""
        tools = []
        for step in steps:
            tool = await self.find_tool_for_task(step)
            if tool:
                tools.append(tool)
        return tools

    def get_tool_schema(self, name: str) -> Optional[dict]:
        """Get the args schema for a tool."""
        tool = self._tools.get(name)
        return tool.args_schema if tool else None

    def get_all_schemas(self) -> dict[str, dict]:
        """Get all tool schemas."""
        return {name: tool.args_schema for name, tool in self._tools.items()}

    async def auto_update_from_registry(self, registry: dict[str, Any]) -> int:
        """
        Auto-update index from a tool registry.
        Returns number of tools added/updated.
        """
        count = 0
        for name, func in registry.items():
            # Extract tool info from function
            tool_info = self._extract_tool_info(name, func)
            if tool_info:
                existing = self._tools.get(name)
                if not existing or existing.version != tool_info.version:
                    self.register_tool(tool_info)
                    count += 1

        if count > 0:
            await self.build_index()

        return count

    def _extract_tool_info(self, name: str, func: Any) -> Optional[ToolInfo]:
        """Extract tool info from a function."""
        import inspect

        try:
            sig = inspect.signature(func)
            doc = inspect.getdoc(func) or ""

            # Parse docstring for structured info
            description = doc.split("\n")[0] if doc else f"Tool: {name}"

            # Build args schema
            args_schema = {
                "type": "object",
                "properties": {},
                "required": [],
            }

            for param_name, param in sig.parameters.items():
                if param_name in ("self", "cls"):
                    continue

                param_type = "string"
                if param.annotation != inspect.Parameter.empty:
                    param_type = self._type_to_json_schema(param.annotation)

                args_schema["properties"][param_name] = {"type": param_type}

                if param.default == inspect.Parameter.empty:
                    args_schema["required"].append(param_name)

            return ToolInfo(
                name=name,
                description=description,
                args_schema=args_schema,
                source="custom",
            )
        except Exception as e:
            logger.warning(f"Failed to extract tool info for {name}: {e}")
            return None

    def _type_to_json_schema(self, typ: Any) -> str:
        """Convert Python type to JSON schema type."""
        if typ is str:
            return "string"
        elif typ is int:
            return "integer"
        elif typ is float:
            return "number"
        elif typ is bool:
            return "boolean"
        elif typ is list or typ is list.__class__:
            return "array"
        elif typ is dict or typ is dict.__class__:
            return "object"
        else:
            return "string"


class MCPToolRAG(ToolRAG):
    """ToolRAG that can index MCP tools."""

    def __init__(self, *args, mcp_servers: list[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.mcp_servers = mcp_servers or []

    async def index_mcp_tools(self, mcp_client: Any) -> int:
        """Index tools from MCP servers."""
        count = 0
        for server in self.mcp_servers:
            try:
                tools = await mcp_client.list_tools(server)
                for tool in tools:
                    tool_info = ToolInfo(
                        name=f"{server}.{tool.name}",
                        description=tool.description,
                        args_schema=tool.inputSchema,
                        source="mcp",
                        category=server,
                    )
                    self.register_tool(tool_info)
                    count += 1
            except Exception as e:
                logger.error(f"Failed to index MCP tools from {server}: {e}")

        if count > 0:
            await self.build_index()

        return count