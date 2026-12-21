"""
Unified Tool Registry - Auto-discovers and manages tools from multiple sources.

Sources:
- MCP servers (via mcp_registry + gateway)
- Local tools (swarm_mcp.TOOLS)
- Skills (skill_registry)
- Reasoning engines (reasoning.EngineRegistry)
- RAG pipeline
- Orchestration patterns
- Custom tools via decorators/entry_points
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Type, Union, get_type_hints
from enum import Enum
from functools import wraps

logger = logging.getLogger(__name__)


class ToolSource(Enum):
    """Source of a tool."""
    MCP = "mcp"
    LOCAL = "local"
    SKILL = "skill"
    REASONING = "reasoning"
    RAG = "rag"
    ORCHESTRATION = "orchestration"
    CUSTOM = "custom"


class ToolCapability(Enum):
    """Tool capabilities for filtering."""
    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    SEARCH = "search"
    ANALYZE = "analyze"
    GENERATE = "generate"
    TRANSFORM = "transform"
    QUERY = "query"
    DEPLOY = "deploy"
    MONITOR = "monitor"
    REASON = "reason"
    PLAN = "plan"
    MEMORY = "memory"
    VISION = "vision"
    AUDIO = "audio"
    FILESYSTEM = "filesystem"
    NETWORK = "network"
    DATABASE = "database"
    GIT = "git"
    DOCKER = "docker"
    KUBERNETES = "kubernetes"
    CLOUD = "cloud"
    AI_3D = "ai_3d"
    AI_IMAGE = "ai_image"
    AI_AUDIO = "ai_audio"
    AI_VIDEO = "ai_video"


@dataclass
class ToolParameter:
    """Tool parameter specification."""
    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    enum: Optional[List[Any]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    pattern: Optional[str] = None


@dataclass
class ToolSpec:
    """Unified tool specification."""
    name: str
    description: str
    schema: Dict[str, Any]  # JSON Schema for parameters
    source: ToolSource
    capabilities: List[ToolCapability] = field(default_factory=list)
    cost_estimate: float = 0.0  # Estimated cost in USD
    latency_estimate_ms: int = 0  # Estimated latency in ms
    reliability: float = 1.0  # 0.0-1.0
    version: str = "1.0.0"
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Runtime
    _callable: Optional[Callable] = field(default=None, repr=False)
    _async: bool = field(default=False, repr=False)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (excludes runtime fields)."""
        data = asdict(self)
        data["source"] = self.source.value
        data["capabilities"] = [c.value for c in self.capabilities]
        data.pop("_callable", None)
        data.pop("_async", None)
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolSpec":
        """Create from dictionary."""
        data = data.copy()
        data["source"] = ToolSource(data["source"])
        data["capabilities"] = [ToolCapability(c) for c in data.get("capabilities", [])]
        return cls(**data)


class ToolProvider(ABC):
    """Abstract base class for tool providers."""
    
    @abstractmethod
    def get_tools(self) -> List[ToolSpec]:
        """Get all tools from this provider."""
        pass
    
    @abstractmethod
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        """Get a specific tool by name."""
        pass
    
    @abstractmethod
    async def initialize(self) -> bool:
        """Initialize the provider."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Shutdown the provider."""
        pass


class MCPProvider(ToolProvider):
    """Provider for MCP servers."""
    
    def __init__(self, mcp_registry):
        self.mcp_registry = mcp_registry
    
    async def initialize(self) -> bool:
        return True
    
    async def shutdown(self) -> None:
        pass
    
    def get_tools(self) -> List[ToolSpec]:
        # Tools are registered via discover_from_mcp
        return []
    
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        return None


class SkillsProvider(ToolProvider):
    """Provider for skills."""
    
    def __init__(self, skill_registry):
        self.skill_registry = skill_registry
    
    async def initialize(self) -> bool:
        return True
    
    async def shutdown(self) -> None:
        pass
    
    def get_tools(self) -> List[ToolSpec]:
        return []
    
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        return None


class ReasoningProvider(ToolProvider):
    """Provider for reasoning engines."""
    
    def __init__(self, engine_registry):
        self.engine_registry = engine_registry
    
    async def initialize(self) -> bool:
        return True
    
    async def shutdown(self) -> None:
        pass
    
    def get_tools(self) -> List[ToolSpec]:
        return []
    
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        return None


class RAGProvider(ToolProvider):
    """Provider for RAG pipeline."""
    
    def __init__(self, rag_pipeline):
        self.rag_pipeline = rag_pipeline
    
    async def initialize(self) -> bool:
        return True
    
    async def shutdown(self) -> None:
        pass
    
    def get_tools(self) -> List[ToolSpec]:
        return []
    
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        return None


class OrchestrationProvider(ToolProvider):
    """Provider for orchestration patterns."""
    
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
    
    async def initialize(self) -> bool:
        return True
    
    async def shutdown(self) -> None:
        pass
    
    def get_tools(self) -> List[ToolSpec]:
        return []
    
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        return None


class LocalProvider(ToolProvider):
    """Provider for local tools (swarm_mcp)."""
    
    async def initialize(self) -> bool:
        return True
    
    async def shutdown(self) -> None:
        pass
    
    def get_tools(self) -> List[ToolSpec]:
        return []
    
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        return None


class ToolRegistry:
    """
    Unified Tool Registry with auto-discovery from multiple sources.
    
    Features:
    - Auto-discover tools from MCP, local, skills, reasoning, RAG, orchestration
    - Unified schema with capabilities, cost estimates, reliability
    - Search by query, capabilities, source
    - Auto-register on module import via decorators/entry_points
    - Thread-safe operations
    """
    
    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self._tools: Dict[str, ToolSpec] = {}
        self._tools_by_source: Dict[ToolSource, Dict[str, ToolSpec]] = defaultdict(dict)
        self._tools_by_capability: Dict[ToolCapability, Set[str]] = defaultdict(set)
        self._providers: Dict[str, ToolProvider] = {}
        self._lock = threading.RLock()
        self._initialized = False
        self._discovery_callbacks: List[Callable[[ToolSpec], None]] = []
        self._registration_callbacks: List[Callable[[ToolSpec], None]] = []
    
    # ==================== Provider Management ====================
    
    def register_provider(self, name: str, provider: ToolProvider) -> None:
        """Register a tool provider."""
        with self._lock:
            self._providers[name] = provider
            logger.info(f"Registered tool provider: {name}")
    
    def unregister_provider(self, name: str) -> bool:
        """Unregister a tool provider."""
        with self._lock:
            if name in self._providers:
                del self._providers[name]
                logger.info(f"Unregistered tool provider: {name}")
                return True
            return False
    
    def get_provider(self, name: str) -> Optional[ToolProvider]:
        """Get a provider by name."""
        with self._lock:
            return self._providers.get(name)
    
    # ==================== Tool Registration ====================
    
    def register_tool(self, tool: ToolSpec) -> bool:
        """Register a tool in the registry."""
        with self._lock:
            if tool.name in self._tools:
                logger.warning(f"Tool {tool.name} already registered, updating")
            
            self._tools[tool.name] = tool
            self._tools_by_source[tool.source][tool.name] = tool
            
            for cap in tool.capabilities:
                self._tools_by_capability[cap].add(tool.name)
            
            # Trigger callbacks
            for callback in self._registration_callbacks:
                try:
                    callback(tool)
                except Exception as e:
                    logger.error(f"Registration callback error: {e}")
            
            logger.debug(f"Registered tool: {tool.name} ({tool.source.value})")
            return True
    
    def unregister_tool(self, name: str) -> bool:
        """Unregister a tool."""
        with self._lock:
            if name not in self._tools:
                return False
            
            tool = self._tools.pop(name)
            self._tools_by_source[tool.source].pop(name, None)
            
            for cap in tool.capabilities:
                self._tools_by_capability[cap].discard(name)
            
            logger.debug(f"Unregistered tool: {name}")
            return True
    
    def register_tool_decorator(self, tool: ToolSpec) -> ToolSpec:
        """Decorator for auto-registering tools on import."""
        self.register_tool(tool)
        return tool
    
    def on_tool_discovered(self, callback: Callable[[ToolSpec], None]) -> None:
        """Register callback for tool discovery."""
        self._discovery_callbacks.append(callback)
    
    def on_tool_registered(self, callback: Callable[[ToolSpec], None]) -> None:
        """Register callback for tool registration."""
        self._registration_callbacks.append(callback)
    
    # ==================== Tool Lookup ====================
    
    def get_tool(self, name: str) -> Optional[ToolSpec]:
        """Get a tool by name."""
        with self._lock:
            return self._tools.get(name)
    
    def get_tools_by_source(self, source: ToolSource) -> List[ToolSpec]:
        """Get all tools from a specific source."""
        with self._lock:
            return list(self._tools_by_source.get(source, {}).values())
    
    def get_tools_by_capability(self, capability: ToolCapability) -> List[ToolSpec]:
        """Get all tools with a specific capability."""
        with self._lock:
            names = self._tools_by_capability.get(capability, set())
            return [self._tools[name] for name in names if name in self._tools]
    
    def list_tools(self, source: Optional[ToolSource] = None) -> List[ToolSpec]:
        """List all tools, optionally filtered by source."""
        with self._lock:
            if source:
                return list(self._tools_by_source.get(source, {}).values())
            return list(self._tools.values())
    
    def find_tools(
        self,
        query: str = "",
        capabilities: Optional[List[ToolCapability]] = None,
        source: Optional[ToolSource] = None,
        tags: Optional[List[str]] = None,
        max_cost: Optional[float] = None,
        max_latency_ms: Optional[int] = None,
        min_reliability: float = 0.0,
        limit: int = 50
    ) -> List[ToolSpec]:
        """
        Search tools by query, capabilities, and filters.
        
        Args:
            query: Text search in name, description, tags
            capabilities: Required capabilities (AND)
            source: Filter by source
            tags: Required tags (AND)
            max_cost: Maximum cost estimate
            max_latency_ms: Maximum latency estimate
            min_reliability: Minimum reliability score
            limit: Maximum results
        
        Returns:
            List of matching tools, sorted by relevance
        """
        with self._lock:
            candidates = list(self._tools.values())
            
            # Filter by source
            if source:
                candidates = [t for t in candidates if t.source == source]
            
            # Filter by capabilities (AND)
            if capabilities:
                for cap in capabilities:
                    candidates = [t for t in candidates if cap in t.capabilities]
            
            # Filter by tags (AND)
            if tags:
                for tag in tags:
                    candidates = [t for t in candidates if tag in t.tags]
            
            # Filter by cost
            if max_cost is not None:
                candidates = [t for t in candidates if t.cost_estimate <= max_cost]
            
            # Filter by latency
            if max_latency_ms is not None:
                candidates = [t for t in candidates if t.latency_estimate_ms <= max_latency_ms]
            
            # Filter by reliability
            if min_reliability > 0:
                candidates = [t for t in candidates if t.reliability >= min_reliability]
            
            # Text search
            if query:
                query_lower = query.lower()
                scored = []
                for tool in candidates:
                    score = 0
                    # Exact name match
                    if query_lower == tool.name.lower():
                        score += 100
                    # Name contains
                    elif query_lower in tool.name.lower():
                        score += 50
                    # Description contains
                    if query_lower in tool.description.lower():
                        score += 20
                    # Tag match
                    for tag in tool.tags:
                        if query_lower in tag.lower():
                            score += 10
                    # Capability match
                    for cap in tool.capabilities:
                        if query_lower in cap.value:
                            score += 10
                    
                    if score > 0:
                        scored.append((score, tool))
                
                scored.sort(key=lambda x: -x[0])
                candidates = [t for _, t in scored]
            
            return candidates[:limit]
    
    # ==================== Discovery ====================
    
    async def discover_all(self) -> Dict[str, int]:
        """
        Discover tools from all registered providers and built-in sources.
        
        Returns:
            Dict of source -> count of discovered tools
        """
        results = {}
        
        # Discover from registered providers
        for name, provider in self._providers.items():
            try:
                await provider.initialize()
                tools = provider.get_tools()
                count = 0
                for tool in tools:
                    if self.register_tool(tool):
                        count += 1
                        # Trigger discovery callbacks
                        for callback in self._discovery_callbacks:
                            try:
                                callback(tool)
                            except Exception as e:
                                logger.error(f"Discovery callback error: {e}")
                results[name] = count
                logger.info(f"Discovered {count} tools from {name}")
            except Exception as e:
                logger.error(f"Failed to discover tools from {name}: {e}")
                results[name] = 0
        
        # Built-in discovery methods
        # Local tools (swarm_mcp)
        try:
            count = await self.discover_local_tools()
            results["local"] = count
            logger.info(f"Discovered {count} local tools")
        except Exception as e:
            logger.error(f"Local tools discovery failed: {e}")
            results["local"] = 0
        
        # Add built-in reasoning tool
        try:
            count = await self._discover_reasoning_tool()
            results["reasoning_tool"] = count
        except Exception as e:
            logger.debug(f"Reasoning tool discovery failed: {e}")
            results["reasoning_tool"] = 0
        
        # MCP tools (if MCP registry available)
        try:
            from ..mcp_registry import get_registry as get_mcp_registry
            mcp_registry = get_mcp_registry()
            count = await self.discover_from_mcp(mcp_registry)
            results["mcp"] = count
        except Exception as e:
            logger.debug(f"MCP discovery not available: {e}")
            results["mcp"] = 0
        
        # Skills (if skill registry available)
        try:
            from ..skill_registry import get_registry as get_skill_registry
            skill_registry = get_skill_registry()
            count = await self.discover_from_skills(skill_registry)
            results["skills"] = count
        except Exception as e:
            logger.debug(f"Skills discovery not available: {e}")
            results["skills"] = 0
        
        # Reasoning engines
        try:
            from ..reasoning_engine import EngineRegistry
            count = await self.discover_from_reasoning(EngineRegistry)
            results["reasoning"] = count
        except Exception as e:
            logger.debug(f"Reasoning discovery not available: {e}")
            results["reasoning"] = 0
        
        # RAG pipeline
        try:
            from ..rag.rag_pipeline import RAGPipeline
            rag_pipeline = RAGPipeline()
            count = await self.discover_from_rag(rag_pipeline)
            results["rag"] = count
        except Exception as e:
            logger.debug(f"RAG discovery not available: {e}")
            results["rag"] = 0
        
        # Orchestration patterns
        try:
            from ..orchestration.orchestrator import Orchestrator
            orchestrator = Orchestrator()
            count = await self.discover_from_orchestration(orchestrator)
            results["orchestration"] = count
        except Exception as e:
            logger.debug(f"Orchestration discovery not available: {e}")
            results["orchestration"] = 0
        
        self._initialized = True
        return results
    
    async def discover_from_mcp(self, mcp_registry) -> int:
        """Discover tools from MCP registry."""
        count = 0
        try:
            servers = mcp_registry.list_servers()
            for server in servers:
                if server.status.value != "healthy":
                    continue
                # Get capabilities from server
                caps = server.manifest.capabilities
                for cap in caps:
                    tool = ToolSpec(
                        name=f"mcp_{server.manifest.name}_{cap}",
                        description=f"MCP tool: {cap} from {server.manifest.name}",
                        schema={"type": "object", "properties": {}},
                        source=ToolSource.MCP,
                        capabilities=[ToolCapability(cap)] if cap in [c.value for c in ToolCapability] else [],
                        cost_estimate=0.001,
                        latency_estimate_ms=100,
                        reliability=0.9,
                        metadata={"mcp_server": server.manifest.name, "mcp_capability": cap}
                    )
                    if self.register_tool(tool):
                        count += 1
        except Exception as e:
            logger.error(f"MCP discovery failed: {e}")
        return count
    
    async def discover_from_skills(self, skill_registry) -> int:
        """Discover tools from skill registry."""
        count = 0
        try:
            for skill in skill_registry.list_skills(loaded_only=True):
                if skill.module and hasattr(skill.module, 'TOOLS'):
                    tools = getattr(skill.module, 'TOOLS', {})
                    for name, func in tools.items():
                        tool = self._create_tool_from_function(
                            f"skill_{skill.name}_{name}",
                            func,
                            ToolSource.SKILL,
                            {"skill": skill.name}
                        )
                        if self.register_tool(tool):
                            count += 1
        except Exception as e:
            logger.error(f"Skill discovery failed: {e}")
        return count
    
    async def discover_from_reasoning(self, engine_registry) -> int:
        """Discover tools from reasoning engine registry."""
        count = 0
        try:
            for name in engine_registry.list_engines():
                engine_class = engine_registry.get(name)
                tool = ToolSpec(
                    name=f"reasoning_{name}",
                    description=f"Reasoning engine: {name}",
                    schema={
                        "type": "object",
                        "properties": {
                            "problem": {"type": "string"},
                            "context": {"type": "object"},
                            "max_iterations": {"type": "integer", "default": 10}
                        },
                        "required": ["problem"]
                    },
                    source=ToolSource.REASONING,
                    capabilities=[ToolCapability.REASON, ToolCapability.PLAN],
                    cost_estimate=0.01,
                    latency_estimate_ms=5000,
                    reliability=0.85,
                    metadata={"engine": name}
                )
                if self.register_tool(tool):
                    count += 1
        except Exception as e:
            logger.error(f"Reasoning discovery failed: {e}")
        return count
    
    async def discover_from_rag(self, rag_pipeline) -> int:
        """Discover tools from RAG pipeline."""
        count = 0
        try:
            # RAG query tool
            tool = ToolSpec(
                name="rag_query",
                description="Query the RAG pipeline for knowledge retrieval",
                schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                        "stream": {"type": "boolean", "default": False}
                    },
                    "required": ["query"]
                },
                source=ToolSource.RAG,
                capabilities=[ToolCapability.SEARCH, ToolCapability.QUERY],
                cost_estimate=0.005,
                latency_estimate_ms=2000,
                reliability=0.9,
                metadata={"pipeline": "rag"}
            )
            if self.register_tool(tool):
                count += 1
            
            # RAG ingest tool
            tool = ToolSpec(
                name="rag_ingest",
                description="Ingest documents into the RAG pipeline",
                schema={
                    "type": "object",
                    "properties": {
                        "documents": {"type": "array", "items": {"type": "object"}},
                        "chunker": {"type": "string"}
                    },
                    "required": ["documents"]
                },
                source=ToolSource.RAG,
                capabilities=[ToolCapability.WRITE, ToolCapability.TRANSFORM],
                cost_estimate=0.01,
                latency_estimate_ms=10000,
                reliability=0.9,
                metadata={"pipeline": "rag"}
            )
            if self.register_tool(tool):
                count += 1
        except Exception as e:
            logger.error(f"RAG discovery failed: {e}")
        return count
    
    async def discover_from_orchestration(self, orchestrator) -> int:
        """Discover tools from orchestration patterns."""
        count = 0
        try:
            patterns = orchestrator.patterns if hasattr(orchestrator, 'patterns') else {}
            for pattern_name, pattern in patterns.items():
                tool = ToolSpec(
                    name=f"orchestration_{pattern_name}",
                    description=f"Orchestration pattern: {pattern_name}",
                    schema={
                        "type": "object",
                        "properties": {
                            "task": {"type": "string"},
                            "payload": {"type": "object"},
                            "priority": {"type": "integer", "default": 0}
                        },
                        "required": ["task"]
                    },
                    source=ToolSource.ORCHESTRATION,
                    capabilities=[ToolCapability.PLAN, ToolCapability.EXECUTE],
                    cost_estimate=0.02,
                    latency_estimate_ms=30000,
                    reliability=0.8,
                    metadata={"pattern": pattern_name}
                )
                if self.register_tool(tool):
                    count += 1
        except Exception as e:
            logger.error(f"Orchestration discovery failed: {e}")
        return count
    
    async def discover_local_tools(self) -> int:
        """Discover local tools from swarm_mcp."""
        count = 0
        try:
            import swarm_mcp
            # Get all t_* functions
            for name in dir(swarm_mcp):
                if name.startswith('t_swarm_'):
                    func = getattr(swarm_mcp, name)
                    if callable(func):
                        tool_name = name[4:]  # Remove 't_swarm_' prefix
                        tool = self._create_tool_from_function(
                            f"local_{tool_name}",
                            func,
                            ToolSource.LOCAL,
                            {}
                        )
                        if self.register_tool(tool):
                            count += 1
        except Exception as e:
            logger.error(f"Local tools discovery failed: {e}")
        return count
    
    async def _discover_reasoning_tool(self) -> int:
        """Add built-in reasoning tool for planning."""
        try:
            # Simple reasoning tool that uses the reasoning engines
            async def reasoning_tool(args: Dict[str, Any]) -> Dict[str, Any]:
                problem = args.get("problem", "")
                context = args.get("context", {})
                
                # Try to use reasoning engines if available
                try:
                    from ..reasoning_engine import EngineRegistry
                    registry = EngineRegistry()
                    engines = registry.list_engines()
                    if engines:
                        engine = engines[0]  # Use first available
                        trace = await engine.reason(problem, context)
                        return {
                            "analysis": trace.final_answer,
                            "confidence": trace.confidence if hasattr(trace, 'confidence') else 0.8,
                            "steps": len(trace.steps) if hasattr(trace, 'steps') else 1
                        }
                except Exception:
                    pass
                
                # Fallback: simple analysis
                return {
                    "analysis": f"Analyzed: {problem[:200]}",
                    "confidence": 0.7,
                    "steps": 1
                }
            
            tool = self._create_tool_from_function(
                "local_reasoning",
                reasoning_tool,
                ToolSource.LOCAL,
                {}
            )
            # Override capabilities to include REASON
            tool.capabilities = [ToolCapability.REASON, ToolCapability.PLAN, ToolCapability.ANALYZE]
            if self.register_tool(tool):
                return 1
        except Exception as e:
            logger.error(f"Reasoning tool discovery failed: {e}")
        return 0
    
    def _create_tool_from_function(
        self,
        name: str,
        func: Callable,
        source: ToolSource,
        metadata: Dict[str, Any]
    ) -> ToolSpec:
        """Create ToolSpec from a function."""
        sig = inspect.signature(func)
        hints = get_type_hints(func)
        doc = inspect.getdoc(func) or ""
        
        properties = {}
        required = []
        
        for param_name, param in sig.parameters.items():
            if param_name in ('a', 'args', 'kwargs', 'self', 'cls'):
                continue
            
            param_type = hints.get(param_name, Any)
            type_str = self._type_to_json_schema(param_type)
            
            properties[param_name] = {
                "type": type_str,
                "description": f"Parameter {param_name}"
            }
            
            if param.default == inspect.Parameter.empty:
                required.append(param_name)
            else:
                properties[param_name]["default"] = param.default
        
        schema = {
            "type": "object",
            "properties": properties,
            "required": required
        }
        
        # Infer capabilities from name
        capabilities = self._infer_capabilities(name)
        
        return ToolSpec(
            name=name,
            description=doc.split('\n')[0] if doc else f"Tool: {name}",
            schema=schema,
            source=source,
            capabilities=capabilities,
            cost_estimate=0.001,
            latency_estimate_ms=1000,
            reliability=0.95,
            metadata=metadata,
            _callable=func,
            _async=asyncio.iscoroutinefunction(func)
        )
    
    def _type_to_json_schema(self, type_hint: Any) -> str:
        """Convert Python type to JSON schema type."""
        if hasattr(type_hint, '__origin__'):
            origin = type_hint.__origin__
            if origin in (list, List, set, Set):
                return "array"
            if origin in (dict, Dict):
                return "object"
            if origin == Union:
                args = type_hint.__args__
                if type(None) in args:
                    return self._type_to_json_schema([a for a in args if a != type(None)][0])
        
        type_map = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            dict: "object",
            list: "array",
            Any: "string"
        }
        return type_map.get(type_hint, "string")
    
    def _infer_capabilities(self, name: str) -> List[ToolCapability]:
        """Infer capabilities from tool name."""
        caps = []
        name_lower = name.lower()
        
        capability_keywords = {
            ToolCapability.READ: ['read', 'get', 'fetch', 'list', 'view'],
            ToolCapability.WRITE: ['write', 'create', 'add', 'insert', 'save', 'edit', 'update'],
            ToolCapability.EXECUTE: ['exec', 'run', 'shell', 'bash', 'command'],
            ToolCapability.SEARCH: ['search', 'find', 'query', 'websearch'],
            ToolCapability.ANALYZE: ['analyze', 'inspect', 'check', 'validate'],
            ToolCapability.GENERATE: ['generate', 'create', 'gen', 'make'],
            ToolCapability.TRANSFORM: ['transform', 'convert', 'process', 'edit'],
            ToolCapability.QUERY: ['query', 'ask', 'question'],
            ToolCapability.DEPLOY: ['deploy', 'publish', 'release'],
            ToolCapability.MONITOR: ['monitor', 'watch', 'observe', 'status'],
            ToolCapability.REASON: ['reason', 'think', 'plan'],
            ToolCapability.PLAN: ['plan', 'schedule', 'orchestrate'],
            ToolCapability.MEMORY: ['memory', 'remember', 'recall', 'store'],
            ToolCapability.VISION: ['vision', 'image', 'see', 'look'],
            ToolCapability.AUDIO: ['audio', 'sound', 'voice'],
            ToolCapability.FILESYSTEM: ['file', 'fs', 'path', 'dir'],
            ToolCapability.NETWORK: ['http', 'network', 'web', 'api'],
            ToolCapability.DATABASE: ['db', 'sql', 'database', 'query'],
            ToolCapability.GIT: ['git', 'commit', 'push', 'pull'],
            ToolCapability.DOCKER: ['docker', 'container'],
            ToolCapability.KUBERNETES: ['k8s', 'kubernetes', 'pod'],
            ToolCapability.CLOUD: ['cloud', 'aws', 'gcp', 'azure'],
            ToolCapability.AI_3D: ['3d', 'model', 'mesh'],
            ToolCapability.AI_IMAGE: ['image', 'picture', 'photo'],
        }
        
        for cap, keywords in capability_keywords.items():
            if any(kw in name_lower for kw in keywords):
                caps.append(cap)
        
        return caps if caps else [ToolCapability.EXECUTE]
    
    # ==================== Invocation ====================
    
    async def invoke_tool(self, name: str, args: Dict[str, Any]) -> Any:
        """Invoke a tool by name with arguments."""
        tool = self.get_tool(name)
        if not tool:
            raise ValueError(f"Tool not found: {name}")
        
        if not tool._callable:
            raise ValueError(f"Tool {name} has no callable implementation")
        
        try:
            if tool._async:
                return await tool._callable(args)
            else:
                return tool._callable(args)
        except Exception as e:
            logger.error(f"Tool {name} invocation failed: {e}")
            raise
    
    def invoke_tool_sync(self, name: str, args: Dict[str, Any]) -> Any:
        """Synchronously invoke a tool."""
        tool = self.get_tool(name)
        if not tool:
            raise ValueError(f"Tool not found: {name}")
        
        if not tool._callable:
            raise ValueError(f"Tool {name} has no callable implementation")
        
        try:
            if tool._async:
                return asyncio.run(tool._callable(args))
            else:
                return tool._callable(args)
        except Exception as e:
            logger.error(f"Tool {name} invocation failed: {e}")
            raise
    
    # ==================== Statistics ====================
    
    def get_stats(self) -> Dict[str, Any]:
        """Get registry statistics."""
        with self._lock:
            by_source = {}
            for source, tools in self._tools_by_source.items():
                by_source[source.value] = len(tools)
            
            by_capability = {}
            for cap, names in self._tools_by_capability.items():
                by_capability[cap.value] = len(names)
            
            return {
                "total_tools": len(self._tools),
                "by_source": by_source,
                "by_capability": by_capability,
                "providers": list(self._providers.keys()),
                "initialized": self._initialized
            }
    
    def export_schema(self) -> Dict[str, Any]:
        """Export all tool schemas for LLM function calling."""
        with self._lock:
            return {
                "tools": [tool.to_dict() for tool in self._tools.values()]
            }


# Decorator for easy tool registration
def tool(
    name: str,
    description: str,
    source: ToolSource = ToolSource.CUSTOM,
    capabilities: Optional[List[ToolCapability]] = None,
    cost_estimate: float = 0.0,
    latency_estimate_ms: int = 0,
    reliability: float = 1.0,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None
):
    """Decorator to register a function as a tool."""
    def decorator(func: Callable) -> Callable:
        registry = get_registry()
        tool_spec = registry._create_tool_from_function(name, func, source, metadata or {})
        tool_spec.description = description
        tool_spec.cost_estimate = cost_estimate
        tool_spec.latency_estimate_ms = latency_estimate_ms
        tool_spec.reliability = reliability
        tool_spec.tags = tags or []
        tool_spec.capabilities = capabilities or tool_spec.capabilities
        registry.register_tool(tool_spec)
        return func
    return decorator


# Global registry instance
_default_registry: Optional[ToolRegistry] = None


def get_registry(config: Optional[Any] = None) -> ToolRegistry:
    """Get or create default tool registry."""
    global _default_registry
    if _default_registry is None:
        _default_registry = ToolRegistry(config)
    return _default_registry


def reset_registry() -> None:
    """Reset default registry (for testing)."""
    global _default_registry
    _default_registry = None


# CLI for registry management
def main():
    """CLI for tool registry management."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Tool Registry CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # list command
    list_parser = subparsers.add_parser('list', help='List all tools')
    list_parser.add_argument('--source', help='Filter by source')
    list_parser.add_argument('--capability', help='Filter by capability')
    list_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # search command
    search_parser = subparsers.add_parser('search', help='Search tools')
    search_parser.add_argument('query', help='Search query')
    search_parser.add_argument('--capability', action='append', help='Required capabilities')
    search_parser.add_argument('--source', help='Filter by source')
    search_parser.add_argument('--limit', type=int, default=20, help='Max results')
    search_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # info command
    info_parser = subparsers.add_parser('info', help='Show tool info')
    info_parser.add_argument('name', help='Tool name')
    info_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # stats command
    stats_parser = subparsers.add_parser('stats', help='Show registry stats')
    stats_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # export command
    export_parser = subparsers.add_parser('export', help='Export tool schemas')
    export_parser.add_argument('--output', help='Output file')
    
    args = parser.parse_args()
    
    registry = get_registry()
    
    # Run async discovery if needed
    if not registry._initialized:
        asyncio.run(registry.discover_all())
    
    if args.command == 'list':
        source = ToolSource(args.source) if args.source else None
        tools = registry.list_tools(source)
        
        if args.json:
            print(json.dumps([t.to_dict() for t in tools], indent=2))
        else:
            for tool in tools:
                caps = ", ".join(c.value for c in tool.capabilities)
                print(f"{tool.name} ({tool.source.value}) - {tool.description}")
                print(f"  Capabilities: {caps}")
                print(f"  Cost: ${tool.cost_estimate:.4f}, Latency: {tool.latency_estimate_ms}ms")
                print()
    
    elif args.command == 'search':
        capabilities = [ToolCapability(c) for c in args.capability] if args.capability else None
        source = ToolSource(args.source) if args.source else None
        tools = registry.find_tools(
            query=args.query,
            capabilities=capabilities,
            source=source,
            limit=args.limit
        )
        
        if args.json:
            print(json.dumps([t.to_dict() for t in tools], indent=2))
        else:
            for tool in tools:
                print(f"{tool.name} ({tool.source.value}) - {tool.description}")
    
    elif args.command == 'info':
        tool = registry.get_tool(args.name)
        if tool:
            if args.json:
                print(json.dumps(tool.to_dict(), indent=2))
            else:
                print(f"Name: {tool.name}")
                print(f"Source: {tool.source.value}")
                print(f"Description: {tool.description}")
                print(f"Capabilities: {', '.join(c.value for c in tool.capabilities)}")
                print(f"Cost: ${tool.cost_estimate:.4f}")
                print(f"Latency: {tool.latency_estimate_ms}ms")
                print(f"Reliability: {tool.reliability}")
                print(f"Schema: {json.dumps(tool.schema, indent=2)}")
        else:
            print(f"Tool not found: {args.name}")
            exit(1)
    
    elif args.command == 'stats':
        stats = registry.get_stats()
        if args.json:
            print(json.dumps(stats, indent=2))
        else:
            print(f"Total tools: {stats['total_tools']}")
            print(f"By source: {stats['by_source']}")
            print(f"By capability: {stats['by_capability']}")
            print(f"Providers: {stats['providers']}")
    
    elif args.command == 'export':
        schema = registry.export_schema()
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(schema, f, indent=2)
            print(f"Exported to {args.output}")
        else:
            print(json.dumps(schema, indent=2))


if __name__ == "__main__":
    main()