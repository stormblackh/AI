#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Memory + Knowledge Graph MCP Server.

Tools:
- memory_add: Add episodic memory with entities and relations
- memory_search: Search episodic memories
- kg_entity: Manage knowledge graph entities (get, list, create, update, delete)
- kg_relation: Manage knowledge graph relations (get, list, create, delete)
- kg_community: Detect and manage communities (detect, get, list)

Backends:
- Graphiti (graphiti-core): Temporal knowledge graph with episodic memory
- Zep (zep-python): Long-term memory with knowledge graph
- Auto-detect: Uses whichever is installed
"""
import sys
import os
import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from abc import ABC, abstractmethod

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, run_server

logger = logging.getLogger("mcp-server.memory_kg_mcp")


class MemoryBackend(str, Enum):
    """Supported memory backends."""
    GRAPHITI = "graphiti"
    ZEP = "zep"
    AUTO = "auto"


class KGEntityAction(str, Enum):
    GET = "get"
    LIST = "list"
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"


class KGRelationAction(str, Enum):
    GET = "get"
    LIST = "list"
    CREATE = "create"
    DELETE = "delete"


class KGCommunityAction(str, Enum):
    DETECT = "detect"
    GET = "get"
    LIST = "list"


class CommunityAlgorithm(str, Enum):
    LOUVAIN = "louvain"
    LEIDEN = "leiden"


@dataclass
class MemoryConfig:
    """Configuration for memory backends."""
    backend: MemoryBackend = MemoryBackend.AUTO
    
    # Graphiti config
    graphiti_neo4j_uri: Optional[str] = None
    graphiti_neo4j_user: str = "neo4j"
    graphiti_neo4j_password: Optional[str] = None
    graphiti_database: str = "neo4j"
    
    # Zep config
    zep_api_url: Optional[str] = None
    zep_api_key: Optional[str] = None
    zep_project: str = "default"


class MemoryBackendBase(ABC):
    """Abstract base class for memory backends."""
    
    def __init__(self, config: MemoryConfig):
        self.config = config
        self.client = None
        self._logger = logging.getLogger(f"mcp-server.memory_kg_mcp.{self.__class__.__name__.lower()}")
    
    @abstractmethod
    async def connect(self):
        pass
    
    @abstractmethod
    async def disconnect(self):
        pass
    
    @abstractmethod
    async def add_memory(
        self, 
        episode: str, 
        entities: Optional[List[Dict]] = None,
        relations: Optional[List[Dict]] = None,
        source: Optional[str] = None
    ) -> str:
        """Add episodic memory. Returns episode_id."""
        pass
    
    @abstractmethod
    async def search_memory(
        self, 
        query: str, 
        limit: int = 10,
        time_range: Optional[Dict] = None
    ) -> List[Dict]:
        """Search episodic memories."""
        pass
    
    @abstractmethod
    async def kg_entity(
        self,
        action: KGEntityAction,
        name: Optional[str] = None,
        type_: Optional[str] = None,
        properties: Optional[Dict] = None
    ) -> Any:
        """Manage KG entities."""
        pass
    
    @abstractmethod
    async def kg_relation(
        self,
        action: KGRelationAction,
        from_entity: Optional[str] = None,
        to_entity: Optional[str] = None,
        relation_type: Optional[str] = None,
        properties: Optional[Dict] = None
    ) -> Any:
        """Manage KG relations."""
        pass
    
    @abstractmethod
    async def kg_community(
        self,
        action: KGCommunityAction,
        algorithm: CommunityAlgorithm = CommunityAlgorithm.LOUVAIN,
        min_size: int = 3
    ) -> Any:
        """Manage KG communities."""
        pass


class GraphitiBackend(MemoryBackendBase):
    """Graphiti backend for temporal knowledge graph."""
    
    async def connect(self):
        try:
            from graphiti_core import Graphiti
            from graphiti_core.nodes import EpisodeType
            
            uri = self.config.graphiti_neo4j_uri or os.getenv("GRAPHITI_NEO4J_URI", "bolt://localhost:7687")
            user = self.config.graphiti_neo4j_user or os.getenv("GRAPHITI_NEO4J_USER", "neo4j")
            password = self.config.graphiti_neo4j_password or os.getenv("GRAPHITI_NEO4J_PASSWORD")
            database = self.config.graphiti_database or os.getenv("GRAPHITI_DATABASE", "neo4j")
            
            if not password:
                raise ValueError("Graphiti Neo4j password not configured")
            
            self.client = Graphiti(uri, user, password, database=database)
            await self.client.build_indices_and_constraints()
            self._logger.info("Connected to Graphiti (Neo4j)")
        except ImportError:
            raise ImportError("graphiti-core required for Graphiti backend: pip install graphiti-core")
    
    async def disconnect(self):
        if self.client:
            await self.client.close()
    
    async def add_memory(
        self, 
        episode: str, 
        entities: Optional[List[Dict]] = None,
        relations: Optional[List[Dict]] = None,
        source: Optional[str] = None
    ) -> str:
        from graphiti_core.nodes import EpisodeType
        
        episode_data = {
            "name": f"episode_{datetime.utcnow().isoformat()}",
            "content": episode,
            "source": source or "mcp",
            "source_description": "Added via MCP server"
        }
        
        # Add entities and relations if provided
        if entities:
            episode_data["entities"] = entities
        if relations:
            episode_data["relations"] = relations
        
        result = await self.client.add_episode(**episode_data)
        return result.episode.uuid if hasattr(result, 'episode') else str(result)
    
    async def search_memory(
        self, 
        query: str, 
        limit: int = 10,
        time_range: Optional[Dict] = None
    ) -> List[Dict]:
        results = await self.client.search(query, num_results=limit)
        
        episodes = []
        for r in results:
            episodes.append({
                "id": r.uuid if hasattr(r, 'uuid') else str(r),
                "content": r.content if hasattr(r, 'content') else str(r),
                "score": r.score if hasattr(r, 'score') else 1.0,
                "timestamp": r.created_at.isoformat() if hasattr(r, 'created_at') else None,
                "source": r.source if hasattr(r, 'source') else None
            })
        return episodes
    
    async def kg_entity(
        self,
        action: KGEntityAction,
        name: Optional[str] = None,
        type_: Optional[str] = None,
        properties: Optional[Dict] = None
    ) -> Any:
        if action == KGEntityAction.CREATE:
            if not name or not type_:
                raise ValueError("name and type required for create")
            # Graphiti creates entities through episodes
            return {"action": "create", "name": name, "type": type_, "properties": properties}
        
        elif action == KGEntityAction.GET:
            if not name:
                raise ValueError("name required for get")
            # Search for entity
            results = await self.client.search(name, num_results=1)
            return results[0] if results else None
        
        elif action == KGEntityAction.LIST:
            # Get all entities (via search with broad query)
            results = await self.client.search("", num_results=100)
            return [r for r in results if hasattr(r, 'name')]
        
        elif action == KGEntityAction.UPDATE:
            if not name:
                raise ValueError("name required for update")
            # Update via adding new episode with updated info
            return {"action": "update", "name": name, "properties": properties}
        
        elif action == KGEntityAction.DELETE:
            if not name:
                raise ValueError("name required for delete")
            # Graphiti doesn't directly support entity deletion
            return {"action": "delete", "name": name, "status": "not_supported_directly"}
        
        return {"error": f"Unknown action: {action}"}
    
    async def kg_relation(
        self,
        action: KGRelationAction,
        from_entity: Optional[str] = None,
        to_entity: Optional[str] = None,
        relation_type: Optional[str] = None,
        properties: Optional[Dict] = None
    ) -> Any:
        if action == KGRelationAction.CREATE:
            if not from_entity or not to_entity or not relation_type:
                raise ValueError("from_entity, to_entity, and relation_type required for create")
            # Relations created through episodes
            return {"action": "create", "from": from_entity, "to": to_entity, "type": relation_type, "properties": properties}
        
        elif action == KGRelationAction.GET:
            # Search for relations
            query = f"{from_entity} {relation_type} {to_entity}" if from_entity and to_entity else relation_type
            results = await self.client.search(query, num_results=10)
            return results
        
        elif action == KGRelationAction.LIST:
            results = await self.client.search("", num_results=100)
            return results
        
        elif action == KGRelationAction.DELETE:
            return {"action": "delete", "status": "not_supported_directly"}
        
        return {"error": f"Unknown action: {action}"}
    
    async def kg_community(
        self,
        action: KGCommunityAction,
        algorithm: CommunityAlgorithm = CommunityAlgorithm.LOUVAIN,
        min_size: int = 3
    ) -> Any:
        # Graphiti doesn't have built-in community detection
        # Would need custom Cypher queries
        if action == KGCommunityAction.DETECT:
            return {
                "action": "detect",
                "algorithm": algorithm.value,
                "min_size": min_size,
                "status": "not_implemented",
                "note": "Community detection requires custom Cypher queries"
            }
        return {"error": f"Unknown action: {action}"}


class ZepBackend(MemoryBackendBase):
    """Zep backend for long-term memory with knowledge graph."""
    
    async def connect(self):
        try:
            from zep_python import ZepClient
            
            api_url = self.config.zep_api_url or os.getenv("ZEP_API_URL", "http://localhost:8000")
            api_key = self.config.zep_api_key or os.getenv("ZEP_API_KEY")
            project = self.config.zep_project or os.getenv("ZEP_PROJECT", "default")
            
            self.client = ZepClient(api_url=api_url, api_key=api_key)
            self.project = project
            self._logger.info(f"Connected to Zep: {api_url}")
        except ImportError:
            raise ImportError("zep-python required for Zep backend: pip install zep-python")
    
    async def disconnect(self):
        # Zep client doesn't have explicit close
        self.client = None
    
    async def add_memory(
        self, 
        episode: str, 
        entities: Optional[List[Dict]] = None,
        relations: Optional[List[Dict]] = None,
        source: Optional[str] = None
    ) -> str:
        # Zep uses sessions/users for memory
        # Create a session or use default
        session_id = f"session_{datetime.utcnow().timestamp()}"
        
        # Add memory to session
        await self.client.memory.add_session_memory(
            session_id=session_id,
            messages=[{"role": "user", "content": episode}],
            metadata={"source": source or "mcp", "entities": entities, "relations": relations}
        )
        return session_id
    
    async def search_memory(
        self, 
        query: str, 
        limit: int = 10,
        time_range: Optional[Dict] = None
    ) -> List[Dict]:
        # Zep search across all sessions
        results = await self.client.memory.search_memory(
            query=query,
            limit=limit
        )
        
        episodes = []
        for r in results:
            episodes.append({
                "id": r.session_id if hasattr(r, 'session_id') else str(r),
                "content": r.content if hasattr(r, 'content') else str(r),
                "score": r.score if hasattr(r, 'score') else 1.0,
                "timestamp": r.created_at.isoformat() if hasattr(r, 'created_at') else None,
                "metadata": r.metadata if hasattr(r, 'metadata') else {}
            })
        return episodes
    
    async def kg_entity(
        self,
        action: KGEntityAction,
        name: Optional[str] = None,
        type_: Optional[str] = None,
        properties: Optional[Dict] = None
    ) -> Any:
        if action == KGEntityAction.CREATE:
            # Zep entities are extracted automatically from memory
            return {"action": "create", "name": name, "type": type_, "properties": properties, "note": "Entities auto-extracted"}
        
        elif action == KGEntityAction.GET:
            if not name:
                raise ValueError("name required for get")
            # Search graph for entity
            results = await self.client.graph.search_entities(name, limit=1)
            return results[0] if results else None
        
        elif action == KGEntityAction.LIST:
            results = await self.client.graph.list_entities(limit=100)
            return results
        
        elif action == KGEntityAction.UPDATE:
            if not name:
                raise ValueError("name required for update")
            # Zep doesn't directly support entity update
            return {"action": "update", "name": name, "status": "auto_managed"}
        
        elif action == KGEntityAction.DELETE:
            if not name:
                raise ValueError("name required for delete")
            return {"action": "delete", "name": name, "status": "not_supported"}
        
        return {"error": f"Unknown action: {action}"}
    
    async def kg_relation(
        self,
        action: KGRelationAction,
        from_entity: Optional[str] = None,
        to_entity: Optional[str] = None,
        relation_type: Optional[str] = None,
        properties: Optional[Dict] = None
    ) -> Any:
        if action == KGRelationAction.CREATE:
            # Relations auto-extracted
            return {"action": "create", "from": from_entity, "to": to_entity, "type": relation_type, "note": "Relations auto-extracted"}
        
        elif action == KGRelationAction.GET:
            results = await self.client.graph.search_relations(from_entity or "", relation_type or "", limit=10)
            return results
        
        elif action == KGRelationAction.LIST:
            results = await self.client.graph.list_relations(limit=100)
            return results
        
        elif action == KGRelationAction.DELETE:
            return {"action": "delete", "status": "not_supported"}
        
        return {"error": f"Unknown action: {action}"}
    
    async def kg_community(
        self,
        action: KGCommunityAction,
        algorithm: CommunityAlgorithm = CommunityAlgorithm.LOUVAIN,
        min_size: int = 3
    ) -> Any:
        if action == KGCommunityAction.DETECT:
            # Zep doesn't have built-in community detection
            return {
                "action": "detect",
                "algorithm": algorithm.value,
                "min_size": min_size,
                "status": "not_implemented"
            }
        
        elif action == KGCommunityAction.LIST:
            return {"communities": [], "note": "Community detection not available"}
        
        return {"error": f"Unknown action: {action}"}


class MemoryKGServer(MCPServerBase):
    """Memory + Knowledge Graph MCP Server with multi-backend support."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = MemoryConfig()
        self.backends: Dict[MemoryBackend, MemoryBackendBase] = {}
        self.current_backend: Optional[MemoryBackendBase] = None
        self._load_config()
    
    def _load_config(self):
        """Load configuration from environment variables."""
        backend_str = os.getenv("MEMORY_BACKEND", "auto").lower()
        try:
            self.config.backend = MemoryBackend(backend_str)
        except ValueError:
            self._logger.warning(f"Unknown backend {backend_str}, defaulting to auto")
            self.config.backend = MemoryBackend.AUTO
        
        # Graphiti config
        self.config.graphiti_neo4j_uri = os.getenv("GRAPHITI_NEO4J_URI")
        self.config.graphiti_neo4j_user = os.getenv("GRAPHITI_NEO4J_USER", "neo4j")
        self.config.graphiti_neo4j_password = os.getenv("GRAPHITI_NEO4J_PASSWORD")
        self.config.graphiti_database = os.getenv("GRAPHITI_DATABASE", "neo4j")
        
        # Zep config
        self.config.zep_api_url = os.getenv("ZEP_API_URL")
        self.config.zep_api_key = os.getenv("ZEP_API_KEY")
        self.config.zep_project = os.getenv("ZEP_PROJECT", "default")
    
    def _get_backend(self, backend: Optional[str] = None) -> MemoryBackendBase:
        """Get or create backend instance."""
        if backend:
            backend_enum = MemoryBackend(backend)
        else:
            # Auto-detect: try Graphiti first, then Zep
            if self.config.backend == MemoryBackend.AUTO:
                # Check what's installed
                try:
                    import graphiti_core
                    backend_enum = MemoryBackend.GRAPHITI
                except ImportError:
                    try:
                        import zep_python
                        backend_enum = MemoryBackend.ZEP
                    except ImportError:
                        raise RuntimeError("No memory backend installed. Install graphiti-core or zep-python")
            else:
                backend_enum = self.config.backend
        
        if backend_enum not in self.backends:
            if backend_enum == MemoryBackend.GRAPHITI:
                self.backends[backend_enum] = GraphitiBackend(self.config)
            elif backend_enum == MemoryBackend.ZEP:
                self.backends[backend_enum] = ZepBackend(self.config)
            else:
                raise ValueError(f"Unsupported backend: {backend_enum}")
        
        return self.backends[backend_enum]
    
    async def _ensure_connected(self, backend: Optional[str] = None):
        """Ensure backend is connected."""
        be = self._get_backend(backend)
        if be.client is None:
            await be.connect()
        self.current_backend = be
        return be
    
    async def register_tools(self):
        """Register all memory and knowledge graph tools."""
        
        @self.tool(
            "memory_add",
            "Add episodic memory with optional entities and relations",
            {
                "type": "object",
                "properties": {
                    "episode": {"type": "string", "description": "Episode content/text"},
                    "entities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "type": {"type": "string"},
                                "properties": {"type": "object"}
                            },
                            "required": ["name", "type"]
                        },
                        "description": "Optional list of entities in the episode"
                    },
                    "relations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "from": {"type": "string"},
                                "to": {"type": "string"},
                                "type": {"type": "string"},
                                "properties": {"type": "object"}
                            },
                            "required": ["from", "to", "type"]
                        },
                        "description": "Optional list of relations between entities"
                    },
                    "source": {"type": "string", "description": "Optional source identifier"}
                },
                "required": ["episode"]
            }
        )
        async def memory_add(args: Dict) -> Any:
            episode = args["episode"]
            entities = args.get("entities")
            relations = args.get("relations")
            source = args.get("source")
            
            backend = await self._ensure_connected()
            episode_id = await backend.add_memory(episode, entities, relations, source)
            return {"episode_id": episode_id, "status": "added"}
        
        @self.tool(
            "memory_search",
            "Search episodic memories by query",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "default": 10, "description": "Maximum results"},
                    "time_range": {
                        "type": "object",
                        "properties": {
                            "start": {"type": "string", "format": "date-time"},
                            "end": {"type": "string", "format": "date-time"}
                        },
                        "description": "Optional time range filter"
                    }
                },
                "required": ["query"]
            }
        )
        async def memory_search(args: Dict) -> Any:
            query = args["query"]
            limit = args.get("limit", 10)
            time_range = args.get("time_range")
            
            backend = await self._ensure_connected()
            results = await backend.search_memory(query, limit, time_range)
            return {"results": results, "count": len(results)}
        
        @self.tool(
            "kg_entity",
            "Manage knowledge graph entities",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "list", "create", "update", "delete"],
                        "description": "Action to perform"
                    },
                    "name": {"type": "string", "description": "Entity name"},
                    "type": {"type": "string", "description": "Entity type (for create)"},
                    "properties": {"type": "object", "description": "Entity properties"}
                },
                "required": ["action"]
            }
        )
        async def kg_entity(args: Dict) -> Any:
            action = KGEntityAction(args["action"])
            name = args.get("name")
            type_ = args.get("type")
            properties = args.get("properties")
            
            backend = await self._ensure_connected()
            result = await backend.kg_entity(action, name, type_, properties)
            return result
        
        @self.tool(
            "kg_relation",
            "Manage knowledge graph relations",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "list", "create", "delete"],
                        "description": "Action to perform"
                    },
                    "from_entity": {"type": "string", "description": "Source entity name"},
                    "to_entity": {"type": "string", "description": "Target entity name"},
                    "relation_type": {"type": "string", "description": "Relation type"},
                    "properties": {"type": "object", "description": "Relation properties"}
                },
                "required": ["action"]
            }
        )
        async def kg_relation(args: Dict) -> Any:
            action = KGRelationAction(args["action"])
            from_entity = args.get("from_entity")
            to_entity = args.get("to_entity")
            relation_type = args.get("relation_type")
            properties = args.get("properties")
            
            backend = await self._ensure_connected()
            result = await backend.kg_relation(action, from_entity, to_entity, relation_type, properties)
            return result
        
        @self.tool(
            "kg_community",
            "Detect and manage knowledge graph communities",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["detect", "get", "list"],
                        "description": "Action to perform"
                    },
                    "algorithm": {
                        "type": "string",
                        "enum": ["louvain", "leiden"],
                        "default": "louvain",
                        "description": "Community detection algorithm"
                    },
                    "min_size": {"type": "integer", "default": 3, "description": "Minimum community size"}
                },
                "required": ["action"]
            }
        )
        async def kg_community(args: Dict) -> Any:
            action = KGCommunityAction(args["action"])
            algorithm = CommunityAlgorithm(args.get("algorithm", "louvain"))
            min_size = args.get("min_size", 3)
            
            backend = await self._ensure_connected()
            result = await backend.kg_community(action, algorithm, min_size)
            return result
    
    async def register_resources(self):
        """Register resources for configuration and status."""
        
        @self.resource("memory://config", "config", "Memory server configuration", "application/json")
        async def config_resource(args):
            return json.dumps({
                "backend": self.config.backend.value,
                "graphiti": {
                    "neo4j_uri": self.config.graphiti_neo4j_uri,
                    "database": self.config.graphiti_database
                } if self.config.graphiti_neo4j_uri else None,
                "zep": {
                    "api_url": self.config.zep_api_url,
                    "project": self.config.zep_project
                } if self.config.zep_api_url else None
            }, indent=2)
        
        @self.resource("memory://backends", "backends", "Available memory backends", "application/json")
        async def backends_resource(args):
            available = []
            try:
                import graphiti_core
                available.append("graphiti")
            except ImportError:
                pass
            try:
                import zep_python
                available.append("zep")
            except ImportError:
                pass
            
            return json.dumps({
                "available": available,
                "current": self.config.backend.value,
                "status": {
                    "graphiti": "graphiti" in self.backends and self.backends[MemoryBackend.GRAPHITI].client is not None,
                    "zep": "zep" in self.backends and self.backends[MemoryBackend.ZEP].client is not None
                }
            }, indent=2)
    
    async def shutdown(self):
        """Cleanup connections on shutdown."""
        for backend in self.backends.values():
            try:
                await backend.disconnect()
            except Exception as e:
                self._logger.error(f"Error disconnecting backend: {e}")
        await super().shutdown()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    
    server = MemoryKGServer(
        name="memory-kg-mcp",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    asyncio.run(run_server(server))