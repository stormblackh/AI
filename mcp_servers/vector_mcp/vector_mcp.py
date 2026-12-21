#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vector MCP Server - Vector database operations with multiple engine support.

Tools:
- vector_upsert: Insert/update vectors in a collection
- vector_search: Search vectors by similarity
- vector_delete: Delete vectors by IDs
- vector_collection: Manage collections (create, delete, list, info)

Engines:
- MongoDB: pymongo + Atlas Vector Search
- Redis: redis-py + RediSearch (FT.SEARCH)
- Qdrant: qdrant-client (local/cloud)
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

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, run_server

logger = logging.getLogger("mcp-server.vector_mcp")


class VectorEngine(str, Enum):
    """Supported vector database engines."""
    MONGODB = "mongodb"
    REDIS = "redis"
    QDRANT = "qdrant"


class DistanceMetric(str, Enum):
    """Distance metrics for vector search."""
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT = "dot"


@dataclass
class VectorConfig:
    """Configuration for vector database connections."""
    engine: VectorEngine = VectorEngine.QDRANT
    mongodb_uri: Optional[str] = None
    mongodb_database: str = "vector_db"
    redis_url: Optional[str] = None
    redis_index_prefix: str = "vec_idx"
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_collection_prefix: str = "vec_"


class VectorDBBase:
    """Abstract base class for vector database engines."""
    
    def __init__(self, config: VectorConfig):
        self.config = config
        self.client = None
    
    async def connect(self):
        raise NotImplementedError
    
    async def disconnect(self):
        raise NotImplementedError
    
    async def upsert(self, collection: str, vectors: List[Dict]) -> int:
        raise NotImplementedError
    
    async def search(
        self, 
        collection: str, 
        query_vector: List[float], 
        top_k: int = 10,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        raise NotImplementedError
    
    async def delete(self, collection: str, ids: List[str]) -> int:
        raise NotImplementedError
    
    async def create_collection(
        self, 
        collection: str, 
        dimension: int, 
        distance: DistanceMetric = DistanceMetric.COSINE
    ) -> Dict:
        raise NotImplementedError
    
    async def delete_collection(self, collection: str) -> bool:
        raise NotImplementedError
    
    async def list_collections(self) -> List[str]:
        raise NotImplementedError
    
    async def get_collection_info(self, collection: str) -> Dict:
        raise NotImplementedError


class MongoDBVectorDB(VectorDBBase):
    """MongoDB Atlas Vector Search implementation."""
    
    async def connect(self):
        try:
            import pymongo
            from pymongo import MongoClient
            
            uri = self.config.mongodb_uri or os.getenv("MONGODB_URI")
            if not uri:
                raise ValueError("MONGODB_URI environment variable not set")
            
            self.client = MongoClient(uri)
            self.db = self.client[self.config.mongodb_database]
            self._logger = logging.getLogger("mcp-server.vector_mcp.mongodb")
            self._logger.info(f"Connected to MongoDB: {self.config.mongodb_database}")
        except ImportError:
            raise ImportError("pymongo required for MongoDB engine: pip install pymongo")
    
    async def disconnect(self):
        if self.client:
            self.client.close()
    
    async def upsert(self, collection: str, vectors: List[Dict]) -> int:
        coll = self.db[collection]
        docs = []
        for v in vectors:
            doc = {
                "_id": v.get("id"),
                "vector": v["vector"],
                "payload": v.get("payload", {})
            }
            docs.append(doc)
        
        if docs:
            result = coll.insert_many(docs, ordered=False)
            return len(result.inserted_ids)
        return 0
    
    async def search(
        self, 
        collection: str, 
        query_vector: List[float], 
        top_k: int = 10,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        coll = self.db[collection]
        
        # Use $vectorSearch (requires Atlas Search index)
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "path": "vector",
                    "queryVector": query_vector,
                    "numCandidates": top_k * 10,
                    "limit": top_k
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "payload": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        
        if filter_dict:
            pipeline.insert(1, {"$match": filter_dict})
        
        results = list(coll.aggregate(pipeline))
        return [
            {"id": str(r["_id"]), "score": r.get("score", 0), "payload": r.get("payload", {})}
            for r in results
        ]
    
    async def delete(self, collection: str, ids: List[str]) -> int:
        coll = self.db[collection]
        result = coll.delete_many({"_id": {"$in": ids}})
        return result.deleted_count
    
    async def create_collection(
        self, 
        collection: str, 
        dimension: int, 
        distance: DistanceMetric = DistanceMetric.COSINE
    ) -> Dict:
        # Create collection if not exists
        if collection not in self.db.list_collection_names():
            self.db.create_collection(collection)
        
        # Note: Vector search index must be created in Atlas UI or via Admin API
        # This is a placeholder - actual index creation requires Atlas Admin API
        return {
            "collection": collection,
            "dimension": dimension,
            "distance": distance.value,
            "status": "created",
            "note": "Create vector search index 'vector_index' in Atlas UI for vector search"
        }
    
    async def delete_collection(self, collection: str) -> bool:
        self.db.drop_collection(collection)
        return True
    
    async def list_collections(self) -> List[str]:
        return self.db.list_collection_names()
    
    async def get_collection_info(self, collection: str) -> Dict:
        coll = self.db[collection]
        stats = self.db.command("collStats", collection)
        return {
            "collection": collection,
            "count": stats.get("count", 0),
            "size_bytes": stats.get("size", 0),
            "avg_obj_size": stats.get("avgObjSize", 0)
        }


class RedisVectorDB(VectorDBBase):
    """Redis + RediSearch implementation."""
    
    async def connect(self):
        try:
            import redis
            from redis.commands.search.field import VectorField, TextField, TagField
            from redis.commands.search.indexDefinition import IndexDefinition, IndexType
            
            url = self.config.redis_url or os.getenv("REDIS_URL")
            if not url:
                raise ValueError("REDIS_URL environment variable not set")
            
            self.client = redis.from_url(url, decode_responses=True)
            self.ft = self.client.ft()
            self._logger = logging.getLogger("mcp-server.vector_mcp.redis")
            self._logger.info("Connected to Redis")
        except ImportError:
            raise ImportError("redis required for Redis engine: pip install redis")
    
    async def disconnect(self):
        if self.client:
            self.client.close()
    
    def _get_index_name(self, collection: str) -> str:
        return f"{self.config.redis_index_prefix}:{collection}"
    
    async def upsert(self, collection: str, vectors: List[Dict]) -> int:
        index_name = self._get_index_name(collection)
        pipe = self.client.pipeline()
        
        for v in vectors:
            vec_id = v.get("id")
            vector = v["vector"]
            payload = v.get("payload", {})
            
            # Store as JSON
            key = f"{collection}:{vec_id}"
            data = {"vector": vector, "payload": payload}
            pipe.json().set(key, "$", data)
            
            # Also store in hash for RediSearch (alternative approach)
            # For RediSearch, we need to add to index
        
        await asyncio.get_event_loop().run_in_executor(None, pipe.execute)
        return len(vectors)
    
    async def search(
        self, 
        collection: str, 
        query_vector: List[float], 
        top_k: int = 10,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        index_name = self._get_index_name(collection)
        
        # Use FT.SEARCH with KNN
        query = f"*=>[KNN {top_k} @vector $vec AS score]"
        params = {"vec": query_vector}
        
        if filter_dict:
            # Add filter conditions
            filter_parts = []
            for k, v in filter_dict.items():
                if isinstance(v, list):
                    filter_parts.append(f"@payload.{k}:{{{ '|'.join(map(str, v)) }}}")
                else:
                    filter_parts.append(f"@payload.{k}:{v}")
            if filter_parts:
                query = f"({' '.join(filter_parts)})=>[KNN {top_k} @vector $vec AS score]"
        
        try:
            results = self.client.ft(index_name).search(
                query, 
                query_params=params,
                return_fields=["id", "payload", "score"]
            )
            
            return [
                {"id": doc.id.split(":")[-1], "score": float(doc.score), "payload": json.loads(doc.payload) if hasattr(doc, 'payload') else {}}
                for doc in results.docs
            ]
        except Exception as e:
            self._logger.warning(f"Search failed: {e}")
            return []
    
    async def delete(self, collection: str, ids: List[str]) -> int:
        pipe = self.client.pipeline()
        for vec_id in ids:
            key = f"{collection}:{vec_id}"
            pipe.delete(key)
        await asyncio.get_event_loop().run_in_executor(None, pipe.execute)
        return len(ids)
    
    async def create_collection(
        self, 
        collection: str, 
        dimension: int, 
        distance: DistanceMetric = DistanceMetric.COSINE
    ) -> Dict:
        index_name = self._get_index_name(collection)
        
        try:
            from redis.commands.search.field import VectorField, TextField, TagField
            from redis.commands.search.indexDefinition import IndexDefinition, IndexType
            
            # Check if index exists
            try:
                self.client.ft(index_name).info()
                return {"collection": collection, "status": "exists"}
            except:
                pass
            
            # Create index with vector field
            schema = (
                VectorField(
                    "$.vector",
                    "FLAT" if distance == DistanceMetric.EUCLIDEAN else "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": dimension,
                        "DISTANCE_METRIC": distance.value.upper()
                    },
                    as_name="vector"
                ),
                TextField("$.payload", as_name="payload"),
            )
            
            definition = IndexDefinition(
                prefix=[f"{collection}:"],
                index_type=IndexType.JSON
            )
            
            self.client.ft(index_name).create_index(schema, definition=definition)
            return {"collection": collection, "dimension": dimension, "distance": distance.value, "status": "created"}
        except Exception as e:
            self._logger.error(f"Failed to create index: {e}")
            raise
    
    async def delete_collection(self, collection: str) -> bool:
        index_name = self._get_index_name(collection)
        try:
            self.client.ft(index_name).dropindex(dd=True)
        except:
            pass
        # Also delete all keys with prefix
        keys = self.client.keys(f"{collection}:*")
        if keys:
            self.client.delete(*keys)
        return True
    
    async def list_collections(self) -> List[str]:
        # Get all index names with our prefix
        prefix = self.config.redis_index_prefix + ":"
        indexes = []
        try:
            # This is a simplified approach - in production you'd track collections
            for key in self.client.scan_iter(match=f"{prefix}*"):
                # Extract collection name from index name
                idx_name = key.decode() if isinstance(key, bytes) else key
                if idx_name.startswith(prefix):
                    coll = idx_name[len(prefix):]
                    if coll not in indexes:
                        indexes.append(coll)
        except:
            pass
        return indexes
    
    async def get_collection_info(self, collection: str) -> Dict:
        index_name = self._get_index_name(collection)
        try:
            info = self.client.ft(index_name).info()
            return {
                "collection": collection,
                "num_docs": info.get("num_docs", 0),
                "index_size": info.get("index_size", 0),
                "status": "active"
            }
        except:
            return {"collection": collection, "status": "not_found"}


class QdrantVectorDB(VectorDBBase):
    """Qdrant implementation (local/cloud)."""
    
    async def connect(self):
        try:
            from qdrant_client import QdrantClient
            
            url = self.config.qdrant_url or os.getenv("QDRANT_URL")
            api_key = self.config.qdrant_api_key or os.getenv("QDRANT_API_KEY")
            
            if url:
                self.client = QdrantClient(url=url, api_key=api_key)
            else:
                # Local embedded mode
                self.client = QdrantClient(":memory:")
            
            self._logger = logging.getLogger("mcp-server.vector_mcp.qdrant")
            self._logger.info(f"Connected to Qdrant: {url or 'local'}")
        except ImportError:
            raise ImportError("qdrant-client required for Qdrant engine: pip install qdrant-client")
    
    async def disconnect(self):
        if self.client:
            self.client.close()
    
    def _get_collection_name(self, collection: str) -> str:
        return f"{self.config.qdrant_collection_prefix}{collection}"
    
    async def upsert(self, collection: str, vectors: List[Dict]) -> int:
        from qdrant_client.models import PointStruct
        
        coll_name = self._get_collection_name(collection)
        points = []
        for v in vectors:
            point = PointStruct(
                id=v.get("id"),
                vector=v["vector"],
                payload=v.get("payload", {})
            )
            points.append(point)
        
        if points:
            self.client.upsert(collection_name=coll_name, points=points)
        return len(points)
    
    async def search(
        self, 
        collection: str, 
        query_vector: List[float], 
        top_k: int = 10,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny
        
        coll_name = self._get_collection_name(collection)
        
        qdrant_filter = None
        if filter_dict:
            conditions = []
            for k, v in filter_dict.items():
                if isinstance(v, list):
                    conditions.append(FieldCondition(key=f"payload.{k}", match=MatchAny(any=v)))
                else:
                    conditions.append(FieldCondition(key=f"payload.{k}", match=MatchValue(value=v)))
            if conditions:
                qdrant_filter = Filter(must=conditions)
        
        results = self.client.search(
            collection_name=coll_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True
        )
        
        return [
            {"id": str(r.id), "score": r.score, "payload": r.payload or {}}
            for r in results
        ]
    
    async def delete(self, collection: str, ids: List[str]) -> int:
        from qdrant_client.models import PointIdsList
        
        coll_name = self._get_collection_name(collection)
        self.client.delete(
            collection_name=coll_name,
            points_selector=PointIdsList(points=ids)
        )
        return len(ids)
    
    async def create_collection(
        self, 
        collection: str, 
        dimension: int, 
        distance: DistanceMetric = DistanceMetric.COSINE
    ) -> Dict:
        from qdrant_client.models import Distance, VectorParams
        
        coll_name = self._get_collection_name(collection)
        distance_map = {
            DistanceMetric.COSINE: Distance.COSINE,
            DistanceMetric.EUCLIDEAN: Distance.EUCLID,
            DistanceMetric.DOT: Distance.DOT
        }
        
        self.client.create_collection(
            collection_name=coll_name,
            vectors_config=VectorParams(size=dimension, distance=distance_map[distance])
        )
        return {
            "collection": collection,
            "dimension": dimension,
            "distance": distance.value,
            "status": "created"
        }
    
    async def delete_collection(self, collection: str) -> bool:
        coll_name = self._get_collection_name(collection)
        self.client.delete_collection(collection_name=coll_name)
        return True
    
    async def list_collections(self) -> List[str]:
        collections = self.client.get_collections()
        prefix = self.config.qdrant_collection_prefix
        return [c.name[len(prefix):] for c in collections.collections if c.name.startswith(prefix)]
    
    async def get_collection_info(self, collection: str) -> Dict:
        coll_name = self._get_collection_name(collection)
        info = self.client.get_collection(collection_name=coll_name)
        return {
            "collection": collection,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status.value
        }


class VectorMCPServer(MCPServerBase):
    """Vector Database MCP Server with multi-engine support."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = VectorConfig()
        self.engines: Dict[VectorEngine, VectorDBBase] = {}
        self.current_engine: Optional[VectorEngine] = None
        self._load_config()
    
    def _load_config(self):
        """Load configuration from environment variables."""
        # Determine engine from env or default to Qdrant
        engine_str = os.getenv("VECTOR_ENGINE", "qdrant").lower()
        try:
            self.config.engine = VectorEngine(engine_str)
        except ValueError:
            self._logger.warning(f"Unknown engine {engine_str}, defaulting to Qdrant")
            self.config.engine = VectorEngine.QDRANT
        
        # Load engine-specific configs
        self.config.mongodb_uri = os.getenv("MONGODB_URI")
        self.config.mongodb_database = os.getenv("MONGODB_DATABASE", "vector_db")
        self.config.redis_url = os.getenv("REDIS_URL")
        self.config.redis_index_prefix = os.getenv("REDIS_INDEX_PREFIX", "vec_idx")
        self.config.qdrant_url = os.getenv("QDRANT_URL")
        self.config.qdrant_api_key = os.getenv("QDRANT_API_KEY")
        self.config.qdrant_collection_prefix = os.getenv("QDRANT_COLLECTION_PREFIX", "vec_")
    
    def _get_engine(self, engine: Optional[str] = None) -> VectorDBBase:
        """Get or create engine instance."""
        engine_enum = VectorEngine(engine) if engine else self.config.engine
        
        if engine_enum not in self.engines:
            if engine_enum == VectorEngine.MONGODB:
                self.engines[engine_enum] = MongoDBVectorDB(self.config)
            elif engine_enum == VectorEngine.REDIS:
                self.engines[engine_enum] = RedisVectorDB(self.config)
            elif engine_enum == VectorEngine.QDRANT:
                self.engines[engine_enum] = QdrantVectorDB(self.config)
            else:
                raise ValueError(f"Unsupported engine: {engine_enum}")
        
        return self.engines[engine_enum]
    
    async def _ensure_connected(self, engine: Optional[str] = None):
        """Ensure engine is connected."""
        eng = self._get_engine(engine)
        if eng.client is None:
            await eng.connect()
        return eng
    
    async def register_tools(self):
        """Register all vector database tools."""
        
        @self.tool(
            "vector_upsert",
            "Insert or update vectors in a collection",
            {
                "type": "object",
                "properties": {
                    "collection": {"type": "string", "description": "Collection name"},
                    "vectors": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": ["string", "integer"], "description": "Vector ID"},
                                "vector": {"type": "array", "items": {"type": "number"}, "description": "Vector embedding"},
                                "payload": {"type": "object", "description": "Optional metadata payload"}
                            },
                            "required": ["id", "vector"]
                        },
                        "description": "List of vectors to upsert"
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["mongodb", "redis", "qdrant"],
                        "description": "Vector engine to use (default from config)"
                    }
                },
                "required": ["collection", "vectors"]
            }
        )
        async def vector_upsert(args: Dict) -> Any:
            collection = args["collection"]
            vectors = args["vectors"]
            engine = args.get("engine")
            
            db = await self._ensure_connected(engine)
            count = await db.upsert(collection, vectors)
            return {"inserted": count, "collection": collection}
        
        @self.tool(
            "vector_search",
            "Search vectors by similarity",
            {
                "type": "object",
                "properties": {
                    "collection": {"type": "string", "description": "Collection name"},
                    "query_vector": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Query vector for similarity search"
                    },
                    "top_k": {"type": "integer", "default": 10, "description": "Number of results to return"},
                    "filter": {"type": "object", "description": "Optional filter on payload fields"},
                    "engine": {
                        "type": "string",
                        "enum": ["mongodb", "redis", "qdrant"],
                        "description": "Vector engine to use (default from config)"
                    }
                },
                "required": ["collection", "query_vector"]
            }
        )
        async def vector_search(args: Dict) -> Any:
            collection = args["collection"]
            query_vector = args["query_vector"]
            top_k = args.get("top_k", 10)
            filter_dict = args.get("filter")
            engine = args.get("engine")
            
            db = await self._ensure_connected(engine)
            results = await db.search(collection, query_vector, top_k, filter_dict)
            return {"results": results, "count": len(results)}
        
        @self.tool(
            "vector_delete",
            "Delete vectors by IDs",
            {
                "type": "object",
                "properties": {
                    "collection": {"type": "string", "description": "Collection name"},
                    "ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of vector IDs to delete"
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["mongodb", "redis", "qdrant"],
                        "description": "Vector engine to use (default from config)"
                    }
                },
                "required": ["collection", "ids"]
            }
        )
        async def vector_delete(args: Dict) -> Any:
            collection = args["collection"]
            ids = args["ids"]
            engine = args.get("engine")
            
            db = await self._ensure_connected(engine)
            count = await db.delete(collection, ids)
            return {"deleted": count, "collection": collection}
        
        @self.tool(
            "vector_collection",
            "Manage vector collections (create, delete, list, info)",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "delete", "list", "info"],
                        "description": "Action to perform"
                    },
                    "collection": {"type": "string", "description": "Collection name (required for create, delete, info)"},
                    "dimension": {"type": "integer", "description": "Vector dimension (required for create)"},
                    "distance": {
                        "type": "string",
                        "enum": ["cosine", "euclidean", "dot"],
                        "default": "cosine",
                        "description": "Distance metric (for create)"
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["mongodb", "redis", "qdrant"],
                        "description": "Vector engine to use (default from config)"
                    }
                },
                "required": ["action"]
            }
        )
        async def vector_collection(args: Dict) -> Any:
            action = args["action"]
            collection = args.get("collection")
            dimension = args.get("dimension")
            distance = DistanceMetric(args.get("distance", "cosine"))
            engine = args.get("engine")
            
            db = await self._ensure_connected(engine)
            
            if action == "create":
                if not collection or not dimension:
                    raise ValueError("collection and dimension required for create")
                result = await db.create_collection(collection, dimension, distance)
                return result
            
            elif action == "delete":
                if not collection:
                    raise ValueError("collection required for delete")
                result = await db.delete_collection(collection)
                return {"deleted": result, "collection": collection}
            
            elif action == "list":
                collections = await db.list_collections()
                return {"collections": collections, "count": len(collections)}
            
            elif action == "info":
                if not collection:
                    raise ValueError("collection required for info")
                info = await db.get_collection_info(collection)
                return info
            
            else:
                raise ValueError(f"Unknown action: {action}")
    
    async def register_resources(self):
        """Register resources for configuration and status."""
        
        @self.resource("vector://config", "config", "Vector server configuration", "application/json")
        async def config_resource(args):
            return json.dumps({
                "engine": self.config.engine.value,
                "mongodb_database": self.config.mongodb_database,
                "redis_index_prefix": self.config.redis_index_prefix,
                "qdrant_collection_prefix": self.config.qdrant_collection_prefix
            }, indent=2)
        
        @self.resource("vector://engines", "engines", "Available vector engines", "application/json")
        async def engines_resource(args):
            return json.dumps({
                "available": [e.value for e in VectorEngine],
                "current": self.config.engine.value,
                "status": {e.value: e.value in self.engines and self.engines[e].client is not None for e in VectorEngine}
            }, indent=2)
    
    async def shutdown(self):
        """Cleanup connections on shutdown."""
        for engine in self.engines.values():
            try:
                await engine.disconnect()
            except Exception as e:
                self._logger.error(f"Error disconnecting engine: {e}")
        await super().shutdown()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    
    server = VectorMCPServer(
        name="vector-mcp",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    asyncio.run(run_server(server))