#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Context7 MCP Server - Context7 docs lookup integration.
Tools:
- resolve_library_id: query, libraryName -> libraryId
- query_docs: libraryId, query, language?, version? -> docs
"""
import sys
import os
import json
import hashlib
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_server_base import MCPServerBase, TransportType, create_server, run_server


class Context7Server(MCPServerBase):
    """Context7 documentation lookup MCP server."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Cache directory
        self._cache_dir = Path.home() / ".cache" / "context7"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_ttl = 3600  # 1 hour
        
        # Context7 API base URL
        self._api_base = "https://api.context7.com"
        
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for a key."""
        safe_key = hashlib.sha256(key.encode()).hexdigest()[:32]
        return self._cache_dir / f"{safe_key}.json"
    
    def _get_cached(self, key: str) -> Optional[Any]:
        """Get cached value if not expired."""
        cache_path = self._get_cache_path(key)
        if not cache_path.exists():
            return None
        try:
            with open(cache_path, 'r') as f:
                data = json.load(f)
            if time.time() - data.get("timestamp", 0) > self._cache_ttl:
                return None
            return data.get("value")
        except Exception:
            return None
    
    def _set_cache(self, key: str, value: Any):
        """Set cache value with timestamp."""
        cache_path = self._get_cache_path(key)
        try:
            with open(cache_path, 'w') as f:
                json.dump({"timestamp": time.time(), "value": value}, f)
        except Exception:
            pass
    
    async def _http_get(self, url: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Make HTTP GET request with error handling."""
        import aiohttp
        try:
            timeout = aiohttp.ClientTimeout(total=30)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, params=params) as resp:
                    if resp.status == 429:
                        return {"error": "rate_limit", "message": "Rate limit exceeded. Please wait before retrying."}
                    if resp.status == 404:
                        return {"error": "not_found", "message": "Library or documentation not found."}
                    if resp.status >= 400:
                        return {"error": "http_error", "message": f"HTTP {resp.status}: {await resp.text()}"}
                    return await resp.json()
        except aiohttp.ClientError as e:
            return {"error": "network", "message": f"Network error: {str(e)}"}
        except Exception as e:
            return {"error": "unknown", "message": f"Unexpected error: {str(e)}"}
    
    async def register_tools(self):
        @self.tool("resolve_library_id", "Resolve a library name to Context7 library ID",
                   {"type": "object", "properties": {
                       "query": {"type": "string", "description": "Search query for the library"},
                       "libraryName": {"type": "string", "description": "Exact library name to search for"}
                   }, "required": ["query", "libraryName"]})
        async def resolve_library_id(args):
            query = args.get("query", "")
            library_name = args.get("libraryName", "")
            
            cache_key = f"resolve:{query}:{library_name}"
            cached = self._get_cached(cache_key)
            if cached:
                return cached
            
            # Call Context7 resolve endpoint
            url = f"{self._api_base}/resolve-library-id"
            params = {"query": query, "libraryName": library_name}
            result = await self._http_get(url, params)
            
            if "error" in result:
                return result
            
            # Extract libraryId from response
            library_id = result.get("libraryId") or result.get("id")
            if not library_id:
                return {"error": "not_found", "message": "Library ID not found in response"}
            
            response = {"libraryId": library_id, "name": result.get("name"), "description": result.get("description")}
            self._set_cache(cache_key, response)
            return response
        
        @self.tool("query_docs", "Query documentation from Context7",
                   {"type": "object", "properties": {
                       "libraryId": {"type": "string", "description": "Context7 library ID"},
                       "query": {"type": "string", "description": "What to look up in the documentation"},
                       "language": {"type": "string", "description": "Programming language for code examples"},
                       "version": {"type": "string", "description": "Library version"}
                   }, "required": ["libraryId", "query"]})
        async def query_docs(args):
            library_id = args.get("libraryId", "")
            query = args.get("query", "")
            language = args.get("language")
            version = args.get("version")
            
            cache_key = f"query:{library_id}:{query}:{language}:{version}"
            cached = self._get_cached(cache_key)
            if cached:
                return cached
            
            # Call Context7 query endpoint
            url = f"{self._api_base}/query-docs"
            params = {"libraryId": library_id, "query": query}
            if language:
                params["language"] = language
            if version:
                params["version"] = version
            
            result = await self._http_get(url, params)
            
            if "error" in result:
                return result
            
            response = {
                "libraryId": library_id,
                "query": query,
                "docs": result.get("docs") or result.get("content") or result.get("results"),
                "language": language,
                "version": version
            }
            self._set_cache(cache_key, response)
            return response
    
    async def register_resources(self):
        @self.resource("context7://cache/stats", "cache_stats", "Cache statistics", "application/json")
        async def cache_stats(args):
            cache_files = list(self._cache_dir.glob("*.json"))
            total_size = sum(f.stat().st_size for f in cache_files)
            return json.dumps({
                "cache_dir": str(self._cache_dir),
                "entries": len(cache_files),
                "total_size_bytes": total_size,
                "ttl_seconds": self._cache_ttl
            }, indent=2)
        
        @self.resource("context7://config", "config", "Server configuration", "application/json")
        async def config_resource(args):
            return json.dumps({
                "server": "context7_mcp",
                "version": "1.0.0",
                "api_base": self._api_base,
                "cache_dir": str(self._cache_dir),
                "cache_ttl_seconds": self._cache_ttl
            }, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    
    server = Context7Server(
        name="context7-mcp",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    import asyncio
    asyncio.run(run_server(server))