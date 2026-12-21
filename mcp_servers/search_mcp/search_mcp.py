#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Search MCP Server - Unified web search across multiple engines.

Provides:
- Tool `search`: query, engine (brave|tavily|exa|duckduckgo|auto), max_results, recency_days
- Engine priority for auto: Brave → Tavily → Exa → DuckDuckGo fallback
- API keys from env: BRAVE_API_KEY, TAVILY_API_KEY, EXA_API_KEY
- Rate limiting per engine, result caching (TTL 30min)
"""
import sys
import os
import asyncio
import time
import json
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mcp_server_base import MCPServerBase, TransportType, run_server


class SearchEngine(Enum):
    BRAVE = "brave"
    TAVILY = "tavily"
    EXA = "exa"
    DUCKDUCKGO = "duckduckgo"
    AUTO = "auto"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str


@dataclass
class CachedResult:
    results: List[SearchResult]
    expires_at: float


class RateLimiter:
    """Token bucket rate limiter per engine."""
    
    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self.tokens: Dict[str, float] = {}
        self.last_refill: Dict[str, float] = {}
        self._lock = asyncio.Lock()
    
    async def acquire(self, engine: str) -> bool:
        async with self._lock:
            now = time.time()
            
            if engine not in self.tokens:
                self.tokens[engine] = self.requests_per_minute
                self.last_refill[engine] = now
            
            # Refill tokens
            elapsed = now - self.last_refill[engine]
            refill_amount = elapsed * (self.requests_per_minute / 60.0)
            self.tokens[engine] = min(self.requests_per_minute, self.tokens[engine] + refill_amount)
            self.last_refill[engine] = now
            
            if self.tokens[engine] >= 1:
                self.tokens[engine] -= 1
                return True
            return False


class SearchCache:
    """In-memory cache with TTL for search results."""
    
    def __init__(self, ttl_seconds: int = 1800):  # 30 minutes default
        self.ttl = ttl_seconds
        self._cache: Dict[str, CachedResult] = {}
        self._lock = asyncio.Lock()
    
    def _make_key(self, query: str, engine: str, max_results: int, recency_days: Optional[int]) -> str:
        key_data = f"{query}:{engine}:{max_results}:{recency_days or 0}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    async def get(self, query: str, engine: str, max_results: int, recency_days: Optional[int]) -> Optional[List[SearchResult]]:
        async with self._lock:
            key = self._make_key(query, engine, max_results, recency_days)
            if key in self._cache:
                cached = self._cache[key]
                if time.time() < cached.expires_at:
                    return cached.results
                else:
                    del self._cache[key]
            return None
    
    async def set(self, query: str, engine: str, max_results: int, recency_days: Optional[int], results: List[SearchResult]):
        async with self._lock:
            key = self._make_key(query, engine, max_results, recency_days)
            self._cache[key] = CachedResult(
                results=results,
                expires_at=time.time() + self.ttl
            )


class SearchMCPServer(MCPServerBase):
    """Unified search MCP server with multiple engine support."""
    
    def __init__(
        self,
        name: str = "search-server",
        version: str = "1.0.0",
        transport: TransportType = TransportType.STDIO,
        host: str = "127.0.0.1",
        port: int = 8011,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name, version, transport, host, port, config)
        
        # Engine configuration
        self.engine_priority = [
            SearchEngine.BRAVE,
            SearchEngine.TAVILY,
            SearchEngine.EXA,
            SearchEngine.DUCKDUCKGO,
        ]
        
        # API keys from environment
        self.api_keys = {
            SearchEngine.BRAVE: os.environ.get("BRAVE_API_KEY"),
            SearchEngine.TAVILY: os.environ.get("TAVILY_API_KEY"),
            SearchEngine.EXA: os.environ.get("EXA_API_KEY"),
        }
        
        # Rate limiters per engine (requests per minute)
        self.rate_limiters = {
            SearchEngine.BRAVE: RateLimiter(20),
            SearchEngine.TAVILY: RateLimiter(60),
            SearchEngine.EXA: RateLimiter(100),
            SearchEngine.DUCKDUCKGO: RateLimiter(30),
        }
        
        # Cache
        cache_ttl = config.get("cache_ttl", 1800) if config else 1800
        self.cache = SearchCache(cache_ttl)
        
        # HTTP session for reuse
        self._http_session = None
    
    async def _get_http_session(self):
        """Get or create aiohttp session."""
        if self._http_session is None or self._http_session.closed:
            import aiohttp
            timeout = aiohttp.ClientTimeout(total=30)
            self._http_session = aiohttp.ClientSession(timeout=timeout)
        return self._http_session
    
    async def _search_brave(self, query: str, max_results: int, recency_days: Optional[int]) -> List[SearchResult]:
        """Search using Brave Search API."""
        api_key = self.api_keys.get(SearchEngine.BRAVE)
        if not api_key:
            raise ValueError("BRAVE_API_KEY not configured")
        
        session = await self._get_http_session()
        
        params = {
            "q": query,
            "count": min(max_results, 20),
            "search_lang": "en",
            "safesearch": "moderate",
        }
        
        if recency_days:
            params["freshness"] = f"pd{recency_days}d"
        
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        }
        
        async with session.get("https://api.search.brave.com/res/v1/web/search", params=params, headers=headers) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError(f"Brave API error {resp.status}: {error_text}")
            
            data = await resp.json()
            results = []
            
            for item in data.get("web", {}).get("results", [])[:max_results]:
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("description", ""),
                    source="brave"
                ))
            
            return results
    
    async def _search_tavily(self, query: str, max_results: int, recency_days: Optional[int]) -> List[SearchResult]:
        """Search using Tavily API."""
        api_key = self.api_keys.get(SearchEngine.TAVILY)
        if not api_key:
            raise ValueError("TAVILY_API_KEY not configured")
        
        session = await self._get_http_session()
        
        payload = {
            "api_key": api_key,
            "query": query,
            "max_results": min(max_results, 20),
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }
        
        if recency_days:
            payload["recency_days"] = recency_days
        
        async with session.post("https://api.tavily.com/search", json=payload) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError(f"Tavily API error {resp.status}: {error_text}")
            
            data = await resp.json()
            results = []
            
            for item in data.get("results", [])[:max_results]:
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("content", ""),
                    source="tavily"
                ))
            
            return results
    
    async def _search_exa(self, query: str, max_results: int, recency_days: Optional[int]) -> List[SearchResult]:
        """Search using Exa API."""
        api_key = self.api_keys.get(SearchEngine.EXA)
        if not api_key:
            raise ValueError("EXA_API_KEY not configured")
        
        session = await self._get_http_session()
        
        payload = {
            "query": query,
            "numResults": min(max_results, 20),
            "useAutoprompt": True,
            "type": "neural",
        }
        
        if recency_days:
            # Exa uses startPublishedDate for recency
            from datetime import datetime, timedelta
            start_date = (datetime.now() - timedelta(days=recency_days)).strftime("%Y-%m-%d")
            payload["startPublishedDate"] = start_date
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        
        async with session.post("https://api.exa.ai/search", json=payload, headers=headers) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError(f"Exa API error {resp.status}: {error_text}")
            
            data = await resp.json()
            results = []
            
            for item in data.get("results", [])[:max_results]:
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("text", "")[:500],
                    source="exa"
                ))
            
            return results
    
    async def _search_duckduckgo(self, query: str, max_results: int, recency_days: Optional[int]) -> List[SearchResult]:
        """Search using DuckDuckGo HTML scraping (fallback)."""
        session = await self._get_http_session()
        
        params = {
            "q": query,
            "kl": "us-en",
            "df": f"d{recency_days}" if recency_days else "",
        }
        
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; SearchMCP/1.0)",
        }
        
        async with session.get("https://html.duckduckgo.com/html/", params=params, headers=headers) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError(f"DuckDuckGo error {resp.status}: {error_text}")
            
            html = await resp.text()
            
            # Parse HTML for results
            results = []
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(html, "html.parser")
                
                for result_div in soup.find_all("a", class_="result__snippet")[:max_results]:
                    title_elem = result_div.find_previous("a", class_="result__url")
                    url_elem = result_div.find_previous("a", class_="result__snippet")
                    
                    title = title_elem.get_text(strip=True) if title_elem else ""
                    url = url_elem.get("href", "") if url_elem else ""
                    snippet = result_div.get_text(strip=True)
                    
                    if url and not url.startswith("http"):
                        url = "https://duckduckgo.com" + url
                    
                    results.append(SearchResult(
                        title=title,
                        url=url,
                        snippet=snippet,
                        source="duckduckgo"
                    ))
            except ImportError:
                # Fallback without BeautifulSoup - basic parsing
                import re
                for match in re.finditer(r'class="result__snippet"[^>]*>([^<]+)', html)[:max_results]:
                    snippet = match.group(1)
                    results.append(SearchResult(
                        title="",
                        url="",
                        snippet=snippet,
                        source="duckduckgo"
                    ))
            
            return results
    
    async def _search_with_engine(self, engine: SearchEngine, query: str, max_results: int, recency_days: Optional[int]) -> List[SearchResult]:
        """Execute search with specific engine."""
        # Check rate limit
        limiter = self.rate_limiters.get(engine)
        if limiter:
            acquired = await limiter.acquire(engine.value)
            if not acquired:
                raise RuntimeError(f"Rate limit exceeded for {engine.value}")
        
        # Check cache
        cached = await self.cache.get(query, engine.value, max_results, recency_days)
        if cached:
            self._logger.info(f"Cache hit for query: {query[:50]}... (engine: {engine.value})")
            return cached
        
        # Execute search
        try:
            if engine == SearchEngine.BRAVE:
                results = await self._search_brave(query, max_results, recency_days)
            elif engine == SearchEngine.TAVILY:
                results = await self._search_tavily(query, max_results, recency_days)
            elif engine == SearchEngine.EXA:
                results = await self._search_exa(query, max_results, recency_days)
            elif engine == SearchEngine.DUCKDUCKGO:
                results = await self._search_duckduckgo(query, max_results, recency_days)
            else:
                raise ValueError(f"Unknown engine: {engine}")
            
            # Cache results
            await self.cache.set(query, engine.value, max_results, recency_days, results)
            self._logger.info(f"Search completed: {query[:50]}... -> {len(results)} results (engine: {engine.value})")
            return results
            
        except Exception as e:
            self._logger.error(f"Search failed for {engine.value}: {e}")
            raise
    
    async def _search_auto(self, query: str, max_results: int, recency_days: Optional[int]) -> List[SearchResult]:
        """Try engines in priority order until one succeeds."""
        last_error = None
        
        for engine in self.engine_priority:
            # Skip if no API key (except DuckDuckGo which doesn't need one)
            if engine != SearchEngine.DUCKDUCKGO and not self.api_keys.get(engine):
                self._logger.debug(f"Skipping {engine.value}: no API key")
                continue
            
            try:
                return await self._search_with_engine(engine, query, max_results, recency_days)
            except Exception as e:
                last_error = e
                self._logger.warning(f"Engine {engine.value} failed: {e}, trying next...")
                continue
        
        # All engines failed
        raise RuntimeError(f"All search engines failed. Last error: {last_error}")
    
    async def register_tools(self):
        @self.tool(
            "search",
            "Search the web using multiple engines with fallback",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "engine": {"type": "string", "enum": ["brave", "tavily", "exa", "duckduckgo", "auto"], "description": "Search engine to use (default: auto)"},
                    "max_results": {"type": "integer", "description": "Maximum number of results (default: 10, max: 20)", "minimum": 1, "maximum": 20, "default": 10},
                    "recency_days": {"type": "integer", "description": "Limit results to last N days (optional)"}
                },
                "required": ["query"]
            }
        )
        async def search(args: Dict[str, Any]) -> List[Dict[str, Any]]:
            query = args.get("query", "")
            if not query:
                raise ValueError("Query is required")
            
            engine_str = args.get("engine", "auto")
            max_results = min(args.get("max_results", 10), 20)
            recency_days = args.get("recency_days")
            
            try:
                if engine_str == "auto":
                    results = await self._search_auto(query, max_results, recency_days)
                else:
                    engine = SearchEngine(engine_str)
                    results = await self._search_with_engine(engine, query, max_results, recency_days)
                
                return [
                    {"title": r.title, "url": r.url, "snippet": r.snippet, "source": r.source}
                    for r in results
                ]
            except Exception as e:
                self._logger.error(f"Search error: {e}")
                return [{"title": "Error", "url": "", "snippet": f"Search failed: {str(e)}", "source": "error"}]
        
        @self.tool(
            "search_status",
            "Get search server status including configured engines and rate limits",
            {"type": "object", "properties": {}}
        )
        async def search_status(args: Dict[str, Any]) -> Dict[str, Any]:
            configured = {e.value: bool(self.api_keys.get(e)) for e in [SearchEngine.BRAVE, SearchEngine.TAVILY, SearchEngine.EXA]}
            
            return {
                "server": self.name,
                "version": self.version,
                "configured_engines": configured,
                "engine_priority": [e.value for e in self.engine_priority],
                "rate_limits": {e.value: f"{lim.requests_per_minute}/min" for e, lim in self.rate_limiters.items()},
                "cache_ttl_seconds": self.cache.ttl,
                "cache_size": len(self.cache._cache),
            }
    
    async def register_resources(self):
        @self.resource("search://engines", "engines", "Available search engines", "application/json")
        async def engines_resource(args):
            import json
            engines = []
            for engine in SearchEngine:
                if engine == SearchEngine.AUTO:
                    continue
                engines.append({
                    "name": engine.value,
                    "configured": bool(self.api_keys.get(engine)) if engine != SearchEngine.DUCKDUCKGO else True,
                    "rate_limit": f"{self.rate_limiters[engine].requests_per_minute}/min",
                })
            return json.dumps({"engines": engines}, indent=2)
        
        @self.resource("search://cache", "cache", "Search cache statistics", "application/json")
        async def cache_resource(args):
            import json
            return json.dumps({
                "size": len(self.cache._cache),
                "ttl_seconds": self.cache.ttl,
                "keys": list(self.cache._cache.keys())[:20]
            }, indent=2)
    
    async def shutdown(self):
        if self._http_session and not self._http_session.closed:
            await self._http_session.close()
        await super().shutdown()


async def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    
    config = {}
    # Can be extended with config file support
    
    server = SearchMCPServer(
        name="search-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port,
        config=config
    )
    
    await run_server(server)


if __name__ == "__main__":
    asyncio.run(main())