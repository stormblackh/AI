#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP Gateway - Unified entry point for MCP servers.

Features:
- Routing: capability-based → server
- Auth: API key + JWT (HS256/RS256)
- Rate limiting: token bucket per client
- Request/response logging (JSONL)
- Metrics: Prometheus exposition (/metrics)
- Circuit breaker per upstream server
"""
import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import aiohttp
import jwt
import yaml
from aiohttp import web

logger = logging.getLogger("mcp-gateway")


# ==================== Data Classes ====================

class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing recovery


@dataclass
class CircuitBreaker:
    """Circuit breaker for upstream server."""
    name: str
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout: float = 30.0  # seconds
    
    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _success_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    
    @property
    def state(self) -> CircuitState:
        return self._state
    
    async def can_execute(self) -> bool:
        async with self._lock:
            if self._state == CircuitState.CLOSED:
                return True
            
            if self._state == CircuitState.OPEN:
                if time.time() - self._last_failure_time >= self.timeout:
                    self._state = CircuitState.HALF_OPEN
                    self._success_count = 0
                    return True
                return False
            
            # HALF_OPEN
            return True
    
    async def record_success(self):
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
            elif self._state == CircuitState.CLOSED:
                self._failure_count = 0
    
    async def record_failure(self):
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
            elif self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                logger.warning(f"Circuit breaker OPEN for {self.name}")


@dataclass
class TokenBucket:
    """Token bucket for rate limiting."""
    capacity: int
    refill_rate: float  # tokens per second
    _tokens: float = field(default=0, init=False)
    _last_refill: float = field(default_factory=time.time, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    
    def __post_init__(self):
        self._tokens = self.capacity
    
    async def consume(self, tokens: int = 1) -> bool:
        async with self._lock:
            now = time.time()
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
            self._last_refill = now
            
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False
    
    async def get_available(self) -> float:
        async with self._lock:
            now = time.time()
            elapsed = now - self._last_refill
            return min(self.capacity, self._tokens + elapsed * self.refill_rate)


@dataclass
class ClientConfig:
    """Client configuration for auth and rate limiting."""
    client_id: str
    api_key: str
    rate_limit: Dict[str, int] = field(default_factory=lambda: {"requests": 100, "window": 60})
    allowed_capabilities: List[str] = field(default_factory=list)
    jwt_secret: Optional[str] = None


@dataclass
class RouteRule:
    """Routing rule mapping capability to server."""
    capability: str
    server_name: str
    weight: int = 1
    fallback: Optional[str] = None


# ==================== Auth ====================

class AuthManager:
    """Handle API key and JWT authentication."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.clients: Dict[str, ClientConfig] = {}
        self.api_keys: Dict[str, str] = {}  # api_key -> client_id
        self.jwt_secrets: Dict[str, str] = {}  # client_id -> secret
        self._load_config(config_path)
    
    def _load_config(self, config_path: Optional[str]):
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f) or {}
            
            for client_config in config.get("clients", []):
                client = ClientConfig(**client_config)
                self.clients[client.client_id] = client
                self.api_keys[client.api_key] = client.client_id
                if client.jwt_secret:
                    self.jwt_secrets[client.client_id] = client.jwt_secret
    
    def verify_api_key(self, api_key: str) -> Optional[ClientConfig]:
        """Verify API key and return client config."""
        client_id = self.api_keys.get(api_key)
        if client_id:
            return self.clients.get(client_id)
        return None
    
    def verify_jwt(self, token: str) -> Optional[ClientConfig]:
        """Verify JWT token and return client config."""
        try:
            # Try each client's secret
            for client_id, secret in self.jwt_secrets.items():
                try:
                    payload = jwt.decode(token, secret, algorithms=["HS256", "RS256"])
                    return self.clients.get(client_id)
                except jwt.InvalidTokenError:
                    continue
        except Exception:
            pass
        return None
    
    def authenticate(self, request: web.Request) -> Optional[ClientConfig]:
        """Authenticate request via API key or JWT."""
        # Check Authorization header
        auth_header = request.headers.get("Authorization", "")
        
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            # Try JWT first
            client = self.verify_jwt(token)
            if client:
                return client
            # Try as API key
            return self.verify_api_key(token)
        
        # Check X-API-Key header
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return self.verify_api_key(api_key)
        
        # Check query parameter
        api_key = request.query.get("api_key")
        if api_key:
            return self.verify_api_key(api_key)
        
        return None


# ==================== Rate Limiter ====================

class RateLimiter:
    """Token bucket rate limiter per client."""
    
    def __init__(self):
        self._buckets: Dict[str, TokenBucket] = {}
        self._lock = asyncio.Lock()
    
    def get_bucket(self, client_id: str, capacity: int, refill_rate: float) -> TokenBucket:
        """Get or create token bucket for client."""
        key = f"{client_id}:{capacity}:{refill_rate}"
        if key not in self._buckets:
            self._buckets[key] = TokenBucket(capacity, refill_rate)
        return self._buckets[key]
    
    async def check_limit(self, client: ClientConfig) -> Tuple[bool, Dict[str, Any]]:
        """Check if request is within rate limit."""
        rate_config = client.rate_limit
        capacity = rate_config.get("requests", 100)
        window = rate_config.get("window", 60)
        refill_rate = capacity / window
        
        bucket = self.get_bucket(client.client_id, capacity, refill_rate)
        allowed = await bucket.consume(1)
        available = await bucket.get_available()
        
        headers = {
            "X-RateLimit-Limit": str(capacity),
            "X-RateLimit-Remaining": str(int(available)),
            "X-RateLimit-Reset": str(int(time.time() + window)),
        }
        
        return allowed, headers
    
    async def cleanup_old_buckets(self, max_age: float = 3600):
        """Clean up unused buckets."""
        now = time.time()
        to_remove = []
        for key, bucket in self._buckets.items():
            if now - bucket._last_refill > max_age:
                to_remove.append(key)
        for key in to_remove:
            del self._buckets[key]


# ==================== Request/Response Logger ====================

class RequestLogger:
    """Log requests and responses to JSONL file."""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "gateway_requests.jsonl"
        self._lock = asyncio.Lock()
    
    async def log_request(
        self,
        request_id: str,
        client_id: str,
        method: str,
        path: str,
        capability: Optional[str],
        server_name: Optional[str],
        status_code: int,
        duration_ms: float,
        request_size: int,
        response_size: int,
        error: Optional[str] = None,
    ):
        """Log request/response entry."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "request_id": request_id,
            "client_id": client_id,
            "method": method,
            "path": path,
            "capability": capability,
            "server_name": server_name,
            "status_code": status_code,
            "duration_ms": round(duration_ms, 2),
            "request_size": request_size,
            "response_size": response_size,
            "error": error,
        }
        
        async with self._lock:
            with open(self.log_file, "a") as f:
                f.write(json.dumps(entry) + "\n")


# ==================== Metrics ====================

class MetricsCollector:
    """Collect and expose Prometheus metrics."""
    
    def __init__(self):
        self._counters: Dict[str, int] = defaultdict(int)
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._gauges: Dict[str, float] = {}
        self._lock = asyncio.Lock()
    
    def increment(self, name: str, labels: Dict[str, str] = None, value: int = 1):
        key = self._make_key(name, labels)
        self._counters[key] += value
    
    def observe(self, name: str, value: float, labels: Dict[str, str] = None):
        key = self._make_key(name, labels)
        self._histograms[key].append(value)
        # Keep only last 1000 values
        if len(self._histograms[key]) > 1000:
            self._histograms[key] = self._histograms[key][-1000:]
    
    def set_gauge(self, name: str, value: float, labels: Dict[str, str] = None):
        key = self._make_key(name, labels)
        self._gauges[key] = value
    
    def _make_key(self, name: str, labels: Dict[str, str] = None) -> str:
        if not labels:
            return name
        label_str = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        return f'{name}{{{label_str}}}'
    
    def generate_prometheus(self) -> str:
        """Generate Prometheus exposition format."""
        lines = []
        
        # Counters
        for key, value in self._counters.items():
            lines.append(f"# TYPE {key.split('{')[0]} counter")
            lines.append(f"{key} {value}")
        
        # Histograms
        for key, values in self._histograms.items():
            if not values:
                continue
            base_name = key.split('{')[0]
            lines.append(f"# TYPE {base_name} histogram")
            
            # Calculate quantiles
            sorted_values = sorted(values)
            count = len(sorted_values)
            sum_values = sum(sorted_values)
            
            lines.append(f'{key}_count {count}')
            lines.append(f'{key}_sum {sum_values}')
            
            for quantile in [0.5, 0.9, 0.95, 0.99]:
                idx = int(count * quantile)
                idx = min(idx, count - 1)
                lines.append(f'{key}{{quantile="{quantile}"}} {sorted_values[idx]}')
        
        # Gauges
        for key, value in self._gauges.items():
            base_name = key.split('{')[0]
            lines.append(f"# TYPE {base_name} gauge")
            lines.append(f"{key} {value}")
        
        return "\n".join(lines) + "\n"


# ==================== Gateway ====================

class MCPGateway:
    """Main MCP Gateway class."""
    
    def __init__(
        self,
        registry: Any,  # MCPRegistry
        config_path: str = "mcp_config.yaml",
        host: str = "127.0.0.1",
        port: int = 8080,
        log_dir: str = "logs",
    ):
        self.registry = registry
        self.config_path = Path(config_path)
        self.host = host
        self.port = port
        
        # Components
        self.auth = AuthManager(str(config_path) if config_path else None)
        self.rate_limiter = RateLimiter()
        self.request_logger = RequestLogger(log_dir)
        self.metrics = MetricsCollector()
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        
        # Routing
        self.routes: List[RouteRule] = []
        self._load_routes()
        
        # HTTP client session
        self._session: Optional[aiohttp.ClientSession] = None
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        
        # Stats
        self._start_time = time.time()
    
    def _load_routes(self):
        """Load routing rules from config."""
        if not self.config_path.exists():
            return
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f) or {}
        
        for route_config in config.get("routes", []):
            route = RouteRule(**route_config)
            self.routes.append(route)
        
        # Auto-generate routes from registry
        for instance in self.registry.list_servers():
            for cap in instance.manifest.capabilities:
                if not any(r.capability == cap for r in self.routes):
                    self.routes.append(RouteRule(capability=cap, server_name=instance.manifest.name))
    
    def get_circuit_breaker(self, server_name: str) -> CircuitBreaker:
        """Get or create circuit breaker for server."""
        if server_name not in self.circuit_breakers:
            self.circuit_breakers[server_name] = CircuitBreaker(server_name)
        return self.circuit_breakers[server_name]
    
    async def start(self):
        """Start the gateway."""
        self._session = aiohttp.ClientSession()
        self._app = self._create_app()
        
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        
        logger.info(f"MCP Gateway started on http://{self.host}:{self.port}")
        
        # Start background tasks
        asyncio.create_task(self._cleanup_task())
        asyncio.create_task(self._metrics_update_task())
    
    async def stop(self):
        """Stop the gateway."""
        if self._runner:
            await self._runner.cleanup()
        if self._session:
            await self._session.close()
        logger.info("MCP Gateway stopped")
    
    def _create_app(self) -> web.Application:
        """Create aiohttp application."""
        app = web.Application(middlewares=[self._auth_middleware, self._rate_limit_middleware])
        
        # Main MCP endpoint
        app.router.add_post('/mcp', self._handle_mcp_request)
        app.router.add_post('/mcp/batch', self._handle_batch_request)
        
        # SSE for notifications
        app.router.add_get('/mcp/sse', self._handle_sse)
        
        # Health & metrics
        app.router.add_get('/health', self._handle_health)
        app.router.add_get('/metrics', self._handle_metrics)
        app.router.add_get('/status', self._handle_status)
        
        # Admin endpoints
        app.router.add_get('/admin/routes', self._handle_routes)
        app.router.add_get('/admin/servers', self._handle_servers)
        app.router.add_get('/admin/circuits', self._handle_circuits)
        
        return app
    
    # ==================== Middleware ====================
    
    @web.middleware
    async def _auth_middleware(self, request: web.Request, handler: Callable):
        """Authentication middleware."""
        # Skip auth for health/metrics
        if request.path in ("/health", "/metrics", "/status"):
            return await handler(request)
        
        client = self.auth.authenticate(request)
        if not client:
            return web.json_response(
                {"error": "Unauthorized", "message": "Valid API key or JWT required"},
                status=401
            )
        
        request["client"] = client
        return await handler(request)
    
    @web.middleware
    async def _rate_limit_middleware(self, request: web.Request, handler: Callable):
        """Rate limiting middleware."""
        client = request.get("client")
        if not client:
            return await handler(request)
        
        allowed, headers = await self.rate_limiter.check_limit(client)
        if not allowed:
            return web.json_response(
                {"error": "Rate limit exceeded", "retry_after": 60},
                status=429,
                headers=headers
            )
        
        response = await handler(request)
        # Add rate limit headers
        for k, v in headers.items():
            response.headers[k] = v
        return response
    
    # ==================== Request Handlers ====================
    
    async def _handle_mcp_request(self, request: web.Request) -> web.Response:
        """Handle single MCP request."""
        start_time = time.time()
        request_id = str(uuid.uuid4())[:8]
        client = request["client"]
        
        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status=400
            )
        
        # Determine capability from request
        capability = self._extract_capability(body)
        if not capability:
            return web.json_response(
                {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32602, "message": "Missing capability"}},
                status=400
            )
        
        # Check client permissions
        if client.allowed_capabilities and capability not in client.allowed_capabilities:
            return web.json_response(
                {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": f"Capability '{capability}' not allowed"}},
                status=403
            )
        
        # Select server
        server = self._select_server(capability, client.client_id)
        if not server:
            return web.json_response(
                {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": f"No healthy server for capability '{capability}'"}},
                status=503
            )
        
        # Check circuit breaker
        breaker = self.get_circuit_breaker(server.manifest.name)
        if not await breaker.can_execute():
            # Try fallback
            fallback = self._get_fallback(capability, server.manifest.name)
            if fallback:
                server = fallback
                breaker = self.get_circuit_breaker(server.manifest.name)
                if not await breaker.can_execute():
                    return web.json_response(
                        {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": "All servers unavailable (circuit breaker open)"}},
                        status=503
                    )
            else:
                return web.json_response(
                    {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": "Server unavailable (circuit breaker open)"}},
                    status=503
                )
        
        # Forward request
        try:
            response_data = await self._forward_request(server, body)
            
            # Record success
            await breaker.record_success()
            server.increment_requests()
            
            # Metrics
            duration = (time.time() - start_time) * 1000
            self.metrics.increment("gateway_requests_total", {"capability": capability, "server": server.manifest.name, "status": "success"})
            self.metrics.observe("gateway_request_duration_ms", duration, {"capability": capability, "server": server.manifest.name})
            
            # Log
            await self.request_logger.log_request(
                request_id=request_id,
                client_id=client.client_id,
                method=request.method,
                path=request.path,
                capability=capability,
                server_name=server.manifest.name,
                status_code=200,
                duration_ms=duration,
                request_size=len(await request.read()) if request.body else 0,
                response_size=len(json.dumps(response_data)),
            )
            
            return web.json_response(response_data)
        
        except Exception as e:
            # Record failure
            await breaker.record_failure()
            server.increment_errors()
            
            duration = (time.time() - start_time) * 1000
            self.metrics.increment("gateway_requests_total", {"capability": capability, "server": server.manifest.name, "status": "error"})
            
            await self.request_logger.log_request(
                request_id=request_id,
                client_id=client.client_id,
                method=request.method,
                path=request.path,
                capability=capability,
                server_name=server.manifest.name,
                status_code=500,
                duration_ms=duration,
                request_size=len(await request.read()) if request.body else 0,
                response_size=0,
                error=str(e),
            )
            
            logger.error(f"Request failed: {e}")
            return web.json_response(
                {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": f"Upstream error: {str(e)}"}},
                status=500
            )
    
    async def _handle_batch_request(self, request: web.Request) -> web.Response:
        """Handle batch MCP request."""
        client = request["client"]
        
        try:
            batch = await request.json()
        except Exception:
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status=400
            )
        
        if not isinstance(batch, list):
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Batch must be array"}},
                status=400
            )
        
        results = []
        for item in batch:
            # Process each request (simplified - could parallelize)
            capability = self._extract_capability(item)
            if not capability:
                results.append({"jsonrpc": "2.0", "id": item.get("id"), "error": {"code": -32602, "message": "Missing capability"}})
                continue
            
            server = self._select_server(capability, client.client_id)
            if not server:
                results.append({"jsonrpc": "2.0", "id": item.get("id"), "error": {"code": -32603, "message": f"No server for '{capability}'"}})
                continue
            
            try:
                result = await self._forward_request(server, item)
                results.append(result)
            except Exception as e:
                results.append({"jsonrpc": "2.0", "id": item.get("id"), "error": {"code": -32603, "message": str(e)}})
        
        return web.json_response(results)
    
    async def _handle_sse(self, request: web.Request) -> web.Response:
        """Handle SSE connection for server notifications."""
        client = request["client"]
        
        response = web.StreamResponse(
            status=200,
            headers={
                'Content-Type': 'text/event-stream',
                'Cache-Control': 'no-cache',
                'Connection': 'keep-alive',
            }
        )
        await response.prepare(request)
        
        try:
            # Send initial event
            await self._send_sse_event(response, "connected", {"gateway": "mcp-gateway", "client": client.client_id})
            
            # Keep alive
            while True:
                await asyncio.sleep(30)
                await self._send_sse_event(response, "keepalive", {"ts": time.time()})
        except Exception:
            pass
        
        return response
    
    async def _send_sse_event(self, response: web.StreamResponse, event: str, data: Dict):
        """Send SSE event."""
        payload = json.dumps({"jsonrpc": "2.0", "method": event, "params": data})
        await response.write(f"data: {payload}\n\n".encode())
    
    async def _handle_health(self, request: web.Request) -> web.Response:
        """Health check endpoint."""
        healthy_servers = sum(1 for s in self.registry.list_servers() if s.status.value == "healthy")
        total_servers = len(self.registry.list_servers())
        
        return web.json_response({
            "status": "healthy" if healthy_servers > 0 else "degraded",
            "gateway": "mcp-gateway",
            "uptime_seconds": time.time() - self._start_time,
            "servers": {
                "total": total_servers,
                "healthy": healthy_servers,
            },
            "circuit_breakers": {
                name: cb.state.value for name, cb in self.circuit_breakers.items()
            }
        })
    
    async def _handle_metrics(self, request: web.Request) -> web.Response:
        """Prometheus metrics endpoint."""
        # Update gauge metrics
        self.metrics.set_gauge("gateway_uptime_seconds", time.time() - self._start_time)
        self.metrics.set_gauge("gateway_servers_total", len(self.registry.list_servers()))
        self.metrics.set_gauge("gateway_servers_healthy", sum(1 for s in self.registry.list_servers() if s.status.value == "healthy"))
        
        for name, cb in self.circuit_breakers.items():
            self.metrics.set_gauge("gateway_circuit_breaker_state", 1 if cb.state == CircuitState.CLOSED else 0, {"server": name})
        
        return web.Response(text=self.metrics.generate_prometheus(), content_type="text/plain")
    
    async def _handle_status(self, request: web.Request) -> web.Response:
        """Gateway status endpoint."""
        return web.json_response({
            "gateway": "mcp-gateway",
            "version": "1.0.0",
            "uptime_seconds": time.time() - self._start_time,
            "registry": self.registry.get_registry_status(),
            "routes": [
                {"capability": r.capability, "server": r.server_name, "weight": r.weight, "fallback": r.fallback}
                for r in self.routes
            ],
            "circuit_breakers": {
                name: {"state": cb.state.value, "failures": cb._failure_count, "successes": cb._success_count}
                for name, cb in self.circuit_breakers.items()
            }
        })
    
    async def _handle_routes(self, request: web.Request) -> web.Response:
        """List routing rules."""
        return web.json_response({
            "routes": [
                {"capability": r.capability, "server": r.server_name, "weight": r.weight, "fallback": r.fallback}
                for r in self.routes
            ]
        })
    
    async def _handle_servers(self, request: web.Request) -> web.Response:
        """List registered servers."""
        return web.json_response(self.registry.get_registry_status())
    
    async def _handle_circuits(self, request: web.Request) -> web.Response:
        """List circuit breaker states."""
        return web.json_response({
            "circuits": {
                name: {"state": cb.state.value, "failures": cb._failure_count, "successes": cb._success_count}
                for name, cb in self.circuit_breakers.items()
            }
        })
    
    # ==================== Routing & Forwarding ====================
    
    def _extract_capability(self, request: Dict) -> Optional[str]:
        """Extract capability from MCP request."""
        method = request.get("method", "")
        params = request.get("params", {})
        
        if method == "tools/call":
            return params.get("name")
        elif method == "resources/read":
            return params.get("uri", "").split("://")[0] if "://" in params.get("uri", "") else "resources"
        elif method == "prompts/get":
            return f"prompt:{params.get('name', '')}"
        return None
    
    def _select_server(self, capability: str, client_id: str) -> Optional[Any]:
        """Select server for capability using registry load balancer."""
        return self.registry.select_server(capability)
    
    def _get_fallback(self, capability: str, exclude: str) -> Optional[Any]:
        """Get fallback server for capability."""
        for route in self.routes:
            if route.capability == capability and route.fallback:
                return self.registry.get_server(route.fallback)
        return None
    
    async def _forward_request(self, server: Any, request: Dict) -> Dict:
        """Forward request to upstream server."""
        manifest = server.manifest
        
        if manifest.transport == "stdio":
            return await self._forward_stdio(server, request)
        else:
            return await self._forward_http(server, request)
    
    async def _forward_stdio(self, server: Any, request: Dict) -> Dict:
        """Forward request via stdio."""
        if not server.process:
            raise Exception("Server process not running")
        
        # Write request
        request_line = json.dumps(request) + "\n"
        server.process.stdin.write(request_line.encode())
        await server.process.stdin.drain()
        
        # Read response
        response_line = await server.process.stdout.readline()
        if not response_line:
            raise Exception("No response from server")
        
        return json.loads(response_line.decode().strip())
    
    async def _forward_http(self, server: Any, request: Dict) -> Dict:
        """Forward request via HTTP."""
        manifest = server.manifest
        host = manifest.metadata.get("host", "127.0.0.1")
        port = manifest.metadata.get("port", 8000)
        url = f"http://{host}:{port}/mcp"
        
        timeout = aiohttp.ClientTimeout(total=30)
        async with self._session.post(url, json=request, timeout=timeout) as resp:
            return await resp.json()
    
    # ==================== Background Tasks ====================
    
    async def _cleanup_task(self):
        """Periodic cleanup."""
        while True:
            await asyncio.sleep(300)  # 5 minutes
            await self.rate_limiter.cleanup_old_buckets()
    
    async def _metrics_update_task(self):
        """Update gauge metrics periodically."""
        while True:
            await asyncio.sleep(10)
            self.metrics.set_gauge("gateway_uptime_seconds", time.time() - self._start_time)
            self.metrics.set_gauge("gateway_servers_total", len(self.registry.list_servers()))
            self.metrics.set_gauge("gateway_servers_healthy", sum(1 for s in self.registry.list_servers() if s.status.value == "healthy"))


# ==================== CLI ====================

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="MCP Gateway")
    parser.add_argument("--config", default="mcp_config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--servers-dir", default="mcp_servers")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()
    
    # Import registry here to avoid circular imports
    from mcp_registry import MCPRegistry
    
    registry = MCPRegistry(servers_dir=args.servers_dir, config_path=args.config)
    
    # Discover and register
    manifests = await registry.discover_servers()
    config_manifests = await registry.load_manifests_from_config()
    
    for m in manifests + config_manifests:
        registry.register_server(m)
    
    # Start servers
    for instance in registry.list_servers():
        if instance.manifest.transport == "stdio":
            await registry.start_server(instance.manifest.name)
    
    # Start health checks
    await registry.start_health_checks()
    
    # Start gateway
    gateway = MCPGateway(
        registry=registry,
        config_path=args.config,
        host=args.host,
        port=args.port,
        log_dir=args.log_dir,
    )
    
    await gateway.start()
    
    try:
        while True:
            await asyncio.sleep(60)
    except KeyboardInterrupt:
        pass
    finally:
        await gateway.stop()
        await registry.stop_health_checks()
        for instance in registry.list_servers():
            if instance.manifest.transport == "stdio":
                await registry.stop_server(instance.manifest.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())