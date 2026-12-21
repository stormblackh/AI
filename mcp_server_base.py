#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP Server Base - Abstract base class for MCP servers.

Provides:
- Transport: stdio + HTTP (SSE)
- JSON-RPC 2.0 compliance (request/response/notification)
- Lifecycle: initialize, started, shutdown
- Capability negotiation (tools, resources, prompts)
- Tool registration decorator
- Health check endpoint (/health)
- Structured logging
"""
import abc
import asyncio
import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, TypeVar, Union

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%dT%H:%M:%S'
)
logger = logging.getLogger("mcp-server")

T = TypeVar('T')


class TransportType(Enum):
    """Supported transport types."""
    STDIO = "stdio"
    HTTP = "http"
    SSE = "sse"


class ServerState(Enum):
    """Server lifecycle states."""
    STOPPED = "stopped"
    INITIALIZING = "initializing"
    STARTED = "started"
    SHUTTING_DOWN = "shutting_down"
    ERROR = "error"


@dataclass
class ToolInfo:
    """Tool metadata for capability negotiation."""
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable


@dataclass
class ResourceInfo:
    """Resource metadata for capability negotiation."""
    uri: str
    name: str
    description: str
    mime_type: str


@dataclass
class PromptInfo:
    """Prompt metadata for capability negotiation."""
    name: str
    description: str
    arguments: List[Dict[str, Any]]


@dataclass
class ServerCapabilities:
    """Server capabilities for negotiation."""
    tools: Dict[str, ToolInfo] = field(default_factory=dict)
    resources: Dict[str, ResourceInfo] = field(default_factory=dict)
    prompts: Dict[str, PromptInfo] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "tools": {"listChanged": True} if self.tools else {},
            "resources": {"subscribe": True, "listChanged": True} if self.resources else {},
            "prompts": {"listChanged": True} if self.prompts else {},
        }


@dataclass
class JSONRPCRequest:
    """JSON-RPC 2.0 request structure."""
    jsonrpc: str = "2.0"
    id: Optional[Union[str, int]] = None
    method: str = ""
    params: Optional[Dict[str, Any]] = None


@dataclass
class JSONRPCResponse:
    """JSON-RPC 2.0 response structure."""
    jsonrpc: str = "2.0"
    id: Optional[Union[str, int]] = None
    result: Optional[Any] = None
    error: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        d = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error is not None:
            d["error"] = self.error
        else:
            d["result"] = self.result
        return d


@dataclass
class JSONRPCNotification:
    """JSON-RPC 2.0 notification structure."""
    jsonrpc: str = "2.0"
    method: str = ""
    params: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {"jsonrpc": self.jsonrpc, "method": self.method, "params": self.params}


class MCPServerBase(abc.ABC):
    """
    Abstract base class for MCP servers.
    
    Subclasses must implement:
    - get_server_info(): return server name and version
    - register_tools(): register all tools using @tool decorator
    - register_resources(): register resources (optional)
    - register_prompts(): register prompts (optional)
    """
    
    def __init__(
        self,
        name: str = "mcp-server",
        version: str = "1.0.0",
        transport: TransportType = TransportType.STDIO,
        host: str = "127.0.0.1",
        port: int = 8000,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.version = version
        self.transport = transport
        self.host = host
        self.port = port
        self.config = config or {}
        
        self._state = ServerState.STOPPED
        self._capabilities = ServerCapabilities()
        self._tool_handlers: Dict[str, Callable] = {}
        self._resource_handlers: Dict[str, Callable] = {}
        self._prompt_handlers: Dict[str, Callable] = {}
        self._initialized = False
        self._shutdown_event = asyncio.Event()
        self._request_id = 0
        
        # HTTP/SSE specific
        self._app = None
        self._server = None
        self._sse_connections: Set[asyncio.Queue] = set()
        
        # Structured logging
        self._logger = logging.getLogger(f"mcp-server.{name}")
        
    @property
    def state(self) -> ServerState:
        return self._state
    
    @property
    def capabilities(self) -> ServerCapabilities:
        return self._capabilities
    
    @property
    def is_running(self) -> bool:
        return self._state == ServerState.STARTED
    
    # ==================== Lifecycle Methods ====================
    
    async def initialize(self) -> Dict[str, Any]:
        """Initialize the server and negotiate capabilities."""
        self._state = ServerState.INITIALIZING
        self._logger.info(f"Initializing {self.name} v{self.version}")
        
        try:
            # Register capabilities
            await self._register_all_capabilities()
            
            self._initialized = True
            self._state = ServerState.STARTED
            self._logger.info(f"{self.name} initialized successfully")
            
            return {
                "protocolVersion": "2024-11-05",
                "capabilities": self._capabilities.to_dict(),
                "serverInfo": {
                    "name": self.name,
                    "version": self.version,
                }
            }
        except Exception as e:
            self._state = ServerState.ERROR
            self._logger.error(f"Initialization failed: {e}")
            raise
    
    async def _register_all_capabilities(self):
        """Register all capabilities from subclasses."""
        await self.register_tools()
        await self.register_resources()
        await self.register_prompts()
    
    @abc.abstractmethod
    async def register_tools(self):
        """Register all tools. Must be implemented by subclass."""
        pass
    
    async def register_resources(self):
        """Register resources. Override if needed."""
        pass
    
    async def register_prompts(self):
        """Register prompts. Override if needed."""
        pass
    
    async def start(self):
        """Start the server based on transport type."""
        if self._state != ServerState.STARTED:
            await self.initialize()
        
        if self.transport == TransportType.STDIO:
            await self._run_stdio()
        elif self.transport in (TransportType.HTTP, TransportType.SSE):
            await self._run_http()
        else:
            raise ValueError(f"Unsupported transport: {self.transport}")
    
    async def shutdown(self):
        """Graceful shutdown."""
        self._state = ServerState.SHUTTING_DOWN
        self._logger.info(f"Shutting down {self.name}")
        
        # Close SSE connections
        for queue in self._sse_connections:
            await queue.put(None)
        self._sse_connections.clear()
        
        # Stop HTTP server
        if self._server:
            await self._server.cleanup()
        
        self._shutdown_event.set()
        self._state = ServerState.STOPPED
        self._logger.info(f"{self.name} stopped")
    
    # ==================== Tool Registration ====================
    
    def tool(self, name: Optional[str] = None, description: str = "", schema: Optional[Dict] = None):
        """
        Decorator to register a tool.
        
        Usage:
            @server.tool("my_tool", "Description", {"type": "object", "properties": {...}})
            async def my_tool(args):
                return "result"
        """
        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            tool_schema = schema or self._infer_schema(func)
            
            tool_info = ToolInfo(
                name=tool_name,
                description=description,
                input_schema=tool_schema,
                handler=func
            )
            self._capabilities.tools[tool_name] = tool_info
            self._tool_handlers[tool_name] = func
            self._logger.debug(f"Registered tool: {tool_name}")
            return func
        return decorator
    
    def _infer_schema(self, func: Callable) -> Dict[str, Any]:
        """Infer JSON schema from function signature."""
        import inspect
        sig = inspect.signature(func)
        properties = {}
        required = []
        
        for param_name, param in sig.parameters.items():
            if param_name in ('self', 'cls', 'args', 'kwargs'):
                continue
            param_type = param.annotation
            if param_type == inspect.Parameter.empty:
                param_type = str
            
            # Simple type mapping
            type_map = {
                str: "string",
                int: "integer",
                float: "number",
                bool: "boolean",
                list: "array",
                dict: "object",
            }
            json_type = type_map.get(param_type, "string")
            
            properties[param_name] = {"type": json_type}
            if param.default == inspect.Parameter.empty:
                required.append(param_name)
        
        return {
            "type": "object",
            "properties": properties,
            "required": required
        }
    
    def resource(self, uri: str, name: str = "", description: str = "", mime_type: str = "text/plain"):
        """Decorator to register a resource."""
        def decorator(func: Callable) -> Callable:
            resource_info = ResourceInfo(
                uri=uri,
                name=name or uri,
                description=description,
                mime_type=mime_type
            )
            self._capabilities.resources[uri] = resource_info
            self._resource_handlers[uri] = func
            self._logger.debug(f"Registered resource: {uri}")
            return func
        return decorator
    
    def prompt(self, name: str, description: str = "", arguments: Optional[List[Dict]] = None):
        """Decorator to register a prompt."""
        def decorator(func: Callable) -> Callable:
            prompt_info = PromptInfo(
                name=name,
                description=description,
                arguments=arguments or []
            )
            self._capabilities.prompts[name] = prompt_info
            self._prompt_handlers[name] = func
            self._logger.debug(f"Registered prompt: {name}")
            return func
        return decorator
    
    # ==================== JSON-RPC Handling ====================
    
    async def handle_request(self, request: JSONRPCRequest) -> Optional[JSONRPCResponse]:
        """Handle a JSON-RPC request."""
        method = request.method
        params = request.params or {}
        msg_id = request.id
        
        self._logger.debug(f"Handling request: {method}")
        
        try:
            if method == "initialize":
                result = await self.initialize()
                return JSONRPCResponse(id=msg_id, result=result)
            
            elif method == "notifications/initialized":
                self._logger.info("Client initialized")
                return None  # No response for notifications
            
            elif method == "ping":
                return JSONRPCResponse(id=msg_id, result={})
            
            elif method == "tools/list":
                tools = [
                    {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    for t in self._capabilities.tools.values()
                ]
                return JSONRPCResponse(id=msg_id, result={"tools": tools})
            
            elif method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments", {})
                if tool_name not in self._tool_handlers:
                    return JSONRPCResponse(
                        id=msg_id,
                        error={"code": -32602, "message": f"Tool '{tool_name}' not found"}
                    )
                handler = self._tool_handlers[tool_name]
                result = await self._call_handler(handler, arguments)
                is_error = isinstance(result, str) and result.startswith(("DITOLAK", "gagal", "error"))
                return JSONRPCResponse(
                    id=msg_id,
                    result={
                        "content": [{"type": "text", "text": str(result)[:60000]}],
                        "isError": is_error
                    }
                )
            
            elif method == "resources/list":
                resources = [
                    {"uri": r.uri, "name": r.name, "description": r.description, "mimeType": r.mime_type}
                    for r in self._capabilities.resources.values()
                ]
                return JSONRPCResponse(id=msg_id, result={"resources": resources})
            
            elif method == "resources/read":
                uri = params.get("uri")
                if uri not in self._resource_handlers:
                    return JSONRPCResponse(
                        id=msg_id,
                        error={"code": -32602, "message": f"Resource '{uri}' not found"}
                    )
                handler = self._resource_handlers[uri]
                result = await self._call_handler(handler, {})
                return JSONRPCResponse(
                    id=msg_id,
                    result={"contents": [{"uri": uri, "mimeType": "text/plain", "text": str(result)}]}
                )
            
            elif method == "prompts/list":
                prompts = [
                    {"name": p.name, "description": p.description, "arguments": p.arguments}
                    for p in self._capabilities.prompts.values()
                ]
                return JSONRPCResponse(id=msg_id, result={"prompts": prompts})
            
            elif method == "prompts/get":
                prompt_name = params.get("name")
                if prompt_name not in self._prompt_handlers:
                    return JSONRPCResponse(
                        id=msg_id,
                        error={"code": -32602, "message": f"Prompt '{prompt_name}' not found"}
                    )
                handler = self._prompt_handlers[prompt_name]
                result = await self._call_handler(handler, params.get("arguments", {}))
                return JSONRPCResponse(
                    id=msg_id,
                    result={"description": str(result), "messages": [{"role": "user", "content": str(result)}]}
                )
            
            else:
                return JSONRPCResponse(
                    id=msg_id,
                    error={"code": -32601, "message": f"Method '{method}' not found"}
                )
        
        except Exception as e:
            self._logger.error(f"Error handling {method}: {e}", exc_info=True)
            return JSONRPCResponse(
                id=msg_id,
                error={"code": -32603, "message": f"Internal error: {str(e)}"}
            )
    
    async def _call_handler(self, handler: Callable, args: Dict[str, Any]) -> Any:
        """Call handler with proper async/sync handling."""
        import inspect
        if inspect.iscoroutinefunction(handler):
            return await handler(args)
        else:
            # Run sync handler in thread pool
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: handler(args))
    
    # ==================== Transport: STDIO ====================
    
    async def _run_stdio(self):
        """Run server over stdio."""
        self._logger.info("Starting stdio transport")
        loop = asyncio.get_event_loop()
        
        async def read_stdin():
            reader = asyncio.StreamReader()
            protocol = asyncio.StreamReaderProtocol(reader)
            await loop.connect_read_pipe(lambda: protocol, sys.stdin)
            
            while self._state == ServerState.STARTED:
                line = await reader.readline()
                if not line:
                    break
                line = line.decode('utf-8').strip()
                if not line:
                    continue
                try:
                    request = JSONRPCRequest(**json.loads(line))
                    response = await self.handle_request(request)
                    if response:
                        print(json.dumps(response.to_dict()), flush=True)
                except json.JSONDecodeError:
                    self._logger.warning(f"Invalid JSON: {line[:100]}")
                except Exception as e:
                    self._logger.error(f"Error processing request: {e}")
        
        await read_stdin()
    
    # ==================== Transport: HTTP/SSE ====================
    
    async def _run_http(self):
        """Run HTTP server with SSE support."""
        try:
            from aiohttp import web
        except ImportError:
            self._logger.error("aiohttp required for HTTP transport: pip install aiohttp")
            raise
        
        # Store web module for use in handlers
        self._web = web
        
        self._app = web.Application()
        
        # Routes
        self._app.router.add_post('/mcp', self._handle_http_request)
        self._app.router.add_get('/mcp/sse', self._handle_sse)
        self._app.router.add_get('/health', self._handle_health)
        self._app.router.add_get('/metrics', self._handle_metrics)
        
        runner = web.AppRunner(self._app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        
        self._server = runner
        self._logger.info(f"HTTP server started on http://{self.host}:{self.port}")
        
        # Wait for shutdown
        await self._shutdown_event.wait()
        await runner.cleanup()
    
    async def _handle_http_request(self, request):
        """Handle HTTP POST request for JSON-RPC."""
        web = getattr(self, '_web', None)
        if web is None:
            try:
                from aiohttp import web as web_module
                web = web_module
            except ImportError:
                return {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": "aiohttp not available"}}
        
        try:
            data = await request.json()
        except Exception:
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status=400
            )
        
        # Handle batch requests
        if isinstance(data, list):
            responses = []
            for item in data:
                req = JSONRPCRequest(**item)
                resp = await self.handle_request(req)
                if resp:
                    responses.append(resp.to_dict())
            return web.json_response(responses)
        
        req = JSONRPCRequest(**data)
        resp = await self.handle_request(req)
        if resp:
            return web.json_response(resp.to_dict())
        return web.Response(status=204)
    
    async def _handle_sse(self, request):
        """Handle SSE connection for server-to-client notifications."""
        web = getattr(self, '_web', None)
        if web is None:
            try:
                from aiohttp import web as web_module
                web = web_module
            except ImportError:
                from aiohttp import web as web_module
                web = web_module
        
        response = web.StreamResponse(
            status=200,
            headers={
                'Content-Type': 'text/event-stream',
                'Cache-Control': 'no-cache',
                'Connection': 'keep-alive',
            }
        )
        await response.prepare(request)
        
        queue: asyncio.Queue = asyncio.Queue()
        self._sse_connections.add(queue)
        
        try:
            # Send initial connection event
            await self._send_sse_event(response, "connected", {"server": self.name})
            
            # Keep connection alive, send events from queue
            while self._state == ServerState.STARTED:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)
                    if event is None:
                        break
                    event_type, data = event
                    await self._send_sse_event(response, event_type, data)
                except asyncio.TimeoutError:
                    # Send keepalive
                    await self._send_sse_event(response, "keepalive", {"ts": time.time()})
        except Exception as e:
            self._logger.debug(f"SSE connection error: {e}")
        finally:
            self._sse_connections.discard(queue)
        
        return response
    
    async def _send_sse_event(self, response, event_type: str, data: Dict):
        """Send SSE event."""
        payload = json.dumps({"jsonrpc": "2.0", "method": event_type, "params": data})
        await response.write(f"data: {payload}\n\n".encode())
    
    async def broadcast_notification(self, method: str, params: Dict[str, Any]):
        """Broadcast notification to all SSE connections."""
        notification = JSONRPCNotification(method=method, params=params)
        payload = json.dumps(notification.to_dict())
        
        for queue in self._sse_connections:
            try:
                queue.put_nowait((method, params))
            except asyncio.QueueFull:
                pass
    
    # ==================== Health & Metrics ====================
    
    async def _handle_health(self, request):
        """Health check endpoint."""
        web = getattr(self, '_web', None)
        if web is None:
            try:
                from aiohttp import web as web_module
                web = web_module
            except ImportError:
                from aiohttp import web as web_module
                web = web_module
        health = {
            "status": "healthy" if self._state == ServerState.STARTED else "unhealthy",
            "server": self.name,
            "version": self.version,
            "state": self._state.value,
            "uptime_seconds": time.time() - getattr(self, '_start_time', time.time()),
            "tools_count": len(self._capabilities.tools),
            "resources_count": len(self._capabilities.resources),
            "prompts_count": len(self._capabilities.prompts),
            "sse_connections": len(self._sse_connections),
        }
        return web.json_response(health)
    
    async def _handle_metrics(self, request):
        """Prometheus metrics endpoint."""
        web = getattr(self, '_web', None)
        if web is None:
            try:
                from aiohttp import web as web_module
                web = web_module
            except ImportError:
                from aiohttp import web as web_module
                web = web_module
        
        metrics = [
            f'mcp_server_up{{server="{self.name}"}} 1',
            f'mcp_server_tools_total{{server="{self.name}"}} {len(self._capabilities.tools)}',
            f'mcp_server_resources_total{{server="{self.name}"}} {len(self._capabilities.resources)}',
            f'mcp_server_prompts_total{{server="{self.name}"}} {len(self._capabilities.prompts)}',
            f'mcp_server_sse_connections{{server="{self.name}"}} {len(self._sse_connections)}',
            f'mcp_server_state{{server="{self.name}",state="{self._state.value}"}} 1',
        ]
        
        return web.Response(text="\n".join(metrics) + "\n", content_type="text/plain")
    
    def log_structured(self, level: str, message: str, **kwargs):
        """Log structured message with extra fields."""
        extra = {"extra_fields": kwargs}
        getattr(self._logger, level.lower())(message, extra=extra)


# ==================== Helper Functions ====================

def create_server(
    server_class: type,
    name: str = None,
    version: str = "1.0.0",
    transport: TransportType = TransportType.STDIO,
    **kwargs
) -> MCPServerBase:
    """Factory function to create and configure a server instance."""
    server = server_class(name=name or server_class.__name__, version=version, transport=transport, **kwargs)
    return server


async def run_server(server: MCPServerBase):
    """Run server with proper signal handling."""
    import signal
    
    loop = asyncio.get_event_loop()
    
    def signal_handler():
        asyncio.create_task(server.shutdown())
    
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, signal_handler)
        except NotImplementedError:
            pass  # Windows
    
    try:
        await server.start()
    except Exception as e:
        logger.error(f"Server error: {e}", exc_info=True)
    finally:
        await server.shutdown()


# ==================== Example Usage ====================

if __name__ == "__main__":
    # Example: Simple echo server
    class EchoServer(MCPServerBase):
        async def register_tools(self):
            @self.tool("echo", "Echo back the input", {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]})
            async def echo(args):
                return f"Echo: {args.get('message', '')}"
            
            @self.tool("add", "Add two numbers", {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]})
            async def add(args):
                return args["a"] + args["b"]
        
        async def register_resources(self):
            @self.resource("file:///config", "config", "Server configuration")
            async def config_resource(args):
                return json.dumps(self.config, indent=2)
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    
    server = EchoServer(
        name="echo-server",
        version="1.0.0",
        transport=TransportType(args.transport),
        host=args.host,
        port=args.port
    )
    
    asyncio.run(run_server(server))