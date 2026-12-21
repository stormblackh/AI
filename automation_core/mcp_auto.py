"""
MCP Auto-Discovery & Wiring Module

Automatically discovers, starts, and manages MCP servers.
Handles OAuth flows, health checks, and tool registration.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
from enum import Enum
import atexit

# Import existing MCP registry
try:
    from ..mcp_registry import MCPRegistry, ServerManifest, ServerInstance, ServerStatus, LoadBalancerStrategy
except ImportError:
    # Fallback if not available
    MCPRegistry = None
    ServerManifest = None
    ServerInstance = None
    ServerStatus = None
    LoadBalancerStrategy = None

logger = logging.getLogger(__name__)


class MCPTransport(Enum):
    STDIO = "stdio"
    HTTP = "http"
    SSE = "sse"


class OAuthProvider(Enum):
    GOOGLE = "google"
    GITHUB = "github"
    MICROSOFT = "microsoft"
    SLACK = "slack"
    NOTION = "notion"
    CUSTOM = "custom"


@dataclass
class OAuthConfig:
    """OAuth configuration for a provider."""
    provider: OAuthProvider
    client_id: str
    client_secret: str
    redirect_uri: str
    scopes: List[str] = field(default_factory=list)
    auth_url: str = ""
    token_url: str = ""
    extra_params: Dict[str, str] = field(default_factory=dict)


@dataclass
class MCPServerConfig:
    """Configuration for an MCP server."""
    name: str
    transport: MCPTransport = MCPTransport.STDIO
    command: List[str] = field(default_factory=list)
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    working_dir: str = ""
    url: str = ""  # For HTTP/SSE
    health_check_path: str = "/health"
    auto_start: bool = True
    restart_on_failure: bool = True
    max_restarts: int = 3
    restart_delay: float = 5.0
    oauth: Optional[OAuthConfig] = None
    capabilities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPServerStatus:
    """Runtime status of an MCP server."""
    name: str
    config: MCPServerConfig
    status: str = "stopped"  # stopped, starting, running, unhealthy, error
    pid: Optional[int] = None
    process: Optional[subprocess.Popen] = None
    start_time: float = 0
    last_health_check: float = 0
    health_check_failures: int = 0
    restart_count: int = 0
    capabilities: List[str] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)
    error: Optional[str] = None


class OAuthHandler:
    """Handles OAuth flows for MCP servers."""
    
    def __init__(self, config: OAuthConfig):
        self.config = config
        self._tokens: Dict[str, Dict] = {}  # user_id -> token_data
        self._state_store: Dict[str, str] = {}  # state -> user_id
    
    def get_auth_url(self, user_id: str, state: Optional[str] = None) -> str:
        """Get OAuth authorization URL."""
        import urllib.parse
        
        if state is None:
            state = str(uuid.uuid4())[:16]
        
        self._state_store[state] = user_id
        
        params = {
            "client_id": self.config.client_id,
            "redirect_uri": self.config.redirect_uri,
            "scope": " ".join(self.config.scopes),
            "response_type": "code",
            "state": state,
            **self.config.extra_params
        }
        
        return f"{self.config.auth_url}?{urllib.parse.urlencode(params)}"
    
    async def handle_callback(
        self,
        code: str,
        state: str
    ) -> Dict[str, Any]:
        """Handle OAuth callback and exchange code for tokens."""
        import aiohttp
        
        user_id = self._state_store.pop(state, None)
        if not user_id:
            raise ValueError("Invalid OAuth state")
        
        data = {
            "client_id": self.config.client_id,
            "client_secret": self.config.client_secret,
            "code": code,
            "redirect_uri": self.config.redirect_uri,
            "grant_type": "authorization_code"
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(self.config.token_url, data=data) as resp:
                if resp.status != 200:
                    error = await resp.text()
                    raise RuntimeError(f"Token exchange failed: {error}")
                
                tokens = await resp.json()
                
                # Store tokens
                self._tokens[user_id] = {
                    "access_token": tokens.get("access_token"),
                    "refresh_token": tokens.get("refresh_token"),
                    "expires_at": time.time() + tokens.get("expires_in", 3600),
                    "scope": tokens.get("scope", " ".join(self.config.scopes))
                }
                
                return self._tokens[user_id]
    
    async def refresh_token(self, user_id: str) -> Dict[str, Any]:
        """Refresh access token using refresh token."""
        import aiohttp
        
        tokens = self._tokens.get(user_id)
        if not tokens or not tokens.get("refresh_token"):
            raise ValueError("No refresh token available")
        
        data = {
            "client_id": self.config.client_id,
            "client_secret": self.config.client_secret,
            "refresh_token": tokens["refresh_token"],
            "grant_type": "refresh_token"
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(self.config.token_url, data=data) as resp:
                if resp.status != 200:
                    error = await resp.text()
                    raise RuntimeError(f"Token refresh failed: {error}")
                
                new_tokens = await resp.json()
                
                tokens.update({
                    "access_token": new_tokens.get("access_token"),
                    "expires_at": time.time() + new_tokens.get("expires_in", 3600)
                })
                
                return tokens
    
    def get_token(self, user_id: str) -> Optional[str]:
        """Get valid access token for user."""
        tokens = self._tokens.get(user_id)
        if not tokens:
            return None
        
        # Check if token needs refresh
        if time.time() >= tokens.get("expires_at", 0) - 60:  # 1 min buffer
            # Would need async refresh here
            pass
        
        return tokens.get("access_token")
    
    def revoke_token(self, user_id: str) -> bool:
        """Revoke tokens for user."""
        if user_id in self._tokens:
            del self._tokens[user_id]
            return True
        return False


class MCPAutoDiscovery:
    """
    Automatically discovers and manages MCP servers.
    
    Features:
    - Scan mcp_servers/ directory for server configs
    - Start servers (stdio/HTTP) on demand
    - Health checks with auto-restart
    - Register tools to ToolRegistry
    - Handle OAuth flows for authenticated servers
    - Generate Kilo config automatically
    """
    
    def __init__(
        self,
        tool_registry,
        config=None,
        servers_dir: str = "mcp_servers",
        config_file: str = "mcp_config.yaml"
    ):
        self.tool_registry = tool_registry
        self.config = config
        self.servers_dir = Path(servers_dir)
        self.config_file = Path(config_file)
        
        # Server management
        self._servers: Dict[str, MCPServerStatus] = {}
        self._server_configs: Dict[str, MCPServerConfig] = {}
        self._oauth_handlers: Dict[str, OAuthHandler] = {}
        
        # MCP Registry integration
        self._mcp_registry = None
        if MCPRegistry:
            self._mcp_registry = MCPRegistry(
                servers_dir=str(self.servers_dir),
                config_path=str(self.config_file) if self.config_file.exists() else None
            )
        
        # Health check
        self._health_check_interval = 30
        self._health_check_task: Optional[asyncio.Task] = None
        self._running = False
        
        # Callbacks
        self._server_started_callbacks: List[Callable[[str], None]] = []
        self._server_stopped_callbacks: List[Callable[[str], None]] = []
        self._server_health_changed_callbacks: List[Callable[[str, str, str], None]] = []
        
        # Load configurations
        self._load_configs()
        
        # Register shutdown
        atexit.register(self.shutdown)
    
    def _load_configs(self) -> None:
        """Load server configurations from directory and config file."""
        # Load from config file
        if self.config_file.exists():
            self._load_from_config_file()
        
        # Discover from directory
        self._discover_from_directory()
        
        logger.info(f"Loaded {len(self._server_configs)} MCP server configurations")
    
    def _load_from_config_file(self) -> None:
        """Load server configs from YAML config file."""
        try:
            import yaml
            with open(self.config_file) as f:
                data = yaml.safe_load(f) or {}
            
            for server_data in data.get("servers", []):
                config = self._parse_server_config(server_data)
                self._server_configs[config.name] = config
        except Exception as e:
            logger.error(f"Failed to load MCP config file: {e}")
    
    def _discover_from_directory(self) -> None:
        """Discover server configs from mcp_servers/ directory."""
        if not self.servers_dir.exists():
            return
        
        for server_dir in self.servers_dir.iterdir():
            if not server_dir.is_dir():
                continue
            
            name = server_dir.name
            if name in self._server_configs:
                continue  # Already loaded from config file
            
            # Look for manifest.yaml or server.yaml
            manifest_path = server_dir / "manifest.yaml"
            server_config_path = server_dir / "server.yaml"
            config_path = manifest_path if manifest_path.exists() else server_config_path
            
            if not config_path.exists():
                # Try to infer from _mcp.py files
                mcp_files = list(server_dir.glob("*_mcp.py"))
                if mcp_files:
                    config = self._create_default_config(name, mcp_files[0])
                    self._server_configs[name] = config
                continue
            
            try:
                import yaml
                with open(config_path) as f:
                    data = yaml.safe_load(f) or {}
                
                config = self._parse_server_config(data)
                if config.name != name:
                    config.name = name
                self._server_configs[name] = config
            except Exception as e:
                logger.error(f"Failed to load config for {name}: {e}")
    
    def _parse_server_config(self, data: Dict) -> MCPServerConfig:
        """Parse server config from dictionary."""
        # Parse transport
        transport_str = data.get("transport", "stdio")
        transport = MCPTransport(transport_str.lower())
        
        # Parse OAuth
        oauth = None
        if "oauth" in data:
            oauth_data = data["oauth"]
            oauth = OAuthConfig(
                provider=OAuthProvider(oauth_data.get("provider", "custom")),
                client_id=oauth_data.get("client_id", ""),
                client_secret=oauth_data.get("client_secret", ""),
                redirect_uri=oauth_data.get("redirect_uri", ""),
                scopes=oauth_data.get("scopes", []),
                auth_url=oauth_data.get("auth_url", ""),
                token_url=oauth_data.get("token_url", ""),
                extra_params=oauth_data.get("extra_params", {})
            )
        
        return MCPServerConfig(
            name=data.get("name", ""),
            transport=transport,
            command=data.get("command", []),
            args=data.get("args", []),
            env=data.get("env", {}),
            working_dir=data.get("working_dir", ""),
            url=data.get("url", ""),
            health_check_path=data.get("health_check_path", "/health"),
            auto_start=data.get("auto_start", True),
            restart_on_failure=data.get("restart_on_failure", True),
            max_restarts=data.get("max_restarts", 3),
            restart_delay=data.get("restart_delay", 5.0),
            oauth=oauth,
            capabilities=data.get("capabilities", []),
            metadata=data.get("metadata", {})
        )
    
    def _create_default_config(self, name: str, mcp_file: Path) -> MCPServerConfig:
        """Create default config from _mcp.py file."""
        return MCPServerConfig(
            name=name,
            transport=MCPTransport.STDIO,
            command=["python", str(mcp_file)],
            working_dir=str(mcp_file.parent),
            auto_start=True,
            capabilities=[]
        )
    
    # ==================== Server Lifecycle ====================
    
    async def start_all(self) -> Dict[str, bool]:
        """Start all configured servers."""
        results = {}
        for name, config in self._server_configs.items():
            if config.auto_start:
                results[name] = await self.start_server(name)
            else:
                results[name] = False
        return results
    
    async def start_server(self, name: str) -> bool:
        """Start a specific MCP server."""
        config = self._server_configs.get(name)
        if not config:
            logger.error(f"Server config not found: {name}")
            return False
        
        # Check if already running
        if name in self._servers and self._servers[name].status == "running":
            logger.info(f"Server {name} already running")
            return True
        
        # Handle OAuth if needed
        if config.oauth:
            await self._ensure_oauth(name)
        
        status = MCPServerStatus(name=name, config=config)
        self._servers[name] = status
        
        try:
            if config.transport == MCPTransport.STDIO:
                await self._start_stdio_server(status)
            elif config.transport in (MCPTransport.HTTP, MCPTransport.SSE):
                await self._start_http_server(status)
            else:
                raise ValueError(f"Unknown transport: {config.transport}")
            
            # Wait for health check
            await asyncio.sleep(2)
            healthy = await self._health_check(name)
            
            if healthy:
                status.status = "running"
                logger.info(f"Started MCP server: {name}")
                
                # Register tools
                await self._register_server_tools(name)
                
                # Trigger callbacks
                for cb in self._server_started_callbacks:
                    try:
                        cb(name)
                    except Exception as e:
                        logger.error(f"Server started callback error: {e}")
                
                return True
            else:
                status.status = "unhealthy"
                await self._stop_server(name)
                return False
                
        except Exception as e:
            status.status = "error"
            status.error = str(e)
            logger.error(f"Failed to start server {name}: {e}")
            return False
    
    async def _start_stdio_server(self, status: MCPServerStatus) -> None:
        """Start a stdio transport server."""
        config = status.config
        
        # Prepare environment
        env = {**os.environ, **config.env}
        if config.oauth:
            # Add OAuth tokens to environment
            pass
        
        # Prepare command
        cmd = config.command + config.args
        
        # Working directory
        cwd = config.working_dir if config.working_dir else str(self.servers_dir / config.name)
        
        # Start process
        status.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
            start_new_session=True
        )
        
        status.pid = status.process.pid
        status.start_time = time.time()
    
    async def _start_http_server(self, status: MCPServerStatus) -> None:
        """Start/verify an HTTP/SSE transport server."""
        config = status.config
        
        # For HTTP servers, we just verify they're reachable
        # They're typically managed externally
        import aiohttp
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{config.url}{config.health_check_path}", timeout=5) as resp:
                    if resp.status == 200:
                        status.status = "running"
                        status.start_time = time.time()
                    else:
                        raise RuntimeError(f"HTTP server unhealthy: {resp.status}")
        except Exception as e:
            raise RuntimeError(f"Failed to connect to HTTP server: {e}")
    
    async def _ensure_oauth(self, name: str) -> None:
        """Ensure OAuth is configured for a server."""
        config = self._server_configs[name]
        if not config.oauth:
            return
        
        if name not in self._oauth_handlers:
            self._oauth_handlers[name] = OAuthHandler(config.oauth)
        
        # OAuth would be handled on-demand when tools are called
        # This is a placeholder for the flow
        logger.info(f"OAuth configured for {name}: {config.oauth.provider.value}")
    
    async def _health_check(self, name: str) -> bool:
        """Perform health check on a server."""
        status = self._servers.get(name)
        if not status:
            return False
        
        config = status.config
        status.last_health_check = time.time()
        
        try:
            if config.transport == MCPTransport.STDIO:
                # Check if process is alive
                if status.process and status.process.poll() is None:
                    # Could also send a ping via stdin
                    status.health_check_failures = 0
                    return True
                else:
                    status.health_check_failures += 1
                    return False
            
            elif config.transport in (MCPTransport.HTTP, MCPTransport.SSE):
                import aiohttp
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                        f"{config.url}{config.health_check_path}",
                        timeout=aiohttp.ClientTimeout(total=5)
                    ) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            if data.get("status") == "healthy":
                                status.health_check_failures = 0
                                # Update capabilities/tools
                                status.capabilities = data.get("capabilities", [])
                                status.tools = data.get("tools", [])
                                return True
                        
                        status.health_check_failures += 1
                        return False
        
        except Exception as e:
            logger.warning(f"Health check failed for {name}: {e}")
            status.health_check_failures += 1
            return False
        
        return False
    
    async def _register_server_tools(self, name: str) -> None:
        """Register server tools with tool registry."""
        status = self._servers.get(name)
        if not status:
            return
        
        # Register each capability as a tool
        for capability in status.capabilities:
            tool_name = f"mcp_{name}_{capability}"
            
            # Create tool spec
            from .registry import ToolSpec, ToolSource, ToolCapability
            
            tool = ToolSpec(
                name=tool_name,
                description=f"MCP tool: {capability} from {name}",
                schema={
                    "type": "object",
                    "properties": {
                        "params": {"type": "object", "description": "Tool parameters"}
                    }
                },
                source=ToolSource.MCP,
                capabilities=[ToolCapability(capability)] if capability in [c.value for c in ToolCapability] else [],
                cost_estimate=0.001,
                latency_estimate_ms=100,
                reliability=0.9,
                metadata={"mcp_server": name, "mcp_capability": capability}
            )
            
            self.tool_registry.register_tool(tool)
        
        logger.info(f"Registered {len(status.capabilities)} tools from MCP server: {name}")
    
    async def stop_server(self, name: str) -> bool:
        """Stop a specific MCP server."""
        return await self._stop_server(name)
    
    async def _stop_server(self, name: str) -> bool:
        """Internal stop server."""
        status = self._servers.get(name)
        if not status:
            return False
        
        config = status.config
        
        try:
            if config.transport == MCPTransport.STDIO and status.process:
                # Terminate process
                status.process.terminate()
                try:
                    await asyncio.wait_for(
                        asyncio.get_event_loop().run_in_executor(None, status.process.wait),
                        timeout=10
                    )
                except asyncio.TimeoutError:
                    status.process.kill()
                    await asyncio.get_event_loop().run_in_executor(None, status.process.wait)
            
            status.status = "stopped"
            status.process = None
            status.pid = None
            
            logger.info(f"Stopped MCP server: {name}")
            
            # Trigger callbacks
            for cb in self._server_stopped_callbacks:
                try:
                    cb(name)
                except Exception as e:
                    logger.error(f"Server stopped callback error: {e}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to stop server {name}: {e}")
            return False
    
    async def restart_server(self, name: str) -> bool:
        """Restart a server."""
        await self._stop_server(name)
        await asyncio.sleep(1)
        return await self.start_server(name)
    
    # ==================== Health Monitoring ====================
    
    async def start_health_monitoring(self) -> None:
        """Start background health monitoring."""
        if self._running:
            return
        
        self._running = True
        self._health_check_task = asyncio.create_task(self._health_check_loop())
        logger.info("MCP health monitoring started")
    
    async def stop_health_monitoring(self) -> None:
        """Stop background health monitoring."""
        self._running = False
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
        logger.info("MCP health monitoring stopped")
    
    async def _health_check_loop(self) -> None:
        """Background health check loop."""
        while self._running:
            try:
                for name in list(self._servers.keys()):
                    status = self._servers[name]
                    if status.status != "running":
                        continue
                    
                    old_status = status.status
                    healthy = await self._health_check(name)
                    
                    if not healthy:
                        status.status = "unhealthy"
                        
                        # Trigger health changed callback
                        for cb in self._server_health_changed_callbacks:
                            try:
                                cb(name, old_status, status.status)
                            except Exception as e:
                                logger.error(f"Health changed callback error: {e}")
                        
                        # Auto-restart if enabled
                        config = status.config
                        if config.restart_on_failure and status.restart_count < config.max_restarts:
                            logger.info(f"Auto-restarting server {name} (attempt {status.restart_count + 1})")
                            status.restart_count += 1
                            await asyncio.sleep(config.restart_delay)
                            await self.restart_server(name)
                        else:
                            status.status = "error"
                            status.error = "Health check failed, max restarts exceeded"
                
            except Exception as e:
                logger.error(f"Health check loop error: {e}")
            
            await asyncio.sleep(self._health_check_interval)
    
    # ==================== Tool Invocation ====================
    
    async def invoke_mcp_tool(
        self,
        server_name: str,
        capability: str,
        params: Dict[str, Any]
    ) -> Any:
        """Invoke a tool on an MCP server."""
        status = self._servers.get(server_name)
        if not status or status.status != "running":
            raise RuntimeError(f"MCP server not running: {server_name}")
        
        config = status.config
        
        if config.transport == MCPTransport.STDIO:
            return await self._invoke_stdio_tool(status, capability, params)
        elif config.transport in (MCPTransport.HTTP, MCPTransport.SSE):
            return await self._invoke_http_tool(status, capability, params)
        else:
            raise ValueError(f"Unknown transport: {config.transport}")
    
    async def _invoke_stdio_tool(
        self,
        status: MCPServerStatus,
        capability: str,
        params: Dict[str, Any]
    ) -> Any:
        """Invoke tool via stdio."""
        if not status.process or not status.process.stdin:
            raise RuntimeError("Server process not available")
        
        # Create JSON-RPC request
        request = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4())[:8],
            "method": "tools/call",
            "params": {
                "name": capability,
                "arguments": params
            }
        }
        
        # Send request
        request_json = json.dumps(request) + "\n"
        status.process.stdin.write(request_json.encode())
        await asyncio.get_event_loop().run_in_executor(None, status.process.stdin.flush)
        
        # Read response (with timeout)
        try:
            line = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, status.process.stdout.readline),
                timeout=30
            )
            response = json.loads(line.decode())
            
            if "error" in response:
                raise RuntimeError(f"MCP error: {response['error']}")
            
            return response.get("result")
        except asyncio.TimeoutError:
            raise RuntimeError("MCP tool invocation timeout")
    
    async def _invoke_http_tool(
        self,
        status: MCPServerStatus,
        capability: str,
        params: Dict[str, Any]
    ) -> Any:
        """Invoke tool via HTTP."""
        import aiohttp
        
        config = status.config
        url = f"{config.url}/tools/{capability}"
        
        # Add OAuth token if available
        headers = {"Content-Type": "application/json"}
        if config.oauth and name in self._oauth_handlers:
            token = self._oauth_handlers[name].get_token("default")
            if token:
                headers["Authorization"] = f"Bearer {token}"
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=params, headers=headers, timeout=30) as resp:
                if resp.status != 200:
                    error = await resp.text()
                    raise RuntimeError(f"HTTP tool error: {error}")
                
                data = await resp.json()
                return data.get("result")
    
    # ==================== Configuration Management ====================
    
    def add_server(self, config: MCPServerConfig) -> None:
        """Add a server configuration."""
        self._server_configs[config.name] = config
        
        # Save to config file
        self._save_config()
    
    def remove_server(self, name: str) -> bool:
        """Remove a server configuration."""
        if name in self._server_configs:
            del self._server_configs[name]
            self._save_config()
            return True
        return False
    
    def update_server(self, name: str, **kwargs) -> bool:
        """Update server configuration."""
        if name not in self._server_configs:
            return False
        
        config = self._server_configs[name]
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        self._save_config()
        return True
    
    def _save_config(self) -> None:
        """Save current configurations to config file."""
        try:
            import yaml
            
            data = {
                "servers": [
                    self._config_to_dict(config)
                    for config in self._server_configs.values()
                ]
            }
            
            self.config_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config_file, 'w') as f:
                yaml.dump(data, f, default_flow_style=False)
            
            logger.info(f"Saved MCP config to {self.config_file}")
        except Exception as e:
            logger.error(f"Failed to save MCP config: {e}")
    
    def _config_to_dict(self, config: MCPServerConfig) -> Dict:
        """Convert config to dictionary for serialization."""
        data = {
            "name": config.name,
            "transport": config.transport.value,
            "command": config.command,
            "args": config.args,
            "env": config.env,
            "working_dir": config.working_dir,
            "url": config.url,
            "health_check_path": config.health_check_path,
            "auto_start": config.auto_start,
            "restart_on_failure": config.restart_on_failure,
            "max_restarts": config.max_restarts,
            "restart_delay": config.restart_delay,
            "capabilities": config.capabilities,
            "metadata": config.metadata
        }
        
        if config.oauth:
            data["oauth"] = {
                "provider": config.oauth.provider.value,
                "client_id": config.oauth.client_id,
                "client_secret": config.oauth.client_secret,
                "redirect_uri": config.oauth.redirect_uri,
                "scopes": config.oauth.scopes,
                "auth_url": config.oauth.auth_url,
                "token_url": config.oauth.token_url,
                "extra_params": config.oauth.extra_params
            }
        
        return data
    
    def generate_kilo_config(self) -> Dict[str, Any]:
        """Generate Kilo configuration for all MCP servers."""
        servers = []
        for name, config in self._server_configs.items():
            server_config = {
                "name": name,
                "transport": config.transport.value
            }
            
            if config.transport == MCPTransport.STDIO:
                server_config["command"] = config.command + config.args
                server_config["env"] = config.env
                server_config["working_dir"] = config.working_dir or str(self.servers_dir / name)
            else:
                server_config["url"] = config.url
            
            servers.append(server_config)
        
        return {
            "mcp": {
                "servers": servers,
                "auto_start": True,
                "health_check_interval": self._health_check_interval
            }
        }
    
    # ==================== Query Methods ====================
    
    def get_server_status(self, name: str) -> Optional[MCPServerStatus]:
        """Get status of a specific server."""
        return self._servers.get(name)
    
    def get_all_status(self) -> Dict[str, MCPServerStatus]:
        """Get status of all servers."""
        return self._servers.copy()
    
    def list_servers(self) -> List[Dict[str, Any]]:
        """List all configured servers with status."""
        result = []
        for name, config in self._server_configs.items():
            status = self._servers.get(name)
            result.append({
                "name": name,
                "transport": config.transport.value,
                "auto_start": config.auto_start,
                "status": status.status if status else "not_started",
                "capabilities": config.capabilities,
                "pid": status.pid if status else None,
                "uptime": time.time() - status.start_time if status and status.start_time else 0
            })
        return result
    
    def get_tools_for_server(self, name: str) -> List[str]:
        """Get list of tools provided by a server."""
        status = self._servers.get(name)
        if status:
            return status.tools
        return self._server_configs.get(name, MCPServerConfig(name="")).capabilities
    
    # ==================== Callbacks ====================
    
    def on_server_started(self, callback: Callable[[str], None]) -> None:
        self._server_started_callbacks.append(callback)
    
    def on_server_stopped(self, callback: Callable[[str], None]) -> None:
        self._server_stopped_callbacks.append(callback)
    
    def on_health_changed(self, callback: Callable[[str, str, str], None]) -> None:
        self._server_health_changed_callbacks.append(callback)
    
    # ==================== Lifecycle ====================
    
    async def shutdown(self) -> None:
        """Shutdown all servers and monitoring."""
        logger.info("Shutting down MCP Auto-Discovery...")
        
        await self.stop_health_monitoring()
        
        # Stop all servers
        for name in list(self._servers.keys()):
            await self._stop_server(name)
        
        logger.info("MCP Auto-Discovery shutdown complete")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        asyncio.run(self.shutdown())


# Global instance
_default_mcp_auto: Optional[MCPAutoDiscovery] = None


def get_mcp_auto(
    tool_registry,
    config=None,
    servers_dir: str = "mcp_servers",
    config_file: str = "mcp_config.yaml"
) -> MCPAutoDiscovery:
    """Get or create default MCP auto-discovery."""
    global _default_mcp_auto
    if _default_mcp_auto is None:
        _default_mcp_auto = MCPAutoDiscovery(
            tool_registry, config, servers_dir, config_file
        )
    return _default_mcp_auto


def reset_mcp_auto() -> None:
    """Reset default MCP auto-discovery (for testing)."""
    global _default_mcp_auto
    if _default_mcp_auto:
        asyncio.run(_default_mcp_auto.shutdown())
    _default_mcp_auto = None


# CLI for MCP auto-discovery
def main():
    """CLI for MCP auto-discovery."""
    import argparse
    
    parser = argparse.ArgumentParser(description="MCP Auto-Discovery CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # list command
    list_parser = subparsers.add_parser('list', help='List all servers')
    list_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # start command
    start_parser = subparsers.add_parser('start', help='Start server(s)')
    start_parser.add_argument('name', nargs='?', help='Server name (all if omitted)')
    start_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # stop command
    stop_parser = subparsers.add_parser('stop', help='Stop server(s)')
    stop_parser.add_argument('name', nargs='?', help='Server name (all if omitted)')
    
    # restart command
    restart_parser = subparsers.add_parser('restart', help='Restart server')
    restart_parser.add_argument('name', help='Server name')
    
    # status command
    status_parser = subparsers.add_parser('status', help='Show server status')
    status_parser.add_argument('name', nargs='?', help='Server name')
    status_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # config command
    config_parser = subparsers.add_parser('config', help='Manage server config')
    config_subparsers = config_parser.add_subparsers(dest='config_command')
    
    # config add
    add_parser = config_subparsers.add_parser('add', help='Add server config')
    add_parser.add_argument('name', help='Server name')
    add_parser.add_argument('--transport', choices=['stdio', 'http', 'sse'], default='stdio')
    add_parser.add_argument('--command', help='Command for stdio')
    add_parser.add_argument('--url', help='URL for HTTP/SSE')
    
    # config remove
    remove_parser = config_subparsers.add_parser('remove', help='Remove server config')
    remove_parser.add_argument('name', help='Server name')
    
    # generate-kilo-config command
    gen_parser = subparsers.add_parser('generate-kilo-config', help='Generate Kilo config')
    gen_parser.add_argument('--output', help='Output file')
    
    args = parser.parse_args()
    
    from .registry import get_registry
    registry = get_registry()
    
    mcp_auto = get_mcp_auto(registry)
    
    if args.command == 'list':
        servers = mcp_auto.list_servers()
        if args.json:
            print(json.dumps(servers, indent=2))
        else:
            for s in servers:
                print(f"{s['name']} ({s['transport']}) - {s['status']}")
    
    elif args.command == 'start':
        async def do_start():
            if args.name:
                result = await mcp_auto.start_server(args.name)
                print(f"Started {args.name}: {result}")
            else:
                results = await mcp_auto.start_all()
                for name, result in results.items():
                    print(f"Started {name}: {result}")
        
        asyncio.run(do_start())
    
    elif args.command == 'stop':
        async def do_stop():
            if args.name:
                result = await mcp_auto.stop_server(args.name)
                print(f"Stopped {args.name}: {result}")
            else:
                for name in list(mcp_auto._servers.keys()):
                    await mcp_auto.stop_server(name)
                    print(f"Stopped {name}")
        
        asyncio.run(do_stop())
    
    elif args.command == 'restart':
        async def do_restart():
            result = await mcp_auto.restart_server(args.name)
            print(f"Restarted {args.name}: {result}")
        asyncio.run(do_restart())
    
    elif args.command == 'status':
        if args.name:
            status = mcp_auto.get_server_status(args.name)
            if status:
                if args.json:
                    print(json.dumps({
                        "name": status.name,
                        "status": status.status,
                        "pid": status.pid,
                        "capabilities": status.capabilities,
                        "tools": status.tools,
                        "uptime": time.time() - status.start_time if status.start_time else 0
                    }, indent=2))
                else:
                    print(f"{status.name}: {status.status}")
                    if status.pid:
                        print(f"  PID: {status.pid}")
                    print(f"  Capabilities: {status.capabilities}")
            else:
                print(f"Server not found: {args.name}")
        else:
            servers = mcp_auto.list_servers()
            if args.json:
                print(json.dumps(servers, indent=2))
            else:
                for s in servers:
                    print(f"{s['name']} ({s['transport']}) - {s['status']}")
    
    elif args.command == 'config':
        if args.config_command == 'add':
            from .mcp_auto import MCPServerConfig, MCPTransport
            config = MCPServerConfig(
                name=args.name,
                transport=MCPTransport(args.transport),
                command=args.command.split() if args.command else [],
                url=args.url or "",
                auto_start=True
            )
            mcp_auto.add_server(config)
            print(f"Added server config: {args.name}")
        
        elif args.config_command == 'remove':
            mcp_auto.remove_server(args.name)
            print(f"Removed server config: {args.name}")
    
    elif args.command == 'generate-kilo-config':
        kilo_config = mcp_auto.generate_kilo_config()
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(kilo_config, f, indent=2)
            print(f"Generated Kilo config to {args.output}")
        else:
            print(json.dumps(kilo_config, indent=2))


if __name__ == "__main__":
    import asyncio
    main()