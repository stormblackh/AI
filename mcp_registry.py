#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP Registry - Server discovery & load balancing.

Features:
- Scan mcp_servers/ folder for *_mcp.py files
- Auto-discover: read manifest.yaml per server (name, version, capabilities, deps)
- Health checks: periodic /health ping
- Load balancing: round-robin + least-loaded
- Registry API: register, unregister, list, get_server(capability)
"""
import asyncio
import importlib.util
import json
import logging
import os
import sys
import threading
import time
import yaml
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Callable
from enum import Enum

logger = logging.getLogger("mcp-registry")


class ServerStatus(Enum):
    """Server health status."""
    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    STARTING = "starting"
    STOPPED = "stopped"


@dataclass
class ServerManifest:
    """Server manifest from manifest.yaml."""
    name: str
    version: str
    description: str = ""
    capabilities: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    transport: str = "stdio"
    command: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    health_check: str = "/health"
    rate_limit: Dict[str, int] = field(default_factory=lambda: {"requests": 100, "window": 60})
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_file(cls, path: Path) -> "ServerManifest":
        with open(path, 'r') as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)
    
    @classmethod
    def from_dict(cls, data: Dict) -> "ServerManifest":
        return cls(**data)
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "capabilities": self.capabilities,
            "dependencies": self.dependencies,
            "transport": self.transport,
            "command": self.command,
            "env": self.env,
            "health_check": self.health_check,
            "rate_limit": self.rate_limit,
            "metadata": self.metadata,
        }


@dataclass
class ServerInstance:
    """Runtime server instance."""
    manifest: ServerManifest
    process: Optional[Any] = None  # subprocess.Popen or asyncio.Process
    status: ServerStatus = ServerStatus.UNKNOWN
    last_health_check: float = 0
    request_count: int = 0
    error_count: int = 0
    start_time: float = field(default_factory=time.time)
    capabilities_cache: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    
    def increment_requests(self):
        with self._lock:
            self.request_count += 1
    
    def increment_errors(self):
        with self._lock:
            self.error_count += 1
    
    def get_load(self) -> float:
        """Calculate load factor (0.0 - 1.0+)."""
        with self._lock:
            uptime = time.time() - self.start_time
            if uptime < 1:
                return 0.0
            return self.request_count / uptime


class LoadBalancerStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_LOADED = "least_loaded"
    WEIGHTED = "weighted"


class MCPRegistry:
    """
    MCP Server Registry with discovery, health checks, and load balancing.
    """
    
    def __init__(
        self,
        servers_dir: str = "mcp_servers",
        config_path: Optional[str] = None,
        health_check_interval: int = 30,
        default_strategy: LoadBalancerStrategy = LoadBalancerStrategy.LEAST_LOADED,
    ):
        self.servers_dir = Path(servers_dir)
        self.config_path = Path(config_path) if config_path else None
        self.health_check_interval = health_check_interval
        self.default_strategy = default_strategy
        
        self._servers: Dict[str, ServerInstance] = {}
        self._round_robin_index: Dict[str, int] = {}
        self._running = False
        self._health_check_task: Optional[asyncio.Task] = None
        self._watch_task: Optional[asyncio.Task] = None
        self._callbacks: Dict[str, List[Callable]] = {
            "server_registered": [],
            "server_unregistered": [],
            "server_health_changed": [],
        }
    
    # ==================== Discovery ====================
    
    async def discover_servers(self) -> List[ServerManifest]:
        """Discover all servers in the servers directory."""
        manifests = []
        
        if not self.servers_dir.exists():
            logger.warning(f"Servers directory not found: {self.servers_dir}")
            return manifests
        
        for server_dir in self.servers_dir.iterdir():
            if not server_dir.is_dir():
                continue
            
            # Look for manifest.yaml
            manifest_path = server_dir / "manifest.yaml"
            if not manifest_path.exists():
                # Try to find *_mcp.py and create default manifest
                mcp_files = list(server_dir.glob("*_mcp.py"))
                if mcp_files:
                    manifest = self._create_default_manifest(server_dir.name, mcp_files[0])
                    manifests.append(manifest)
                continue
            
            try:
                manifest = ServerManifest.from_file(manifest_path)
                manifests.append(manifest)
                logger.info(f"Discovered server: {manifest.name} v{manifest.version}")
            except Exception as e:
                logger.error(f"Failed to load manifest from {manifest_path}: {e}")
        
        return manifests
    
    def _create_default_manifest(self, name: str, mcp_file: Path) -> ServerManifest:
        """Create default manifest from _mcp.py file."""
        return ServerManifest(
            name=name,
            version="1.0.0",
            description=f"Auto-discovered server from {mcp_file.name}",
            capabilities=[],
            transport="stdio",
            command=[sys.executable, str(mcp_file)],
            health_check="/health",
        )
    
    async def load_manifests_from_config(self) -> List[ServerManifest]:
        """Load server manifests from mcp_config.yaml."""
        if not self.config_path or not self.config_path.exists():
            return []
        
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f) or {}
            
            manifests = []
            for server_config in config.get("servers", []):
                manifest = ServerManifest.from_dict(server_config)
                manifests.append(manifest)
            
            return manifests
        except Exception as e:
            logger.error(f"Failed to load config from {self.config_path}: {e}")
            return []
    
    # ==================== Registration ====================
    
    def register_server(self, manifest: ServerManifest) -> ServerInstance:
        """Register a server in the registry."""
        if manifest.name in self._servers:
            logger.warning(f"Server {manifest.name} already registered, updating")
        
        instance = ServerInstance(manifest=manifest)
        self._servers[manifest.name] = instance
        
        self._trigger_callback("server_registered", instance)
        logger.info(f"Registered server: {manifest.name}")
        
        return instance
    
    def unregister_server(self, name: str) -> bool:
        """Unregister a server."""
        if name not in self._servers:
            return False
        
        instance = self._servers.pop(name)
        self._trigger_callback("server_unregistered", instance)
        logger.info(f"Unregistered server: {name}")
        return True
    
    def get_server(self, name: str) -> Optional[ServerInstance]:
        """Get server by name."""
        return self._servers.get(name)
    
    def list_servers(self) -> List[ServerInstance]:
        """List all registered servers."""
        return list(self._servers.values())
    
    def get_servers_by_capability(self, capability: str) -> List[ServerInstance]:
        """Get all servers that provide a capability."""
        return [
            s for s in self._servers.values()
            if capability in s.manifest.capabilities
        ]
    
    # ==================== Load Balancing ====================
    
    def select_server(
        self,
        capability: str,
        strategy: Optional[LoadBalancerStrategy] = None,
        exclude: Optional[Set[str]] = None
    ) -> Optional[ServerInstance]:
        """
        Select a server for a capability using load balancing strategy.
        
        Args:
            capability: Required capability
            strategy: Load balancing strategy (default: least_loaded)
            exclude: Set of server names to exclude
        
        Returns:
            Selected server instance or None
        """
        servers = self.get_servers_by_capability(capability)
        
        if exclude:
            servers = [s for s in servers if s.manifest.name not in exclude]
        
        # Filter healthy servers
        servers = [s for s in servers if s.status == ServerStatus.HEALTHY]
        
        if not servers:
            return None
        
        strategy = strategy or self.default_strategy
        
        if strategy == LoadBalancerStrategy.ROUND_ROBIN:
            return self._round_robin_select(capability, servers)
        elif strategy == LoadBalancerStrategy.LEAST_LOADED:
            return self._least_loaded_select(servers)
        elif strategy == LoadBalancerStrategy.WEIGHTED:
            return self._weighted_select(servers)
        
        return servers[0]
    
    def _round_robin_select(self, capability: str, servers: List[ServerInstance]) -> ServerInstance:
        """Round-robin selection."""
        idx = self._round_robin_index.get(capability, 0)
        server = servers[idx % len(servers)]
        self._round_robin_index[capability] = (idx + 1) % len(servers)
        return server
    
    def _least_loaded_select(self, servers: List[ServerInstance]) -> ServerInstance:
        """Least loaded selection."""
        return min(servers, key=lambda s: s.get_load())
    
    def _weighted_select(self, servers: List[ServerInstance]) -> ServerInstance:
        """Weighted selection based on rate limit config."""
        # Simple weight: higher rate limit = higher weight
        weights = []
        for s in servers:
            rate_limit = s.manifest.rate_limit.get("requests", 100)
            weights.append(rate_limit)
        
        total = sum(weights)
        if total == 0:
            return servers[0]
        
        import random
        r = random.uniform(0, total)
        cumulative = 0
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                return servers[i]
        return servers[-1]
    
    # ==================== Health Checks ====================
    
    async def start_health_checks(self):
        """Start periodic health checks."""
        self._running = True
        self._health_check_task = asyncio.create_task(self._health_check_loop())
        logger.info("Health checks started")
    
    async def stop_health_checks(self):
        """Stop periodic health checks."""
        self._running = False
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
        logger.info("Health checks stopped")
    
    async def _health_check_loop(self):
        """Periodic health check loop."""
        while self._running:
            await self.check_all_health()
            await asyncio.sleep(self.health_check_interval)
    
    async def check_all_health(self) -> Dict[str, ServerStatus]:
        """Check health of all servers."""
        results = {}
        
        for name, instance in self._servers.items():
            try:
                status = await self._check_server_health(instance)
                old_status = instance.status
                instance.status = status
                instance.last_health_check = time.time()
                
                if old_status != status:
                    self._trigger_callback("server_health_changed", instance, old_status, status)
                
                results[name] = status
            except Exception as e:
                logger.error(f"Health check failed for {name}: {e}")
                instance.status = ServerStatus.UNHEALTHY
                results[name] = ServerStatus.UNHEALTHY
        
        return results
    
    async def _check_server_health(self, instance: ServerInstance) -> ServerStatus:
        """Check health of a single server."""
        manifest = instance.manifest
        
        # For stdio transport, check if process is alive
        if manifest.transport == "stdio":
            if instance.process and instance.process.poll() is None:
                return ServerStatus.HEALTHY
            elif instance.process:
                return ServerStatus.UNHEALTHY
            else:
                return ServerStatus.STOPPED
        
        # For HTTP/SSE, check /health endpoint
        if manifest.transport in ("http", "sse"):
            import aiohttp
            try:
                # Determine health check URL
                base_url = f"http://{manifest.metadata.get('host', '127.0.0.1')}:{manifest.metadata.get('port', 8000)}"
                health_url = f"{base_url}{manifest.health_check}"
                
                timeout = aiohttp.ClientTimeout(total=5)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(health_url) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            if data.get("status") == "healthy":
                                return ServerStatus.HEALTHY
            except Exception:
                pass
            return ServerStatus.UNHEALTHY
        
        return ServerStatus.UNKNOWN
    
    # ==================== Server Process Management ====================
    
    async def start_server(self, name: str) -> bool:
        """Start a server process."""
        instance = self._servers.get(name)
        if not instance:
            return False
        
        manifest = instance.manifest
        
        if manifest.transport == "stdio":
            try:
                env = {**os.environ, **manifest.env}
                instance.process = await asyncio.create_subprocess_exec(
                    *manifest.command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                )
                instance.status = ServerStatus.STARTING
                instance.start_time = time.time()
                logger.info(f"Started server {name} (PID: {instance.process.pid})")
                return True
            except Exception as e:
                logger.error(f"Failed to start server {name}: {e}")
                instance.status = ServerStatus.UNHEALTHY
                return False
        
        # For HTTP/SSE, server is assumed to be externally managed
        instance.status = ServerStatus.HEALTHY
        return True
    
    async def stop_server(self, name: str) -> bool:
        """Stop a server process."""
        instance = self._servers.get(name)
        if not instance or not instance.process:
            return False
        
        try:
            instance.process.terminate()
            await asyncio.wait_for(instance.process.wait(), timeout=10)
            instance.status = ServerStatus.STOPPED
            logger.info(f"Stopped server {name}")
            return True
        except asyncio.TimeoutError:
            instance.process.kill()
            await instance.process.wait()
            instance.status = ServerStatus.STOPPED
            logger.warning(f"Force killed server {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to stop server {name}: {e}")
            return False
    
    async def restart_server(self, name: str) -> bool:
        """Restart a server."""
        await self.stop_server(name)
        await asyncio.sleep(1)
        return await self.start_server(name)
    
    # ==================== Callbacks ====================
    
    def on(self, event: str, callback: Callable):
        """Register event callback."""
        if event in self._callbacks:
            self._callbacks[event].append(callback)
    
    def _trigger_callback(self, event: str, *args, **kwargs):
        """Trigger event callbacks."""
        for callback in self._callbacks.get(event, []):
            try:
                callback(*args, **kwargs)
            except Exception as e:
                logger.error(f"Callback error for {event}: {e}")
    
    # ==================== Status & Metrics ====================
    
    def get_registry_status(self) -> Dict[str, Any]:
        """Get overall registry status."""
        return {
            "servers": {
                name: {
                    "name": s.manifest.name,
                    "version": s.manifest.version,
                    "status": s.status.value,
                    "transport": s.manifest.transport,
                    "capabilities": s.manifest.capabilities,
                    "request_count": s.request_count,
                    "error_count": s.error_count,
                    "load": s.get_load(),
                    "uptime": time.time() - s.start_time,
                    "last_health_check": s.last_health_check,
                }
                for name, s in self._servers.items()
            },
            "total_servers": len(self._servers),
            "healthy_servers": sum(1 for s in self._servers.values() if s.status == ServerStatus.HEALTHY),
        }
    
    def get_capabilities_map(self) -> Dict[str, List[str]]:
        """Get map of capability -> server names."""
        cap_map = {}
        for instance in self._servers.values():
            for cap in instance.manifest.capabilities:
                if cap not in cap_map:
                    cap_map[cap] = []
                cap_map[cap].append(instance.manifest.name)
        return cap_map


# ==================== File Watcher for Hot Reload ====================

class ServerFileWatcher:
    """Watch server files for changes and trigger reload."""
    
    def __init__(self, registry: MCPRegistry, debounce: float = 1.0):
        self.registry = registry
        self.debounce = debounce
        self._last_change: Dict[str, float] = {}
        self._running = False
        self._task: Optional[asyncio.Task] = None
    
    async def start(self):
        """Start watching."""
        self._running = True
        self._task = asyncio.create_task(self._watch_loop())
    
    async def stop(self):
        """Stop watching."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
    
    async def _watch_loop(self):
        """Watch loop."""
        while self._running:
            await self._check_changes()
            await asyncio.sleep(1)
    
    async def _check_changes(self):
        """Check for file changes."""
        for server_dir in self.registry.servers_dir.iterdir():
            if not server_dir.is_dir():
                continue
            
            # Check manifest.yaml and *_mcp.py files
            for pattern in ["manifest.yaml", "*_mcp.py"]:
                for file_path in server_dir.glob(pattern):
                    try:
                        mtime = file_path.stat().st_mtime
                        key = str(file_path)
                        last = self._last_change.get(key, 0)
                        
                        if mtime > last + self.debounce:
                            self._last_change[key] = mtime
                            logger.info(f"Detected change in {file_path}, triggering reload")
                            await self._reload_server(server_dir.name)
                    except Exception as e:
                        logger.debug(f"Error checking {file_path}: {e}")
    
    async def _reload_server(self, server_name: str):
        """Reload a server."""
        instance = self.registry.get_server(server_name)
        if instance:
            logger.info(f"Reloading server {server_name}")
            await self.registry.restart_server(server_name)


# ==================== CLI ====================

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="MCP Registry")
    parser.add_argument("--servers-dir", default="mcp_servers")
    parser.add_argument("--config", default="mcp_config.yaml")
    parser.add_argument("--health-interval", type=int, default=30)
    parser.add_argument("--discover-only", action="store_true")
    args = parser.parse_args()
    
    registry = MCPRegistry(
        servers_dir=args.servers_dir,
        config_path=args.config,
        health_check_interval=args.health_interval,
    )
    
    # Discover and register
    manifests = await registry.discover_servers()
    config_manifests = await registry.load_manifests_from_config()
    
    for m in manifests + config_manifests:
        registry.register_server(m)
    
    if args.discover_only:
        print(json.dumps(registry.get_registry_status(), indent=2))
        return
    
    # Start health checks
    await registry.start_health_checks()
    
    # Start file watcher
    watcher = ServerFileWatcher(registry)
    await watcher.start()
    
    try:
        # Keep running
        while True:
            await asyncio.sleep(60)
            print(json.dumps(registry.get_registry_status(), indent=2))
    except KeyboardInterrupt:
        pass
    finally:
        await watcher.stop()
        await registry.stop_health_checks()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())