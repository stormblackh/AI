"""
P16-T11: Network Tunnels

Provides network tunnel management:
- Port forwarding (socat, SSH)
- SSH tunnels (paramiko, sshtunnel)
- Interface management
- Reverse tunnels
- Dynamic port forwarding (SOCKS)

Dependencies: paramiko, sshtunnel (optional)
"""

import os
import sys
import platform
import socket
import subprocess
import threading
import time
import logging
import select
import signal
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
from contextlib import contextmanager

logger = logging.getLogger("network_tunnels")

# Optional imports
try:
    import paramiko
    HAS_PARAMIKO = True
except ImportError:
    HAS_PARAMIKO = False
    logger.debug("paramiko not available")

try:
    import sshtunnel
    HAS_SSHTUNNEL = True
except ImportError:
    HAS_SSHTUNNEL = False
    logger.debug("sshtunnel not available")


class TunnelType(Enum):
    """Tunnel type."""
    LOCAL = "local"        # Local port -> remote host:port
    REMOTE = "remote"      # Remote port -> local host:port
    DYNAMIC = "dynamic"    # SOCKS proxy
    REVERSE = "reverse"    # Reverse tunnel


class TunnelStatus(Enum):
    """Tunnel status."""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    ERROR = "error"
    RECONNECTING = "reconnecting"


@dataclass
class TunnelConfig:
    """Tunnel configuration."""
    tunnel_type: TunnelType
    local_host: str = "127.0.0.1"
    local_port: int = 0
    remote_host: str = ""
    remote_port: int = 0
    ssh_host: str = ""
    ssh_port: int = 22
    ssh_user: str = ""
    ssh_password: Optional[str] = None
    ssh_key: Optional[str] = None
    ssh_key_passphrase: Optional[str] = None
    bind_address: str = ""  # For remote tunnels
    keepalive: int = 30
    compress: bool = True


@dataclass
class TunnelInfo:
    """Tunnel runtime info."""
    name: str
    config: TunnelConfig
    status: TunnelStatus = TunnelStatus.STOPPED
    pid: Optional[int] = None
    local_port: Optional[int] = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    bytes_sent: int = 0
    bytes_received: int = 0


class SocatForwarder:
    """Port forwarder using socat."""

    def __init__(self):
        self._available = self._check_socat()
        self._processes: Dict[str, subprocess.Popen] = {}

    def _check_socat(self) -> bool:
        return os.system("which socat >/dev/null 2>&1") == 0

    def is_available(self) -> bool:
        return self._available

    def forward(
        self,
        name: str,
        listen_port: int,
        target_host: str,
        target_port: int,
        listen_host: str = "127.0.0.1",
        fork: bool = True,
        reuseaddr: bool = True,
    ) -> bool:
        """Create port forward using socat."""
        if not self._available:
            logger.error("socat not available")
            return False

        args = ["socat"]
        if reuseaddr:
            args.append("TCP-LISTEN:" + str(listen_port) + ",reuseaddr")
        else:
            args.append("TCP-LISTEN:" + str(listen_port))

        if listen_host != "127.0.0.1":
            args[-1] += f",bind={listen_host}"

        if fork:
            args[-1] += ",fork"

        args.append(f"TCP:{target_host}:{target_port}")

        try:
            proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._processes[name] = proc
            logger.info(f"Socat forward started: {name} -> {target_host}:{target_port}")
            return True
        except Exception as e:
            logger.error(f"Socat forward error: {e}")
            return False

    def stop(self, name: str) -> bool:
        """Stop port forward."""
        proc = self._processes.pop(name, None)
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            return True
        return False

    def stop_all(self):
        """Stop all forwards."""
        for name in list(self._processes.keys()):
            self.stop(name)


class SSHTunnelManager:
    """SSH tunnel manager using paramiko or sshtunnel."""

    def __init__(self):
        self._tunnels: Dict[str, Any] = {}  # name -> tunnel object
        self._threads: Dict[str, threading.Thread] = {}
        self._stop_events: Dict[str, threading.Event] = {}

    def create_tunnel(
        self,
        name: str,
        config: TunnelConfig,
        callback: Optional[Callable[[str, TunnelStatus], None]] = None,
    ) -> bool:
        """
        Create SSH tunnel.

        Args:
            name: Tunnel name
            config: Tunnel configuration
            callback: Status change callback
        """
        if HAS_SSHTUNNEL:
            return self._create_sshtunnel(name, config, callback)
        elif HAS_PARAMIKO:
            return self._create_paramiko(name, config, callback)
        else:
            logger.error("Neither sshtunnel nor paramiko available")
            return False

    def _create_sshtunnel(
        self,
        name: str,
        config: TunnelConfig,
        callback: Optional[Callable[[str, TunnelStatus], None]],
    ) -> bool:
        """Create tunnel using sshtunnel."""
        try:
            ssh_config = {
                'ssh_address_or_host': (config.ssh_host, config.ssh_port),
                'ssh_username': config.ssh_user,
                'ssh_password': config.ssh_password,
                'ssh_pkey': config.ssh_key,
                'ssh_private_key_password': config.ssh_key_passphrase,
                'remote_bind_address': (config.remote_host, config.remote_port) if config.remote_host else None,
                'local_bind_address': (config.local_host, config.local_port),
                'set_keepalive': config.keepalive,
                'compress': config.compress,
            }

            # Remove None values
            ssh_config = {k: v for k, v in ssh_config.items() if v is not None}

            if config.tunnel_type == TunnelType.LOCAL:
                tunnel = sshtunnel.SSHTunnelForwarder(**ssh_config)
            elif config.tunnel_type == TunnelType.REMOTE:
                tunnel = sshtunnel.SSHTunnelForwarder(
                    **ssh_config,
                    remote_bind_address=(config.remote_host, config.remote_port),
                )
            elif config.tunnel_type == TunnelType.DYNAMIC:
                tunnel = sshtunnel.SSHTunnelForwarder(
                    **ssh_config,
                    local_bind_address=(config.local_host, config.local_port),
                )
            else:
                logger.error(f"Unsupported tunnel type: {config.tunnel_type}")
                return False

            tunnel.start()
            self._tunnels[name] = tunnel

            actual_port = tunnel.local_bind_port
            logger.info(f"SSH tunnel started: {name} on port {actual_port}")

            if callback:
                callback(name, TunnelStatus.RUNNING)

            return True

        except Exception as e:
            logger.error(f"SSHTunnel error: {e}")
            if callback:
                callback(name, TunnelStatus.ERROR)
            return False

    def _create_paramiko(
        self,
        name: str,
        config: TunnelConfig,
        callback: Optional[Callable[[str, TunnelStatus], None]],
    ) -> bool:
        """Create tunnel using paramiko directly."""
        stop_event = threading.Event()
        self._stop_events[name] = stop_event

        def tunnel_thread():
            try:
                # Connect SSH
                client = paramiko.SSHClient()
                client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

                connect_kwargs = {
                    'hostname': config.ssh_host,
                    'port': config.ssh_port,
                    'username': config.ssh_user,
                    'timeout': 10,
                }

                if config.ssh_password:
                    connect_kwargs['password'] = config.ssh_password
                if config.ssh_key:
                    connect_kwargs['key_filename'] = config.ssh_key
                    if config.ssh_key_passphrase:
                        connect_kwargs['passphrase'] = config.ssh_key_passphrase

                client.connect(**connect_kwargs)

                if callback:
                    callback(name, TunnelStatus.RUNNING)

                # Setup port forwarding
                transport = client.get_transport()

                if config.tunnel_type == TunnelType.LOCAL:
                    # Local port -> remote
                    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    server.bind((config.local_host, config.local_port))
                    server.listen(100)
                    server.setblocking(False)

                    def handle_connections():
                        while not stop_event.is_set():
                            try:
                                ready, _, _ = select.select([server], [], [], 1.0)
                                if ready:
                                    client_sock, addr = server.accept()
                                    # Open channel to remote
                                    chan = transport.open_channel(
                                        "direct-tcpip",
                                        (config.remote_host, config.remote_port),
                                        addr,
                                    )
                                    if chan:
                                        threading.Thread(
                                            target=self._forward_data,
                                            args=(client_sock, chan),
                                            daemon=True
                                        ).start()
                            except Exception:
                                pass

                    handler_thread = threading.Thread(target=handle_connections, daemon=True)
                    handler_thread.start()

                # Keep alive
                while not stop_event.is_set():
                    time.sleep(config.keepalive)
                    try:
                        transport.send_ignore()
                    except Exception:
                        break

                server.close()
                client.close()

            except Exception as e:
                logger.error(f"Paramiko tunnel error: {e}")
                if callback:
                    callback(name, TunnelStatus.ERROR)

        thread = threading.Thread(target=tunnel_thread, daemon=True)
        self._threads[name] = thread
        thread.start()
        return True

    def _forward_data(self, local_sock: socket.socket, remote_chan):
        """Forward data between local socket and remote channel."""
        try:
            local_sock.setblocking(True)
            remote_chan.setblocking(True)

            while True:
                r, _, _ = select.select([local_sock, remote_chan], [], [], 1.0)
                if local_sock in r:
                    data = local_sock.recv(4096)
                    if not data:
                        break
                    remote_chan.send(data)
                if remote_chan in r:
                    data = remote_chan.recv(4096)
                    if not data:
                        break
                    local_sock.send(data)
        except Exception:
            pass
        finally:
            local_sock.close()
            remote_chan.close()

    def stop_tunnel(self, name: str) -> bool:
        """Stop SSH tunnel."""
        # sshtunnel
        tunnel = self._tunnels.pop(name, None)
        if tunnel:
            try:
                tunnel.stop()
                return True
            except Exception:
                pass

        # paramiko
        stop_event = self._stop_events.pop(name, None)
        if stop_event:
            stop_event.set()
            thread = self._threads.pop(name, None)
            if thread:
                thread.join(timeout=5.0)
            return True

        return False

    def stop_all(self):
        """Stop all tunnels."""
        for name in list(self._tunnels.keys()):
            self.stop_tunnel(name)
        for name in list(self._stop_events.keys()):
            self.stop_tunnel(name)

    def get_tunnel_info(self, name: str) -> Optional[TunnelInfo]:
        """Get tunnel info."""
        tunnel = self._tunnels.get(name)
        if tunnel and hasattr(tunnel, 'local_bind_port'):
            return TunnelInfo(
                name=name,
                config=TunnelConfig(tunnel_type=TunnelType.LOCAL),  # Simplified
                status=TunnelStatus.RUNNING,
                local_port=tunnel.local_bind_port,
            )
        return None


class NetworkInterfaceManager:
    """Network interface management."""

    @staticmethod
    def list_interfaces() -> List[Dict[str, Any]]:
        """List network interfaces."""
        import psutil
        interfaces = []
        for name, addrs in psutil.net_if_addrs().items():
            stats = psutil.net_if_stats().get(name)
            info = {
                'name': name,
                'addresses': [],
                'is_up': stats.isup if stats else False,
                'speed': stats.speed if stats else 0,
                'mtu': stats.mtu if stats else 0,
            }
            for addr in addrs:
                info['addresses'].append({
                    'family': addr.family.name,
                    'address': addr.address,
                    'netmask': addr.netmask,
                    'broadcast': addr.broadcast,
                })
            interfaces.append(info)
        return interfaces

    @staticmethod
    def get_interface(name: str) -> Optional[Dict[str, Any]]:
        """Get interface by name."""
        for iface in NetworkInterfaceManager.list_interfaces():
            if iface['name'] == name:
                return iface
        return None

    @staticmethod
    def set_interface_up(name: str) -> bool:
        """Bring interface up."""
        try:
            subprocess.run(["ip", "link", "set", name, "up"], check=True)
            return True
        except Exception as e:
            logger.error(f"Interface up error: {e}")
            return False

    @staticmethod
    def set_interface_down(name: str) -> bool:
        """Bring interface down."""
        try:
            subprocess.run(["ip", "link", "set", name, "down"], check=True)
            return True
        except Exception as e:
            logger.error(f"Interface down error: {e}")
            return False

    @staticmethod
    def add_ip(name: str, ip: str) -> bool:
        """Add IP address to interface."""
        try:
            subprocess.run(["ip", "addr", "add", ip, "dev", name], check=True)
            return True
        except Exception as e:
            logger.error(f"Add IP error: {e}")
            return False

    @staticmethod
    def del_ip(name: str, ip: str) -> bool:
        """Remove IP address from interface."""
        try:
            subprocess.run(["ip", "addr", "del", ip, "dev", name], check=True)
            return True
        except Exception as e:
            logger.error(f"Del IP error: {e}")
            return False

    @staticmethod
    def add_route(network: str, gateway: str, interface: str) -> bool:
        """Add route."""
        try:
            subprocess.run(["ip", "route", "add", network, "via", gateway, "dev", interface], check=True)
            return True
        except Exception as e:
            logger.error(f"Add route error: {e}")
            return False

    @staticmethod
    def del_route(network: str, gateway: str, interface: str) -> bool:
        """Delete route."""
        try:
            subprocess.run(["ip", "route", "del", network, "via", gateway, "dev", interface], check=True)
            return True
        except Exception as e:
            logger.error(f"Del route error: {e}")
            return False


class NetworkTunnels:
    """
    Unified network tunnel manager.

    Combines:
    - Socat port forwarding
    - SSH tunnels (paramiko/sshtunnel)
    - Interface management
    """

    def __init__(self):
        self._socat = SocatForwarder()
        self._ssh = SSHTunnelManager()
        self._tunnels: Dict[str, TunnelInfo] = {}
        self._lock = threading.RLock()

    # === Socat Port Forwarding ===

    def forward_port(
        self,
        name: str,
        listen_port: int,
        target_host: str,
        target_port: int,
        listen_host: str = "127.0.0.1",
    ) -> bool:
        """Create local port forward using socat."""
        with self._lock:
            if name in self._tunnels:
                return False

            success = self._socat.forward(name, listen_port, target_host, target_port, listen_host)
            if success:
                self._tunnels[name] = TunnelInfo(
                    name=name,
                    config=TunnelConfig(
                        tunnel_type=TunnelType.LOCAL,
                        local_host=listen_host,
                        local_port=listen_port,
                        remote_host=target_host,
                        remote_port=target_port,
                    ),
                    status=TunnelStatus.RUNNING,
                    local_port=listen_port,
                    started_at=time.time(),
                )
            return success

    def stop_forward(self, name: str) -> bool:
        """Stop port forward."""
        with self._lock:
            tunnel = self._tunnels.pop(name, None)
        if tunnel:
            return self._socat.stop(name)
        return False

    # === SSH Tunnels ===

    def create_ssh_tunnel(
        self,
        name: str,
        config: TunnelConfig,
        callback: Optional[Callable[[str, TunnelStatus], None]] = None,
    ) -> bool:
        """Create SSH tunnel."""
        with self._lock:
            if name in self._tunnels:
                return False

            self._tunnels[name] = TunnelInfo(
                name=name,
                config=config,
                status=TunnelStatus.STARTING,
                started_at=time.time(),
            )

        def status_cb(n: str, status: TunnelStatus):
            with self._lock:
                if n in self._tunnels:
                    self._tunnels[n].status = status
            if callback:
                callback(n, status)

        success = self._ssh.create_tunnel(name, config, status_cb)

        if not success:
            with self._lock:
                self._tunnels.pop(name, None)

        return success

    def stop_ssh_tunnel(self, name: str) -> bool:
        """Stop SSH tunnel."""
        with self._lock:
            tunnel = self._tunnels.pop(name, None)
        if tunnel:
            return self._ssh.stop_tunnel(name)
        return False

    # === Management ===

    def list_tunnels(self) -> List[TunnelInfo]:
        """List all tunnels."""
        with self._lock:
            return list(self._tunnels.values())

    def get_tunnel(self, name: str) -> Optional[TunnelInfo]:
        """Get tunnel info."""
        with self._lock:
            return self._tunnels.get(name)

    def stop_all(self):
        """Stop all tunnels."""
        with self._lock:
            names = list(self._tunnels.keys())
        for name in names:
            self.stop_forward(name)
            self.stop_ssh_tunnel(name)
        self._ssh.stop_all()
        self._socat.stop_all()

    # === Interface Management ===

    @property
    def interfaces(self) -> NetworkInterfaceManager:
        """Get interface manager."""
        return NetworkInterfaceManager()


# Convenience functions
def forward_port(
    listen_port: int,
    target_host: str,
    target_port: int,
    listen_host: str = "127.0.0.1",
) -> bool:
    """Quick port forward using socat."""
    tunnels = NetworkTunnels()
    return tunnels.forward_port("quick_forward", listen_port, target_host, target_port, listen_host)


def ssh_tunnel(
    ssh_host: str,
    ssh_user: str,
    local_port: int,
    remote_host: str,
    remote_port: int,
    ssh_port: int = 22,
    ssh_key: Optional[str] = None,
    ssh_password: Optional[str] = None,
) -> bool:
    """Quick SSH local tunnel."""
    config = TunnelConfig(
        tunnel_type=TunnelType.LOCAL,
        local_port=local_port,
        remote_host=remote_host,
        remote_port=remote_port,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_user=ssh_user,
        ssh_key=ssh_key,
        ssh_password=ssh_password,
    )
    tunnels = NetworkTunnels()
    return tunnels.create_ssh_tunnel("quick_ssh", config)


def reverse_ssh_tunnel(
    ssh_host: str,
    ssh_user: str,
    remote_port: int,
    local_host: str,
    local_port: int,
    ssh_port: int = 22,
    ssh_key: Optional[str] = None,
) -> bool:
    """Quick SSH reverse tunnel."""
    config = TunnelConfig(
        tunnel_type=TunnelType.REMOTE,
        local_host=local_host,
        local_port=local_port,
        remote_host="127.0.0.1",
        remote_port=remote_port,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_user=ssh_user,
        ssh_key=ssh_key,
    )
    tunnels = NetworkTunnels()
    return tunnels.create_ssh_tunnel("quick_reverse", config)


def socks_proxy(
    ssh_host: str,
    ssh_user: str,
    local_port: int = 1080,
    ssh_port: int = 22,
    ssh_key: Optional[str] = None,
) -> bool:
    """Quick SSH dynamic tunnel (SOCKS proxy)."""
    config = TunnelConfig(
        tunnel_type=TunnelType.DYNAMIC,
        local_port=local_port,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_user=ssh_user,
        ssh_key=ssh_key,
    )
    tunnels = NetworkTunnels()
    return tunnels.create_ssh_tunnel("quick_socks", config)