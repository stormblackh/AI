"""
P36-T2: Desktop HUD - Waybar/AGS/eww module

Displays real-time agent metrics: agents running, tokens/min, net I/O, file ops, trust level.
Click → details popup/window.
"""

import json
import threading
import time
import socket
import subprocess
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TrustLevel(Enum):
    """Progressive trust levels matching progressive_trust.py"""
    READ_ONLY = "ro"           # Read-only filesystem, no network
    SANDBOX = "sandbox"        # Bubblewrap with allowlist
    SUPERVISED = "supervised"  # HITL for each write
    AUTO = "auto"              # Full autonomy


class HUDFormat(Enum):
    """Supported desktop bar formats"""
    WAYBAR = "waybar"          # JSON output for Waybar
    EWW = "eww"                # JSON output for eww
    AGS = "ags"                # JSON output for AGS (Aylur's GTK Shell)
    POLYBAR = "polybar"        # Text output for Polybar
    BITBAR = "bitbar"          # Text output for BitBar/xbar
    TMUX = "tmux"              # Text for tmux status line


@dataclass
class AgentMetrics:
    """Metrics for a single agent"""
    agent_id: str
    name: str
    status: str  # running, idle, error, stopped
    tokens_per_min: float = 0.0
    net_io_bytes: int = 0
    file_ops: int = 0
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    last_update: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemMetrics:
    """Aggregated system metrics"""
    total_agents: int = 0
    running_agents: int = 0
    total_tokens_per_min: float = 0.0
    total_net_io_bytes: int = 0
    total_file_ops: int = 0
    trust_level: TrustLevel = TrustLevel.READ_ONLY
    uptime_seconds: float = 0.0
    last_update: float = field(default_factory=time.time)


@dataclass
class HUDConfig:
    """Configuration for Desktop HUD"""
    format: HUDFormat = HUDFormat.WAYBAR
    update_interval: float = 2.0  # seconds
    click_action: str = "popup"   # popup, window, none
    popup_command: Optional[str] = None  # Custom command for popup
    show_tokens: bool = True
    show_net_io: bool = True
    show_file_ops: bool = True
    show_trust_level: bool = True
    show_agent_count: bool = True
    colors: Dict[str, str] = field(default_factory=lambda: {
        "ro": "#ff6b6b",       # Red for read-only
        "sandbox": "#ffa500",  # Orange for sandbox
        "supervised": "#ffd93d", # Yellow for supervised
        "auto": "#6bcb77",     # Green for auto
        "error": "#ff6b6b",
        "idle": "#74b9ff",
        "running": "#6bcb77",
    })
    icons: Dict[str, str] = field(default_factory=lambda: {
        "agent": "🤖",
        "tokens": "📊",
        "net_up": "⬆",
        "net_down": "⬇",
        "files": "📁",
        "trust": "🔐",
        "ro": "🔒",
        "sandbox": "📦",
        "supervised": "👁",
        "auto": "🚀",
    })


class DesktopHUD:
    """
    Desktop HUD for Waybar/AGS/eww.
    
    Displays:
    - Agents running count
    - Tokens/minute
    - Network I/O
    - File operations
    - Trust level
    
    Click action opens detailed popup/window.
    """
    
    def __init__(
        self,
        config: Optional[HUDConfig] = None,
        metrics_provider: Optional[Callable[[], SystemMetrics]] = None,
    ):
        """
        Initialize Desktop HUD.
        
        Args:
            config: HUD configuration
            metrics_provider: Callable that returns current SystemMetrics
        """
        self.config = config or HUDConfig()
        self.metrics_provider = metrics_provider
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._current_metrics: Optional[SystemMetrics] = None
        self._callbacks: List[Callable[[SystemMetrics], None]] = []
        self._socket_path: Optional[str] = None
        self._socket_server: Optional[socket.socket] = None
        
    def start(self) -> None:
        """Start the HUD update loop."""
        if self._running:
            logger.warning("HUD already running")
            return
            
        self._running = True
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()
        
        # Start IPC socket for external updates
        self._start_ipc_socket()
        
        logger.info(f"Desktop HUD started (format: {self.config.format.value})")
    
    def stop(self) -> None:
        """Stop the HUD update loop."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        self._stop_ipc_socket()
        logger.info("Desktop HUD stopped")
    
    def update_metrics(self, metrics: SystemMetrics) -> None:
        """
        Update current metrics.
        
        Args:
            metrics: New system metrics
        """
        with self._lock:
            self._current_metrics = metrics
        self._notify_callbacks(metrics)
        self._output_to_bar(metrics)
    
    def set_trust_level(self, level: TrustLevel) -> None:
        """
        Set the trust level.
        
        Args:
            level: New trust level
        """
        with self._lock:
            if self._current_metrics:
                self._current_metrics.trust_level = level
                self._output_to_bar(self._current_metrics)
    
    def register_callback(self, callback: Callable[[SystemMetrics], None]) -> None:
        """Register a callback for metric updates."""
        self._callbacks.append(callback)
    
    def _notify_callbacks(self, metrics: SystemMetrics) -> None:
        """Notify all registered callbacks."""
        for callback in self._callbacks:
            try:
                callback(metrics)
            except Exception as e:
                logger.error(f"Callback error: {e}")
    
    def _update_loop(self) -> None:
        """Main update loop."""
        while self._running:
            try:
                if self.metrics_provider:
                    metrics = self.metrics_provider()
                    self.update_metrics(metrics)
            except Exception as e:
                logger.error(f"Error in update loop: {e}")
            time.sleep(self.config.update_interval)
    
    def _output_to_bar(self, metrics: SystemMetrics) -> None:
        """Output formatted metrics to the desktop bar."""
        try:
            if self.config.format == HUDFormat.WAYBAR:
                self._output_waybar(metrics)
            elif self.config.format == HUDFormat.EWW:
                self._output_eww(metrics)
            elif self.config.format == HUDFormat.AGS:
                self._output_ags(metrics)
            elif self.config.format == HUDFormat.POLYBAR:
                self._output_polybar(metrics)
            elif self.config.format == HUDFormat.BITBAR:
                self._output_bitbar(metrics)
            elif self.config.format == HUDFormat.TMUX:
                self._output_tmux(metrics)
        except Exception as e:
            logger.error(f"Output error: {e}")
    
    def _output_waybar(self, metrics: SystemMetrics) -> None:
        """Output JSON for Waybar."""
        trust = metrics.trust_level
        color = self.config.colors.get(trust.value, "#ffffff")
        icon = self.config.icons.get(trust.value, "🔐")
        
        # Build tooltip with details
        tooltip_lines = [
            f"AI Swarm HUD",
            f"Trust Level: {trust.value.upper()} {icon}",
            f"Agents: {metrics.running_agents}/{metrics.total_agents} running",
            f"Tokens/min: {metrics.total_tokens_per_min:.1f}",
            f"Net I/O: {self._format_bytes(metrics.total_net_io_bytes)}/s",
            f"File Ops: {metrics.total_file_ops}",
            f"Uptime: {self._format_uptime(metrics.uptime_seconds)}",
        ]
        
        output = {
            "text": f"{icon} {metrics.running_agents}/{metrics.total_agents}",
            "tooltip": "\n".join(tooltip_lines),
            "class": trust.value,
            "percentage": min(100, int(metrics.running_agents / max(1, metrics.total_agents) * 100)) if metrics.total_agents > 0 else 0,
        }
        
        # Add custom modules for detailed view
        if self.config.show_tokens:
            output["tokens"] = f"{metrics.total_tokens_per_min:.0f} tok/min"
        if self.config.show_net_io:
            output["net_io"] = self._format_bytes(metrics.total_net_io_bytes) + "/s"
        if self.config.show_file_ops:
            output["file_ops"] = str(metrics.total_file_ops)
        
        print(json.dumps(output), flush=True)
    
    def _output_eww(self, metrics: SystemMetrics) -> None:
        """Output JSON for eww."""
        trust = metrics.trust_level
        output = {
            "agents_running": metrics.running_agents,
            "agents_total": metrics.total_agents,
            "tokens_per_min": round(metrics.total_tokens_per_min, 1),
            "net_io_bytes": metrics.total_net_io_bytes,
            "file_ops": metrics.total_file_ops,
            "trust_level": trust.value,
            "trust_icon": self.config.icons.get(trust.value, "🔐"),
            "trust_color": self.config.colors.get(trust.value, "#ffffff"),
            "uptime": self._format_uptime(metrics.uptime_seconds),
        }
        print(json.dumps(output), flush=True)
    
    def _output_ags(self, metrics: SystemMetrics) -> None:
        """Output JSON for AGS (Aylur's GTK Shell)."""
        trust = metrics.trust_level
        output = {
            "widget": "ai-swarm-hud",
            "data": {
                "agents": {
                    "running": metrics.running_agents,
                    "total": metrics.total_agents,
                },
                "performance": {
                    "tokens_per_min": round(metrics.total_tokens_per_min, 1),
                    "net_io": self._format_bytes(metrics.total_net_io_bytes) + "/s",
                    "file_ops": metrics.total_file_ops,
                },
                "trust": {
                    "level": trust.value,
                    "icon": self.config.icons.get(trust.value, "🔐"),
                    "color": self.config.colors.get(trust.value, "#ffffff"),
                    "description": self._trust_description(trust),
                },
                "uptime": self._format_uptime(metrics.uptime_seconds),
            }
        }
        print(json.dumps(output), flush=True)
    
    def _output_polybar(self, metrics: SystemMetrics) -> None:
        """Output text for Polybar."""
        trust = metrics.trust_level
        icon = self.config.icons.get(trust.value, "🔐")
        color = self.config.colors.get(trust.value, "#ffffff")
        
        parts = [f"%{{F{color}}}{icon}%{{F-}}"]
        
        if self.config.show_agent_count:
            parts.append(f"{metrics.running_agents}/{metrics.total_agents}")
        if self.config.show_tokens:
            parts.append(f"{metrics.total_tokens_per_min:.0f} tok/min")
        if self.config.show_net_io:
            parts.append(f"{self._format_bytes(metrics.total_net_io_bytes)}/s")
        if self.config.show_file_ops:
            parts.append(f"{metrics.total_file_ops} ops")
        
        print(" ".join(parts), flush=True)
    
    def _output_bitbar(self, metrics: SystemMetrics) -> None:
        """Output text for BitBar/xbar."""
        trust = metrics.trust_level
        icon = self.config.icons.get(trust.value, "🔐")
        
        print(f"{icon} AI Swarm | color={self.config.colors.get(trust.value, '#ffffff')}")
        print("---")
        print(f"Trust Level: {trust.value.upper()} {icon}")
        print(f"Agents Running: {metrics.running_agents}/{metrics.total_agents}")
        print(f"Tokens/min: {metrics.total_tokens_per_min:.1f}")
        print(f"Net I/O: {self._format_bytes(metrics.total_net_io_bytes)}/s")
        print(f"File Ops: {metrics.total_file_ops}")
        print(f"Uptime: {self._format_uptime(metrics.uptime_seconds)}")
        print("---")
        print("Refresh | refresh=true")
    
    def _output_tmux(self, metrics: SystemMetrics) -> None:
        """Output text for tmux status line."""
        trust = metrics.trust_level
        icon = self.config.icons.get(trust.value, "🔐")
        
        parts = [
            f"#{icon}",
            f"A:{metrics.running_agents}/{metrics.total_agents}",
            f"T:{metrics.total_tokens_per_min:.0f}",
            f"N:{self._format_bytes(metrics.total_net_io_bytes)}",
            f"F:{metrics.total_file_ops}",
        ]
        print(" ".join(parts), flush=True)
    
    def _start_ipc_socket(self) -> None:
        """Start Unix domain socket for IPC."""
        try:
            self._socket_path = f"/tmp/ai-swarm-hud-{os.getuid()}.sock"
            if os.path.exists(self._socket_path):
                os.unlink(self._socket_path)
            
            self._socket_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._socket_server.bind(self._socket_path)
            self._socket_server.listen(5)
            self._socket_server.settimeout(1.0)
            
            threading.Thread(target=self._socket_handler, daemon=True).start()
        except Exception as e:
            logger.warning(f"Could not start IPC socket: {e}")
    
    def _stop_ipc_socket(self) -> None:
        """Stop IPC socket."""
        if self._socket_server:
            self._socket_server.close()
        if self._socket_path and os.path.exists(self._socket_path):
            os.unlink(self._socket_path)
    
    def _socket_handler(self) -> None:
        """Handle incoming socket connections."""
        while self._running and self._socket_server:
            try:
                conn, _ = self._socket_server.accept()
                data = conn.recv(4096)
                if data:
                    self._handle_ipc_command(data.decode().strip(), conn)
                conn.close()
            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    logger.error(f"Socket error: {e}")
    
    def _handle_ipc_command(self, command: str, conn: socket.socket) -> None:
        """Handle IPC command."""
        try:
            if command == "get_metrics":
                with self._lock:
                    if self._current_metrics:
                        conn.sendall(json.dumps(asdict(self._current_metrics)).encode())
                    else:
                        conn.sendall(b"{}")
            elif command == "get_trust":
                with self._lock:
                    if self._current_metrics:
                        conn.sendall(self._current_metrics.trust_level.value.encode())
                    else:
                        conn.sendall(b"unknown")
            elif command.startswith("set_trust "):
                level_str = command.split(" ", 1)[1]
                try:
                    level = TrustLevel(level_str)
                    self.set_trust_level(level)
                    conn.sendall(b"OK")
                except ValueError:
                    conn.sendall(b"INVALID_LEVEL")
            elif command == "click":
                self._handle_click()
                conn.sendall(b"OK")
            else:
                conn.sendall(b"UNKNOWN_COMMAND")
        except Exception as e:
            logger.error(f"IPC command error: {e}")
            conn.sendall(b"ERROR")
    
    def _handle_click(self) -> None:
        """Handle click event from bar."""
        if self.config.click_action == "popup" and self.config.popup_command:
            try:
                subprocess.Popen(self.config.popup_command, shell=True)
            except Exception as e:
                logger.error(f"Popup command failed: {e}")
        elif self.config.click_action == "window":
            self._show_detail_window()
    
    def _show_detail_window(self) -> None:
        """Show detailed metrics window (using zenity, yad, or similar)."""
        with self._lock:
            if not self._current_metrics:
                return
            m = self._current_metrics
        
        try:
            # Try zenity first
            msg = (
                f"AI Swarm HUD - Details\n\n"
                f"Trust Level: {m.trust_level.value.upper()}\n"
                f"Agents: {m.running_agents}/{m.total_agents} running\n"
                f"Tokens/min: {m.total_tokens_per_min:.1f}\n"
                f"Net I/O: {self._format_bytes(m.total_net_io_bytes)}/s\n"
                f"File Ops: {m.total_file_ops}\n"
                f"Uptime: {self._format_uptime(m.uptime_seconds)}"
            )
            subprocess.run(["zenity", "--info", "--title=AI Swarm HUD", f"--text={msg}"], 
                         check=False, timeout=2)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            try:
                # Fallback to notify-send
                subprocess.run(["notify-send", "AI Swarm HUD", msg], check=False)
            except FileNotFoundError:
                pass
    
    def _trust_description(self, level: TrustLevel) -> str:
        """Get description for trust level."""
        descriptions = {
            TrustLevel.READ_ONLY: "Read-only filesystem, no network access",
            TrustLevel.SANDBOX: "Bubblewrap sandbox with allowlist",
            TrustLevel.SUPERVISED: "Human-in-the-loop for each write",
            TrustLevel.AUTO: "Full autonomy",
        }
        return descriptions.get(level, "")
    
    @staticmethod
    def _format_bytes(bytes_val: int) -> str:
        """Format bytes to human readable."""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if bytes_val < 1024:
                return f"{bytes_val:.1f}{unit}"
            bytes_val /= 1024
        return f"{bytes_val:.1f}TB"
    
    @staticmethod
    def _format_uptime(seconds: float) -> str:
        """Format uptime to human readable."""
        if seconds < 60:
            return f"{int(seconds)}s"
        elif seconds < 3600:
            return f"{int(seconds/60)}m {int(seconds%60)}s"
        elif seconds < 86400:
            return f"{int(seconds/3600)}h {int((seconds%3600)/60)}m"
        else:
            return f"{int(seconds/86400)}d {int((seconds%86400)/3600)}h"
    
    def get_current_metrics(self) -> Optional[SystemMetrics]:
        """Get current metrics."""
        with self._lock:
            return self._current_metrics
    
    def is_running(self) -> bool:
        """Check if HUD is running."""
        return self._running


# Convenience function for quick setup
def create_hud(
    format: HUDFormat = HUDFormat.WAYBAR,
    update_interval: float = 2.0,
    metrics_provider: Optional[Callable[[], SystemMetrics]] = None,
) -> DesktopHUD:
    """Create and configure a DesktopHUD instance."""
    config = HUDConfig(format=format, update_interval=update_interval)
    return DesktopHUD(config=config, metrics_provider=metrics_provider)


if __name__ == "__main__":
    # Demo
    import random
    
    def demo_metrics() -> SystemMetrics:
        return SystemMetrics(
            total_agents=5,
            running_agents=random.randint(0, 5),
            total_tokens_per_min=random.uniform(100, 5000),
            total_net_io_bytes=random.randint(0, 10_000_000),
            total_file_ops=random.randint(0, 100),
            trust_level=random.choice(list(TrustLevel)),
            uptime_seconds=time.time() - 1700000000,
        )
    
    hud = create_hud(
        format=HUDFormat.WAYBAR,
        update_interval=1.0,
        metrics_provider=demo_metrics,
    )
    
    print("Starting Desktop HUD demo (Waybar format)...")
    print("Press Ctrl+C to stop")
    
    hud.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        hud.stop()
        print("\nStopped")