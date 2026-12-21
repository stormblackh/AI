"""
OS-Level Control & Laptop Integration (Phase 16)

Provides cross-platform system control capabilities:
- PTY shell sessions
- Daemon management
- Window management
- Clipboard monitoring
- Native notifications
- System telemetry
- File system watching
- Audio I/O
- Keyboard macros
- Screen capture
- Network tunnels
- Dotfiles & environment management
"""

from .pty_shell import PTYShell
from .daemon_manager import DaemonManager
from .window_manager import WindowManager
from .clipboard_monitor import ClipboardMonitor
from .notifications import NotificationManager
from .system_telemetry import SystemTelemetry
from .fs_watcher import FSWatcher
from .audio_io import AudioIO
from .keyboard_macros import KeyboardMacros
from .screen_capture import ScreenCapture
from .network_tunnels import NetworkTunnels
from .dotfiles_env import DotfilesManager

__all__ = [
    "PTYShell",
    "DaemonManager",
    "WindowManager",
    "ClipboardMonitor",
    "NotificationManager",
    "SystemTelemetry",
    "FSWatcher",
    "AudioIO",
    "KeyboardMacros",
    "ScreenCapture",
    "NetworkTunnels",
    "DotfilesManager",
]

__version__ = "16.0.0"