"""
P16-T4: Clipboard Monitor

Provides cross-platform clipboard read/write/history with change detection
and auto-sanitization using regex patterns.
"""

import os
import sys
import platform
import re
import time
import threading
import logging
from typing import Optional, List, Callable, Pattern, Union, Any
from dataclasses import dataclass, field
from datetime import datetime
from abc import ABC, abstractmethod
from collections import deque

logger = logging.getLogger("clipboard_monitor")


@dataclass
class ClipboardEntry:
    """Clipboard history entry."""
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    mime_type: str = "text/plain"
    sanitized: bool = False


class ClipboardBackend(ABC):
    """Abstract clipboard backend."""

    @abstractmethod
    def read(self) -> Optional[str]:
        """Read clipboard content."""
        pass

    @abstractmethod
    def write(self, content: str) -> bool:
        """Write content to clipboard."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if backend is available."""
        pass


class PyperclipBackend(ClipboardBackend):
    """Cross-platform clipboard using pyperclip."""

    def __init__(self):
        self._available = False
        try:
            import pyperclip
            self._pyperclip = pyperclip
            self._available = True
        except ImportError:
            logger.debug("pyperclip not available")

    def is_available(self) -> bool:
        return self._available

    def read(self) -> Optional[str]:
        if not self._available:
            return None
        try:
            return self._pyperclip.paste()
        except Exception as e:
            logger.debug(f"pyperclip read error: {e}")
            return None

    def write(self, content: str) -> bool:
        if not self._available:
            return False
        try:
            self._pyperclip.copy(content)
            return True
        except Exception as e:
            logger.debug(f"pyperclip write error: {e}")
            return False


class WlClipboardBackend(ClipboardBackend):
    """Wayland clipboard using wl-clipboard (wl-copy/wl-paste)."""

    def __init__(self):
        self._available = self._check_available()

    def _check_available(self) -> bool:
        return (os.system("which wl-copy >/dev/null 2>&1") == 0 and
                os.system("which wl-paste >/dev/null 2>&1") == 0)

    def is_available(self) -> bool:
        return self._available

    def read(self) -> Optional[str]:
        if not self._available:
            return None
        try:
            result = subprocess.run(
                ["wl-paste", "--no-newline"],
                capture_output=True,
                text=True,
                timeout=2
            )
            if result.returncode == 0:
                return result.stdout
        except Exception as e:
            logger.debug(f"wl-clipboard read error: {e}")
        return None

    def write(self, content: str) -> bool:
        if not self._available:
            return False
        try:
            result = subprocess.run(
                ["wl-copy"],
                input=content,
                text=True,
                timeout=2
            )
            return result.returncode == 0
        except Exception as e:
            logger.debug(f"wl-clipboard write error: {e}")
        return False


class X11ClipboardBackend(ClipboardBackend):
    """X11 clipboard using xclip or xsel."""

    def __init__(self):
        self._cmd_copy = None
        self._cmd_paste = None
        self._check_available()

    def _check_available(self) -> bool:
        for cmd in ["xclip", "xsel"]:
            if os.system(f"which {cmd} >/dev/null 2>&1") == 0:
                if cmd == "xclip":
                    self._cmd_copy = ["xclip", "-selection", "clipboard"]
                    self._cmd_paste = ["xclip", "-selection", "clipboard", "-o"]
                else:
                    self._cmd_copy = ["xsel", "--clipboard", "--input"]
                    self._cmd_paste = ["xsel", "--clipboard", "--output"]
                return True
        return False

    def is_available(self) -> bool:
        return self._cmd_copy is not None

    def read(self) -> Optional[str]:
        if not self._cmd_paste:
            return None
        try:
            result = subprocess.run(
                self._cmd_paste,
                capture_output=True,
                text=True,
                timeout=2
            )
            if result.returncode == 0:
                return result.stdout
        except Exception as e:
            logger.debug(f"X11 clipboard read error: {e}")
        return None

    def write(self, content: str) -> bool:
        if not self._cmd_copy:
            return False
        try:
            result = subprocess.run(
                self._cmd_copy,
                input=content,
                text=True,
                timeout=2
            )
            return result.returncode == 0
        except Exception as e:
            logger.debug(f"X11 clipboard write error: {e}")
        return False


class MacOSClipboardBackend(ClipboardBackend):
    """macOS clipboard using pbcopy/pbpaste."""

    def __init__(self):
        self._available = platform.system() == "Darwin"

    def is_available(self) -> bool:
        return self._available

    def read(self) -> Optional[str]:
        if not self._available:
            return None
        try:
            result = subprocess.run(
                ["pbpaste"],
                capture_output=True,
                text=True,
                timeout=2
            )
            if result.returncode == 0:
                return result.stdout
        except Exception as e:
            logger.debug(f"macOS clipboard read error: {e}")
        return None

    def write(self, content: str) -> bool:
        if not self._available:
            return False
        try:
            result = subprocess.run(
                ["pbcopy"],
                input=content,
                text=True,
                timeout=2
            )
            return result.returncode == 0
        except Exception as e:
            logger.debug(f"macOS clipboard write error: {e}")
        return False


class WindowsClipboardBackend(ClipboardBackend):
    """Windows clipboard using win32clipboard."""

    def __init__(self):
        self._available = False
        if platform.system() == "Windows":
            try:
                import win32clipboard
                self._win32clipboard = win32clipboard
                self._available = True
            except ImportError:
                logger.debug("pywin32 not available")

    def is_available(self) -> bool:
        return self._available

    def read(self) -> Optional[str]:
        if not self._available:
            return None
        try:
            self._win32clipboard.OpenClipboard()
            try:
                if self._win32clipboard.IsClipboardFormatAvailable(
                    self._win32clipboard.CF_UNICODETEXT
                ):
                    return self._win32clipboard.GetClipboardData(
                        self._win32clipboard.CF_UNICODETEXT
                    )
                elif self._win32clipboard.IsClipboardFormatAvailable(
                    self._win32clipboard.CF_TEXT
                ):
                    return self._win32clipboard.GetClipboardData(
                        self._win32clipboard.CF_TEXT
                    ).decode("utf-8", errors="replace")
            finally:
                self._win32clipboard.CloseClipboard()
        except Exception as e:
            logger.debug(f"Windows clipboard read error: {e}")
        return None

    def write(self, content: str) -> bool:
        if not self._available:
            return False
        try:
            self._win32clipboard.OpenClipboard()
            try:
                self._win32clipboard.EmptyClipboard()
                self._win32clipboard.SetClipboardData(
                    self._win32clipboard.CF_UNICODETEXT, content
                )
                return True
            finally:
                self._win32clipboard.CloseClipboard()
        except Exception as e:
            logger.debug(f"Windows clipboard write error: {e}")
        return False


import subprocess


class ClipboardMonitor:
    """
    Clipboard monitor with history, change detection, and auto-sanitization.

    Features:
    - Cross-platform clipboard read/write
    - Change detection with callbacks
    - History with configurable size
    - Auto-sanitization using regex patterns
    - MIME type support (text/plain, text/html, etc.)
    """

    DEFAULT_SANITIZE_PATTERNS = [
        # API keys and tokens
        (r'(?i)(api[_-]?key|token|secret|password|auth)[\s:=]+[\w\-]{20,}', '[REDACTED]'),
        # Email addresses
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]'),
        # Phone numbers
        (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]'),
        # Credit card numbers (basic)
        (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', '[CARD]'),
        # SSN
        (r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]'),
        # IP addresses
        (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '[IP]'),
        # URLs with credentials
        (r'https?://[^:]+:[^@]+@', 'https://[CREDS]@'),
    ]

    def __init__(
        self,
        history_size: int = 100,
        poll_interval: float = 0.5,
        sanitize_patterns: Optional[List[Tuple[Pattern, str]]] = None,
        auto_sanitize: bool = False,
        backend: Optional[str] = None,
    ):
        """
        Initialize clipboard monitor.

        Args:
            history_size: Maximum history entries
            poll_interval: Polling interval in seconds
            sanitize_patterns: List of (regex_pattern, replacement) tuples
            auto_sanitize: Automatically sanitize on read/write
            backend: Force specific backend ('pyperclip', 'wl-clipboard', 'x11', 'macos', 'win32', 'auto')
        """
        self.history_size = history_size
        self.poll_interval = poll_interval
        self.auto_sanitize = auto_sanitize
        self._sanitize_patterns = sanitize_patterns or self.DEFAULT_SANITIZE_PATTERNS
        self._compiled_patterns = [(re.compile(p), r) for p, r in self._sanitize_patterns]

        # History
        self._history: deque[ClipboardEntry] = deque(maxlen=history_size)
        self._last_content: Optional[str] = None

        # Callbacks
        self._change_callbacks: List[Callable[[str, str], None]] = []
        self._history_callbacks: List[Callable[[ClipboardEntry], None]] = []

        # Backend selection
        self._backend = self._select_backend(backend)
        logger.info(f"ClipboardMonitor using backend: {self._backend.__class__.__name__}")

        # Monitoring
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()
        self._lock = threading.RLock()

    def _select_backend(self, backend: Optional[str]) -> ClipboardBackend:
        """Select appropriate clipboard backend."""
        backends = []

        if backend and backend != "auto":
            backend = backend.lower()
            if backend == "pyperclip":
                backends = [PyperclipBackend()]
            elif backend == "wl-clipboard":
                backends = [WlClipboardBackend()]
            elif backend == "x11":
                backends = [X11ClipboardBackend()]
            elif backend == "macos":
                backends = [MacOSClipboardBackend()]
            elif backend == "win32":
                backends = [WindowsClipboardBackend()]
            else:
                raise ValueError(f"Unknown backend: {backend}")
        else:
            # Auto-detect based on platform
            system = platform.system().lower()
            if system == "linux":
                if os.environ.get("WAYLAND_DISPLAY"):
                    backends = [WlClipboardBackend(), X11ClipboardBackend(), PyperclipBackend()]
                else:
                    backends = [X11ClipboardBackend(), PyperclipBackend()]
            elif system == "darwin":
                backends = [MacOSClipboardBackend(), PyperclipBackend()]
            elif system == "windows":
                backends = [WindowsClipboardBackend(), PyperclipBackend()]
            else:
                backends = [PyperclipBackend()]

        # Try backends in order
        for b in backends:
            if b.is_available():
                return b

        # Fallback to pyperclip even if not available (will fail gracefully)
        logger.warning("No clipboard backend available, using pyperclip as fallback")
        return PyperclipBackend()

    def _sanitize(self, content: str) -> str:
        """Apply sanitization patterns to content."""
        result = content
        for pattern, replacement in self._compiled_patterns:
            result = pattern.sub(replacement, result)
        return result

    def read(self, sanitize: Optional[bool] = None) -> Optional[str]:
        """
        Read clipboard content.

        Args:
            sanitize: Override auto_sanitize setting

        Returns:
            Clipboard content or None
        """
        content = self._backend.read()
        if content is None:
            return None

        should_sanitize = sanitize if sanitize is not None else self.auto_sanitize
        if should_sanitize:
            content = self._sanitize(content)

        return content

    def write(self, content: str, sanitize: Optional[bool] = None) -> bool:
        """
        Write content to clipboard.

        Args:
            content: Content to write
            sanitize: Override auto_sanitize setting

        Returns:
            True if successful
        """
        should_sanitize = sanitize if sanitize is not None else self.auto_sanitize
        if should_sanitize:
            content = self._sanitize(content)

        return self._backend.write(content)

    def get_history(self, limit: Optional[int] = None) -> List[ClipboardEntry]:
        """Get clipboard history."""
        with self._lock:
            history = list(self._history)
        if limit:
            return history[-limit:]
        return history

    def clear_history(self) -> None:
        """Clear clipboard history."""
        with self._lock:
            self._history.clear()

    def add_to_history(self, content: str, mime_type: str = "text/plain") -> ClipboardEntry:
        """Manually add entry to history."""
        entry = ClipboardEntry(content=content, mime_type=mime_type)
        with self._lock:
            self._history.append(entry)
        for cb in self._history_callbacks:
            try:
                cb(entry)
            except Exception as e:
                logger.debug(f"History callback error: {e}")
        return entry

    def on_change(self, callback: Callable[[str, str], None]) -> Callable[[], None]:
        """
        Register callback for clipboard changes.

        Args:
            callback: Function(old_content, new_content)

        Returns:
            Function to unregister callback
        """
        self._change_callbacks.append(callback)

        def unregister():
            if callback in self._change_callbacks:
                self._change_callbacks.remove(callback)

        return unregister

    def on_history(self, callback: Callable[[ClipboardEntry], None]) -> Callable[[], None]:
        """
        Register callback for history additions.

        Args:
            callback: Function(entry)

        Returns:
            Function to unregister callback
        """
        self._history_callbacks.append(callback)

        def unregister():
            if callback in self._history_callbacks:
                self._history_callbacks.remove(callback)

        return unregister

    def _check_change(self) -> None:
        """Check for clipboard changes."""
        content = self._backend.read()
        if content is None:
            return

        with self._lock:
            if content != self._last_content:
                old_content = self._last_content
                self._last_content = content
                self._history.append(ClipboardEntry(content=content))

                # Notify change callbacks
                for cb in self._change_callbacks:
                    try:
                        cb(old_content or "", content)
                    except Exception as e:
                        logger.debug(f"Change callback error: {e}")

                # Notify history callbacks
                entry = self._history[-1]
                for cb in self._history_callbacks:
                    try:
                        cb(entry)
                    except Exception as e:
                        logger.debug(f"History callback error: {e}")

    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while not self._stop_monitor.is_set():
            try:
                self._check_change()
            except Exception as e:
                logger.debug(f"Monitor loop error: {e}")
            self._stop_monitor.wait(self.poll_interval)

    def start_monitoring(self) -> None:
        """Start background clipboard monitoring."""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return

        # Initialize last content
        self._last_content = self._backend.read()

        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("Clipboard monitoring started")

    def stop_monitoring(self) -> None:
        """Stop background clipboard monitoring."""
        self._stop_monitor.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        logger.info("Clipboard monitoring stopped")

    def wait_for_change(self, timeout: Optional[float] = None) -> Optional[str]:
        """
        Wait for clipboard to change.

        Args:
            timeout: Maximum time to wait (None = forever)

        Returns:
            New clipboard content or None on timeout
        """
        start = time.time()
        last_content = self._backend.read()

        while True:
            if timeout and time.time() - start > timeout:
                return None

            content = self._backend.read()
            if content is not None and content != last_content:
                return content

            time.sleep(self.poll_interval)

    def get_last_content(self) -> Optional[str]:
        """Get last known clipboard content."""
        with self._lock:
            return self._last_content

    def __enter__(self):
        self.start_monitoring()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_monitoring()


# Convenience functions
_default_monitor: Optional[ClipboardMonitor] = None


def get_clipboard_monitor(**kwargs) -> ClipboardMonitor:
    """Get or create default clipboard monitor."""
    global _default_monitor
    if _default_monitor is None:
        _default_monitor = ClipboardMonitor(**kwargs)
    return _default_monitor


def read_clipboard(**kwargs) -> Optional[str]:
    """Read clipboard using default monitor."""
    return get_clipboard_monitor(**kwargs).read()


def write_clipboard(content: str, **kwargs) -> bool:
    """Write clipboard using default monitor."""
    return get_clipboard_monitor(**kwargs).write(content)