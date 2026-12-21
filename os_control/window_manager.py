"""
P16-T3: Cross-Platform Window Management

Provides window control across platforms:
- X11: python-xlib
- Wayland: wlr-protocols (via wlr-foreign-toplevel-management)
- Windows: pywinauto
- macOS: Quartz/CoreGraphics
"""

import os
import sys
import platform
import subprocess
import logging
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum

logger = logging.getLogger("window_manager")


class WindowState(Enum):
    """Window state enumeration."""
    NORMAL = "normal"
    MINIMIZED = "minimized"
    MAXIMIZED = "maximized"
    FULLSCREEN = "fullscreen"
    HIDDEN = "hidden"


@dataclass
class WindowInfo:
    """Window information."""
    id: str
    title: str
    pid: Optional[int] = None
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    state: WindowState = WindowState.NORMAL
    desktop: Optional[int] = None
    class_name: Optional[str] = None
    instance_name: Optional[str] = None


class WindowBackend(ABC):
    """Abstract base class for window management backends."""

    @abstractmethod
    def list_windows(self) -> List[WindowInfo]:
        """List all windows."""
        pass

    @abstractmethod
    def focus(self, window_id: str) -> bool:
        """Focus a window by ID."""
        pass

    @abstractmethod
    def move(self, window_id: str, x: int, y: int) -> bool:
        """Move window to position."""
        pass

    @abstractmethod
    def resize(self, window_id: str, width: int, height: int) -> bool:
        """Resize window."""
        pass

    @abstractmethod
    def minimize(self, window_id: str) -> bool:
        """Minimize window."""
        pass

    @abstractmethod
    def maximize(self, window_id: str) -> bool:
        """Maximize window."""
        pass

    @abstractmethod
    def close(self, window_id: str) -> bool:
        """Close window."""
        pass

    @abstractmethod
    def get_window_info(self, window_id: str) -> Optional[WindowInfo]:
        """Get detailed window info."""
        pass


class X11Backend(WindowBackend):
    """X11 window management using python-xlib."""

    def __init__(self):
        try:
            from Xlib import display, X
            from Xlib.xobject.drawable import Window as XWindow
            self._display = display.Display()
            self._root = self._display.screen().root
            self._X = X
            self._has_xlib = True
        except ImportError:
            self._has_xlib = False
            logger.warning("python-xlib not available, X11 backend disabled")

    def _get_window_attrs(self, win) -> Optional[WindowInfo]:
        """Extract window info from X window."""
        try:
            geom = win.get_geometry()
            attrs = win.get_attributes()

            # Get window title
            title = ""
            try:
                wm_name = win.get_wm_name()
                if wm_name:
                    title = wm_name
            except Exception:
                pass

            # Get WM_CLASS
            class_name = instance_name = None
            try:
                wm_class = win.get_wm_class()
                if wm_class:
                    instance_name, class_name = wm_class
            except Exception:
                pass

            # Get PID
            pid = None
            try:
                pid_prop = win.get_full_property(
                    self._display.intern_atom("_NET_WM_PID"),
                    self._X.AnyPropertyType
                )
                if pid_prop:
                    pid = pid_prop.value[0]
            except Exception:
                pass

            # Get desktop
            desktop = None
            try:
                desk_prop = win.get_full_property(
                    self._display.intern_atom("_NET_WM_DESKTOP"),
                    self._X.AnyPropertyType
                )
                if desk_prop:
                    desktop = desk_prop.value[0]
            except Exception:
                pass

            # Get window state
            state = WindowState.NORMAL
            try:
                state_prop = win.get_full_property(
                    self._display.intern_atom("_NET_WM_STATE"),
                    self._X.AnyPropertyType
                )
                if state_prop:
                    atoms = state_prop.value
                    atom_names = [self._display.get_atom_name(a) for a in atoms]
                    if "_NET_WM_STATE_MAXIMIZED_VERT" in atom_names and \
                       "_NET_WM_STATE_MAXIMIZED_HORZ" in atom_names:
                        state = WindowState.MAXIMIZED
                    elif "_NET_WM_STATE_FULLSCREEN" in atom_names:
                        state = WindowState.FULLSCREEN
                    elif "_NET_WM_STATE_HIDDEN" in atom_names:
                        state = WindowState.HIDDEN
            except Exception:
                pass

            return WindowInfo(
                id=f"0x{win.id:x}",
                title=title,
                pid=pid,
                x=geom.x,
                y=geom.y,
                width=geom.width,
                height=geom.height,
                state=state,
                desktop=desktop,
                class_name=class_name,
                instance_name=instance_name,
            )
        except Exception as e:
            logger.debug(f"Failed to get window attrs: {e}")
            return None

    def list_windows(self) -> List[WindowInfo]:
        if not self._has_xlib:
            return []

        windows = []
        try:
            # Query tree
            tree = self._root.query_tree()
            for win in tree.children:
                info = self._get_window_attrs(win)
                if info and info.width > 0 and info.height > 0:
                    # Filter out override-redirect windows (tooltips, menus)
                    attrs = win.get_attributes()
                    if not attrs.override_redirect:
                        windows.append(info)
        except Exception as e:
            logger.error(f"X11 list_windows error: {e}")
        return windows

    def focus(self, window_id: str) -> bool:
        if not self._has_xlib:
            return False
        try:
            win_id = int(window_id, 16) if window_id.startswith("0x") else int(window_id)
            win = self._display.create_resource_object("window", win_id)
            win.set_input_focus(self._X.RevertToParent, self._X.CurrentTime)
            self._display.flush()
            return True
        except Exception as e:
            logger.error(f"X11 focus error: {e}")
            return False

    def move(self, window_id: str, x: int, y: int) -> bool:
        if not self._has_xlib:
            return False
        try:
            win_id = int(window_id, 16) if window_id.startswith("0x") else int(window_id)
            win = self._display.create_resource_object("window", win_id)
            win.configure(x=x, y=y)
            self._display.flush()
            return True
        except Exception as e:
            logger.error(f"X11 move error: {e}")
            return False

    def resize(self, window_id: str, width: int, height: int) -> bool:
        if not self._has_xlib:
            return False
        try:
            win_id = int(window_id, 16) if window_id.startswith("0x") else int(window_id)
            win = self._display.create_resource_object("window", win_id)
            win.configure(width=width, height=height)
            self._display.flush()
            return True
        except Exception as e:
            logger.error(f"X11 resize error: {e}")
            return False

    def _send_net_wm_message(self, window_id: str, action: str, *args) -> bool:
        """Send _NET_WM message to window."""
        if not self._has_xlib:
            return False
        try:
            win_id = int(window_id, 16) if window_id.startswith("0x") else int(window_id)
            win = self._display.create_resource_object("window", win_id)

            atom = self._display.intern_atom("_NET_WM_STATE")
            action_atom = self._display.intern_atom(action)

            event = self._display.protocol.event.ClientMessage(
                window=win_id,
                client_type=atom,
                data=(32, [1, action_atom, 0, 0, 0])  # _NET_WM_STATE_ADD
            )
            self._root.send_event(event, self._X.SubstructureRedirectMask | self._X.SubstructureNotifyMask)
            self._display.flush()
            return True
        except Exception as e:
            logger.error(f"X11 _send_net_wm_message error: {e}")
            return False

    def minimize(self, window_id: str) -> bool:
        if not self._has_xlib:
            return False
        try:
            win_id = int(window_id, 16) if window_id.startswith("0x") else int(window_id)
            win = self._display.create_resource_object("window", win_id)
            win.iconify()
            self._display.flush()
            return True
        except Exception as e:
            logger.error(f"X11 minimize error: {e}")
            return False

    def maximize(self, window_id: str) -> bool:
        return self._send_net_wm_message(window_id, "_NET_WM_STATE_MAXIMIZED_HORZ") and \
               self._send_net_wm_message(window_id, "_NET_WM_STATE_MAXIMIZED_VERT")

    def close(self, window_id: str) -> bool:
        if not self._has_xlib:
            return False
        try:
            win_id = int(window_id, 16) if window_id.startswith("0x") else int(window_id)
            win = self._display.create_resource_object("window", win_id)

            # Try WM_DELETE_WINDOW first
            wm_delete = self._display.intern_atom("WM_DELETE_WINDOW")
            protocols = win.get_wm_protocols()
            if protocols and wm_delete in protocols:
                event = self._display.protocol.event.ClientMessage(
                    window=win_id,
                    client_type=self._display.intern_atom("WM_PROTOCOLS"),
                    data=(32, [wm_delete, self._X.CurrentTime, 0, 0, 0])
                )
                win.send_event(event)
            else:
                # Force destroy
                win.destroy()
            self._display.flush()
            return True
        except Exception as e:
            logger.error(f"X11 close error: {e}")
            return False

    def get_window_info(self, window_id: str) -> Optional[WindowInfo]:
        if not self._has_xlib:
            return None
        try:
            win_id = int(window_id, 16) if window_id.startswith("0x") else int(window_id)
            win = self._display.create_resource_object("window", win_id)
            return self._get_window_attrs(win)
        except Exception:
            return None


class WaylandBackend(WindowBackend):
    """Wayland window management using wlr-foreign-toplevel-management."""

    def __init__(self):
        self._has_wayland = False
        self._toplevels = {}
        self._init_wayland()

    def _init_wayland(self):
        """Initialize Wayland connection."""
        try:
            # Try to use wlroots foreign toplevel management
            # This requires a running Wayland compositor supporting the protocol
            import wayland.client as wl_client
            import wayland.protocol.foreign_toplevel_management_v1 as ftm

            self._display = wl_client.Display()
            self._display.connect()
            self._registry = self._display.get_registry()

            self._toplevel_manager = None

            def registry_handler(registry, id, interface, version):
                if interface == "foreign_toplevel_management_v1":
                    self._toplevel_manager = registry.bind(id, ftm.foreign_toplevel_management_v1, version)

            self._registry.dispatcher["global"] = registry_handler
            self._display.roundtrip()

            if self._toplevel_manager:
                self._has_wayland = True
                logger.info("Wayland backend initialized")
            else:
                logger.warning("foreign-toplevel-management-v1 not available")

        except ImportError:
            logger.debug("python-wayland not available")
        except Exception as e:
            logger.debug(f"Wayland init failed: {e}")

    def list_windows(self) -> List[WindowInfo]:
        if not self._has_wayland:
            return []

        windows = []
        for toplevel in self._toplevels.values():
            windows.append(WindowInfo(
                id=toplevel.get("id", ""),
                title=toplevel.get("title", ""),
                pid=toplevel.get("pid"),
                x=toplevel.get("x", 0),
                y=toplevel.get("y", 0),
                width=toplevel.get("width", 0),
                height=toplevel.get("height", 0),
                state=WindowState(toplevel.get("state", "normal")),
            ))
        return windows

    def focus(self, window_id: str) -> bool:
        if not self._has_wayland:
            return False
        try:
            toplevel = self._toplevels.get(window_id)
            if toplevel and "obj" in toplevel:
                toplevel["obj"].activate()
                self._display.roundtrip()
                return True
        except Exception as e:
            logger.error(f"Wayland focus error: {e}")
        return False

    def move(self, window_id: str, x: int, y: int) -> bool:
        # Wayland doesn't typically allow external move/resize
        logger.warning("Wayland: move not supported by protocol")
        return False

    def resize(self, window_id: str, width: int, height: int) -> bool:
        logger.warning("Wayland: resize not supported by protocol")
        return False

    def minimize(self, window_id: str) -> bool:
        logger.warning("Wayland: minimize not supported by protocol")
        return False

    def maximize(self, window_id: str) -> bool:
        logger.warning("Wayland: maximize not supported by protocol")
        return False

    def close(self, window_id: str) -> bool:
        if not self._has_wayland:
            return False
        try:
            toplevel = self._toplevels.get(window_id)
            if toplevel and "obj" in toplevel:
                toplevel["obj"].close()
                self._display.roundtrip()
                return True
        except Exception as e:
            logger.error(f"Wayland close error: {e}")
        return False

    def get_window_info(self, window_id: str) -> Optional[WindowInfo]:
        if not self._has_wayland:
            return None
        data = self._toplevels.get(window_id)
        if data:
            return WindowInfo(
                id=data.get("id", ""),
                title=data.get("title", ""),
                pid=data.get("pid"),
                x=data.get("x", 0),
                y=data.get("y", 0),
                width=data.get("width", 0),
                height=data.get("height", 0),
                state=WindowState(data.get("state", "normal")),
            )
        return None


class Win32Backend(WindowBackend):
    """Windows window management using pywinauto."""

    def __init__(self):
        try:
            import pywinauto
            from pywinauto import Desktop
            self._Desktop = Desktop
            self._has_pywinauto = True
        except ImportError:
            self._has_pywinauto = False
            logger.warning("pywinauto not available, Win32 backend disabled")

    def list_windows(self) -> List[WindowInfo]:
        if not self._has_pywinauto:
            return []

        windows = []
        try:
            desktop = self._Desktop(backend="uia")
            for win in desktop.windows():
                try:
                    rect = win.rectangle()
                    info = WindowInfo(
                        id=str(win.handle),
                        title=win.window_text(),
                        pid=win.process_id(),
                        x=rect.left,
                        y=rect.top,
                        width=rect.width(),
                        height=rect.height(),
                        state=WindowState.NORMAL,  # Could detect minimized/maximized
                        class_name=win.class_name(),
                    )
                    if info.width > 0 and info.height > 0:
                        windows.append(info)
                except Exception:
                    continue
        except Exception as e:
            logger.error(f"Win32 list_windows error: {e}")
        return windows

    def _get_window(self, window_id: str):
        if not self._has_pywinauto:
            return None
        try:
            handle = int(window_id)
            return self._Desktop(backend="uia").window(handle=handle)
        except Exception:
            return None

    def focus(self, window_id: str) -> bool:
        win = self._get_window(window_id)
        if win:
            try:
                win.set_focus()
                return True
            except Exception as e:
                logger.error(f"Win32 focus error: {e}")
        return False

    def move(self, window_id: str, x: int, y: int) -> bool:
        win = self._get_window(window_id)
        if win:
            try:
                win.move_window(x, y)
                return True
            except Exception as e:
                logger.error(f"Win32 move error: {e}")
        return False

    def resize(self, window_id: str, width: int, height: int) -> bool:
        win = self._get_window(window_id)
        if win:
            try:
                win.resize_window(width, height)
                return True
            except Exception as e:
                logger.error(f"Win32 resize error: {e}")
        return False

    def minimize(self, window_id: str) -> bool:
        win = self._get_window(window_id)
        if win:
            try:
                win.minimize()
                return True
            except Exception as e:
                logger.error(f"Win32 minimize error: {e}")
        return False

    def maximize(self, window_id: str) -> bool:
        win = self._get_window(window_id)
        if win:
            try:
                win.maximize()
                return True
            except Exception as e:
                logger.error(f"Win32 maximize error: {e}")
        return False

    def close(self, window_id: str) -> bool:
        win = self._get_window(window_id)
        if win:
            try:
                win.close()
                return True
            except Exception as e:
                logger.error(f"Win32 close error: {e}")
        return False

    def get_window_info(self, window_id: str) -> Optional[WindowInfo]:
        win = self._get_window(window_id)
        if win:
            try:
                rect = win.rectangle()
                return WindowInfo(
                    id=str(win.handle),
                    title=win.window_text(),
                    pid=win.process_id(),
                    x=rect.left,
                    y=rect.top,
                    width=rect.width(),
                    height=rect.height(),
                    class_name=win.class_name(),
                )
            except Exception:
                pass
        return None


class MacOSBackend(WindowBackend):
    """macOS window management using Quartz/CoreGraphics."""

    def __init__(self):
        try:
            import Quartz
            self._Quartz = Quartz
            self._has_quartz = True
        except ImportError:
            self._has_quartz = False
            logger.warning("pyobjc-framework-Quartz not available, macOS backend disabled")

    def list_windows(self) -> List[WindowInfo]:
        if not self._has_quartz:
            return []

        windows = []
        try:
            # Get window list
            window_list = self._Quartz.CGWindowListCopyWindowInfo(
                self._Quartz.kCGWindowListOptionOnScreenOnly |
                self._Quartz.kCGWindowListExcludeDesktopElements,
                self._Quartz.kCGNullWindowID
            )

            for win in window_list:
                try:
                    bounds = win.get(self._Quartz.kCGWindowBounds, {})
                    x = int(bounds.get("X", 0))
                    y = int(bounds.get("Y", 0))
                    width = int(bounds.get("Width", 0))
                    height = int(bounds.get("Height", 0))

                    if width <= 0 or height <= 0:
                        continue

                    info = WindowInfo(
                        id=str(win.get(self._Quartz.kCGWindowNumber, "")),
                        title=win.get(self._Quartz.kCGWindowName, "") or "",
                        pid=win.get(self._Quartz.kCGWindowOwnerPID),
                        x=x,
                        y=y,
                        width=width,
                        height=height,
                        state=WindowState.NORMAL,
                        class_name=win.get(self._Quartz.kCGWindowOwnerName, ""),
                    )
                    windows.append(info)
                except Exception:
                    continue
        except Exception as e:
            logger.error(f"macOS list_windows error: {e}")
        return windows

    def _get_window_id(self, window_id: str) -> int:
        try:
            return int(window_id)
        except ValueError:
            return 0

    def focus(self, window_id: str) -> bool:
        if not self._has_quartz:
            return False
        # macOS doesn't have a direct "focus window" API from external process
        # Would need accessibility permissions and AXUIElement
        logger.warning("macOS: focus requires accessibility permissions")
        return False

    def move(self, window_id: str, x: int, y: int) -> bool:
        if not self._has_quartz:
            return False
        logger.warning("macOS: move requires accessibility permissions")
        return False

    def resize(self, window_id: str, width: int, height: int) -> bool:
        if not self._has_quartz:
            return False
        logger.warning("macOS: resize requires accessibility permissions")
        return False

    def minimize(self, window_id: str) -> bool:
        if not self._has_quartz:
            return False
        logger.warning("macOS: minimize requires accessibility permissions")
        return False

    def maximize(self, window_id: str) -> bool:
        if not self._has_quartz:
            return False
        logger.warning("macOS: maximize requires accessibility permissions")
        return False

    def close(self, window_id: str) -> bool:
        if not self._has_quartz:
            return False
        logger.warning("macOS: close requires accessibility permissions")
        return False

    def get_window_info(self, window_id: str) -> Optional[WindowInfo]:
        if not self._has_quartz:
            return None
        try:
            win_id = self._get_window_id(window_id)
            window_list = self._Quartz.CGWindowListCopyWindowInfo(
                self._Quartz.kCGWindowListOptionOnScreenOnly,
                win_id
            )
            if window_list:
                win = window_list[0]
                bounds = win.get(self._Quartz.kCGWindowBounds, {})
                return WindowInfo(
                    id=str(win.get(self._Quartz.kCGWindowNumber, "")),
                    title=win.get(self._Quartz.kCGWindowName, "") or "",
                    pid=win.get(self._Quartz.kCGWindowOwnerPID),
                    x=int(bounds.get("X", 0)),
                    y=int(bounds.get("Y", 0)),
                    width=int(bounds.get("Width", 0)),
                    height=int(bounds.get("Height", 0)),
                    class_name=win.get(self._Quartz.kCGWindowOwnerName, ""),
                )
        except Exception:
            pass
        return None


class WindowManager:
    """
    Cross-platform window manager.

    Automatically selects the appropriate backend for the current platform.
    """

    def __init__(self, backend: Optional[str] = None):
        """
        Initialize window manager.

        Args:
            backend: Force specific backend ('x11', 'wayland', 'win32', 'macos', 'auto')
        """
        self._backend: Optional[WindowBackend] = None
        self._backend_name = ""
        self._init_backend(backend)

    def _init_backend(self, backend: Optional[str]):
        """Initialize the appropriate backend."""
        system = platform.system().lower()

        if backend and backend != "auto":
            backend = backend.lower()
        else:
            # Auto-detect
            if system == "linux":
                # Check for Wayland
                if os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland":
                    backend = "wayland"
                else:
                    backend = "x11"
            elif system == "windows":
                backend = "win32"
            elif system == "darwin":
                backend = "macos"
            else:
                backend = "x11"

        if backend == "x11":
            self._backend = X11Backend()
            self._backend_name = "x11"
        elif backend == "wayland":
            self._backend = WaylandBackend()
            self._backend_name = "wayland"
        elif backend == "win32":
            self._backend = Win32Backend()
            self._backend_name = "win32"
        elif backend == "macos":
            self._backend = MacOSBackend()
            self._backend_name = "macos"
        else:
            raise ValueError(f"Unknown backend: {backend}")

        logger.info(f"WindowManager using backend: {self._backend_name}")

    @property
    def backend_name(self) -> str:
        """Get current backend name."""
        return self._backend_name

    def list_windows(self) -> List[WindowInfo]:
        """List all windows."""
        if self._backend:
            return self._backend.list_windows()
        return []

    def focus(self, window_id: str) -> bool:
        """Focus a window by ID."""
        if self._backend:
            return self._backend.focus(window_id)
        return False

    def move(self, window_id: str, x: int, y: int) -> bool:
        """Move window to position."""
        if self._backend:
            return self._backend.move(window_id, x, y)
        return False

    def resize(self, window_id: str, width: int, height: int) -> bool:
        """Resize window."""
        if self._backend:
            return self._backend.resize(window_id, width, height)
        return False

    def minimize(self, window_id: str) -> bool:
        """Minimize window."""
        if self._backend:
            return self._backend.minimize(window_id)
        return False

    def maximize(self, window_id: str) -> bool:
        """Maximize window."""
        if self._backend:
            return self._backend.maximize(window_id)
        return False

    def close(self, window_id: str) -> bool:
        """Close window."""
        if self._backend:
            return self._backend.close(window_id)
        return False

    def get_window_info(self, window_id: str) -> Optional[WindowInfo]:
        """Get detailed window info."""
        if self._backend:
            return self._backend.get_window_info(window_id)
        return None

    def find_windows(self, title_contains: str = "", class_name: str = "",
                     pid: Optional[int] = None) -> List[WindowInfo]:
        """Find windows matching criteria."""
        results = []
        for win in self.list_windows():
            match = True
            if title_contains and title_contains.lower() not in win.title.lower():
                match = False
            if class_name and class_name.lower() != (win.class_name or "").lower():
                match = False
            if pid is not None and win.pid != pid:
                match = False
            if match:
                results.append(win)
        return results

    def get_active_window(self) -> Optional[WindowInfo]:
        """Get currently active/focused window (platform-dependent)."""
        # This is a best-effort implementation
        windows = self.list_windows()
        # On X11, we could query _NET_ACTIVE_WINDOW
        # For now, return first window as fallback
        return windows[0] if windows else None


# Convenience functions
def get_window_manager(backend: Optional[str] = None) -> WindowManager:
    """Get a WindowManager instance."""
    return WindowManager(backend)


def list_windows() -> List[WindowInfo]:
    """List all windows using default backend."""
    return get_window_manager().list_windows()


def find_window(title_contains: str = "", class_name: str = "",
                pid: Optional[int] = None) -> Optional[WindowInfo]:
    """Find first window matching criteria."""
    results = get_window_manager().find_windows(title_contains, class_name, pid)
    return results[0] if results else None