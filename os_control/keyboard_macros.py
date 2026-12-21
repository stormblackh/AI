"""
P16-T9: Keyboard Macros

Provides keyboard/mouse automation and shortcut injection.
Supports:
- Wayland: ydotool (uinput)
- X11: xdotool
- Cross-platform: pyautogui

Features:
- Key press/release/type
- Mouse move/click/drag
- Shortcut/hotkey registration
- Macro recording/playback
- Text input with Unicode support
"""

import os
import sys
import platform
import subprocess
import time
import threading
import logging
import json
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Union, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

logger = logging.getLogger("keyboard_macros")


class Key(Enum):
    """Common key constants."""
    # Modifiers
    CTRL = "ctrl"
    ALT = "alt"
    SHIFT = "shift"
    SUPER = "super"  # Windows/Command key
    META = "meta"

    # Navigation
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    HOME = "home"
    END = "end"
    PAGE_UP = "pageup"
    PAGE_DOWN = "pagedown"

    # Editing
    ENTER = "enter"
    TAB = "tab"
    BACKSPACE = "backspace"
    DELETE = "delete"
    INSERT = "insert"
    ESCAPE = "escape"
    SPACE = "space"

    # Function keys
    F1 = "f1"
    F2 = "f2"
    F3 = "f3"
    F4 = "f4"
    F5 = "f5"
    F6 = "f6"
    F7 = "f7"
    F8 = "f8"
    F9 = "f9"
    F10 = "f10"
    F11 = "f11"
    F12 = "f12"

    # Media
    VOLUME_UP = "volumeup"
    VOLUME_DOWN = "volumedown"
    VOLUME_MUTE = "volumemute"
    PLAY_PAUSE = "playpause"
    NEXT_TRACK = "nexttrack"
    PREV_TRACK = "prevtrack"


class MouseButton(Enum):
    """Mouse buttons."""
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"
    X1 = "x1"
    X2 = "x2"


class InputBackend(Enum):
    """Input injection backend."""
    YDOTOOL = "ydotool"      # Wayland (uinput)
    XDOTOOL = "xdotool"      # X11
    PYAUTOGUI = "pyautogui"  # Cross-platform
    AUTO = "auto"


@dataclass
class MacroAction:
    """Single macro action."""
    type: str  # key_down, key_up, key_press, type, mouse_move, mouse_click, mouse_down, mouse_up, scroll, wait
    params: Dict[str, Any] = field(default_factory=dict)
    delay: float = 0.0  # Delay after action


@dataclass
class Macro:
    """Keyboard/mouse macro."""
    name: str
    actions: List[MacroAction] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "actions": [
                {
                    "type": a.type,
                    "params": a.params,
                    "delay": a.delay,
                }
                for a in self.actions
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'Macro':
        macro = cls(name=data["name"], description=data.get("description", ""))
        for a in data.get("actions", []):
            macro.actions.append(MacroAction(
                type=a["type"],
                params=a.get("params", {}),
                delay=a.get("delay", 0.0),
            ))
        return macro


class InputBackendBase:
    """Base class for input backends."""

    def key_down(self, key: Union[str, Key]) -> bool:
        raise NotImplementedError

    def key_up(self, key: Union[str, Key]) -> bool:
        raise NotImplementedError

    def key_press(self, key: Union[str, Key], presses: int = 1, interval: float = 0.0) -> bool:
        raise NotImplementedError

    def type_text(self, text: str, interval: float = 0.0) -> bool:
        raise NotImplementedError

    def hotkey(self, *keys: Union[str, Key]) -> bool:
        raise NotImplementedError

    def mouse_move(self, x: int, y: int, duration: float = 0.0) -> bool:
        raise NotImplementedError

    def mouse_click(self, x: int, y: int, button: MouseButton = MouseButton.LEFT,
                    clicks: int = 1, interval: float = 0.0) -> bool:
        raise NotImplementedError

    def mouse_down(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        raise NotImplementedError

    def mouse_up(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        raise NotImplementedError

    def mouse_drag(self, x1: int, y1: int, x2: int, y2: int,
                   button: MouseButton = MouseButton.LEFT, duration: float = 0.5) -> bool:
        raise NotImplementedError

    def scroll(self, clicks: int, x: int = 0, y: int = 0) -> bool:
        raise NotImplementedError

    def get_mouse_position(self) -> Tuple[int, int]:
        raise NotImplementedError


class YDotoolBackend(InputBackendBase):
    """Wayland input via ydotool (requires uinput)."""

    def __init__(self):
        self._available = self._check_available()
        self._socket = os.environ.get("YDOTOOL_SOCKET", "/tmp/.ydotool_socket")

    def _check_available(self) -> bool:
        return (os.system("which ydotool >/dev/null 2>&1") == 0 and
                os.path.exists(self._socket))

    def _run(self, *args) -> bool:
        try:
            result = subprocess.run(["ydotool", *args], capture_output=True, timeout=5)
            return result.returncode == 0
        except Exception as e:
            logger.debug(f"ydotool error: {e}")
            return False

    def key_down(self, key: Union[str, Key]) -> bool:
        key_str = key.value if isinstance(key, Key) else key
        return self._run("key", f"{key_str}:1")

    def key_up(self, key: Union[str, Key]) -> bool:
        key_str = key.value if isinstance(key, Key) else key
        return self._run("key", f"{key_str}:0")

    def key_press(self, key: Union[str, Key], presses: int = 1, interval: float = 0.0) -> bool:
        key_str = key.value if isinstance(key, Key) else key
        for i in range(presses):
            if not self._run("key", f"{key_str}:1", f"{key_str}:0"):
                return False
            if interval > 0 and i < presses - 1:
                time.sleep(interval)
        return True

    def type_text(self, text: str, interval: float = 0.0) -> bool:
        # ydotool type doesn't support interval well
        return self._run("type", text)

    def hotkey(self, *keys: Union[str, Key]) -> bool:
        key_strs = [k.value if isinstance(k, Key) else k for k in keys]
        # Press all down
        down_args = []
        for k in key_strs:
            down_args.extend(["key", f"{k}:1"])
        # Press all up
        up_args = []
        for k in reversed(key_strs):
            up_args.extend(["key", f"{k}:0"])
        return self._run(*down_args, *up_args)

    def mouse_move(self, x: int, y: int, duration: float = 0.0) -> bool:
        if duration > 0:
            # ydotool mousemove doesn't support duration, approximate
            return self._run("mousemove", str(x), str(y))
        return self._run("mousemove", str(x), str(y))

    def mouse_click(self, x: int, y: int, button: MouseButton = MouseButton.LEFT,
                    clicks: int = 1, interval: float = 0.0) -> bool:
        self.mouse_move(x, y)
        btn_map = {
            MouseButton.LEFT: "1",
            MouseButton.RIGHT: "2",
            MouseButton.MIDDLE: "3",
        }
        btn = btn_map.get(button, "1")
        for i in range(clicks):
            if not self._run("mousedown", btn):
                return False
            if not self._run("mouseup", btn):
                return False
            if interval > 0 and i < clicks - 1:
                time.sleep(interval)
        return True

    def mouse_down(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        self.mouse_move(x, y)
        btn_map = {MouseButton.LEFT: "1", MouseButton.RIGHT: "2", MouseButton.MIDDLE: "3"}
        return self._run("mousedown", btn_map.get(button, "1"))

    def mouse_up(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        btn_map = {MouseButton.LEFT: "1", MouseButton.RIGHT: "2", MouseButton.MIDDLE: "3"}
        return self._run("mouseup", btn_map.get(button, "1"))

    def mouse_drag(self, x1: int, y1: int, x2: int, y2: int,
                   button: MouseButton = MouseButton.LEFT, duration: float = 0.5) -> bool:
        self.mouse_down(x1, y1, button)
        time.sleep(0.05)
        self.mouse_move(x2, y2)
        time.sleep(0.05)
        self.mouse_up(x2, y2, button)
        return True

    def scroll(self, clicks: int, x: int = 0, y: int = 0) -> bool:
        if x or y:
            self.mouse_move(x, y)
        # ydotool uses positive for up, negative for down
        return self._run("scroll", str(clicks))

    def get_mouse_position(self) -> Tuple[int, int]:
        # ydotool doesn't provide position query
        return (0, 0)


class XDotoolBackend(InputBackendBase):
    """X11 input via xdotool."""

    def __init__(self):
        self._available = os.system("which xdotool >/dev/null 2>&1") == 0

    def _run(self, *args) -> bool:
        try:
            result = subprocess.run(["xdotool", *args], capture_output=True, timeout=5)
            return result.returncode == 0
        except Exception as e:
            logger.debug(f"xdotool error: {e}")
            return False

    def key_down(self, key: Union[str, Key]) -> bool:
        key_str = key.value if isinstance(key, Key) else key
        return self._run("keydown", key_str)

    def key_up(self, key: Union[str, Key]) -> bool:
        key_str = key.value if isinstance(key, Key) else key
        return self._run("keyup", key_str)

    def key_press(self, key: Union[str, Key], presses: int = 1, interval: float = 0.0) -> bool:
        key_str = key.value if isinstance(key, Key) else key
        args = ["key", "--repeat", str(presses)]
        if interval > 0:
            args.extend(["--delay", str(int(interval * 1000))])
        args.append(key_str)
        return self._run(*args)

    def type_text(self, text: str, interval: float = 0.0) -> bool:
        args = ["type"]
        if interval > 0:
            args.extend(["--delay", str(int(interval * 1000))])
        args.append(text)
        return self._run(*args)

    def hotkey(self, *keys: Union[str, Key]) -> bool:
        key_strs = [k.value if isinstance(k, Key) else k for k in keys]
        return self._run("key", "+".join(key_strs))

    def mouse_move(self, x: int, y: int, duration: float = 0.0) -> bool:
        if duration > 0:
            # xdotool mousemove doesn't support duration directly
            # Use mousemove_relative with steps
            return self._run("mousemove", str(x), str(y))
        return self._run("mousemove", str(x), str(y))

    def mouse_click(self, x: int, y: int, button: MouseButton = MouseButton.LEFT,
                    clicks: int = 1, interval: float = 0.0) -> bool:
        self.mouse_move(x, y)
        btn_map = {MouseButton.LEFT: "1", MouseButton.RIGHT: "3", MouseButton.MIDDLE: "2"}
        btn = btn_map.get(button, "1")
        args = ["click", "--repeat", str(clicks), btn]
        if interval > 0:
            args.extend(["--delay", str(int(interval * 1000))])
        return self._run(*args)

    def mouse_down(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        self.mouse_move(x, y)
        btn_map = {MouseButton.LEFT: "1", MouseButton.RIGHT: "3", MouseButton.MIDDLE: "2"}
        return self._run("mousedown", btn_map.get(button, "1"))

    def mouse_up(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        btn_map = {MouseButton.LEFT: "1", MouseButton.RIGHT: "3", MouseButton.MIDDLE: "2"}
        return self._run("mouseup", btn_map.get(button, "1"))

    def mouse_drag(self, x1: int, y1: int, x2: int, y2: int,
                   button: MouseButton = MouseButton.LEFT, duration: float = 0.5) -> bool:
        self.mouse_down(x1, y1, button)
        steps = max(10, int(duration * 60))
        for i in range(1, steps + 1):
            t = i / steps
            x = int(x1 + (x2 - x1) * t)
            y = int(y1 + (y2 - y1) * t)
            self._run("mousemove", str(x), str(y))
            time.sleep(duration / steps)
        self.mouse_up(x2, y2, button)
        return True

    def scroll(self, clicks: int, x: int = 0, y: int = 0) -> bool:
        if x or y:
            self.mouse_move(x, y)
        # xdotool: 4=up, 5=down
        btn = "4" if clicks > 0 else "5"
        return self._run("click", "--repeat", str(abs(clicks)), btn)

    def get_mouse_position(self) -> Tuple[int, int]:
        try:
            result = subprocess.run(["xdotool", "getmouselocation", "--shell"],
                                    capture_output=True, text=True, timeout=2)
            if result.returncode == 0:
                x = y = 0
                for line in result.stdout.strip().split('\n'):
                    if line.startswith("X="):
                        x = int(line.split("=")[1])
                    elif line.startswith("Y="):
                        y = int(line.split("=")[1])
                return (x, y)
        except Exception:
            pass
        return (0, 0)


class PyAutoGUIBackend(InputBackendBase):
    """Cross-platform input via pyautogui."""

    def __init__(self):
        self._available = False
        try:
            import pyautogui
            self._pyautogui = pyautogui
            self._available = True
            # Disable failsafe for automation
            pyautogui.FAILSAFE = False
        except ImportError:
            logger.debug("pyautogui not available")

    def key_down(self, key: Union[str, Key]) -> bool:
        if not self._available:
            return False
        try:
            key_str = key.value if isinstance(key, Key) else key
            self._pyautogui.keyDown(key_str)
            return True
        except Exception as e:
            logger.debug(f"pyautogui key_down error: {e}")
            return False

    def key_up(self, key: Union[str, Key]) -> bool:
        if not self._available:
            return False
        try:
            key_str = key.value if isinstance(key, Key) else key
            self._pyautogui.keyUp(key_str)
            return True
        except Exception as e:
            logger.debug(f"pyautogui key_up error: {e}")
            return False

    def key_press(self, key: Union[str, Key], presses: int = 1, interval: float = 0.0) -> bool:
        if not self._available:
            return False
        try:
            key_str = key.value if isinstance(key, Key) else key
            self._pyautogui.press(key_str, presses=presses, interval=interval)
            return True
        except Exception as e:
            logger.debug(f"pyautogui key_press error: {e}")
            return False

    def type_text(self, text: str, interval: float = 0.0) -> bool:
        if not self._available:
            return False
        try:
            self._pyautogui.write(text, interval=interval)
            return True
        except Exception as e:
            logger.debug(f"pyautogui type_text error: {e}")
            return False

    def hotkey(self, *keys: Union[str, Key]) -> bool:
        if not self._available:
            return False
        try:
            key_strs = [k.value if isinstance(k, Key) else k for k in keys]
            self._pyautogui.hotkey(*key_strs)
            return True
        except Exception as e:
            logger.debug(f"pyautogui hotkey error: {e}")
            return False

    def mouse_move(self, x: int, y: int, duration: float = 0.0) -> bool:
        if not self._available:
            return False
        try:
            self._pyautogui.moveTo(x, y, duration=duration)
            return True
        except Exception as e:
            logger.debug(f"pyautogui mouse_move error: {e}")
            return False

    def mouse_click(self, x: int, y: int, button: MouseButton = MouseButton.LEFT,
                    clicks: int = 1, interval: float = 0.0) -> bool:
        if not self._available:
            return False
        try:
            btn_map = {
                MouseButton.LEFT: "left",
                MouseButton.RIGHT: "right",
                MouseButton.MIDDLE: "middle",
            }
            self._pyautogui.click(x, y, clicks=clicks, interval=interval, button=btn_map.get(button, "left"))
            return True
        except Exception as e:
            logger.debug(f"pyautogui mouse_click error: {e}")
            return False

    def mouse_down(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        if not self._available:
            return False
        try:
            btn_map = {MouseButton.LEFT: "left", MouseButton.RIGHT: "right", MouseButton.MIDDLE: "middle"}
            self._pyautogui.mouseDown(x, y, button=btn_map.get(button, "left"))
            return True
        except Exception as e:
            logger.debug(f"pyautogui mouse_down error: {e}")
            return False

    def mouse_up(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        if not self._available:
            return False
        try:
            btn_map = {MouseButton.LEFT: "left", MouseButton.RIGHT: "right", MouseButton.MIDDLE: "middle"}
            self._pyautogui.mouseUp(x, y, button=btn_map.get(button, "left"))
            return True
        except Exception as e:
            logger.debug(f"pyautogui mouse_up error: {e}")
            return False

    def mouse_drag(self, x1: int, y1: int, x2: int, y2: int,
                   button: MouseButton = MouseButton.LEFT, duration: float = 0.5) -> bool:
        if not self._available:
            return False
        try:
            btn_map = {MouseButton.LEFT: "left", MouseButton.RIGHT: "right", MouseButton.MIDDLE: "middle"}
            self._pyautogui.dragTo(x2, y2, duration=duration, button=btn_map.get(button, "left"))
            return True
        except Exception as e:
            logger.debug(f"pyautogui mouse_drag error: {e}")
            return False

    def scroll(self, clicks: int, x: int = 0, y: int = 0) -> bool:
        if not self._available:
            return False
        try:
            if x or y:
                self._pyautogui.moveTo(x, y)
            self._pyautogui.scroll(clicks)
            return True
        except Exception as e:
            logger.debug(f"pyautogui scroll error: {e}")
            return False

    def get_mouse_position(self) -> Tuple[int, int]:
        if not self._available:
            return (0, 0)
        try:
            return self._pyautogui.position()
        except Exception:
            return (0, 0)


class KeyboardMacros:
    """
    Keyboard and mouse automation manager.

    Features:
    - Multiple backend support (ydotool, xdotool, pyautogui)
    - Key/mouse actions
    - Macro recording and playback
    - Hotkey registration
    - Text input with Unicode
    """

    def __init__(self, backend: InputBackend = InputBackend.AUTO):
        self._backend: Optional[InputBackendBase] = None
        self._backend_name = ""
        self._init_backend(backend)

        # Macro storage
        self._macros: Dict[str, Macro] = {}

        # Recording
        self._recording = False
        self._recorded_actions: List[MacroAction] = []
        self._last_event_time: float = 0
        self._record_hook: Optional[threading.Thread] = None
        self._stop_record = threading.Event()

        # Hotkeys
        self._hotkeys: Dict[str, Callable] = {}
        self._hotkey_thread: Optional[threading.Thread] = None
        self._stop_hotkeys = threading.Event()

    def _init_backend(self, backend: InputBackend):
        """Initialize input backend."""
        if backend != InputBackend.AUTO:
            backends = [backend]
        else:
            system = platform.system().lower()
            if system == "linux":
                if os.environ.get("WAYLAND_DISPLAY"):
                    backends = [InputBackend.YDOTOOL, InputBackend.XDOTOOL, InputBackend.PYAUTOGUI]
                else:
                    backends = [InputBackend.XDOTOOL, InputBackend.YDOTOOL, InputBackend.PYAUTOGUI]
            elif system == "windows":
                backends = [InputBackend.PYAUTOGUI]
            elif system == "darwin":
                backends = [InputBackend.PYAUTOGUI]
            else:
                backends = [InputBackend.PYAUTOGUI]

        backend_classes = {
            InputBackend.YDOTOOL: YDotoolBackend,
            InputBackend.XDOTOOL: XDotoolBackend,
            InputBackend.PYAUTOGUI: PyAutoGUIBackend,
        }

        for b in backends:
            if b in backend_classes:
                try:
                    instance = backend_classes[b]()
                    if instance._available:
                        self._backend = instance
                        self._backend_name = b.value
                        logger.info(f"KeyboardMacros using backend: {self._backend_name}")
                        return
                except Exception as e:
                    logger.debug(f"Backend {b.value} failed: {e}")

        raise RuntimeError("No input backend available")

    @property
    def backend_name(self) -> str:
        return self._backend_name

    # === Basic Actions ===

    def key_down(self, key: Union[str, Key]) -> bool:
        """Press and hold key."""
        if self._backend:
            return self._backend.key_down(key)
        return False

    def key_up(self, key: Union[str, Key]) -> bool:
        """Release key."""
        if self._backend:
            return self._backend.key_up(key)
        return False

    def key_press(self, key: Union[str, Key], presses: int = 1, interval: float = 0.0) -> bool:
        """Press and release key."""
        if self._backend:
            return self._backend.key_press(key, presses, interval)
        return False

    def type_text(self, text: str, interval: float = 0.0) -> bool:
        """Type text."""
        if self._backend:
            return self._backend.type_text(text, interval)
        return False

    def hotkey(self, *keys: Union[str, Key]) -> bool:
        """Press key combination."""
        if self._backend:
            return self._backend.hotkey(*keys)
        return False

    # === Mouse Actions ===

    def mouse_move(self, x: int, y: int, duration: float = 0.0) -> bool:
        """Move mouse to position."""
        if self._backend:
            return self._backend.mouse_move(x, y, duration)
        return False

    def mouse_click(self, x: int, y: int, button: MouseButton = MouseButton.LEFT,
                    clicks: int = 1, interval: float = 0.0) -> bool:
        """Click at position."""
        if self._backend:
            return self._backend.mouse_click(x, y, button, clicks, interval)
        return False

    def mouse_down(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        """Press mouse button."""
        if self._backend:
            return self._backend.mouse_down(x, y, button)
        return False

    def mouse_up(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        """Release mouse button."""
        if self._backend:
            return self._backend.mouse_up(x, y, button)
        return False

    def mouse_drag(self, x1: int, y1: int, x2: int, y2: int,
                   button: MouseButton = MouseButton.LEFT, duration: float = 0.5) -> bool:
        """Drag from start to end."""
        if self._backend:
            return self._backend.mouse_drag(x1, y1, x2, y2, button, duration)
        return False

    def scroll(self, clicks: int, x: int = 0, y: int = 0) -> bool:
        """Scroll wheel."""
        if self._backend:
            return self._backend.scroll(clicks, x, y)
        return False

    def get_mouse_position(self) -> Tuple[int, int]:
        """Get current mouse position."""
        if self._backend:
            return self._backend.get_mouse_position()
        return (0, 0)

    # === Macros ===

    def create_macro(self, name: str, description: str = "") -> Macro:
        """Create a new macro."""
        macro = Macro(name=name, description=description)
        self._macros[name] = macro
        return macro

    def add_action(self, macro_name: str, action: MacroAction) -> bool:
        """Add action to macro."""
        macro = self._macros.get(macro_name)
        if macro:
            macro.actions.append(action)
            return True
        return False

    def run_macro(self, macro_name: str, repeat: int = 1, delay: float = 0.0) -> bool:
        """Execute a macro."""
        macro = self._macros.get(macro_name)
        if not macro:
            logger.warning(f"Macro not found: {macro_name}")
            return False

        for _ in range(repeat):
            for action in macro.actions:
                self._execute_action(action)
                if action.delay > 0:
                    time.sleep(action.delay)
            if delay > 0 and _ < repeat - 1:
                time.sleep(delay)
        return True

    def _execute_action(self, action: MacroAction) -> bool:
        """Execute a single macro action."""
        params = action.params

        if action.type == "key_down":
            return self.key_down(params.get("key"))
        elif action.type == "key_up":
            return self.key_up(params.get("key"))
        elif action.type == "key_press":
            return self.key_press(
                params.get("key"),
                params.get("presses", 1),
                params.get("interval", 0.0)
            )
        elif action.type == "type":
            return self.type_text(params.get("text", ""), params.get("interval", 0.0))
        elif action.type == "hotkey":
            keys = params.get("keys", [])
            return self.hotkey(*keys)
        elif action.type == "mouse_move":
            return self.mouse_move(params.get("x", 0), params.get("y", 0), params.get("duration", 0.0))
        elif action.type == "mouse_click":
            return self.mouse_click(
                params.get("x", 0), params.get("y", 0),
                MouseButton(params.get("button", "left")),
                params.get("clicks", 1),
                params.get("interval", 0.0)
            )
        elif action.type == "mouse_down":
            return self.mouse_down(params.get("x", 0), params.get("y", 0),
                                   MouseButton(params.get("button", "left")))
        elif action.type == "mouse_up":
            return self.mouse_up(params.get("x", 0), params.get("y", 0),
                                 MouseButton(params.get("button", "left")))
        elif action.type == "mouse_drag":
            return self.mouse_drag(
                params.get("x1", 0), params.get("y1", 0),
                params.get("x2", 0), params.get("y2", 0),
                MouseButton(params.get("button", "left")),
                params.get("duration", 0.5)
            )
        elif action.type == "scroll":
            return self.scroll(params.get("clicks", 0), params.get("x", 0), params.get("y", 0))
        elif action.type == "wait":
            time.sleep(params.get("duration", 0.0))
            return True

        return False

    def save_macro(self, macro_name: str, filepath: Union[str, Path]) -> bool:
        """Save macro to file."""
        macro = self._macros.get(macro_name)
        if not macro:
            return False

        try:
            with open(filepath, 'w') as f:
                json.dump(macro.to_dict(), f, indent=2)
            return True
        except Exception as e:
            logger.error(f"Save macro error: {e}")
            return False

    def load_macro(self, filepath: Union[str, Path]) -> Optional[Macro]:
        """Load macro from file."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            macro = Macro.from_dict(data)
            self._macros[macro.name] = macro
            return macro
        except Exception as e:
            logger.error(f"Load macro error: {e}")
            return None

    def list_macros(self) -> List[str]:
        """List available macros."""
        return list(self._macros.keys())

    def delete_macro(self, macro_name: str) -> bool:
        """Delete a macro."""
        if macro_name in self._macros:
            del self._macros[macro_name]
            return True
        return False

    # === Recording ===

    def start_recording(self) -> bool:
        """Start recording macro actions."""
        if self._recording:
            return False

        self._recording = True
        self._recorded_actions = []
        self._last_event_time = time.time()
        self._stop_record.clear()

        # Note: Actual event capture requires platform-specific hooks
        # This is a placeholder for manual action addition during recording
        logger.info("Recording started (use record_action to add actions)")
        return True

    def record_action(self, action: MacroAction):
        """Record an action during recording session."""
        if not self._recording:
            return

        now = time.time()
        delay = now - self._last_event_time
        action.delay = delay
        self._recorded_actions.append(action)
        self._last_event_time = now

    def stop_recording(self, macro_name: str, description: str = "") -> Optional[Macro]:
        """Stop recording and save as macro."""
        if not self._recording:
            return None

        self._recording = False
        macro = Macro(name=macro_name, description=description, actions=self._recorded_actions)
        self._macros[macro_name] = macro
        logger.info(f"Recorded macro '{macro_name}' with {len(self._recorded_actions)} actions")
        return macro

    # === Convenience Methods ===

    def press(self, key: Union[str, Key]) -> bool:
        """Press and release a key."""
        return self.key_press(key)

    def hold(self, key: Union[str, Key], duration: float) -> bool:
        """Hold a key for duration."""
        self.key_down(key)
        time.sleep(duration)
        self.key_up(key)
        return True

    def combo(self, *keys: Union[str, Key]) -> bool:
        """Press key combination."""
        return self.hotkey(*keys)

    def click(self, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        """Click at position."""
        return self.mouse_click(x, y, button)

    def right_click(self, x: int, y: int) -> bool:
        """Right click at position."""
        return self.mouse_click(x, y, MouseButton.RIGHT)

    def double_click(self, x: int, y: int) -> bool:
        """Double click at position."""
        return self.mouse_click(x, y, clicks=2)

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        """Drag from start to end."""
        return self.mouse_drag(x1, y1, x2, y2)

    def move(self, x: int, y: int) -> bool:
        """Move mouse."""
        return self.mouse_move(x, y)

    def write(self, text: str, interval: float = 0.01) -> bool:
        """Type text."""
        return self.type_text(text, interval)

    # Common shortcuts
    def copy(self) -> bool:
        return self.hotkey(Key.CTRL, 'c')

    def paste(self) -> bool:
        return self.hotkey(Key.CTRL, 'v')

    def cut(self) -> bool:
        return self.hotkey(Key.CTRL, 'x')

    def select_all(self) -> bool:
        return self.hotkey(Key.CTRL, 'a')

    def undo(self) -> bool:
        return self.hotkey(Key.CTRL, 'z')

    def redo(self) -> bool:
        return self.hotkey(Key.CTRL, Key.SHIFT, 'z')

    def save(self) -> bool:
        return self.hotkey(Key.CTRL, 's')

    def find(self) -> bool:
        return self.hotkey(Key.CTRL, 'f')

    def new_tab(self) -> bool:
        return self.hotkey(Key.CTRL, 't')

    def close_tab(self) -> bool:
        return self.hotkey(Key.CTRL, 'w')

    def switch_tab(self, index: int) -> bool:
        if 1 <= index <= 8:
            return self.hotkey(Key.CTRL, str(index))
        elif index == 9:
            return self.hotkey(Key.CTRL, '9')
        return False

    def alt_tab(self) -> bool:
        return self.hotkey(Key.ALT, Key.TAB)

    def win_d(self) -> bool:
        return self.hotkey(Key.SUPER, 'd')

    def screenshot(self) -> bool:
        return self.hotkey(Key.SUPER, Key.SHIFT, 's')


# Convenience functions
def get_keyboard_macros(backend: InputBackend = InputBackend.AUTO) -> KeyboardMacros:
    """Get KeyboardMacros instance."""
    return KeyboardMacros(backend)


def press_key(key: Union[str, Key]) -> bool:
    """Quick key press."""
    return get_keyboard_macros().press(key)


def type_text(text: str) -> bool:
    """Quick text typing."""
    return get_keyboard_macros().write(text)


def click_mouse(x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
    """Quick mouse click."""
    return get_keyboard_macros().click(x, y, button)


def hotkey(*keys: Union[str, Key]) -> bool:
    """Quick hotkey."""
    return get_keyboard_macros().hotkey(*keys)