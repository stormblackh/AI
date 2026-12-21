"""
P16-T5: Native Notifications

Provides cross-platform desktop notifications with actions, persistence, and grouping.
Supports:
- Linux: notify2/libnotify (DBus), notify-send
- Windows: win10toast, plyer, or PowerShell
- macOS: pync, osascript, or rumps
- Cross-platform: plyer as fallback
"""

import os
import sys
import platform
import subprocess
import threading
import time
import logging
import uuid
from typing import Optional, List, Dict, Any, Callable, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from abc import ABC, abstractmethod

logger = logging.getLogger("notifications")


class NotificationUrgency(Enum):
    """Notification urgency levels."""
    LOW = "low"
    NORMAL = "normal"
    CRITICAL = "critical"


class NotificationCategory(Enum):
    """Notification categories for grouping."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    SUCCESS = "success"
    PROGRESS = "progress"
    SYSTEM = "system"
    CUSTOM = "custom"


@dataclass
class NotificationAction:
    """Notification action/button."""
    id: str
    label: str
    callback: Optional[Callable[[], None]] = None
    dismiss_on_click: bool = True


@dataclass
class Notification:
    """Notification data structure."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    title: str = ""
    message: str = ""
    urgency: NotificationUrgency = NotificationUrgency.NORMAL
    category: NotificationCategory = NotificationCategory.INFO
    icon: Optional[str] = None
    actions: List[NotificationAction] = field(default_factory=list)
    timeout: Optional[int] = None  # milliseconds, None = default
    persistent: bool = False
    group: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class NotificationBackend(ABC):
    """Abstract notification backend."""

    @abstractmethod
    def send(self, notification: Notification) -> bool:
        """Send notification."""
        pass

    @abstractmethod
    def close(self, notification_id: str) -> bool:
        """Close notification by ID."""
        pass

    @abstractmethod
    def close_all(self) -> bool:
        """Close all notifications."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if backend is available."""
        pass


class Notify2Backend(NotificationBackend):
    """Linux notifications using notify2 (libnotify via DBus)."""

    def __init__(self):
        self._notify2 = None
        self._notifications: Dict[str, Any] = {}
        self._init_notify2()

    def _init_notify2(self):
        try:
            import notify2
            self._notify2 = notify2
            notify2.init("os-control")
            self._available = True
        except ImportError:
            logger.debug("notify2 not available")
            self._available = False
        except Exception as e:
            logger.debug(f"notify2 init failed: {e}")
            self._available = False

    def is_available(self) -> bool:
        return self._available

    def send(self, notification: Notification) -> bool:
        if not self._available:
            return False

        try:
            n = self._notify2.Notification(
                notification.title,
                notification.message,
                notification.icon or ""
            )

            # Set urgency
            urgency_map = {
                NotificationUrgency.LOW: self._notify2.URGENCY_LOW,
                NotificationUrgency.NORMAL: self._notify2.URGENCY_NORMAL,
                NotificationUrgency.CRITICAL: self._notify2.URGENCY_CRITICAL,
            }
            n.set_urgency(urgency_map.get(notification.urgency, self._notify2.URGENCY_NORMAL))

            # Set timeout
            if notification.timeout is not None:
                n.set_timeout(notification.timeout)

            # Add actions (limited support in libnotify)
            for action in notification.actions:
                n.add_action(action.id, action.label)

            # Connect action callback
            if notification.actions:
                def action_callback(n, action_key):
                    for act in notification.actions:
                        if act.id == action_key and act.callback:
                            act.callback()
                n.connect("action", action_callback)

            # Connect closed callback
            def closed_callback(n):
                self._notifications.pop(notification.id, None)
            n.connect("closed", closed_callback)

            n.show()
            self._notifications[notification.id] = n
            return True

        except Exception as e:
            logger.error(f"notify2 send error: {e}")
            return False

    def close(self, notification_id: str) -> bool:
        if not self._available:
            return False
        n = self._notifications.pop(notification_id, None)
        if n:
            try:
                n.close()
                return True
            except Exception:
                pass
        return False

    def close_all(self) -> bool:
        if not self._available:
            return False
        for n in self._notifications.values():
            try:
                n.close()
            except Exception:
                pass
        self._notifications.clear()
        return True


class NotifySendBackend(NotificationBackend):
    """Linux notifications using notify-send command."""

    def __init__(self):
        self._available = self._check_available()

    def _check_available(self) -> bool:
        return os.system("which notify-send >/dev/null 2>&1") == 0

    def is_available(self) -> bool:
        return self._available

    def send(self, notification: Notification) -> bool:
        if not self._available:
            return False

        try:
            cmd = ["notify-send"]

            # Urgency
            cmd.extend(["-u", notification.urgency.value])

            # Timeout
            if notification.timeout is not None:
                cmd.extend(["-t", str(notification.timeout)])

            # Icon
            if notification.icon:
                cmd.extend(["-i", notification.icon])

            # Category/hint
            if notification.category != NotificationCategory.INFO:
                cmd.extend(["-h", f"string:category:{notification.category.value}"])

            # Title and message
            cmd.append(notification.title)
            cmd.append(notification.message)

            # Actions not supported by notify-send
            # Persistent: use large timeout
            if notification.persistent:
                cmd.extend(["-t", "0"])

            subprocess.run(cmd, check=True, timeout=5)
            return True

        except Exception as e:
            logger.error(f"notify-send error: {e}")
            return False

    def close(self, notification_id: str) -> bool:
        # notify-send doesn't support closing specific notifications
        return False

    def close_all(self) -> bool:
        # Can't close all notify-send notifications
        return False


class WindowsBackend(NotificationBackend):
    """Windows notifications using win10toast or PowerShell."""

    def __init__(self):
        self._toast = None
        self._use_powershell = False
        self._init_backend()

    def _init_backend(self):
        try:
            from win10toast import ToastNotifier
            self._toast = ToastNotifier()
            self._available = True
        except ImportError:
            # Fallback to PowerShell
            self._use_powershell = True
            self._available = True

    def is_available(self) -> bool:
        return self._available

    def send(self, notification: Notification) -> bool:
        if self._use_powershell:
            return self._send_powershell(notification)
        else:
            return self._send_win10toast(notification)

    def _send_win10toast(self, notification: Notification) -> bool:
        try:
            duration = notification.timeout / 1000 if notification.timeout else 10
            self._toast.show_toast(
                notification.title,
                notification.message,
                duration=duration,
                icon_path=notification.icon,
                threaded=True
            )
            return True
        except Exception as e:
            logger.error(f"win10toast error: {e}")
            return False

    def _send_powershell(self, notification: Notification) -> bool:
        try:
            # PowerShell script for toast notification
            script = f"""
            [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
            [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null

            $template = @"
            <toast>
                <visual>
                    <binding template="ToastGeneric">
                        <text>{notification.title}</text>
                        <text>{notification.message}</text>
                    </binding>
                </visual>
            </toast>
"@

            $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
            $xml.LoadXml($template)
            $toast = New-Object Windows.UI.Notifications.ToastNotification $xml
            [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("os-control").Show($toast)
            """
            subprocess.run(["powershell", "-Command", script], check=True, timeout=10)
            return True
        except Exception as e:
            logger.error(f"PowerShell notification error: {e}")
            return False

    def close(self, notification_id: str) -> bool:
        # Windows toast notifications auto-dismiss
        return True

    def close_all(self) -> bool:
        return True


class MacOSBackend(NotificationBackend):
    """macOS notifications using osascript or pync."""

    def __init__(self):
        self._pync = None
        self._init_backend()

    def _init_backend(self):
        try:
            import pync
            self._pync = pync
            self._available = True
        except ImportError:
            # osascript is always available on macOS
            self._available = platform.system() == "Darwin"

    def is_available(self) -> bool:
        return self._available

    def send(self, notification: Notification) -> bool:
        if self._pync:
            return self._send_pync(notification)
        else:
            return self._send_osascript(notification)

    def _send_pync(self, notification: Notification) -> bool:
        try:
            self._pync.notify(
                notification.message,
                title=notification.title,
                appIcon=notification.icon,
                contentImage=notification.icon,
            )
            return True
        except Exception as e:
            logger.error(f"pync error: {e}")
            return False

    def _send_osascript(self, notification: Notification) -> bool:
        try:
            # Escape quotes
            title = notification.title.replace('"', '\\"')
            message = notification.message.replace('"', '\\"')

            script = f'display notification "{message}" with title "{title}"'
            if notification.icon:
                script += f' subtitle "{notification.icon}"'

            if notification.urgency == NotificationUrgency.CRITICAL:
                script += ' sound name "Sosumi"'

            subprocess.run(["osascript", "-e", script], check=True, timeout=5)
            return True
        except Exception as e:
            logger.error(f"osascript error: {e}")
            return False

    def close(self, notification_id: str) -> bool:
        # macOS notifications auto-dismiss
        return True

    def close_all(self) -> bool:
        return True


class PlyerBackend(NotificationBackend):
    """Cross-platform notifications using plyer."""

    def __init__(self):
        self._plyer = None
        self._init_backend()

    def _init_backend(self):
        try:
            from plyer import notification
            self._plyer = notification
            self._available = True
        except ImportError:
            logger.debug("plyer not available")
            self._available = False

    def is_available(self) -> bool:
        return self._available

    def send(self, notification: Notification) -> bool:
        if not self._available:
            return False

        try:
            self._plyer.notify(
                title=notification.title,
                message=notification.message,
                app_name="os-control",
                app_icon=notification.icon,
                timeout=notification.timeout / 1000 if notification.timeout else 10,
            )
            return True
        except Exception as e:
            logger.error(f"plyer error: {e}")
            return False

    def close(self, notification_id: str) -> bool:
        return True

    def close_all(self) -> bool:
        return True


class NotificationManager:
    """
    Cross-platform notification manager.

    Features:
    - Multiple backend support with auto-fallback
    - Notification actions with callbacks
    - Persistent notifications
    - Grouping and categorization
    - History tracking
    """

    def __init__(
        self,
        app_name: str = "os-control",
        backend: Optional[str] = None,
        default_timeout: int = 5000,
        max_history: int = 100,
    ):
        """
        Initialize notification manager.

        Args:
            app_name: Application name for notifications
            backend: Force specific backend ('notify2', 'notify-send', 'win10toast',
                     'pync', 'osascript', 'plyer', 'auto')
            default_timeout: Default timeout in milliseconds
            max_history: Maximum notification history size
        """
        self.app_name = app_name
        self.default_timeout = default_timeout
        self.max_history = max_history
        self._history: List[Notification] = []
        self._callbacks: Dict[str, List[Callable]] = {
            "sent": [],
            "closed": [],
            "action": [],
        }
        self._lock = threading.RLock()

        # Initialize backends in priority order
        self._backends: List[NotificationBackend] = []
        self._init_backends(backend)

        if not self._backends:
            logger.warning("No notification backends available")

    def _init_backends(self, backend: Optional[str]):
        """Initialize notification backends."""
        system = platform.system().lower()

        if backend and backend != "auto":
            backend = backend.lower()
            backends_to_try = [backend]
        else:
            # Auto-detect priority order
            if system == "linux":
                backends_to_try = ["notify2", "notify-send", "plyer"]
            elif system == "windows":
                backends_to_try = ["win10toast", "plyer"]
            elif system == "darwin":
                backends_to_try = ["pync", "osascript", "plyer"]
            else:
                backends_to_try = ["plyer"]

        backend_classes = {
            "notify2": Notify2Backend,
            "notify-send": NotifySendBackend,
            "win10toast": WindowsBackend,
            "pync": MacOSBackend,
            "osascript": MacOSBackend,
            "plyer": PlyerBackend,
        }

        for b in backends_to_try:
            if b in backend_classes:
                try:
                    instance = backend_classes[b]()
                    if instance.is_available():
                        self._backends.append(instance)
                        logger.info(f"Notification backend loaded: {b}")
                        break  # Use first available
                except Exception as e:
                    logger.debug(f"Backend {b} failed: {e}")

    @property
    def active_backend(self) -> Optional[NotificationBackend]:
        """Get active backend."""
        return self._backends[0] if self._backends else None

    def notify(
        self,
        title: str,
        message: str,
        urgency: NotificationUrgency = NotificationUrgency.NORMAL,
        category: NotificationCategory = NotificationCategory.INFO,
        icon: Optional[str] = None,
        actions: Optional[List[NotificationAction]] = None,
        timeout: Optional[int] = None,
        persistent: bool = False,
        group: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Send a notification.

        Args:
            title: Notification title
            message: Notification message
            urgency: Urgency level
            category: Category for grouping
            icon: Icon path or name
            actions: List of actions
            timeout: Timeout in milliseconds
            persistent: Keep notification until dismissed
            group: Group identifier
            metadata: Additional metadata

        Returns:
            Notification ID or None if failed
        """
        notification = Notification(
            title=title,
            message=message,
            urgency=urgency,
            category=category,
            icon=icon,
            actions=actions or [],
            timeout=timeout or self.default_timeout,
            persistent=persistent,
            group=group,
            metadata=metadata or {},
        )

        if not self._backends:
            logger.warning("No notification backend available")
            return None

        # Try backends in order
        for backend in self._backends:
            if backend.send(notification):
                with self._lock:
                    self._history.append(notification)
                    if len(self._history) > self.max_history:
                        self._history.pop(0)

                # Trigger callbacks
                for cb in self._callbacks["sent"]:
                    try:
                        cb(notification)
                    except Exception as e:
                        logger.debug(f"Sent callback error: {e}")

                return notification.id

        logger.error("All notification backends failed")
        return None

    def close(self, notification_id: str) -> bool:
        """Close a specific notification."""
        for backend in self._backends:
            if backend.close(notification_id):
                with self._lock:
                    # Find and trigger closed callbacks
                    for n in self._history:
                        if n.id == notification_id:
                            for cb in self._callbacks["closed"]:
                                try:
                                    cb(n)
                                except Exception:
                                    pass
                            break
                return True
        return False

    def close_all(self) -> bool:
        """Close all notifications."""
        success = True
        for backend in self._backends:
            if not backend.close_all():
                success = False
        return success

    def close_group(self, group: str) -> int:
        """Close all notifications in a group."""
        closed = 0
        with self._lock:
            for n in self._history:
                if n.group == group:
                    if self.close(n.id):
                        closed += 1
        return closed

    def get_history(self, limit: Optional[int] = None, group: Optional[str] = None,
                    category: Optional[NotificationCategory] = None) -> List[Notification]:
        """Get notification history."""
        with self._lock:
            history = list(self._history)

        if group:
            history = [n for n in history if n.group == group]
        if category:
            history = [n for n in history if n.category == category]
        if limit:
            history = history[-limit:]

        return history

    def clear_history(self) -> None:
        """Clear notification history."""
        with self._lock:
            self._history.clear()

    def on_sent(self, callback: Callable[[Notification], None]) -> Callable[[], None]:
        """Register callback for sent notifications."""
        self._callbacks["sent"].append(callback)

        def unregister():
            if callback in self._callbacks["sent"]:
                self._callbacks["sent"].remove(callback)
        return unregister

    def on_closed(self, callback: Callable[[Notification], None]) -> Callable[[], None]:
        """Register callback for closed notifications."""
        self._callbacks["closed"].append(callback)

        def unregister():
            if callback in self._callbacks["closed"]:
                self._callbacks["closed"].remove(callback)
        return unregister

    def on_action(self, callback: Callable[[Notification, str], None]) -> Callable[[], None]:
        """Register callback for action clicks."""
        self._callbacks["action"].append(callback)

        def unregister():
            if callback in self._callbacks["action"]:
                self._callbacks["action"].remove(callback)
        return unregister

    # Convenience methods
    def info(self, title: str, message: str, **kwargs) -> Optional[str]:
        """Send info notification."""
        return self.notify(title, message, category=NotificationCategory.INFO, **kwargs)

    def warning(self, title: str, message: str, **kwargs) -> Optional[str]:
        """Send warning notification."""
        return self.notify(title, message, category=NotificationCategory.WARNING,
                          urgency=NotificationUrgency.NORMAL, **kwargs)

    def error(self, title: str, message: str, **kwargs) -> Optional[str]:
        """Send error notification."""
        return self.notify(title, message, category=NotificationCategory.ERROR,
                          urgency=NotificationUrgency.CRITICAL, **kwargs)

    def success(self, title: str, message: str, **kwargs) -> Optional[str]:
        """Send success notification."""
        return self.notify(title, message, category=NotificationCategory.SUCCESS, **kwargs)

    def progress(self, title: str, message: str, **kwargs) -> Optional[str]:
        """Send progress notification."""
        return self.notify(title, message, category=NotificationCategory.PROGRESS,
                          persistent=True, **kwargs)


# Convenience functions
_default_manager: Optional[NotificationManager] = None


def get_notification_manager(**kwargs) -> NotificationManager:
    """Get or create default notification manager."""
    global _default_manager
    if _default_manager is None:
        _default_manager = NotificationManager(**kwargs)
    return _default_manager


def notify(title: str, message: str, **kwargs) -> Optional[str]:
    """Send notification using default manager."""
    return get_notification_manager().notify(title, message, **kwargs)


def notify_info(title: str, message: str, **kwargs) -> Optional[str]:
    """Send info notification using default manager."""
    return get_notification_manager().info(title, message, **kwargs)


def notify_warning(title: str, message: str, **kwargs) -> Optional[str]:
    """Send warning notification using default manager."""
    return get_notification_manager().warning(title, message, **kwargs)


def notify_error(title: str, message: str, **kwargs) -> Optional[str]:
    """Send error notification using default manager."""
    return get_notification_manager().error(title, message, **kwargs)


def notify_success(title: str, message: str, **kwargs) -> Optional[str]:
    """Send success notification using default manager."""
    return get_notification_manager().success(title, message, **kwargs)