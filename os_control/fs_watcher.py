"""
P16-T7: File System Watcher

Provides cross-platform file system monitoring using:
- Linux: inotify (via watchdog or pyinotify)
- macOS: fsevents (via watchdog)
- Windows: ReadDirectoryChangesW (via watchdog)
- Fallback: polling

Features:
- Recursive directory watching
- Event filtering (patterns, ignore patterns)
- Debouncing
- Structured events (created, modified, deleted, moved)
"""

import os
import sys
import platform
import time
import threading
import logging
import fnmatch
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Set, Pattern, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from collections import deque
from abc import ABC, abstractmethod

logger = logging.getLogger("fs_watcher")


class EventType(Enum):
    """File system event types."""
    CREATED = "created"
    MODIFIED = "modified"
    DELETED = "deleted"
    MOVED = "moved"
    ATTRIBUTES = "attributes"  # permissions, ownership, etc.


@dataclass
class FileEvent:
    """File system event."""
    type: EventType
    path: Path
    dest_path: Optional[Path] = None  # For moved events
    is_directory: bool = False
    timestamp: datetime = field(default_factory=datetime.now)
    size: Optional[int] = None


class WatchBackend(ABC):
    """Abstract file system watch backend."""

    @abstractmethod
    def start(self) -> bool:
        """Start watching."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stop watching."""
        pass

    @abstractmethod
    def add_watch(self, path: Path, recursive: bool) -> bool:
        """Add a path to watch."""
        pass

    @abstractmethod
    def remove_watch(self, path: Path) -> bool:
        """Remove a path from watching."""
        pass

    @abstractmethod
    def is_running(self) -> bool:
        """Check if watcher is running."""
        pass


class WatchdogBackend(WatchBackend):
    """File system watcher using watchdog library."""

    def __init__(self, event_queue: 'threading.Queue'):
        self._event_queue = event_queue
        self._observer = None
        self._watches: Dict[str, Any] = {}
        self._running = False
        self._init_watchdog()

    def _init_watchdog(self):
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler, FileSystemEvent

            class EventHandler(FileSystemEventHandler):
                def __init__(self, queue):
                    self.queue = queue

                def on_any_event(self, event: FileSystemEvent):
                    # Convert watchdog event to our format
                    event_type_map = {
                        'created': EventType.CREATED,
                        'modified': EventType.MODIFIED,
                        'deleted': EventType.DELETED,
                        'moved': EventType.MOVED,
                    }
                    etype = event_type_map.get(event.event_type)
                    if etype:
                        fs_event = FileEvent(
                            type=etype,
                            path=Path(event.src_path),
                            dest_path=Path(event.dest_path) if hasattr(event, 'dest_path') and event.dest_path else None,
                            is_directory=event.is_directory,
                        )
                        self.queue.put(fs_event)

            self._EventHandler = EventHandler
            self._Observer = Observer
            self._available = True
        except ImportError:
            self._available = False
            logger.debug("watchdog not available")

    def is_available(self) -> bool:
        return self._available

    def start(self) -> bool:
        if not self._available or self._running:
            return False

        try:
            self._observer = self._Observer()
            self._observer.start()
            self._running = True
            return True
        except Exception as e:
            logger.error(f"Watchdog start error: {e}")
            return False

    def stop(self) -> None:
        if self._observer and self._running:
            self._observer.stop()
            self._observer.join(timeout=5.0)
            self._running = False

    def add_watch(self, path: Path, recursive: bool) -> bool:
        if not self._available or not self._running:
            return False

        try:
            path_str = str(path.resolve())
            handler = self._EventHandler(self._event_queue)
            watch = self._observer.schedule(handler, path_str, recursive=recursive)
            self._watches[path_str] = watch
            return True
        except Exception as e:
            logger.error(f"Watchdog add_watch error: {e}")
            return False

    def remove_watch(self, path: Path) -> bool:
        if not self._observer:
            return False

        try:
            path_str = str(path.resolve())
            watch = self._watches.pop(path_str, None)
            if watch:
                self._observer.unschedule(watch)
                return True
        except Exception as e:
            logger.error(f"Watchdog remove_watch error: {e}")
        return False

    def is_running(self) -> bool:
        return self._running


class PollingBackend(WatchBackend):
    """Fallback polling-based file watcher."""

    def __init__(self, event_queue: 'threading.Queue', poll_interval: float = 1.0):
        self._event_queue = event_queue
        self._poll_interval = poll_interval
        self._watches: Dict[str, Dict] = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self) -> bool:
        if self._running:
            return False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        self._running = True
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        self._running = False

    def add_watch(self, path: Path, recursive: bool) -> bool:
        path_str = str(path.resolve())
        if path_str in self._watches:
            return True

        # Snapshot initial state
        state = self._snapshot(path, recursive)
        self._watches[path_str] = {
            'path': path,
            'recursive': recursive,
            'state': state,
        }
        return True

    def remove_watch(self, path: Path) -> bool:
        path_str = str(path.resolve())
        if path_str in self._watches:
            del self._watches[path_str]
            return True
        return False

    def is_running(self) -> bool:
        return self._running

    def _snapshot(self, path: Path, recursive: bool) -> Dict[str, Dict]:
        """Create snapshot of directory state."""
        state = {}
        try:
            if recursive:
                for root, dirs, files in os.walk(path):
                    for name in dirs + files:
                        full = Path(root) / name
                        try:
                            stat = full.stat()
                            state[str(full)] = {
                                'mtime': stat.st_mtime,
                                'size': stat.st_size,
                                'is_dir': full.is_dir(),
                            }
                        except OSError:
                            pass
            else:
                for entry in path.iterdir():
                    try:
                        stat = entry.stat()
                        state[str(entry)] = {
                            'mtime': stat.st_mtime,
                            'size': stat.st_size,
                            'is_dir': entry.is_dir(),
                        }
                    except OSError:
                        pass
        except OSError:
            pass
        return state

    def _poll_loop(self):
        while not self._stop_event.is_set():
            for watch_info in list(self._watches.values()):
                self._check_watch(watch_info)
            self._stop_event.wait(self._poll_interval)

    def _check_watch(self, watch_info: Dict):
        path = watch_info['path']
        recursive = watch_info['recursive']
        old_state = watch_info['state']

        new_state = self._snapshot(path, recursive)

        # Detect changes
        all_paths = set(old_state.keys()) | set(new_state.keys())
        for p in all_paths:
            old = old_state.get(p)
            new = new_state.get(p)

            if old is None and new is not None:
                # Created
                self._event_queue.put(FileEvent(
                    type=EventType.CREATED,
                    path=Path(p),
                    is_directory=new['is_dir'],
                    size=new['size'],
                ))
            elif old is not None and new is None:
                # Deleted
                self._event_queue.put(FileEvent(
                    type=EventType.DELETED,
                    path=Path(p),
                    is_directory=old['is_dir'],
                ))
            elif old and new and old['mtime'] != new['mtime']:
                # Modified
                self._event_queue.put(FileEvent(
                    type=EventType.MODIFIED,
                    path=Path(p),
                    is_directory=new['is_dir'],
                    size=new['size'],
                ))

        watch_info['state'] = new_state


class FSWatcher:
    """
    File system watcher with cross-platform support.

    Features:
    - Recursive directory watching
    - Event filtering (include/exclude patterns)
    - Debouncing
    - Multiple watch paths
    - Callback-based event handling
    """

    def __init__(
        self,
        debounce_ms: int = 50,
        poll_interval: float = 1.0,
        backend: Optional[str] = None,
    ):
        """
        Initialize file watcher.

        Args:
            debounce_ms: Debounce time in milliseconds
            poll_interval: Polling interval for fallback backend
            backend: Force backend ('watchdog', 'polling', 'auto')
        """
        import queue
        self._event_queue: 'queue.Queue[FileEvent]' = queue.Queue()
        self._debounce_ms = debounce_ms
        self._poll_interval = poll_interval

        # Watch configuration
        self._watches: Dict[str, Dict] = {}  # path -> {recursive, patterns, ignore_patterns}
        self._callbacks: List[Callable[[FileEvent], None]] = []

        # Pattern matching
        self._include_patterns: List[Pattern] = []
        self._exclude_patterns: List[Pattern] = []

        # Backend
        self._backend: Optional[WatchBackend] = None
        self._init_backend(backend)

        # Processing
        self._process_thread: Optional[threading.Thread] = None
        self._stop_process = threading.Event()
        self._pending_events: Dict[str, FileEvent] = {}
        self._debounce_timers: Dict[str, threading.Timer] = {}

    def _init_backend(self, backend: Optional[str]):
        """Initialize watch backend."""
        if backend and backend != "auto":
            backends = [backend]
        else:
            # Prefer watchdog
            backends = ["watchdog", "polling"]

        for b in backends:
            if b == "watchdog":
                backend_instance = WatchdogBackend(self._event_queue)
                if backend_instance.is_available():
                    self._backend = backend_instance
                    logger.info("FSWatcher using watchdog backend")
                    return
            elif b == "polling":
                self._backend = PollingBackend(self._event_queue, self._poll_interval)
                logger.info("FSWatcher using polling backend")
                return

        raise RuntimeError("No file watcher backend available")

    def add_watch(
        self,
        path: Union[str, Path],
        recursive: bool = True,
        patterns: Optional[List[str]] = None,
        ignore_patterns: Optional[List[str]] = None,
    ) -> bool:
        """
        Add a directory to watch.

        Args:
            path: Directory path
            recursive: Watch recursively
            patterns: Include patterns (fnmatch)
            ignore_patterns: Exclude patterns (fnmatch)

        Returns:
            True if watch added
        """
        path = Path(path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        path_str = str(path)
        if path_str in self._watches:
            logger.warning(f"Already watching: {path_str}")
            return False

        # Compile patterns
        include_compiled = [re.compile(fnmatch.translate(p)) for p in (patterns or [])]
        exclude_compiled = [re.compile(fnmatch.translate(p)) for p in (ignore_patterns or [])]

        self._watches[path_str] = {
            'path': path,
            'recursive': recursive,
            'patterns': patterns or [],
            'ignore_patterns': ignore_patterns or [],
            'include_compiled': include_compiled,
            'exclude_compiled': exclude_compiled,
        }

        if self._backend:
            return self._backend.add_watch(path, recursive)
        return False

    def remove_watch(self, path: Union[str, Path]) -> bool:
        """Remove a watch."""
        path_str = str(Path(path).resolve())
        if path_str not in self._watches:
            return False

        del self._watches[path_str]
        if self._backend:
            return self._backend.remove_watch(Path(path_str))
        return False

    def _match_patterns(self, path: Path, watch_info: Dict) -> bool:
        """Check if path matches watch patterns."""
        path_str = str(path)

        # Check exclude patterns first
        for pattern in watch_info['exclude_compiled']:
            if pattern.match(path_str):
                return False

        # If include patterns specified, must match at least one
        if watch_info['include_compiled']:
            for pattern in watch_info['include_compiled']:
                if pattern.match(path_str):
                    return True
            return False

        return True

    def _debounce_event(self, event: FileEvent):
        """Debounce events for same path."""
        key = f"{event.type.value}:{event.path}"

        # Cancel existing timer
        if key in self._debounce_timers:
            self._debounce_timers[key].cancel()

        # Store pending event
        self._pending_events[key] = event

        # Schedule debounced callback
        def emit():
            with self._lock:
                pending = self._pending_events.pop(key, None)
                self._debounce_timers.pop(key, None)
            if pending:
                self._dispatch_event(pending)

        timer = threading.Timer(self._debounce_ms / 1000.0, emit)
        timer.daemon = True
        timer.start()
        self._debounce_timers[key] = timer

    def _dispatch_event(self, event: FileEvent):
        """Dispatch event to callbacks."""
        # Check if event matches any watch patterns
        matched = False
        for watch_info in self._watches.values():
            if self._match_patterns(event.path, watch_info):
                matched = True
                break

        if not matched:
            return

        for callback in self._callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.debug(f"FSWatcher callback error: {e}")

    def _process_loop(self):
        """Process events from queue."""
        while not self._stop_process.is_set():
            try:
                event = self._event_queue.get(timeout=0.1)
                self._debounce_event(event)
            except Exception:
                pass  # Queue empty

    def on_event(self, callback: Callable[[FileEvent], None]) -> Callable[[], None]:
        """
        Register event callback.

        Args:
            callback: Function(event)

        Returns:
            Unregister function
        """
        self._callbacks.append(callback)

        def unregister():
            if callback in self._callbacks:
                self._callbacks.remove(callback)

        return unregister

    def start(self) -> bool:
        """Start watching."""
        if not self._backend:
            return False

        if not self._backend.start():
            return False

        self._stop_process.clear()
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()
        logger.info("FSWatcher started")
        return True

    def stop(self) -> None:
        """Stop watching."""
        self._stop_process.set()
        if self._process_thread:
            self._process_thread.join(timeout=2.0)

        # Cancel pending debounce timers
        for timer in self._debounce_timers.values():
            timer.cancel()
        self._debounce_timers.clear()
        self._pending_events.clear()

        if self._backend:
            self._backend.stop()
        logger.info("FSWatcher stopped")

    def get_watches(self) -> List[Dict]:
        """Get list of active watches."""
        return [
            {
                'path': info['path'],
                'recursive': info['recursive'],
                'patterns': info['patterns'],
                'ignore_patterns': info['ignore_patterns'],
            }
            for info in self._watches.values()
        ]

    def wait_for_event(self, timeout: Optional[float] = None) -> Optional[FileEvent]:
        """Wait for next event (blocking)."""
        try:
            return self._event_queue.get(timeout=timeout)
        except Exception:
            return None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


import re


# Convenience functions
def watch_path(
    path: Union[str, Path],
    callback: Callable[[FileEvent], None],
    recursive: bool = True,
    patterns: Optional[List[str]] = None,
    ignore_patterns: Optional[List[str]] = None,
    debounce_ms: int = 50,
) -> FSWatcher:
    """
    Convenience function to watch a path.

    Args:
        path: Directory to watch
        callback: Event callback
        recursive: Watch recursively
        patterns: Include patterns
        ignore_patterns: Exclude patterns
        debounce_ms: Debounce time

    Returns:
        FSWatcher instance (call .stop() to stop)
    """
    watcher = FSWatcher(debounce_ms=debounce_ms)
    watcher.add_watch(path, recursive, patterns, ignore_patterns)
    watcher.on_event(callback)
    watcher.start()
    return watcher


async def async_watch(
    path: Union[str, Path],
    callback: Callable[[FileEvent], Any],
    recursive: bool = True,
    patterns: Optional[List[str]] = None,
    ignore_patterns: Optional[List[str]] = None,
    debounce_ms: int = 50,
):
    """
    Async file watcher (requires asyncio).
    """
    import asyncio
    watcher = FSWatcher(debounce_ms=debounce_ms)
    watcher.add_watch(path, recursive, patterns, ignore_patterns)

    def sync_callback(event):
        asyncio.create_task(callback(event))

    watcher.on_event(sync_callback)
    watcher.start()

    try:
        while True:
            await asyncio.sleep(1)
    finally:
        watcher.stop()