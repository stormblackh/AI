"""
Kill Switch - Panic button for emergency shutdown.
Integrates with P36-T1 for systemd cgroup kill, network isolation, disk flush.
"""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional


class KillSwitchState(Enum):
    """Kill switch states."""
    ARMED = "armed"
    ACTIVATED = "activated"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    DISARMED = "disarmed"


class KillMethod(Enum):
    """Kill methods available."""
    SIGKILL_TREE = "sigkill_tree"
    SYSTEMD_CGROUP = "systemd_cgroup"
    NETWORK_ISOLATE = "network_isolate"
    DISK_FLUSH = "disk_flush"
    CUSTOM = "custom"


@dataclass
class CleanupAction:
    """Registered cleanup function."""
    name: str
    func: Callable[[], None]
    priority: int = 0  # Higher priority runs first
    timeout: float = 5.0


@dataclass
class KillSwitchStatus:
    """Kill switch status information."""
    state: KillSwitchState
    activated_at: Optional[str] = None
    completed_at: Optional[str] = None
    methods_executed: list[KillMethod] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cleanup_results: dict[str, bool] = field(default_factory=dict)


class KillSwitch:
    """
    Emergency kill switch with panic button functionality.
    
    Features:
    - Hotkey activation (SIGUSR1 by default)
    - Process tree SIGKILL
    - Systemd cgroup kill
    - Network isolation
    - Disk flush/sync
    - Registered cleanup callbacks
    - Integration with P36-T1 monitoring
    """

    def __init__(
        self,
        hotkey_signal: int = signal.SIGUSR1,
        enable_hotkey: bool = True,
        cgroup_path: str = "/sys/fs/cgroup",
        network_isolate_cmd: Optional[list[str]] = None,
        disk_sync: bool = True,
    ):
        self.hotkey_signal = hotkey_signal
        self.enable_hotkey = enable_hotkey
        self.cgroup_path = Path(cgroup_path)
        self.network_isolate_cmd = network_isolate_cmd or [
            "iptables", "-A", "OUTPUT", "-j", "DROP"
        ]
        self.disk_sync = disk_sync
        
        self._state = KillSwitchState.ARMED
        self._lock = threading.RLock()
        self._cleanups: list[CleanupAction] = []
        self._activated_at: Optional[datetime] = None
        self._completed_at: Optional[datetime] = None
        self._methods_executed: list[KillMethod] = []
        self._errors: list[str] = []
        self._cleanup_results: dict[str, bool] = {}
        self._original_sigusr1: Optional[Callable] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()

        # Register default cleanup actions
        self.register_cleanup("disk_sync", self._disk_sync, priority=100, timeout=10.0)
        self.register_cleanup("network_isolate", self._network_isolate, priority=90, timeout=5.0)
        self.register_cleanup("cgroup_kill", self._cgroup_kill, priority=80, timeout=10.0)
        self.register_cleanup("sigkill_tree", self._sigkill_tree, priority=70, timeout=5.0)

        if enable_hotkey:
            self._install_hotkey()

        # Register atexit for graceful shutdown
        atexit.register(self._atexit_handler)

    def _install_hotkey(self) -> None:
        """Install signal handler for hotkey activation."""
        try:
            self._original_sigusr1 = signal.signal(self.hotkey_signal, self._signal_handler)
        except (ValueError, OSError):
            # Signal not available on this platform
            pass

    def _signal_handler(self, signum: int, frame: Any) -> None:
        """Signal handler for hotkey activation."""
        self.activate()

    def _atexit_handler(self) -> None:
        """Atexit handler - disarm on normal exit."""
        with self._lock:
            if self._state == KillSwitchState.ARMED:
                self._state = KillSwitchState.DISARMED

    def register_cleanup(
        self,
        name: str,
        func: Callable[[], None],
        priority: int = 0,
        timeout: float = 5.0,
    ) -> None:
        """
        Register a cleanup function to run on activation.
        
        Args:
            name: Unique name for the cleanup
            func: Callable with no arguments
            priority: Higher priority runs first (default 0)
            timeout: Max time to wait for cleanup (seconds)
        """
        with self._lock:
            # Remove existing with same name
            self._cleanups = [c for c in self._cleanups if c.name != name]
            self._cleanups.append(CleanupAction(name, func, priority, timeout))
            # Sort by priority (highest first)
            self._cleanups.sort(key=lambda c: -c.priority)

    def unregister_cleanup(self, name: str) -> bool:
        """Unregister a cleanup function."""
        with self._lock:
            for i, c in enumerate(self._cleanups):
                if c.name == name:
                    self._cleanups.pop(i)
                    return True
            return False

    def activate(self, reason: str = "Manual activation") -> bool:
        """
        Activate the kill switch - panic button.
        
        Args:
            reason: Reason for activation
            
        Returns:
            True if activation started, False if already activated
        """
        with self._lock:
            if self._state in (KillSwitchState.ACTIVATED, KillSwitchState.EXECUTING, KillSwitchState.COMPLETED):
                return False
            
            self._state = KillSwitchState.ACTIVATED
            self._activated_at = datetime.utcnow()
            self._errors = []
            self._methods_executed = []
            self._cleanup_results = {}
            self._shutdown_event.clear()

        # Run in background thread to not block caller
        thread = threading.Thread(target=self._execute_kill, args=(reason,), daemon=True)
        thread.start()
        return True

    def _execute_kill(self, reason: str) -> None:
        """Execute all kill methods and cleanups."""
        with self._lock:
            self._state = KillSwitchState.EXECUTING

        try:
            # Run registered cleanups in priority order
            for cleanup in self._cleanups:
                if self._shutdown_event.is_set():
                    break
                try:
                    success = self._run_with_timeout(cleanup)
                    self._cleanup_results[cleanup.name] = success
                    if success:
                        self._methods_executed.append(KillMethod.CUSTOM)
                except Exception as e:
                    self._errors.append(f"Cleanup '{cleanup.name}' failed: {e}")
                    self._cleanup_results[cleanup.name] = False

        finally:
            with self._lock:
                self._completed_at = datetime.utcnow()
                if self._errors and not any(self._cleanup_results.values()):
                    self._state = KillSwitchState.FAILED
                else:
                    self._state = KillSwitchState.COMPLETED

    def _run_with_timeout(self, cleanup: CleanupAction) -> bool:
        """Run cleanup with timeout."""
        result = [False]
        exception = [None]
        
        def target():
            try:
                cleanup.func()
                result[0] = True
            except Exception as e:
                exception[0] = e
        
        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(timeout=cleanup.timeout)
        
        if thread.is_alive():
            self._errors.append(f"Cleanup '{cleanup.name}' timed out after {cleanup.timeout}s")
            return False
        
        if exception[0]:
            raise exception[0]
        
        return result[0]

    def _sigkill_tree(self) -> None:
        """Send SIGKILL to entire process tree."""
        try:
            # Get all child processes
            result = subprocess.run(
                ["pgrep", "-P", str(os.getpid())],
                capture_output=True,
                text=True,
            )
            pids = [int(p) for p in result.stdout.strip().split() if p.isdigit()]
            pids.append(os.getpid())
            
            # Send SIGTERM first, then SIGKILL
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            
            time.sleep(0.5)
            
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                    
            self._methods_executed.append(KillMethod.SIGKILL_TREE)
        except Exception as e:
            self._errors.append(f"SIGKILL tree failed: {e}")
            raise

    def _cgroup_kill(self) -> None:
        """Kill processes via systemd cgroup."""
        try:
            # Find our cgroup
            cgroup_file = Path(f"/proc/{os.getpid()}/cgroup")
            if not cgroup_file.exists():
                return
                
            cgroup_content = cgroup_file.read_text()
            # Parse cgroup path
            for line in cgroup_content.strip().split('\n'):
                parts = line.split(':')
                if len(parts) >= 3:
                    cgroup_rel = parts[2]
                    cgroup_full = self.cgroup_path / cgroup_rel.lstrip('/')
                    if cgroup_full.exists():
                        # Write to cgroup.kill or use systemd-run
                        kill_file = cgroup_full / "cgroup.kill"
                        if kill_file.exists():
                            kill_file.write_text("1")
                        else:
                            # Try systemd-cgls and systemd-cgtop approach
                            subprocess.run(
                                ["systemd-cgls", "--no-pager", str(cgroup_full)],
                                capture_output=True,
                            )
                        self._methods_executed.append(KillMethod.SYSTEMD_CGROUP)
                        break
        except Exception as e:
            self._errors.append(f"Cgroup kill failed: {e}")

    def _network_isolate(self) -> None:
        """Isolate network - block all outgoing connections."""
        try:
            # Check if we have root/iptables access
            result = subprocess.run(
                ["iptables", "--version"],
                capture_output=True,
            )
            if result.returncode != 0:
                # Try with nftables
                result = subprocess.run(
                    ["nft", "add", "rule", "ip", "filter", "output", "drop"],
                    capture_output=True,
                )
                if result.returncode == 0:
                    self._methods_executed.append(KillMethod.NETWORK_ISOLATE)
                    return
                raise PermissionError("No iptables/nftables access")
            
            # Add DROP rule for OUTPUT chain
            subprocess.run(
                self.network_isolate_cmd,
                capture_output=True,
                check=False,
            )
            self._methods_executed.append(KillMethod.NETWORK_ISOLATE)
        except Exception as e:
            self._errors.append(f"Network isolate failed: {e}")

    def _disk_sync(self) -> None:
        """Flush disk buffers."""
        try:
            if self.disk_sync:
                os.sync()
                # Also try to flush specific mounts
                subprocess.run(["sync"], capture_output=True)
            self._methods_executed.append(KillMethod.DISK_FLUSH)
        except Exception as e:
            self._errors.append(f"Disk sync failed: {e}")

    def status(self) -> KillSwitchStatus:
        """Get current kill switch status."""
        with self._lock:
            return KillSwitchStatus(
                state=self._state,
                activated_at=self._activated_at.isoformat() + "Z" if self._activated_at else None,
                completed_at=self._completed_at.isoformat() + "Z" if self._completed_at else None,
                methods_executed=self._methods_executed.copy(),
                errors=self._errors.copy(),
                cleanup_results=self._cleanup_results.copy(),
            )

    def is_armed(self) -> bool:
        """Check if kill switch is armed."""
        with self._lock:
            return self._state == KillSwitchState.ARMED

    def is_activated(self) -> bool:
        """Check if kill switch has been activated."""
        with self._lock:
            return self._state in (
                KillSwitchState.ACTIVATED,
                KillSwitchState.EXECUTING,
                KillSwitchState.COMPLETED,
                KillSwitchState.FAILED,
            )

    def disarm(self) -> bool:
        """
        Disarm the kill switch (only if not activated).
        
        Returns:
            True if disarmed, False if already activated
        """
        with self._lock:
            if self._state != KillSwitchState.ARMED:
                return False
            self._state = KillSwitchState.DISARMED
            return True

    def rearm(self) -> bool:
        """
        Rearm the kill switch (only if disarmed or completed).
        
        Returns:
            True if rearmed, False otherwise
        """
        with self._lock:
            if self._state not in (KillSwitchState.DISARMED, KillSwitchState.COMPLETED, KillSwitchState.FAILED):
                return False
            self._state = KillSwitchState.ARMED
            self._activated_at = None
            self._completed_at = None
            self._methods_executed = []
            self._errors = []
            self._cleanup_results = {}
            return True

    def wait_for_completion(self, timeout: Optional[float] = None) -> bool:
        """
        Wait for kill switch execution to complete.
        
        Args:
            timeout: Max time to wait (seconds), None for infinite
            
        Returns:
            True if completed, False if timeout
        """
        start = time.time()
        while True:
            with self._lock:
                if self._state in (KillSwitchState.COMPLETED, KillSwitchState.FAILED):
                    return True
            if timeout and (time.time() - start) >= timeout:
                return False
            time.sleep(0.1)

    def trigger_hotkey(self) -> None:
        """Programmatically trigger the hotkey (for testing)."""
        self._signal_handler(self.hotkey_signal, None)

    def __enter__(self) -> "KillSwitch":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disarm()


# Global singleton for easy access
_global_kill_switch: Optional[KillSwitch] = None
_global_lock = threading.Lock()


def get_kill_switch(**kwargs) -> KillSwitch:
    """Get or create global kill switch instance."""
    global _global_kill_switch
    with _global_lock:
        if _global_kill_switch is None:
            _global_kill_switch = KillSwitch(**kwargs)
        return _global_kill_switch


def activate_kill_switch(reason: str = "Global activation") -> bool:
    """Activate global kill switch."""
    return get_kill_switch().activate(reason)


def kill_switch_status() -> KillSwitchStatus:
    """Get global kill switch status."""
    return get_kill_switch().status()


def register_global_cleanup(name: str, func: Callable[[], None], priority: int = 0, timeout: float = 5.0) -> None:
    """Register cleanup on global kill switch."""
    get_kill_switch().register_cleanup(name, func, priority, timeout)