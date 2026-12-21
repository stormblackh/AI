"""
P35-T4: Systemd Inhibit
systemd-inhibit --what=sleep --who=ai-agent --why="long task"
Hold during exec, release on done
"""

import subprocess
import os
import signal
import threading
import time
import atexit
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from contextlib import contextmanager
import logging

logger = logging.getLogger(__name__)


@dataclass
class InhibitHandle:
    """Represents an active systemd inhibit lock."""
    fd: int
    pid: int
    what: str
    who: str
    why: str
    mode: str
    acquired_at: float
    process: subprocess.Popen


class SystemdInhibit:
    """
    Manage systemd inhibit locks to prevent sleep/shutdown during long tasks.
    
    Features:
    - Acquire inhibit locks (sleep, shutdown, idle, handle-power-key, handle-suspend-key, handle-hibernate-key, handle-lid-switch)
    - Automatic release on context exit or process termination
    - Thread-safe handle tracking
    - Cleanup on exit via atexit
    """
    
    # Valid inhibit "what" values
    VALID_WHAT = {
        "sleep",           # Prevent system sleep/suspend
        "shutdown",        # Prevent system shutdown/reboot
        "idle",            # Prevent idle detection
        "handle-power-key",     # Inhibit power key handling
        "handle-suspend-key",   # Inhibit suspend key handling
        "handle-hibernate-key", # Inhibit hibernate key handling
        "handle-lid-switch",    # Inhibit lid switch handling
    }
    
    # Valid modes
    VALID_MODES = {"block", "delay"}
    
    def __init__(self):
        self._handles: Dict[int, InhibitHandle] = {}
        self._lock = threading.RLock()
        self._systemd_available = self._check_systemd()
        
        # Register cleanup on exit
        atexit.register(self.release_all)
    
    def _check_systemd(self) -> bool:
        """Check if systemd-inhibit is available."""
        try:
            result = subprocess.run(
                ["systemd-inhibit", "--help"],
                capture_output=True,
                timeout=2
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
    
    def is_available(self) -> bool:
        """Check if systemd inhibit is available."""
        return self._systemd_available
    
    def acquire(
        self,
        what: str = "sleep",
        who: str = "ai-agent",
        why: str = "long-running task",
        mode: str = "block"
    ) -> Optional[InhibitHandle]:
        """
        Acquire a systemd inhibit lock.
        
        Args:
            what: What to inhibit (sleep, shutdown, idle, handle-power-key, etc.)
            who: Who is requesting the lock
            why: Reason for the lock
            mode: "block" (indefinite) or "delay" (brief delay only)
            
        Returns:
            InhibitHandle if successful, None if systemd not available or error
        """
        if not self._systemd_available:
            logger.warning("systemd-inhibit not available")
            return None
        
        if what not in self.VALID_WHAT:
            raise ValueError(f"Invalid 'what': {what}. Valid: {self.VALID_WHAT}")
        
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid 'mode': {mode}. Valid: {self.VALID_MODES}")
        
        # Build command: systemd-inhibit --what=... --who=... --why=... --mode=... sleep infinity
        cmd = [
            "systemd-inhibit",
            f"--what={what}",
            f"--who={who}",
            f"--why={why}",
            f"--mode={mode}",
            "sleep", "infinity"
        ]
        
        try:
            # Start the inhibit process
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True  # Detach from parent
            )
            
            # Give it a moment to acquire the lock
            time.sleep(0.1)
            
            # Check if process is still running (lock acquired)
            if proc.poll() is not None:
                logger.error(f"systemd-inhibit failed to acquire lock: {what}")
                return None
            
            # Get the file descriptor from /proc/<pid>/fd/
            # systemd-inhibit creates an fd that we can track
            fd = self._get_inhibit_fd(proc.pid)
            
            handle = InhibitHandle(
                fd=fd or -1,
                pid=proc.pid,
                what=what,
                who=who,
                why=why,
                mode=mode,
                acquired_at=time.time(),
                process=proc
            )
            
            with self._lock:
                self._handles[proc.pid] = handle
            
            logger.info(f"Acquired systemd inhibit: {what} (pid={proc.pid}, fd={fd})")
            return handle
            
        except Exception as e:
            logger.error(f"Failed to acquire systemd inhibit: {e}")
            return None
    
    def _get_inhibit_fd(self, pid: int) -> Optional[int]:
        """Get the inhibit file descriptor from /proc/pid/fd/."""
        try:
            fd_path = f"/proc/{pid}/fd"
            if not os.path.exists(fd_path):
                return None
            
            for fd_str in os.listdir(fd_path):
                try:
                    target = os.readlink(os.path.join(fd_path, fd_str))
                    if "systemd-inhibit" in target or "inhibit" in target:
                        return int(fd_str)
                except (OSError, ValueError):
                    continue
        except Exception:
            pass
        return None
    
    def release(self, handle: InhibitHandle) -> bool:
        """
        Release an inhibit lock.
        
        Args:
            handle: InhibitHandle returned from acquire()
            
        Returns:
            True if released successfully
        """
        with self._lock:
            if handle.pid not in self._handles:
                return False
            
            try:
                # Terminate the sleep infinity process
                handle.process.terminate()
                try:
                    handle.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    handle.process.kill()
                    handle.process.wait()
                
                del self._handles[handle.pid]
                logger.info(f"Released systemd inhibit: {handle.what} (pid={handle.pid})")
                return True
                
            except Exception as e:
                logger.error(f"Failed to release inhibit: {e}")
                return False
    
    def release_by_pid(self, pid: int) -> bool:
        """Release inhibit lock by PID."""
        with self._lock:
            handle = self._handles.get(pid)
            if handle:
                return self.release(handle)
            return False
    
    def release_all(self) -> int:
        """Release all held inhibit locks."""
        with self._lock:
            pids = list(self._handles.keys())
        
        count = 0
        for pid in pids:
            if self.release_by_pid(pid):
                count += 1
        
        return count
    
    def get_active_handles(self) -> List[InhibitHandle]:
        """Get list of currently active inhibit handles."""
        with self._lock:
            # Clean up any dead processes
            active = {}
            for pid, handle in self._handles.items():
                if handle.process.poll() is None:
                    active[pid] = handle
                else:
                    logger.debug(f"Cleaning up dead inhibit process: {pid}")
            self._handles = active
            return list(active.values())
    
    def is_held(self, what: Optional[str] = None) -> bool:
        """Check if any inhibit lock is held (optionally for specific 'what')."""
        handles = self.get_active_handles()
        if what:
            return any(h.what == what for h in handles)
        return len(handles) > 0
    
    @contextmanager
    def inhibit(
        self,
        what: str = "sleep",
        who: str = "ai-agent",
        why: str = "long-running task",
        mode: str = "block"
    ):
        """
        Context manager for automatic inhibit acquire/release.
        
        Usage:
            with inhibit.inhibit(what="sleep", why="training model"):
                # long task here
                pass
            # automatically released
        """
        handle = self.acquire(what, who, why, mode)
        try:
            yield handle
        finally:
            if handle:
                self.release(handle)
    
    def run_with_inhibit(
        self,
        func: callable,
        what: str = "sleep",
        who: str = "ai-agent",
        why: str = "long-running task",
        mode: str = "block",
        *args,
        **kwargs
    ) -> Any:
        """
        Run a function with inhibit lock held.
        
        Args:
            func: Function to run
            what, who, why, mode: Inhibit parameters
            *args, **kwargs: Arguments to pass to func
            
        Returns:
            Return value of func
        """
        with self.inhibit(what, who, why, mode):
            return func(*args, **kwargs)


# Global instance for convenience
_global_inhibit: Optional[SystemdInhibit] = None
_global_lock = threading.Lock()


def get_inhibit_manager() -> SystemdInhibit:
    """Get global SystemdInhibit instance (singleton)."""
    global _global_inhibit
    with _global_lock:
        if _global_inhibit is None:
            _global_inhibit = SystemdInhibit()
        return _global_inhibit


def acquire_inhibit(
    what: str = "sleep",
    who: str = "ai-agent",
    why: str = "long-running task",
    mode: str = "block"
) -> Optional[InhibitHandle]:
    """Convenience function to acquire inhibit using global manager."""
    return get_inhibit_manager().acquire(what, who, why, mode)


def release_inhibit(handle: InhibitHandle) -> bool:
    """Convenience function to release inhibit using global manager."""
    return get_inhibit_manager().release(handle)


@contextmanager
def inhibit_context(
    what: str = "sleep",
    who: str = "ai-agent",
    why: str = "long-running task",
    mode: str = "block"
):
    """Convenience context manager using global manager."""
    with get_inhibit_manager().inhibit(what, who, why, mode) as handle:
        yield handle


if __name__ == "__main__":
    # Demo
    logging.basicConfig(level=logging.INFO)
    
    inhibit = SystemdInhibit()
    
    if not inhibit.is_available():
        print("systemd-inhibit not available on this system")
    else:
        print("systemd-inhibit available")
        
        # Test acquire/release
        handle = inhibit.acquire(what="sleep", why="demo task")
        if handle:
            print(f"Acquired: pid={handle.pid}, what={handle.what}")
            time.sleep(1)
            inhibit.release(handle)
            print("Released")
        
        # Test context manager
        print("Testing context manager...")
        with inhibit.inhibit(what="idle", why="context manager demo"):
            print("Inside context - inhibit held")
            time.sleep(0.5)
        print("Outside context - inhibit released")
        
        # Test run_with_inhibit
        def long_task():
            print("Running long task with inhibit...")
            time.sleep(0.5)
            return "done"
        
        result = inhibit.run_with_inhibit(long_task, what="shutdown", why="critical task")
        print(f"Task result: {result}")