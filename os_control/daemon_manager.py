"""
P16-T2: Background Daemon Management

Provides daemon process management with pidfile, log rotation, and systemd/user service installation.
"""

import os
import sys
import signal
import subprocess
import time
import atexit
import logging
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass, field
from datetime import datetime
import threading
import json

try:
    import systemd.daemon as sd_daemon
    import systemd.journal as sd_journal
    HAS_SYSTEMD = True
except ImportError:
    HAS_SYSTEMD = False

try:
    from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
    HAS_ROTATING_HANDLER = True
except ImportError:
    HAS_ROTATING_HANDLER = False


@dataclass
class DaemonInfo:
    """Information about a managed daemon."""
    name: str
    cmd: List[str]
    pid: Optional[int] = None
    pidfile: Optional[Path] = None
    logfile: Optional[Path] = None
    env: Dict[str, str] = field(default_factory=dict)
    cwd: Optional[Path] = None
    started_at: Optional[datetime] = None
    status: str = "stopped"  # stopped, starting, running, stopping, failed
    exit_code: Optional[int] = None
    restart_count: int = 0
    max_restarts: int = 3
    restart_delay: float = 5.0


class DaemonManager:
    """
    Background daemon manager with pidfile, log rotation, and systemd integration.

    Features:
    - Start/stop/restart daemons
    - PID file management
    - Log rotation (size and time based)
    - Systemd/user service installation
    - Auto-restart on failure
    - Health checks
    """

    def __init__(
        self,
        base_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
        pid_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize daemon manager.

        Args:
            base_dir: Base directory for daemon data (default: ~/.local/share/daemon_manager)
            log_dir: Log directory (default: base_dir/logs)
            pid_dir: PID file directory (default: base_dir/pids)
        """
        if base_dir is None:
            base_dir = Path.home() / ".local" / "share" / "daemon_manager"
        self.base_dir = Path(base_dir)
        self.log_dir = Path(log_dir) if log_dir else self.base_dir / "logs"
        self.pid_dir = Path(pid_dir) if pid_dir else self.base_dir / "pids"

        # Create directories
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.pid_dir.mkdir(parents=True, exist_ok=True)

        self._daemons: Dict[str, DaemonInfo] = {}
        self._processes: Dict[str, subprocess.Popen] = {}
        self._lock = threading.RLock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()

        # Setup logging
        self._logger = logging.getLogger("daemon_manager")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            ))
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)

    def _get_logfile(self, name: str) -> Path:
        """Get log file path for daemon."""
        return self.log_dir / f"{name}.log"

    def _get_pidfile(self, name: str) -> Path:
        """Get PID file path for daemon."""
        return self.pid_dir / f"{name}.pid"

    def _setup_logging(self, name: str, max_bytes: int = 10_000_000, backup_count: int = 5) -> logging.Logger:
        """Setup rotating file logger for daemon."""
        logger = logging.getLogger(f"daemon.{name}")
        logger.setLevel(logging.DEBUG)

        # Remove existing handlers
        for h in logger.handlers[:]:
            logger.removeHandler(h)

        logfile = self._get_logfile(name)
        if HAS_ROTATING_HANDLER:
            handler = RotatingFileHandler(
                logfile,
                maxBytes=max_bytes,
                backupCount=backup_count,
            )
        else:
            handler = logging.FileHandler(logfile)

        handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s"
        ))
        logger.addHandler(handler)
        return logger

    def start(
        self,
        name: str,
        cmd: Union[str, List[str]],
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[Union[str, Path]] = None,
        max_restarts: int = 3,
        restart_delay: float = 5.0,
        detach: bool = True,
        stdout_log: bool = True,
        stderr_log: bool = True,
    ) -> bool:
        """
        Start a daemon.

        Args:
            name: Daemon name (unique identifier)
            cmd: Command to run (string or list)
            env: Environment variables
            cwd: Working directory
            max_restarts: Maximum restart attempts on failure
            restart_delay: Delay between restarts (seconds)
            detach: Run in background (detach from parent)
            stdout_log: Log stdout to file
            stderr_log: Log stderr to file

        Returns:
            True if started successfully
        """
        with self._lock:
            if name in self._daemons and self._daemons[name].status == "running":
                self._logger.warning(f"Daemon '{name}' already running")
                return False

            if isinstance(cmd, str):
                cmd_list = cmd.split()
            else:
                cmd_list = cmd

            if not cmd_list:
                raise ValueError("Empty command")

            # Prepare environment
            proc_env = os.environ.copy()
            if env:
                proc_env.update(env)

            # Setup paths
            pidfile = self._get_pidfile(name)
            logfile = self._get_logfile(name) if stdout_log or stderr_log else None
            cwd_path = Path(cwd) if cwd else None

            # Create daemon info
            info = DaemonInfo(
                name=name,
                cmd=cmd_list,
                pidfile=pidfile,
                logfile=logfile,
                env=env or {},
                cwd=cwd_path,
                max_restarts=max_restarts,
                restart_delay=restart_delay,
            )

            # Setup logging
            logger = self._setup_logging(name) if logfile else None

            # Start process
            try:
                if detach:
                    # Double-fork daemonization
                    proc = self._daemonize(cmd_list, proc_env, cwd_path, logfile, logger)
                else:
                    # Simple subprocess
                    stdout = open(logfile, "a") if logfile and stdout_log else subprocess.DEVNULL
                    stderr = open(logfile, "a") if logfile and stderr_log else subprocess.DEVNULL
                    proc = subprocess.Popen(
                        cmd_list,
                        env=proc_env,
                        cwd=cwd_path,
                        stdout=stdout,
                        stderr=stderr,
                        start_new_session=True,
                    )

                info.pid = proc.pid
                info.started_at = datetime.now()
                info.status = "running"

                # Write PID file
                pidfile.write_text(str(proc.pid))

                # Store
                self._daemons[name] = info
                self._processes[name] = proc

                self._logger.info(f"Started daemon '{name}' (PID: {proc.pid})")
                return True

            except Exception as e:
                info.status = "failed"
                self._logger.error(f"Failed to start daemon '{name}': {e}")
                return False

    def _daemonize(
        self,
        cmd: List[str],
        env: Dict[str, str],
        cwd: Optional[Path],
        logfile: Optional[Path],
        logger: Optional[logging.Logger],
    ) -> subprocess.Popen:
        """Double-fork daemonization for true background process."""
        # First fork
        try:
            pid = os.fork()
            if pid > 0:
                # Parent exits
                os._exit(0)
        except OSError as e:
            raise RuntimeError(f"First fork failed: {e}")

        # Decouple from parent environment
        os.chdir("/")
        os.setsid()
        os.umask(0)

        # Second fork
        try:
            pid = os.fork()
            if pid > 0:
                # First child exits
                os._exit(0)
        except OSError as e:
            raise RuntimeError(f"Second fork failed: {e}")

        # Redirect standard file descriptors
        sys.stdout.flush()
        sys.stderr.flush()

        if logfile:
            with open(logfile, "a") as f:
                os.dup2(f.fileno(), sys.stdout.fileno())
                os.dup2(f.fileno(), sys.stderr.fileno())
        else:
            devnull = os.open(os.devnull, os.O_RDWR)
            os.dup2(devnull, sys.stdin.fileno())
            os.dup2(devnull, sys.stdout.fileno())
            os.dup2(devnull, sys.stderr.fileno())
            os.close(devnull)

        # Execute command
        os.execvpe(cmd[0], cmd, env)
        # If we reach here, exec failed
        os._exit(1)

    def stop(self, name: str, force: bool = False, timeout: float = 10.0) -> bool:
        """
        Stop a daemon.

        Args:
            name: Daemon name
            force: Use SIGKILL after timeout
            timeout: Seconds to wait before force kill

        Returns:
            True if stopped successfully
        """
        with self._lock:
            info = self._daemons.get(name)
            proc = self._processes.get(name)

            if not info or not proc:
                self._logger.warning(f"Daemon '{name}' not found or not running")
                return False

            if info.status != "running":
                return True

            info.status = "stopping"
            pid = info.pid

        try:
            # Send SIGTERM
            os.kill(pid, signal.SIGTERM)

            # Wait for process to exit
            start = time.time()
            while time.time() - start < timeout:
                try:
                    os.kill(pid, 0)  # Check if process exists
                    time.sleep(0.1)
                except OSError:
                    break
            else:
                if force:
                    os.kill(pid, signal.SIGKILL)
                    time.sleep(0.5)

            # Cleanup
            with self._lock:
                info.status = "stopped"
                info.exit_code = proc.poll()
                info.pid = None
                self._processes.pop(name, None)
                pidfile = info.pidfile
                if pidfile and pidfile.exists():
                    pidfile.unlink()

            self._logger.info(f"Stopped daemon '{name}'")
            return True

        except ProcessLookupError:
            # Process already dead
            with self._lock:
                info.status = "stopped"
                info.pid = None
                pidfile = info.pidfile
                if pidfile and pidfile.exists():
                    pidfile.unlink()
            return True
        except Exception as e:
            self._logger.error(f"Error stopping daemon '{name}': {e}")
            with self._lock:
                info.status = "failed"
            return False

    def restart(self, name: str, **kwargs) -> bool:
        """
        Restart a daemon.

        Args:
            name: Daemon name
            **kwargs: Additional arguments passed to start()

        Returns:
            True if restarted successfully
        """
        self.stop(name)
        time.sleep(0.5)
        return self.start(name, **kwargs)

    def status(self, name: str) -> Dict[str, Any]:
        """
        Get daemon status.

        Args:
            name: Daemon name

        Returns:
            Status dictionary
        """
        with self._lock:
            info = self._daemons.get(name)

        if not info:
            return {"name": name, "status": "unknown", "exists": False}

        # Check if process is still alive
        is_alive = False
        if info.pid:
            try:
                os.kill(info.pid, 0)
                is_alive = True
            except OSError:
                is_alive = False

        return {
            "name": name,
            "status": info.status if is_alive else "dead",
            "pid": info.pid,
            "cmd": info.cmd,
            "started_at": info.started_at.isoformat() if info.started_at else None,
            "exit_code": info.exit_code,
            "restart_count": info.restart_count,
            "is_alive": is_alive,
            "pidfile_exists": info.pidfile.exists() if info.pidfile else False,
            "logfile_exists": info.logfile.exists() if info.logfile else False,
        }

    def list_daemons(self) -> List[Dict[str, Any]]:
        """List all managed daemons with their status."""
        with self._lock:
            names = list(self._daemons.keys())
        return [self.status(name) for name in names]

    def get_logs(self, name: str, lines: int = 100) -> List[str]:
        """Get last N lines from daemon log."""
        info = self._daemons.get(name)
        if not info or not info.logfile or not info.logfile.exists():
            return []

        try:
            with open(info.logfile, "r") as f:
                return f.readlines()[-lines:]
        except Exception:
            return []

    def follow_logs(self, name: str, callback: callable) -> threading.Thread:
        """
        Follow daemon logs in real-time.

        Args:
            name: Daemon name
            callback: Function called with each new line

        Returns:
            Thread object (call .stop() to stop)
        """
        info = self._daemons.get(name)
        if not info or not info.logfile:
            raise ValueError(f"No logfile for daemon '{name}'")

        stop_event = threading.Event()

        def tail_log():
            with open(info.logfile, "r") as f:
                f.seek(0, 2)  # Seek to end
                while not stop_event.is_set():
                    line = f.readline()
                    if line:
                        callback(line.rstrip("\n"))
                    else:
                        time.sleep(0.1)

        thread = threading.Thread(target=tail_log, daemon=True)
        thread.stop = stop_event.set
        thread.start()
        return thread

    def install_service(
        self,
        name: str,
        cmd: Union[str, List[str]],
        description: str = "",
        user: bool = True,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[Union[str, Path]] = None,
        restart: str = "on-failure",
        restart_sec: int = 5,
    ) -> Path:
        """
        Install systemd service unit file.

        Args:
            name: Service name
            cmd: Command to run
            description: Service description
            user: Install as user service (default) or system service
            env: Environment variables
            cwd: Working directory
            restart: Restart policy (always, on-failure, on-abnormal, etc.)
            restart_sec: Restart delay in seconds

        Returns:
            Path to installed service file
        """
        if not HAS_SYSTEMD:
            raise RuntimeError("systemd-python not available")

        if isinstance(cmd, str):
            cmd_str = cmd
        else:
            cmd_str = " ".join(shlex.quote(c) for c in cmd)

        # Determine service directory
        if user:
            service_dir = Path.home() / ".config" / "systemd" / "user"
        else:
            service_dir = Path("/etc/systemd/system")

        service_dir.mkdir(parents=True, exist_ok=True)
        service_file = service_dir / f"{name}.service"

        # Build environment lines
        env_lines = []
        if env:
            for k, v in env.items():
                env_lines.append(f"Environment={k}={v}")

        # Build service content
        content = f"""[Unit]
Description={description or name}
After=network.target

[Service]
Type=simple
ExecStart={cmd_str}
WorkingDirectory={cwd or self.base_dir}
Restart={restart}
RestartSec={restart_sec}
StandardOutput=journal
StandardError=journal
{"\n".join(env_lines)}

[Install]
WantedBy=default.target
"""

        service_file.write_text(content)

        # Reload systemd
        subprocess.run(["systemctl", "--user" if user else "", "daemon-reload"], check=False)

        self._logger.info(f"Installed systemd service: {service_file}")
        return service_file

    def enable_service(self, name: str, user: bool = True, now: bool = False) -> bool:
        """Enable and optionally start systemd service."""
        cmd = ["systemctl"]
        if user:
            cmd.append("--user")
        cmd.extend(["enable", name])
        if now:
            cmd.append("--now")
        result = subprocess.run(cmd, capture_output=True)
        return result.returncode == 0

    def disable_service(self, name: str, user: bool = True, now: bool = False) -> bool:
        """Disable and optionally stop systemd service."""
        cmd = ["systemctl"]
        if user:
            cmd.append("--user")
        cmd.extend(["disable", name])
        if now:
            cmd.append("--now")
        result = subprocess.run(cmd, capture_output=True)
        return result.returncode == 0

    def start_service(self, name: str, user: bool = True) -> bool:
        """Start systemd service."""
        cmd = ["systemctl"]
        if user:
            cmd.append("--user")
        cmd.extend(["start", name])
        result = subprocess.run(cmd, capture_output=True)
        return result.returncode == 0

    def stop_service(self, name: str, user: bool = True) -> bool:
        """Stop systemd service."""
        cmd = ["systemctl"]
        if user:
            cmd.append("--user")
        cmd.extend(["stop", name])
        result = subprocess.run(cmd, capture_output=True)
        return result.returncode == 0

    def service_status(self, name: str, user: bool = True) -> Dict[str, Any]:
        """Get systemd service status."""
        cmd = ["systemctl"]
        if user:
            cmd.append("--user")
        cmd.extend(["status", name, "--no-pager", "-l"])
        result = subprocess.run(cmd, capture_output=True, text=True)
        return {
            "name": name,
            "active": result.returncode == 0,
            "output": result.stdout,
            "error": result.stderr,
        }

    def remove_service(self, name: str, user: bool = True) -> bool:
        """Remove systemd service file."""
        if user:
            service_file = Path.home() / ".config" / "systemd" / "user" / f"{name}.service"
        else:
            service_file = Path("/etc/systemd/system") / f"{name}.service"

        if service_file.exists():
            service_file.unlink()
            subprocess.run(["systemctl", "--user" if user else "", "daemon-reload"], check=False)
            return True
        return False

    def _monitor_loop(self):
        """Background monitor for auto-restart."""
        while not self._stop_monitor.is_set():
            with self._lock:
                daemons = list(self._daemons.items())

            for name, info in daemons:
                if info.status == "running" and info.pid:
                    try:
                        os.kill(info.pid, 0)
                    except OSError:
                        # Process died
                        if info.restart_count < info.max_restarts:
                            self._logger.warning(
                                f"Daemon '{name}' died, restarting "
                                f"({info.restart_count + 1}/{info.max_restarts})"
                            )
                            info.restart_count += 1
                            time.sleep(info.restart_delay)
                            # Restart with same params
                            self.start(
                                name,
                                info.cmd,
                                env=info.env,
                                cwd=info.cwd,
                                max_restarts=info.max_restarts,
                                restart_delay=info.restart_delay,
                            )
                        else:
                            self._logger.error(f"Daemon '{name}' exceeded max restarts")
                            info.status = "failed"

            self._stop_monitor.wait(5.0)

    def start_monitor(self):
        """Start background monitor thread for auto-restart."""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return
        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def stop_monitor(self):
        """Stop background monitor thread."""
        self._stop_monitor.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)

    def shutdown(self):
        """Stop all daemons and cleanup."""
        self.stop_monitor()
        for name in list(self._daemons.keys()):
            self.stop(name, force=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()


# Convenience: register atexit handler for cleanup
_default_manager: Optional[DaemonManager] = None


def get_default_manager() -> DaemonManager:
    """Get or create default daemon manager."""
    global _default_manager
    if _default_manager is None:
        _default_manager = DaemonManager()
        atexit.register(_default_manager.shutdown)
    return _default_manager