"""
P16-T1: Async PTY Session Management

Provides asynchronous pseudo-terminal session handling using ptyprocess and asyncio.
Supports spawn, read/write, resize, signal, and exit code retrieval.
"""

import asyncio
import os
import signal
import shlex
from typing import Optional, List, Union, Callable, Awaitable
from dataclasses import dataclass, field
from pathlib import Path

import ptyprocess


@dataclass
class PTYProcess:
    """Wrapper for ptyprocess.PtyProcess with async helpers."""
    process: ptyprocess.PtyProcess
    pid: int
    cmd: List[str]
    _read_task: Optional[asyncio.Task] = field(default=None, repr=False)
    _read_callback: Optional[Callable[[bytes], Awaitable[None]]] = field(default=None, repr=False)
    _closed: bool = field(default=False, repr=False)

    async def read(self, n: int = 1024) -> bytes:
        """Read up to n bytes from the PTY."""
        if self._closed:
            return b""
        try:
            loop = asyncio.get_event_loop()
            data = await loop.run_in_executor(None, self.process.read, n)
            return data
        except EOFError:
            self._closed = True
            return b""
        except OSError:
            self._closed = True
            return b""

    async def write(self, data: Union[bytes, str]) -> int:
        """Write data to the PTY."""
        if self._closed:
            raise RuntimeError("PTY is closed")
        if isinstance(data, str):
            data = data.encode()
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.process.write, data)

    def write_blocking(self, data: Union[bytes, str]) -> int:
        """Write data to the PTY (blocking)."""
        if self._closed:
            raise RuntimeError("PTY is closed")
        if isinstance(data, str):
            data = data.encode()
        return self.process.write(data)

    async def resize(self, cols: int, rows: int) -> None:
        """Resize the PTY window."""
        if self._closed:
            raise RuntimeError("PTY is closed")
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.process.setwinsize, rows, cols)

    async def send_signal(self, sig: int) -> None:
        """Send a signal to the process."""
        if self._closed:
            return
        try:
            os.kill(self.pid, sig)
        except ProcessLookupError:
            self._closed = True

    async def terminate(self) -> None:
        """Terminate the process gracefully (SIGTERM)."""
        await self.send_signal(signal.SIGTERM)

    async def kill(self) -> None:
        """Force kill the process (SIGKILL)."""
        await self.send_signal(signal.SIGKILL)

    async def wait(self) -> int:
        """Wait for process to exit and return exit code."""
        if self._closed:
            return self.process.exitstatus or -1
        loop = asyncio.get_event_loop()
        exit_code = await loop.run_in_executor(None, self.process.wait)
        self._closed = True
        return exit_code

    @property
    def exit_code(self) -> Optional[int]:
        """Get exit code if process has exited."""
        return self.process.exitstatus

    @property
    def is_alive(self) -> bool:
        """Check if process is still running."""
        if self._closed:
            return False
        return self.process.isalive()

    def close(self) -> None:
        """Close the PTY."""
        if not self._closed:
            self._closed = True
            try:
                self.process.close()
            except Exception:
                pass


class PTYShell:
    """
    Async PTY Shell manager.

    Provides high-level API for spawning and managing PTY sessions.
    """

    def __init__(self, default_cols: int = 80, default_rows: int = 24):
        self.default_cols = default_cols
        self.default_rows = default_rows
        self._sessions: dict[str, PTYProcess] = {}
        self._lock = asyncio.Lock()

    async def run(
        self,
        cmd: Union[str, List[str]],
        name: Optional[str] = None,
        cwd: Optional[Union[str, Path]] = None,
        env: Optional[dict] = None,
        cols: Optional[int] = None,
        rows: Optional[int] = None,
        read_callback: Optional[Callable[[bytes], Awaitable[None]]] = None,
    ) -> PTYProcess:
        """
        Spawn a new PTY session.

        Args:
            cmd: Command to run (string or list of args)
            name: Optional session name for tracking
            cwd: Working directory
            env: Environment variables
            cols: Terminal columns
            rows: Terminal rows
            read_callback: Optional async callback for streaming output

        Returns:
            PTYProcess instance
        """
        if isinstance(cmd, str):
            cmd_list = shlex.split(cmd)
        else:
            cmd_list = cmd

        if not cmd_list:
            raise ValueError("Empty command")

        # Prepare environment
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)

        # Spawn PTY
        cols = cols or self.default_cols
        rows = rows or self.default_rows

        loop = asyncio.get_event_loop()
        pty_proc = await loop.run_in_executor(
            None,
            lambda: ptyprocess.PtyProcess.spawn(
                cmd_list,
                cwd=str(cwd) if cwd else None,
                env=proc_env,
                dimensions=(rows, cols),
            ),
        )

        session = PTYProcess(
            process=pty_proc,
            pid=pty_proc.pid,
            cmd=cmd_list,
            _read_callback=read_callback,
        )

        # Generate session name if not provided
        if name is None:
            name = f"session_{len(self._sessions)}"

        async with self._lock:
            self._sessions[name] = session

        # Start read loop if callback provided
        if read_callback:
            session._read_task = asyncio.create_task(self._read_loop(session, name))

        return session

    async def _read_loop(self, session: PTYProcess, name: str) -> None:
        """Background task to read output and call callback."""
        try:
            while session.is_alive:
                data = await session.read(4096)
                if not data:
                    break
                if session._read_callback:
                    await session._read_callback(data)
        except Exception:
            pass
        finally:
            async with self._lock:
                if name in self._sessions:
                    del self._sessions[name]

    async def write(self, name: str, data: Union[bytes, str]) -> int:
        """Write to a named session."""
        async with self._lock:
            session = self._sessions.get(name)
        if not session:
            raise KeyError(f"Session '{name}' not found")
        return await session.write(data)

    async def read(self, name: str, n: int = 1024) -> bytes:
        """Read from a named session."""
        async with self._lock:
            session = self._sessions.get(name)
        if not session:
            raise KeyError(f"Session '{name}' not found")
        return await session.read(n)

    async def resize(self, name: str, cols: int, rows: int) -> None:
        """Resize a named session."""
        async with self._lock:
            session = self._sessions.get(name)
        if not session:
            raise KeyError(f"Session '{name}' not found")
        await session.resize(cols, rows)

    async def send_signal(self, name: str, sig: int) -> None:
        """Send signal to a named session."""
        async with self._lock:
            session = self._sessions.get(name)
        if not session:
            raise KeyError(f"Session '{name}' not found")
        await session.send_signal(sig)

    async def terminate(self, name: str) -> None:
        """Terminate a named session gracefully."""
        async with self._lock:
            session = self._sessions.get(name)
        if not session:
            raise KeyError(f"Session '{name}' not found")
        await session.terminate()

    async def kill(self, name: str) -> None:
        """Force kill a named session."""
        async with self._lock:
            session = self._sessions.get(name)
        if not session:
            raise KeyError(f"Session '{name}' not found")
        await session.kill()

    async def wait(self, name: str) -> int:
        """Wait for session to exit and return exit code."""
        async with self._lock:
            session = self._sessions.get(name)
        if not session:
            raise KeyError(f"Session '{name}' not found")
        return await session.wait()

    def get_session(self, name: str) -> Optional[PTYProcess]:
        """Get session by name (sync)."""
        return self._sessions.get(name)

    def list_sessions(self) -> List[str]:
        """List all active session names."""
        return list(self._sessions.keys())

    async def close_session(self, name: str) -> None:
        """Close and remove a session."""
        async with self._lock:
            session = self._sessions.pop(name, None)
        if session:
            if session._read_task:
                session._read_task.cancel()
                try:
                    await session._read_task
                except asyncio.CancelledError:
                    pass
            session.close()

    async def close_all(self) -> None:
        """Close all sessions."""
        names = list(self._sessions.keys())
        for name in names:
            await self.close_session(name)

    @property
    def active_count(self) -> int:
        """Number of active sessions."""
        return len(self._sessions)


# Convenience functions
async def run_command(
    cmd: Union[str, List[str]],
    cwd: Optional[Union[str, Path]] = None,
    env: Optional[dict] = None,
    timeout: Optional[float] = None,
) -> tuple[int, bytes, bytes]:
    """
    Run a command in a PTY and return (exit_code, stdout, stderr).

    Note: PTY combines stdout/stderr, so stderr will be empty.
    """
    shell = PTYShell()
    session = await shell.run(cmd, cwd=cwd, env=env)

    stdout_chunks = []

    async def collect_output(data: bytes):
        stdout_chunks.append(data)

    session._read_callback = collect_output
    session._read_task = asyncio.create_task(shell._read_loop(session, "temp"))

    try:
        if timeout:
            exit_code = await asyncio.wait_for(session.wait(), timeout=timeout)
        else:
            exit_code = await session.wait()
    except asyncio.TimeoutError:
        await session.kill()
        exit_code = -1

    stdout = b"".join(stdout_chunks)
    return exit_code, stdout, b""