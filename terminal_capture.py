"""
Terminal Capture: PTY-based terminal session capture with error pattern detection.
Supports asyncio for non-blocking operation.
"""

import os
import sys
import json
import asyncio
import pty
import select
import signal
import struct
import fcntl
import termios
import time
import re
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Callable, Any, AsyncIterator
from pathlib import Path
from enum import Enum
from datetime import datetime
import threading
import queue


class StreamType(Enum):
    STDOUT = "stdout"
    STDERR = "stderr"
    MIXED = "mixed"


@dataclass
class TerminalEvent:
    """Single terminal event (output chunk)."""
    timestamp: float
    stream: StreamType
    data: str
    sequence: int


@dataclass
class ErrorPattern:
    """Error pattern for detection."""
    name: str
    pattern: str
    regex: re.Pattern
    severity: str = "error"  # error, warning, info
    category: str = "general"  # timeout, permission, not_found, syntax, etc.
    description: str = ""


@dataclass
class DetectedError:
    """Detected error in terminal output."""
    pattern_name: str
    match: str
    line: int
    column: int
    severity: str
    category: str
    description: str
    context_before: List[str] = field(default_factory=list)
    context_after: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class TerminalSession:
    """Complete terminal session record."""
    session_id: str
    command: List[str]
    working_dir: str
    env: Dict[str, str]
    start_time: float
    end_time: Optional[float] = None
    exit_code: Optional[int] = None
    events: List[TerminalEvent] = field(default_factory=list)
    errors: List[DetectedError] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_jsonl(self) -> str:
        """Convert to JSONL format (one event per line)."""
        lines = []
        # Session header
        header = {
            "type": "session_start",
            "session_id": self.session_id,
            "command": self.command,
            "working_dir": self.working_dir,
            "env": self.env,
            "start_time": self.start_time,
            "metadata": self.metadata
        }
        lines.append(json.dumps(header))
        
        # Events
        for event in self.events:
            lines.append(json.dumps({
                "type": "output",
                "session_id": self.session_id,
                "timestamp": event.timestamp,
                "stream": event.stream.value,
                "data": event.data,
                "sequence": event.sequence
            }))
        
        # Errors
        for error in self.errors:
            lines.append(json.dumps({
                "type": "error",
                "session_id": self.session_id,
                "timestamp": error.timestamp,
                "pattern_name": error.pattern_name,
                "match": error.match,
                "line": error.line,
                "column": error.column,
                "severity": error.severity,
                "category": error.category,
                "description": error.description,
                "context_before": error.context_before,
                "context_after": error.context_after
            }))
        
        # Session end
        if self.end_time is not None:
            lines.append(json.dumps({
                "type": "session_end",
                "session_id": self.session_id,
                "end_time": self.end_time,
                "exit_code": self.exit_code,
                "duration": self.end_time - self.start_time
            }))
        
        return "\n".join(lines) + "\n"
    
    @classmethod
    def from_jsonl(cls, jsonl_text: str) -> "TerminalSession":
        """Reconstruct session from JSONL."""
        session = None
        events = []
        errors = []
        
        for line in jsonl_text.strip().split("\n"):
            if not line:
                continue
            data = json.loads(line)
            
            if data["type"] == "session_start":
                session = cls(
                    session_id=data["session_id"],
                    command=data["command"],
                    working_dir=data["working_dir"],
                    env=data.get("env", {}),
                    start_time=data["start_time"],
                    metadata=data.get("metadata", {})
                )
            elif data["type"] == "output":
                events.append(TerminalEvent(
                    timestamp=data["timestamp"],
                    stream=StreamType(data["stream"]),
                    data=data["data"],
                    sequence=data["sequence"]
                ))
            elif data["type"] == "error":
                errors.append(DetectedError(
                    pattern_name=data["pattern_name"],
                    match=data["match"],
                    line=data["line"],
                    column=data["column"],
                    severity=data["severity"],
                    category=data["category"],
                    description=data["description"],
                    context_before=data.get("context_before", []),
                    context_after=data.get("context_after", []),
                    timestamp=data["timestamp"]
                ))
            elif data["type"] == "session_end":
                if session:
                    session.end_time = data["end_time"]
                    session.exit_code = data["exit_code"]
        
        if session:
            session.events = events
            session.errors = errors
        
        return session


# Default error patterns
DEFAULT_ERROR_PATTERNS = [
    ErrorPattern(
        name="timeout",
        pattern=r"(?i)(timeout|timed out|connection timed out)",
        regex=re.compile(r"(?i)(timeout|timed out|connection timed out)"),
        severity="error",
        category="timeout",
        description="Operation timed out"
    ),
    ErrorPattern(
        name="permission_denied",
        pattern=r"(?i)(permission denied|access denied|not permitted)",
        regex=re.compile(r"(?i)(permission denied|access denied|not permitted)"),
        severity="error",
        category="permission",
        description="Permission denied"
    ),
    ErrorPattern(
        name="not_found",
        pattern=r"(?i)(no such file|not found|does not exist|cannot find)",
        regex=re.compile(r"(?i)(no such file|not found|does not exist|cannot find)"),
        severity="error",
        category="not_found",
        description="File or resource not found"
    ),
    ErrorPattern(
        name="command_not_found",
        pattern=r"(?i)(command not found|not a command|unrecognized command)",
        regex=re.compile(r"(?i)(command not found|not a command|unrecognized command)"),
        severity="error",
        category="command_not_found",
        description="Command not found"
    ),
    ErrorPattern(
        name="syntax_error",
        pattern=r"(?i)(syntax error|invalid syntax|parse error|unexpected token)",
        regex=re.compile(r"(?i)(syntax error|invalid syntax|parse error|unexpected token)"),
        severity="error",
        category="syntax",
        description="Syntax error in code"
    ),
    ErrorPattern(
        name="import_error",
        pattern=r"(?i)(import error|modulenotfounderror|importerror|no module named)",
        regex=re.compile(r"(?i)(import error|modulenotfounderror|importerror|no module named)"),
        severity="error",
        category="import",
        description="Import/module error"
    ),
    ErrorPattern(
        name="connection_error",
        pattern=r"(?i)(connection refused|connection reset|network unreachable|host unreachable)",
        regex=re.compile(r"(?i)(connection refused|connection reset|network unreachable|host unreachable)"),
        severity="error",
        category="network",
        description="Network connection error"
    ),
    ErrorPattern(
        name="memory_error",
        pattern=r"(?i)(out of memory|memory error|allocation failed|oom)",
        regex=re.compile(r"(?i)(out of memory|memory error|allocation failed|oom)"),
        severity="error",
        category="memory",
        description="Out of memory error"
    ),
    ErrorPattern(
        name="assertion_error",
        pattern=r"(?i)(assertion error|assert failed|test failed)",
        regex=re.compile(r"(?i)(assertion error|assert failed|test failed)"),
        severity="error",
        category="test",
        description="Test assertion failure"
    ),
    ErrorPattern(
        name="generic_error",
        pattern=r"(?i)(error:|failed:|exception:|traceback)",
        regex=re.compile(r"(?i)(error:|failed:|exception:|traceback)"),
        severity="error",
        category="general",
        description="Generic error indicator"
    ),
    ErrorPattern(
        name="warning",
        pattern=r"(?i)(warning:|warn:|deprecated)",
        regex=re.compile(r"(?i)(warning:|warn:|deprecated)"),
        severity="warning",
        category="warning",
        description="Warning message"
    ),
]


class ErrorDetector:
    """Detects error patterns in terminal output."""
    
    def __init__(self, patterns: Optional[List[ErrorPattern]] = None):
        self.patterns = patterns or DEFAULT_ERROR_PATTERNS
        self._compiled = {p.name: p.regex for p in self.patterns}
    
    def add_pattern(self, pattern: ErrorPattern):
        """Add a custom error pattern."""
        self.patterns.append(pattern)
        self._compiled[pattern.name] = pattern.regex
    
    def remove_pattern(self, name: str):
        """Remove an error pattern by name."""
        self.patterns = [p for p in self.patterns if p.name != name]
        self._compiled.pop(name, None)
    
    def scan(self, text: str, context_lines: int = 3) -> List[DetectedError]:
        """Scan text for error patterns."""
        errors = []
        lines = text.split("\n")
        
        for i, line in enumerate(lines):
            for pattern in self.patterns:
                matches = pattern.regex.finditer(line)
                for match in matches:
                    # Get context
                    start = max(0, i - context_lines)
                    end = min(len(lines), i + context_lines + 1)
                    
                    error = DetectedError(
                        pattern_name=pattern.name,
                        match=match.group(),
                        line=i + 1,
                        column=match.start() + 1,
                        severity=pattern.severity,
                        category=pattern.category,
                        description=pattern.description,
                        context_before=lines[start:i],
                        context_after=lines[i+1:end]
                    )
                    errors.append(error)
        
        return errors


class PtyProcess:
    """Manages a PTY subprocess."""
    
    def __init__(self, command: List[str], cwd: str, env: Dict[str, str],
                 cols: int = 80, rows: int = 24):
        self.command = command
        self.cwd = cwd
        self.env = env
        self.cols = cols
        self.rows = rows
        self.pid: Optional[int] = None
        self.fd: Optional[int] = None
        self._running = False
    
    def spawn(self) -> int:
        """Spawn the PTY process. Returns master FD."""
        self.pid, self.fd = pty.fork()
        
        if self.pid == 0:
            # Child process
            try:
                # Set up environment
                for key, value in self.env.items():
                    os.environ[key] = value
                
                # Change directory
                os.chdir(self.cwd)
                
                # Set window size
                winsize = struct.pack("HHHH", self.rows, self.cols, 0, 0)
                fcntl.ioctl(sys.stdout.fileno(), termios.TIOCSWINSZ, winsize)
                
                # Execute command
                os.execvpe(self.command[0], self.command, self.env)
            except Exception:
                os._exit(1)
        
        # Parent process
        self._running = True
        return self.fd
    
    def resize(self, cols: int, rows: int):
        """Resize the PTY window."""
        self.cols = cols
        self.rows = rows
        if self.fd is not None:
            winsize = struct.pack("HHHH", rows, cols, 0, 0)
            fcntl.ioctl(self.fd, termios.TIOCSWINSZ, winsize)
    
    def write(self, data: bytes) -> int:
        """Write to PTY stdin."""
        if self.fd is not None:
            return os.write(self.fd, data)
        return 0
    
    def read(self, size: int = 4096) -> bytes:
        """Read from PTY stdout/stderr."""
        if self.fd is not None:
            return os.read(self.fd, size)
        return b""
    
    def wait(self) -> int:
        """Wait for process to exit and return exit code."""
        if self.pid is not None:
            _, status = os.waitpid(self.pid, 0)
            self._running = False
            if os.WIFEXITED(status):
                return os.WEXITSTATUS(status)
            elif os.WIFSIGNALED(status):
                return -os.WTERMSIG(status)
        return -1
    
    def is_running(self) -> bool:
        """Check if process is still running."""
        if self.pid is None:
            return False
        try:
            os.kill(self.pid, 0)
            return True
        except OSError:
            return False
    
    def terminate(self):
        """Terminate the process."""
        if self.pid is not None:
            os.kill(self.pid, signal.SIGTERM)
            self._running = False
    
    def kill(self):
        """Force kill the process."""
        if self.pid is not None:
            os.kill(self.pid, signal.SIGKILL)
            self._running = False


class TerminalCapture:
    """
    Captures terminal sessions via PTY with error detection.
    Supports both synchronous and asynchronous operation.
    """
    
    def __init__(self, 
                 error_patterns: Optional[List[ErrorPattern]] = None,
                 log_file: Optional[str] = None,
                 max_buffer: int = 10000):
        self.error_detector = ErrorDetector(error_patterns)
        self.log_file = log_file
        self.max_buffer = max_buffer
        self._session: Optional[TerminalSession] = None
        self._process: Optional[PtyProcess] = None
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self._sequence = 0
        self._line_buffer = ""
        self._line_number = 0
    
    def _generate_session_id(self) -> str:
        """Generate unique session ID."""
        return f"term_{int(time.time() * 1000)}_{os.getpid()}"
    
    def _log_event(self, event: TerminalEvent):
        """Log event to file if configured."""
        if self.log_file:
            try:
                with open(self.log_file, "a") as f:
                    f.write(json.dumps({
                        "type": "output",
                        "session_id": self._session.session_id if self._session else "unknown",
                        "timestamp": event.timestamp,
                        "stream": event.stream.value,
                        "data": event.data,
                        "sequence": event.sequence
                    }) + "\n")
            except Exception:
                pass
    
    def _log_error(self, error: DetectedError):
        """Log error to file if configured."""
        if self.log_file:
            try:
                with open(self.log_file, "a") as f:
                    f.write(json.dumps({
                        "type": "error",
                        "session_id": self._session.session_id if self._session else "unknown",
                        "timestamp": error.timestamp,
                        "pattern_name": error.pattern_name,
                        "match": error.match,
                        "line": error.line,
                        "column": error.column,
                        "severity": error.severity,
                        "category": error.category,
                        "description": error.description,
                        "context_before": error.context_before,
                        "context_after": error.context_after
                    }) + "\n")
            except Exception:
                pass
    
    def run_sync(self, command: List[str], cwd: str = ".", 
                 env: Optional[Dict[str, str]] = None,
                 cols: int = 80, rows: int = 24,
                 timeout: Optional[float] = None) -> TerminalSession:
        """Run command synchronously and capture output."""
        # Prepare environment
        full_env = os.environ.copy()
        if env:
            full_env.update(env)
        
        # Create session
        session = TerminalSession(
            session_id=self._generate_session_id(),
            command=command,
            working_dir=str(Path(cwd).resolve()),
            env=full_env,
            start_time=time.time()
        )
        self._session = session
        self._sequence = 0
        self._line_buffer = ""
        self._line_number = 0
        
        # Spawn process
        self._process = PtyProcess(command, session.working_dir, full_env, cols, rows)
        fd = self._process.spawn()
        
        # Set non-blocking
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        
        start_time = time.time()
        buffer = ""
        
        try:
            while self._process.is_running():
                # Check timeout
                if timeout and (time.time() - start_time) > timeout:
                    self._process.terminate()
                    break
                
                # Wait for data
                ready, _, _ = select.select([fd], [], [], 0.1)
                
                if ready:
                    try:
                        data = os.read(fd, 4096)
                        if not data:
                            break
                        
                        text = data.decode("utf-8", errors="replace")
                        buffer += text
                        
                        # Process complete lines
                        while "\n" in buffer:
                            line, buffer = buffer.split("\n", 1)
                            self._line_number += 1
                            self._sequence += 1
                            
                            event = TerminalEvent(
                                timestamp=time.time(),
                                stream=StreamType.MIXED,
                                data=line + "\n",
                                sequence=self._sequence
                            )
                            session.events.append(event)
                            self._log_event(event)
                        
                        # Keep buffer manageable
                        if len(buffer) > self.max_buffer:
                            buffer = buffer[-self.max_buffer:]
                    
                    except OSError:
                        break
                
                # Small sleep to prevent busy loop
                time.sleep(0.01)
            
            # Process remaining buffer
            if buffer:
                self._line_number += 1
                self._sequence += 1
                event = TerminalEvent(
                    timestamp=time.time(),
                    stream=StreamType.MIXED,
                    data=buffer,
                    sequence=self._sequence
                )
                session.events.append(event)
                self._log_event(event)
            
            # Wait for exit
            exit_code = self._process.wait()
            session.exit_code = exit_code
            session.end_time = time.time()
            
            # Scan for errors
            full_output = "".join(e.data for e in session.events)
            session.errors = self.error_detector.scan(full_output)
            for error in session.errors:
                self._log_error(error)
            
        finally:
            if self._process and self._process.is_running():
                self._process.kill()
        
        return session
    
    async def run_async(self, command: List[str], cwd: str = ".",
                        env: Optional[Dict[str, str]] = None,
                        cols: int = 80, rows: int = 24,
                        timeout: Optional[float] = None) -> TerminalSession:
        """Run command asynchronously and capture output."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.run_sync, command, cwd, env, cols, rows, timeout
        )
    
    async def stream_async(self, command: List[str], cwd: str = ".",
                           env: Optional[Dict[str, str]] = None,
                           cols: int = 80, rows: int = 24) -> AsyncIterator[TerminalEvent]:
        """Stream terminal events asynchronously."""
        # For true async streaming, we'd need a more complex implementation
        # This is a simplified version that yields events after sync run
        session = await self.run_async(command, cwd, env, cols, rows)
        for event in session.events:
            yield event
    
    def replay_session(self, session: TerminalSession, 
                       speed: float = 1.0,
                       callback: Optional[Callable[[TerminalEvent], None]] = None):
        """Replay a terminal session with timing."""
        if not session.events:
            return
        
        start_time = session.events[0].timestamp
        
        for event in session.events:
            # Calculate delay
            delay = (event.timestamp - start_time) / speed
            if delay > 0:
                time.sleep(delay)
            
            if callback:
                callback(event)
            else:
                # Default: print to stdout
                sys.stdout.write(event.data)
                sys.stdout.flush()
            
            start_time = event.timestamp
    
    def save_session(self, session: TerminalSession, file_path: str):
        """Save session to JSONL file."""
        with open(file_path, "w") as f:
            f.write(session.to_jsonl())
    
    def load_session(self, file_path: str) -> TerminalSession:
        """Load session from JSONL file."""
        with open(file_path, "r") as f:
            return TerminalSession.from_jsonl(f.read())
    
    def get_session_summary(self, session: TerminalSession) -> Dict[str, Any]:
        """Get summary statistics for a session."""
        total_output = sum(len(e.data) for e in session.events)
        error_counts = {}
        for error in session.errors:
            error_counts[error.category] = error_counts.get(error.category, 0) + 1
        
        return {
            "session_id": session.session_id,
            "command": " ".join(session.command),
            "working_dir": session.working_dir,
            "duration": (session.end_time or time.time()) - session.start_time,
            "exit_code": session.exit_code,
            "total_events": len(session.events),
            "total_output_chars": total_output,
            "total_lines": session.events[-1].sequence if session.events else 0,
            "errors": {
                "total": len(session.errors),
                "by_category": error_counts,
                "by_severity": {
                    "error": sum(1 for e in session.errors if e.severity == "error"),
                    "warning": sum(1 for e in session.errors if e.severity == "warning"),
                    "info": sum(1 for e in session.errors if e.severity == "info")
                }
            }
        }


class TerminalCaptureContext:
    """Context manager for terminal capture."""
    
    def __init__(self, capture: TerminalCapture):
        self.capture = capture
        self.session: Optional[TerminalSession] = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
    
    def run(self, command: List[str], **kwargs) -> TerminalSession:
        """Run command and capture."""
        self.session = self.capture.run_sync(command, **kwargs)
        return self.session
    
    async def run_async(self, command: List[str], **kwargs) -> TerminalSession:
        """Run command async and capture."""
        self.session = await self.capture.run_async(command, **kwargs)
        return self.session


def capture_command(command: List[str], **kwargs) -> TerminalSession:
    """Convenience function to capture a command."""
    capture = TerminalCapture()
    return capture.run_sync(command, **kwargs)


async def capture_command_async(command: List[str], **kwargs) -> TerminalSession:
    """Convenience function to capture a command async."""
    capture = TerminalCapture()
    return await capture.run_async(command, **kwargs)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python terminal_capture.py <command> [args...]")
        sys.exit(1)
    
    command = sys.argv[1:]
    capture = TerminalCapture(log_file="terminal_session.jsonl")
    
    print(f"Running: {' '.join(command)}")
    session = capture.run_sync(command)
    
    summary = capture.get_session_summary(session)
    print(f"\nSession Summary:")
    print(f"  Command: {summary['command']}")
    print(f"  Duration: {summary['duration']:.2f}s")
    print(f"  Exit Code: {summary['exit_code']}")
    print(f"  Events: {summary['total_events']}")
    print(f"  Output: {summary['total_output_chars']} chars")
    print(f"  Errors: {summary['errors']['total']}")
    
    if session.errors:
        print("\nDetected Errors:")
        for error in session.errors:
            print(f"  [{error.severity.upper()}] {error.category}: {error.match}")
            print(f"    Line {error.line}: {error.description}")
    
    # Save session
    capture.save_session(session, "terminal_session.jsonl")
    print("\nSession saved to terminal_session.jsonl")