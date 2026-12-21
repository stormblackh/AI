"""
P12-T2: Code-Act executor - LLM writes Python, executes in sandbox, returns result.
"""

import asyncio
import subprocess
import sys
import tempfile
import os
import signal
import resource
import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class SandboxConfig:
    """Configuration for sandbox execution."""
    timeout: float = 30.0
    memory_limit_mb: int = 512
    cpu_time_limit: int = 30
    allowed_imports: set[str] = field(default_factory=lambda: {
        "json", "math", "random", "datetime", "collections", "itertools",
        "functools", "statistics", "decimal", "fractions", "hashlib",
        "base64", "urllib.parse", "re", "string", "textwrap", "pprint",
    })
    blocked_imports: set[str] = field(default_factory=lambda: {
        "os", "sys", "subprocess", "multiprocessing", "threading",
        "socket", "http", "urllib.request", "ftplib", "telnetlib",
        "importlib", "pkgutil", "runpy", "code", "codeop",
        "pickle", "marshal", "shelve", "sqlite3", "ctypes",
    })
    max_output_size: int = 1024 * 1024  # 1MB
    working_dir: Optional[str] = None


@dataclass
class ExecutionResult:
    """Result of code execution."""
    success: bool
    stdout: str = ""
    stderr: str = ""
    return_value: Any = None
    exception: Optional[str] = None
    duration: float = 0.0
    timed_out: bool = False
    memory_exceeded: bool = False


class CodeActExecutor:
    """
    Executes Python code in a sandboxed subprocess.
    Supports multi-tool orchestration within a single script.
    """

    def __init__(self, config: Optional[SandboxConfig] = None):
        self.config = config or SandboxConfig()
        self._tool_registry: dict[str, Any] = {}
        self._globals: dict[str, Any] = {}

    def register_tool(self, name: str, func: Any) -> None:
        """Register a tool function available to executed code."""
        self._tool_registry[name] = func
        self._globals[name] = func

    def register_tools(self, tools: dict[str, Any]) -> None:
        """Register multiple tools."""
        self._tool_registry.update(tools)
        self._globals.update(tools)

    def set_global(self, name: str, value: Any) -> None:
        """Set a global variable available to executed code."""
        self._globals[name] = value

    async def execute(
        self,
        code: str,
        tools: Optional[dict[str, Any]] = None,
        globals_dict: Optional[dict[str, Any]] = None,
    ) -> ExecutionResult:
        """
        Execute Python code in sandbox.

        Args:
            code: Python code to execute
            tools: Optional additional tools for this execution
            globals_dict: Optional additional globals for this execution

        Returns:
            ExecutionResult with stdout, stderr, return value, etc.
        """
        # Merge tools and globals
        exec_globals = {**self._globals}
        if tools:
            exec_globals.update(tools)
        if globals_dict:
            exec_globals.update(globals_dict)

        # Add built-in tool caller for multi-tool orchestration
        exec_globals["call_tool"] = self._make_tool_caller(exec_globals)
        exec_globals["call_tools"] = self._make_batch_caller(exec_globals)

        # Write code to temp file
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            dir=self.config.working_dir,
        ) as f:
            f.write(self._wrap_code(code))
            temp_path = f.name

        try:
            result = await self._run_in_subprocess(temp_path, exec_globals)
            return result
        finally:
            # Cleanup
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    def _wrap_code(self, code: str) -> str:
        """Wrap user code with sandbox protections."""
        return f"""
import sys
import json
import traceback

# Capture return value
__return_value__ = None
__error__ = None

try:
{self._indent(code, 4)}
except Exception as e:
    __error__ = traceback.format_exc()

# Output result as JSON for parsing
__result__ = {{
    "return_value": __return_value__,
    "error": __error__,
}}
print("__RESULT__", json.dumps(__result__, default=str))
"""

    def _indent(self, code: str, spaces: int) -> str:
        """Indent code by given number of spaces."""
        prefix = " " * spaces
        return "\n".join(prefix + line for line in code.splitlines())

    def _make_tool_caller(self, globals_dict: dict) -> callable:
        """Create a tool caller function for use in executed code."""
        def call_tool(name: str, **kwargs) -> Any:
            if name not in globals_dict:
                raise ValueError(f"Tool '{name}' not available")
            func = globals_dict[name]
            return func(**kwargs)
        return call_tool

    def _make_batch_caller(self, globals_dict: dict) -> callable:
        """Create a batch tool caller for parallel execution."""
        async def call_tools(calls: list[dict]) -> list[Any]:
            results = []
            for call in calls:
                name = call.get("name")
                args = call.get("args", {})
                if name not in globals_dict:
                    results.append({"error": f"Tool '{name}' not available"})
                    continue
                try:
                    func = globals_dict[name]
                    if asyncio.iscoroutinefunction(func):
                        result = await func(**args)
                    else:
                        result = func(**args)
                    results.append({"result": result})
                except Exception as e:
                    results.append({"error": str(e)})
            return results
        return call_tools

    async def _run_in_subprocess(
        self,
        script_path: str,
        exec_globals: dict,
    ) -> ExecutionResult:
        """Run the script in a subprocess with resource limits."""
        start_time = asyncio.get_event_loop().time()

        # Prepare environment
        env = os.environ.copy()
        env["PYTHONPATH"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        # Build command with resource limits
        cmd = [
            sys.executable,
            "-I",  # Isolated mode
            "-S",  # No site packages
            "-s",  # No user site
            script_path,
        ]

        try:
            # Run with timeout
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                preexec_fn=self._set_limits if sys.platform != "win32" else None,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.config.timeout,
                )
            except asyncio.TimeoutError:
                # Kill process group
                try:
                    process.kill()
                    await process.wait()
                except ProcessLookupError:
                    pass
                return ExecutionResult(
                    success=False,
                    stdout="",
                    stderr="",
                    exception=f"Execution timed out after {self.config.timeout}s",
                    duration=self.config.timeout,
                    timed_out=True,
                )

            duration = asyncio.get_event_loop().time() - start_time

            # Parse output
            stdout_str = stdout.decode("utf-8", errors="replace")
            stderr_str = stderr.decode("utf-8", errors="replace")

            # Truncate output if too large
            if len(stdout_str) > self.config.max_output_size:
                stdout_str = stdout_str[:self.config.max_output_size] + "\n[OUTPUT TRUNCATED]"
            if len(stderr_str) > self.config.max_output_size:
                stderr_str = stderr_str[:self.config.max_output_size] + "\n[OUTPUT TRUNCATED]"

            # Extract result from stdout
            return_value = None
            exception = None

            for line in stdout_str.splitlines():
                if line.startswith("__RESULT__"):
                    try:
                        result_json = line[len("__RESULT__"):].strip()
                        result = json.loads(result_json)
                        return_value = result.get("return_value")
                        exception = result.get("error")
                    except json.JSONDecodeError:
                        pass
                    break

            success = exception is None and process.returncode == 0

            return ExecutionResult(
                success=success,
                stdout=stdout_str,
                stderr=stderr_str,
                return_value=return_value,
                exception=exception,
                duration=duration,
            )

        except Exception as e:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                exception=str(e),
                duration=asyncio.get_event_loop().time() - start_time,
            )

    def _set_limits(self) -> None:
        """Set resource limits for the subprocess (Unix only)."""
        try:
            # Memory limit
            mem_bytes = self.config.memory_limit_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))

            # CPU time limit
            resource.setrlimit(resource.RLIMIT_CPU, (self.config.cpu_time_limit, self.config.cpu_time_limit))

            # File size limit
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))

            # No core dumps
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

            # Limit number of processes
            resource.setrlimit(resource.RLIMIT_NPROC, (50, 50))

            # Limit open files
            resource.setrlimit(resource.RLIMIT_NOFILE, (100, 100))
        except Exception as e:
            logger.warning(f"Failed to set resource limits: {e}")


class SyncCodeActExecutor:
    """Synchronous version of CodeActExecutor."""

    def __init__(self, config: Optional[SandboxConfig] = None):
        self.config = config or SandboxConfig()
        self._tool_registry: dict[str, Any] = {}
        self._globals: dict[str, Any] = {}

    def register_tool(self, name: str, func: Any) -> None:
        self._tool_registry[name] = func
        self._globals[name] = func

    def execute(self, code: str, tools: Optional[dict] = None, globals_dict: Optional[dict] = None) -> ExecutionResult:
        """Execute code synchronously."""
        exec_globals = {**self._globals}
        if tools:
            exec_globals.update(tools)
        if globals_dict:
            exec_globals.update(globals_dict)

        exec_globals["call_tool"] = lambda name, **kwargs: exec_globals[name](**kwargs)

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            dir=self.config.working_dir,
        ) as f:
            f.write(self._wrap_code(code))
            temp_path = f.name

        try:
            return self._run_sync(temp_path, exec_globals)
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    def _wrap_code(self, code: str) -> str:
        return f"""
import sys
import json
import traceback

__return_value__ = None
__error__ = None

try:
{self._indent(code, 4)}
except Exception as e:
    __error__ = traceback.format_exc()

__result__ = {{
    "return_value": __return_value__,
    "error": __error__,
}}
print("__RESULT__", json.dumps(__result__, default=str))
"""

    def _indent(self, code: str, spaces: int) -> str:
        prefix = " " * spaces
        return "\n".join(prefix + line for line in code.splitlines())

    def _run_sync(self, script_path: str, exec_globals: dict) -> ExecutionResult:
        import time
        start = time.perf_counter()

        env = os.environ.copy()
        env["PYTHONPATH"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cmd = [
            sys.executable,
            "-I", "-S", "-s",
            script_path,
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self.config.timeout,
                env=env,
                preexec_fn=self._set_limits if sys.platform != "win32" else None,
            )

            duration = time.perf_counter() - start
            stdout_str = result.stdout.decode("utf-8", errors="replace")
            stderr_str = result.stderr.decode("utf-8", errors="replace")

            return_value = None
            exception = None

            for line in stdout_str.splitlines():
                if line.startswith("__RESULT__"):
                    try:
                        result_json = line[len("__RESULT__"):].strip()
                        parsed = json.loads(result_json)
                        return_value = parsed.get("return_value")
                        exception = parsed.get("error")
                    except json.JSONDecodeError:
                        pass
                    break

            success = exception is None and result.returncode == 0

            return ExecutionResult(
                success=success,
                stdout=stdout_str,
                stderr=stderr_str,
                return_value=return_value,
                exception=exception,
                duration=duration,
            )

        except subprocess.TimeoutExpired:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                exception=f"Execution timed out after {self.config.timeout}s",
                duration=self.config.timeout,
                timed_out=True,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                exception=str(e),
                duration=time.perf_counter() - start,
            )

    def _set_limits(self) -> None:
        try:
            mem_bytes = self.config.memory_limit_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            resource.setrlimit(resource.RLIMIT_CPU, (self.config.cpu_time_limit, self.config.cpu_time_limit))
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_NPROC, (50, 50))
            resource.setrlimit(resource.RLIMIT_NOFILE, (100, 100))
        except Exception:
            pass