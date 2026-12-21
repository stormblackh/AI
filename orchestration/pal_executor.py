"""
P5-T10: PAL Executor - Program-Aided Language

LLM writes Python code -> execute in sandbox -> return result.
Integration with sandbox (P24) for safe execution.
"""

import asyncio
import logging
import time
import uuid
import subprocess
import tempfile
import os
import sys
import signal
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ExecutionStatus(Enum):
    """Code execution status"""
    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"
    SECURITY_VIOLATION = "security_violation"
    RESOURCE_LIMIT = "resource_limit"


@dataclass
class SandboxConfig:
    """Sandbox configuration"""
    # Resource limits
    max_memory_mb: int = 512
    max_cpu_time_sec: int = 30
    max_wall_time_sec: int = 60
    max_disk_mb: int = 100
    max_processes: int = 10

    # Network
    allow_network: bool = False

    # Filesystem
    allow_write: bool = False
    allowed_paths: List[str] = field(default_factory=list)
    blocked_paths: List[str] = field(default_factory=lambda: ["/etc", "/root", "/home", "/proc", "/sys"])

    # Python specifics
    allowed_imports: List[str] = field(default_factory=lambda: [
        "math", "random", "datetime", "json", "re", "collections",
        "itertools", "statistics", "decimal", "fractions", "typing",
        "pandas", "numpy", "requests", "beautifulsoup4",
    ])
    blocked_imports: List[str] = field(default_factory=lambda: [
        "os", "sys", "subprocess", "socket", "threading", "multiprocessing",
        "ctypes", "importlib", "pkgutil", "runpy", "code", "exec",
    ])

    # Security
    enable_seccomp: bool = False  # Linux only
    user_namespace: bool = True


@dataclass
class CodeExecution:
    """Code execution request/result"""
    id: str
    code: str
    language: str = "python"
    input_data: Dict[str, Any] = field(default_factory=dict)
    config: Optional[SandboxConfig] = None

    # Results
    status: ExecutionStatus = ExecutionStatus.ERROR
    output: Any = None
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    return_code: int = -1
    execution_time_ms: float = 0.0
    memory_used_mb: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class Sandbox:
    """Code execution sandbox"""

    def __init__(self, config: Optional[SandboxConfig] = None):
        self.config = config or SandboxConfig()

    async def execute(self, execution: CodeExecution) -> CodeExecution:
        """Execute code in sandbox"""
        start_time = time.time()

        if execution.language == "python":
            return await self._execute_python(execution, start_time)
        elif execution.language == "javascript":
            return await self._execute_javascript(execution, start_time)
        else:
            execution.status = ExecutionStatus.ERROR
            execution.error = f"Unsupported language: {execution.language}"
            return execution

    async def _execute_python(self, execution: CodeExecution, start_time: float) -> CodeExecution:
        """Execute Python code with restrictions"""
        # Validate code
        validation_error = self._validate_python_code(execution.code)
        if validation_error:
            execution.status = ExecutionStatus.SECURITY_VIOLATION
            execution.error = validation_error
            return execution

        # Prepare execution environment
        exec_globals = self._prepare_globals(execution.input_data)

        # Write code to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(self._wrap_code(execution.code))
            temp_file = f.name

        try:
            # Run with resource limits
            proc = await asyncio.create_subprocess_exec(
                sys.executable, temp_file,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                preexec_fn=self._set_limits if sys.platform != 'win32' else None,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=self.config.max_wall_time_sec
                )
                execution.stdout = stdout.decode('utf-8', errors='replace')
                execution.stderr = stderr.decode('utf-8', errors='replace')
                execution.return_code = proc.returncode or 0

            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                execution.status = ExecutionStatus.TIMEOUT
                execution.error = f"Execution timed out after {self.config.max_wall_time_sec}s"
                return execution

            execution.execution_time_ms = (time.time() - start_time) * 1000

            if execution.return_code == 0:
                execution.status = ExecutionStatus.SUCCESS
                # Extract result from stdout (last line if JSON)
                execution.output = self._extract_result(execution.stdout)
            else:
                execution.status = ExecutionStatus.ERROR
                execution.error = execution.stderr

        except Exception as e:
            execution.status = ExecutionStatus.ERROR
            execution.error = str(e)
        finally:
            try:
                os.unlink(temp_file)
            except:
                pass

        return execution

    def _validate_python_code(self, code: str) -> Optional[str]:
        """Validate Python code for security violations"""
        import ast

        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return f"Syntax error: {e}"

        # Check for blocked imports and dangerous patterns
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in self.config.blocked_imports:
                        return f"Blocked import: {alias.name}"
                    if alias.name not in self.config.allowed_imports and alias.name not in ['builtins']:
                        # Allow but warn
                        pass

            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module in self.config.blocked_imports:
                    return f"Blocked import: {node.module}"

            # Check for dangerous calls
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in ['eval', 'exec', 'compile', '__import__']:
                        return f"Blocked function: {node.func.id}"
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in ['system', 'popen', 'spawn']:
                        return f"Blocked method: {node.func.attr}"

        return None

    def _prepare_globals(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare restricted globals for execution"""
        safe_builtins = {
            'print': print,
            'len': len,
            'range': range,
            'enumerate': enumerate,
            'zip': zip,
            'map': map,
            'filter': filter,
            'sorted': sorted,
            'sum': sum,
            'min': min,
            'max': max,
            'abs': abs,
            'round': round,
            'int': int,
            'float': float,
            'str': str,
            'list': list,
            'dict': dict,
            'set': set,
            'tuple': tuple,
            'bool': bool,
            'isinstance': isinstance,
            'hasattr': hasattr,
            'getattr': getattr,
            'setattr': setattr,
            'type': type,
            'Exception': Exception,
            'ValueError': ValueError,
            'TypeError': TypeError,
        }

        globals_dict = {
            '__builtins__': safe_builtins,
            'input_data': input_data,
            'result': None,  # Will hold result
        }

        # Add allowed modules
        for mod_name in self.config.allowed_imports:
            try:
                globals_dict[mod_name] = __import__(mod_name)
            except ImportError:
                pass

        return globals_dict

    def _wrap_code(self, code: str) -> str:
        """Wrap code to capture result"""
        return f"""
import json
import sys

# User code
{code}

# Capture result
if 'result' in locals() or 'result' in globals():
    print("__RESULT__" + json.dumps(result, default=str))
"""

    def _extract_result(self, stdout: str) -> Any:
        """Extract result from stdout"""
        import json
        for line in stdout.strip().split('\n'):
            if line.startswith("__RESULT__"):
                try:
                    return json.loads(line[10:])
                except:
                    return line[10:]
        return stdout.strip()

    def _set_limits(self):
        """Set resource limits (Unix only)"""
        import resource
        # Memory limit
        resource.setrlimit(resource.RLIMIT_AS, (self.config.max_memory_mb * 1024 * 1024,) * 2)
        # CPU time
        resource.setrlimit(resource.RLIMIT_CPU, (self.config.max_cpu_time_sec,) * 2)
        # Processes
        resource.setrlimit(resource.RLIMIT_NPROC, (self.config.max_processes,) * 2)

    async def _execute_javascript(self, execution: CodeExecution, start_time: float) -> CodeExecution:
        """Execute JavaScript via Node.js (if available)"""
        # Check if node is available
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False) as f:
                f.write(execution.code)
                temp_file = f.name

            proc = await asyncio.create_subprocess_exec(
                'node', temp_file,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.config.max_wall_time_sec
            )

            execution.stdout = stdout.decode('utf-8', errors='replace')
            execution.stderr = stderr.decode('utf-8', errors='replace')
            execution.return_code = proc.returncode or 0
            execution.execution_time_ms = (time.time() - start_time) * 1000

            if execution.return_code == 0:
                execution.status = ExecutionStatus.SUCCESS
                execution.output = execution.stdout
            else:
                execution.status = ExecutionStatus.ERROR
                execution.error = execution.stderr

        except FileNotFoundError:
            execution.status = ExecutionStatus.ERROR
            execution.error = "Node.js not available"
        except asyncio.TimeoutError:
            execution.status = ExecutionStatus.TIMEOUT
            execution.error = "JavaScript execution timed out"
        except Exception as e:
            execution.status = ExecutionStatus.ERROR
            execution.error = str(e)
        finally:
            try:
                os.unlink(temp_file)
            except:
                pass

        return execution


class PALExecutor:
    """
    Program-Aided Language Executor.

    Flow:
    1. LLM generates code to solve task
    2. Code executed in sandbox
    3. Result returned to LLM for final answer
    """

    def __init__(
        self,
        code_generator: Callable[[str, Dict[str, Any]], Any],  # (task, context) -> code
        result_interpreter: Callable[[str, Any, Dict[str, Any]], Any],  # (task, result, context) -> answer
        sandbox: Optional[Sandbox] = None,
        max_retries: int = 2,
        retry_on_error: bool = True,
    ):
        self.code_generator = code_generator
        self.result_interpreter = result_interpreter
        self.sandbox = sandbox or Sandbox()
        self.max_retries = max_retries
        self.retry_on_error = retry_on_error

        self.execution_history: List[CodeExecution] = []

    async def execute(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute PAL workflow.

        Returns:
            Dict with 'answer', 'code', 'execution', 'success'
        """
        context = context or {}
        input_data = input_data or {}

        for attempt in range(self.max_retries + 1):
            # Generate code
            code_prompt = self._build_code_prompt(task, context, attempt > 0)
            code_response = await self._call_generator(code_prompt, context)

            # Extract code from response
            code = self._extract_code(code_response)
            if not code:
                return {
                    "success": False,
                    "answer": "Failed to generate valid code",
                    "code": "",
                    "execution": None,
                }

            # Execute code
            execution = CodeExecution(
                id=str(uuid.uuid4())[:8],
                code=code,
                input_data=input_data,
            )

            execution = await self.sandbox.execute(execution)
            self.execution_history.append(execution)

            if execution.status == ExecutionStatus.SUCCESS:
                # Interpret result
                answer = await self._call_interpreter(task, execution.output, context)
                return {
                    "success": True,
                    "answer": answer,
                    "code": code,
                    "execution": execution,
                    "attempt": attempt + 1,
                }

            elif attempt < self.max_retries and self.retry_on_error:
                # Add error to context for retry
                context["last_error"] = execution.error
                context["last_code"] = code
                context["last_output"] = execution.stdout
                logger.info(f"PAL attempt {attempt + 1} failed, retrying: {execution.error}")
                continue
            else:
                return {
                    "success": False,
                    "answer": f"Execution failed: {execution.error}",
                    "code": code,
                    "execution": execution,
                    "attempt": attempt + 1,
                }

        return {
            "success": False,
            "answer": "Max retries exceeded",
            "code": "",
            "execution": None,
        }

    def _build_code_prompt(self, task: str, context: Dict[str, Any], is_retry: bool) -> str:
        """Build prompt for code generation"""
        prompt = f"""Task: {task}

Write Python code to solve this task. The code should:
1. Use the input_data dictionary for inputs
2. Store the final result in a variable named 'result'
3. Only use allowed imports: math, random, datetime, json, re, collections, itertools, statistics

"""
        if context.get("input_data"):
            prompt += f"Input data structure: {context['input_data']}\n"

        if is_retry:
            prompt += f"""
Previous attempt failed:
Code: {context.get('last_code', '')}
Error: {context.get('last_error', '')}
Output: {context.get('last_output', '')}

Fix the code and try again.
"""

        return prompt

    def _extract_code(self, response: str) -> str:
        """Extract Python code from LLM response"""
        import re

        # Try markdown code blocks
        code_blocks = re.findall(r'```python\n(.*?)\n```', response, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()

        # Try any code block
        code_blocks = re.findall(r'```\n(.*?)\n```', response, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()

        # Try to find code-like content
        lines = response.strip().split('\n')
        code_lines = []
        in_code = False
        for line in lines:
            if line.strip().startswith(('def ', 'import ', 'from ', 'result', 'if __name__')):
                in_code = True
            if in_code:
                code_lines.append(line)

        if code_lines:
            return '\n'.join(code_lines)

        return response.strip()

    async def _call_generator(self, prompt: str, context: Dict[str, Any]) -> str:
        """Call code generator"""
        if asyncio.iscoroutinefunction(self.code_generator):
            return await self.code_generator(prompt, context)
        else:
            return self.code_generator(prompt, context)

    async def _call_interpreter(self, task: str, result: Any, context: Dict[str, Any]) -> Any:
        """Call result interpreter"""
        if asyncio.iscoroutinefunction(self.result_interpreter):
            return await self.result_interpreter(task, result, context)
        else:
            return self.result_interpreter(task, result, context)

    def execute_sync(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper"""
        return asyncio.run(self.execute(task, context, input_data))


# Convenience: LLM-based code generator
def create_llm_code_generator(model_executor: Callable[[str, str], Any]) -> Callable[[str, Dict[str, Any]], Any]:
    """Create code generator using LLM"""

    async def generator(prompt: str, context: Dict[str, Any]) -> str:
        system = """You are a Python code generator. Write clean, safe Python code to solve the task.
        Only use standard library and allowed imports. No file I/O, network, or system calls.
        Always store the final answer in a variable named 'result'."""
        return await model_executor(system, prompt)

    return generator


# Convenience: LLM-based result interpreter
def create_llm_result_interpreter(model_executor: Callable[[str, str], Any]) -> Callable[[str, Any, Dict[str, Any]], Any]:
    """Create result interpreter using LLM"""

    async def interpreter(task: str, result: Any, context: Dict[str, Any]) -> str:
        system = "You are a result interpreter. Convert the computational result into a natural language answer."
        prompt = f"Task: {task}\nComputed result: {result}\nProvide a clear answer."
        return await model_executor(system, prompt)

    return interpreter


# Example usage
async def example_pal():
    """Example PAL execution"""
    # Mock model executor
    async def mock_model(system: str, prompt: str) -> str:
        if "code generator" in system.lower():
            return '''```python
import math
import statistics

# Calculate statistics
data = input_data.get("numbers", [1, 2, 3, 4, 5])
result = {
    "mean": statistics.mean(data),
    "median": statistics.median(data),
    "stdev": statistics.stdev(data) if len(data) > 1 else 0,
    "min": min(data),
    "max": max(data),
}
```'''
        else:
            return f"The statistical analysis shows: mean={result.get('mean')}, median={result.get('median')}"

    executor = PALExecutor(
        code_generator=create_llm_code_generator(mock_model),
        result_interpreter=create_llm_result_interpreter(mock_model),
    )

    result = await executor.execute(
        task="Calculate mean, median, and standard deviation of a list of numbers",
        input_data={"numbers": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]},
    )

    print(f"Success: {result['success']}")
    print(f"Answer: {result['answer']}")
    print(f"Code:\n{result['code']}")
    print(f"Execution time: {result['execution'].execution_time_ms:.1f}ms")

    return result