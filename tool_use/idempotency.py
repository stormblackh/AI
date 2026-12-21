"""
P12-T5: Idempotency keys + dry-run preview, simulate, confirm.
Integration with HITL (P2-T17) for confirm-before-execute.
"""

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Callable
from enum import Enum
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


class ExecutionStatus(Enum):
    PENDING = "pending"
    DRY_RUN = "dry_run"
    SIMULATED = "simulated"
    CONFIRMED = "confirmed"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class IdempotencyKey:
    """Idempotency key with metadata."""
    key: str
    tool_name: str
    args_hash: str
    created_at: float
    expires_at: Optional[float] = None
    status: ExecutionStatus = ExecutionStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    execution_count: int = 0


@dataclass
class DryRunResult:
    """Result of a dry-run simulation."""
    tool_name: str
    args: dict
    would_execute: bool
    estimated_effect: str
    side_effects: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    requires_confirmation: bool = True
    preview_data: Any = None


@dataclass
class ExecutionRecord:
    """Record of an execution for audit trail."""
    idempotency_key: str
    tool_name: str
    args: dict
    status: ExecutionStatus
    started_at: float
    completed_at: Optional[float] = None
    result: Any = None
    error: Optional[str] = None
    dry_run_result: Optional[DryRunResult] = None
    confirmed_by: Optional[str] = None
    confirmed_at: Optional[float] = None


class StorageBackend(ABC):
    """Abstract storage backend for idempotency keys."""

    @abstractmethod
    async def get(self, key: str) -> Optional[IdempotencyKey]:
        pass

    @abstractmethod
    async def set(self, key: str, value: IdempotencyKey, ttl: Optional[int] = None) -> None:
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        pass

    @abstractmethod
    async def exists(self, key: str) -> bool:
        pass


class LocalStorage(StorageBackend):
    """In-memory local storage backend."""

    def __init__(self):
        self._data: dict[str, IdempotencyKey] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[IdempotencyKey]:
        async with self._lock:
            record = self._data.get(key)
            if record and record.expires_at and record.expires_at < time.time():
                del self._data[key]
                return None
            return record

    async def set(self, key: str, value: IdempotencyKey, ttl: Optional[int] = None) -> None:
        async with self._lock:
            if ttl:
                value.expires_at = time.time() + ttl
            self._data[key] = value

    async def delete(self, key: str) -> bool:
        async with self._lock:
            if key in self._data:
                del self._data[key]
                return True
            return False

    async def exists(self, key: str) -> bool:
        async with self._lock:
            record = self._data.get(key)
            if record and record.expires_at and record.expires_at < time.time():
                del self._data[key]
                return False
            return key in self._data


class RedisStorage(StorageBackend):
    """Redis storage backend for distributed idempotency."""

    def __init__(self, redis_client: Any, prefix: str = "idempotency:"):
        self.redis = redis_client
        self.prefix = prefix

    def _key(self, key: str) -> str:
        return f"{self.prefix}{key}"

    async def get(self, key: str) -> Optional[IdempotencyKey]:
        data = await self.redis.get(self._key(key))
        if data:
            return IdempotencyKey(**json.loads(data))
        return None

    async def set(self, key: str, value: IdempotencyKey, ttl: Optional[int] = None) -> None:
        data = json.dumps({
            "key": value.key,
            "tool_name": value.tool_name,
            "args_hash": value.args_hash,
            "created_at": value.created_at,
            "expires_at": value.expires_at,
            "status": value.status.value,
            "result": value.result,
            "error": value.error,
            "execution_count": value.execution_count,
        })
        if ttl:
            await self.redis.setex(self._key(key), ttl, data)
        else:
            await self.redis.set(self._key(key), data)

    async def delete(self, key: str) -> bool:
        result = await self.redis.delete(self._key(key))
        return result > 0

    async def exists(self, key: str) -> bool:
        return await self.redis.exists(self._key(key)) > 0


class IdempotencyManager:
    """
    Manages idempotency keys, dry-run previews, and confirmed execution.
    Integrates with HITL for confirm-before-execute workflows.
    """

    def __init__(
        self,
        storage: Optional[StorageBackend] = None,
        default_ttl: int = 86400,  # 24 hours
        require_confirmation: bool = True,
        hitl_callback: Optional[Callable] = None,
    ):
        self.storage = storage or LocalStorage()
        self.default_ttl = default_ttl
        self.require_confirmation = require_confirmation
        self.hitl_callback = hitl_callback
        self._tool_registry: dict[str, Callable] = {}
        self._dry_run_handlers: dict[str, Callable] = {}
        self._simulate_handlers: dict[str, Callable] = {}
        self._execution_log: list[ExecutionRecord] = []
        self._log_lock = asyncio.Lock()

    def register_tool(self, name: str, func: Callable) -> None:
        """Register a tool for execution."""
        self._tool_registry[name] = func

    def register_dry_run(self, name: str, handler: Callable) -> None:
        """Register a custom dry-run handler for a tool."""
        self._dry_run_handlers[name] = handler

    def register_simulate(self, name: str, handler: Callable) -> None:
        """Register a custom simulation handler for a tool."""
        self._simulate_handlers[name] = handler

    def generate_key(self, tool_name: str, args: dict, prefix: str = "") -> str:
        """Generate an idempotency key from tool name and args."""
        args_str = json.dumps(args, sort_keys=True)
        args_hash = hashlib.sha256(args_str.encode()).hexdigest()[:16]
        prefix_part = f"{prefix}:" if prefix else ""
        return f"{prefix_part}{tool_name}:{args_hash}"

    async def check_idempotency(self, key: str) -> Optional[IdempotencyKey]:
        """Check if an idempotency key exists and return its record."""
        return await self.storage.get(key)

    async def get_or_create(
        self,
        tool_name: str,
        args: dict,
        prefix: str = "",
    ) -> IdempotencyKey:
        """Get existing idempotency record or create new one."""
        key = self.generate_key(tool_name, args, prefix)
        existing = await self.storage.get(key)

        if existing:
            existing.execution_count += 1
            await self.storage.set(key, existing, self.default_ttl)
            return existing

        record = IdempotencyKey(
            key=key,
            tool_name=tool_name,
            args_hash=hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:16],
            created_at=time.time(),
        )
        await self.storage.set(key, record, self.default_ttl)
        return record

    async def dry_run(
        self,
        tool_name: str,
        args: dict,
        key: Optional[str] = None,
    ) -> DryRunResult:
        """
        Perform a dry-run preview of tool execution.

        Args:
            tool_name: Name of the tool to preview
            args: Arguments for the tool
            key: Optional idempotency key (generated if not provided)

        Returns:
            DryRunResult with preview information
        """
        if key is None:
            key = self.generate_key(tool_name, args)

        # Check for custom dry-run handler
        if tool_name in self._dry_run_handlers:
            handler = self._dry_run_handlers[tool_name]
            if asyncio.iscoroutinefunction(handler):
                return await handler(args)
            return handler(args)

        # Default dry-run: analyze args and estimate effects
        tool = self._tool_registry.get(tool_name)
        if not tool:
            return DryRunResult(
                tool_name=tool_name,
                args=args,
                would_execute=False,
                estimated_effect=f"Tool '{tool_name}' not registered",
                warnings=["Tool not found in registry"],
            )

        # Basic analysis
        return DryRunResult(
            tool_name=tool_name,
            args=args,
            would_execute=True,
            estimated_effect=f"Would execute {tool_name} with {len(args)} arguments",
            side_effects=self._estimate_side_effects(tool_name, args),
            requires_confirmation=self.require_confirmation,
        )

    def _estimate_side_effects(self, tool_name: str, args: dict) -> list[str]:
        """Estimate side effects based on tool name and args."""
        effects = []

        # Heuristic based on tool name patterns
        name_lower = tool_name.lower()
        if any(word in name_lower for word in ["write", "create", "insert", "add", "put", "post"]):
            effects.append("Creates new resources")
        if any(word in name_lower for word in ["delete", "remove", "drop", "destroy"]):
            effects.append("Deletes resources")
        if any(word in name_lower for word in ["update", "modify", "patch", "edit", "set"]):
            effects.append("Modifies existing resources")
        if any(word in name_lower for word in ["send", "publish", "emit", "notify"]):
            effects.append("Sends external notifications")
        if any(word in name_lower for word in ["execute", "run", "invoke", "call"]):
            effects.append("Executes code or commands")

        return effects

    async def simulate(
        self,
        tool_name: str,
        args: dict,
        key: Optional[str] = None,
    ) -> DryRunResult:
        """
        Simulate tool execution (more detailed than dry-run).

        Args:
            tool_name: Name of the tool to simulate
            args: Arguments for the tool
            key: Optional idempotency key

        Returns:
            DryRunResult with simulation results
        """
        if key is None:
            key = self.generate_key(tool_name, args)

        # Check for custom simulate handler
        if tool_name in self._simulate_handlers:
            handler = self._simulate_handlers[tool_name]
            if asyncio.iscoroutinefunction(handler):
                return await handler(args)
            return handler(args)

        # Default simulation: run dry-run
        return await self.dry_run(tool_name, args, key)

    async def confirm_and_execute(
        self,
        tool_name: str,
        args: dict,
        key: Optional[str] = None,
        confirm: bool = True,
        confirmer: Optional[str] = None,
    ) -> Any:
        """
        Execute a tool with optional confirmation.

        Args:
            tool_name: Name of the tool to execute
            args: Arguments for the tool
            key: Optional idempotency key
            confirm: Whether to require confirmation (uses HITL if available)
            confirmer: Identifier of who confirmed

        Returns:
            Tool execution result
        """
        if key is None:
            key = self.generate_key(tool_name, args)

        # Check idempotency
        existing = await self.storage.get(key)
        if existing and existing.status == ExecutionStatus.COMPLETED:
            logger.info(f"Idempotency hit for {key}, returning cached result")
            return existing.result

        if existing and existing.status == ExecutionStatus.EXECUTING:
            # Wait for existing execution
            while existing.status == ExecutionStatus.EXECUTING:
                await asyncio.sleep(0.1)
                existing = await self.storage.get(key)
            if existing.status == ExecutionStatus.COMPLETED:
                return existing.result
            raise Exception(f"Previous execution failed: {existing.error}")

        # Dry run first
        dry_run_result = await self.dry_run(tool_name, args, key)

        # Require confirmation if needed
        if confirm and dry_run_result.requires_confirmation:
            if self.hitl_callback:
                # Use HITL callback for confirmation
                confirmed = await self.hitl_callback(
                    tool_name=tool_name,
                    args=args,
                    dry_run_result=dry_run_result,
                    key=key,
                )
                if not confirmed:
                    await self._log_execution(ExecutionRecord(
                        idempotency_key=key,
                        tool_name=tool_name,
                        args=args,
                        status=ExecutionStatus.CANCELLED,
                        started_at=time.time(),
                        completed_at=time.time(),
                        error="Cancelled by user",
                    ))
                    raise Exception("Execution cancelled by user")
            else:
                # No HITL callback, auto-confirm if not required
                if self.require_confirmation:
                    raise Exception("Confirmation required but no HITL callback configured")

        # Execute
        tool = self._tool_registry.get(tool_name)
        if not tool:
            raise ValueError(f"Tool '{tool_name}' not registered")

        # Update status to executing
        record = IdempotencyKey(
            key=key,
            tool_name=tool_name,
            args_hash=hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:16],
            created_at=time.time(),
            status=ExecutionStatus.EXECUTING,
        )
        await self.storage.set(key, record, self.default_ttl)

        start_time = time.time()
        try:
            if asyncio.iscoroutinefunction(tool):
                result = await tool(**args)
            else:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, lambda: tool(**args))

            # Update record with success
            record.status = ExecutionStatus.COMPLETED
            record.result = result
            record.execution_count = 1
            await self.storage.set(key, record, self.default_ttl)

            # Log execution
            await self._log_execution(ExecutionRecord(
                idempotency_key=key,
                tool_name=tool_name,
                args=args,
                status=ExecutionStatus.COMPLETED,
                started_at=start_time,
                completed_at=time.time(),
                result=result,
                dry_run_result=dry_run_result,
                confirmed_by=confirmer,
                confirmed_at=time.time() if confirm else None,
            ))

            return result

        except Exception as e:
            # Update record with failure
            record.status = ExecutionStatus.FAILED
            record.error = str(e)
            await self.storage.set(key, record, self.default_ttl)

            # Log execution
            await self._log_execution(ExecutionRecord(
                idempotency_key=key,
                tool_name=tool_name,
                args=args,
                status=ExecutionStatus.FAILED,
                started_at=start_time,
                completed_at=time.time(),
                error=str(e),
                dry_run_result=dry_run_result,
            ))

            raise

    async def execute_with_idempotency(
        self,
        tool_name: str,
        args: dict,
        key: Optional[str] = None,
    ) -> Any:
        """
        Execute a tool with idempotency (no confirmation required).

        Args:
            tool_name: Name of the tool
            args: Arguments
            key: Optional idempotency key

        Returns:
            Tool result
        """
        return await self.confirm_and_execute(
            tool_name, args, key, confirm=False
        )

    async def _log_execution(self, record: ExecutionRecord) -> None:
        """Log execution to audit trail."""
        async with self._log_lock:
            self._execution_log.append(record)
            # Keep last 10000 records
            if len(self._execution_log) > 10000:
                self._execution_log = self._execution_log[-10000:]

    def get_execution_history(
        self,
        tool_name: Optional[str] = None,
        limit: int = 100,
    ) -> list[ExecutionRecord]:
        """Get execution history."""
        history = self._execution_log
        if tool_name:
            history = [r for r in history if r.tool_name == tool_name]
        return history[-limit:]

    async def invalidate_key(self, key: str) -> bool:
        """Invalidate an idempotency key (force re-execution)."""
        return await self.storage.delete(key)

    async def get_key_status(self, key: str) -> Optional[ExecutionStatus]:
        """Get the status of an idempotency key."""
        record = await self.storage.get(key)
        return record.status if record else None


class HITLCallback:
    """
    Human-in-the-loop callback for confirmation.
    Can be implemented to integrate with UI, CLI, or messaging systems.
    """

    def __init__(self, callback: Callable):
        self.callback = callback

    async def __call__(
        self,
        tool_name: str,
        args: dict,
        dry_run_result: DryRunResult,
        key: str,
    ) -> bool:
        """Call the HITL callback for confirmation."""
        if asyncio.iscoroutinefunction(self.callback):
            return await self.callback(tool_name, args, dry_run_result, key)
        return self.callback(tool_name, args, dry_run_result, key)


def create_cli_hitl_callback() -> HITLCallback:
    """Create a CLI-based HITL callback for interactive confirmation."""
    async def cli_confirm(tool_name: str, args: dict, dry_run: DryRunResult, key: str) -> bool:
        print(f"\n=== Confirmation Required ===")
        print(f"Tool: {tool_name}")
        print(f"Key: {key}")
        print(f"Args: {json.dumps(args, indent=2)}")
        print(f"Estimated Effect: {dry_run.estimated_effect}")
        if dry_run.side_effects:
            print(f"Side Effects: {', '.join(dry_run.side_effects)}")
        if dry_run.warnings:
            print(f"Warnings: {', '.join(dry_run.warnings)}")

        while True:
            response = input("\nConfirm execution? [y/N]: ").strip().lower()
            if response in ('y', 'yes'):
                return True
            elif response in ('n', 'no', ''):
                return False
            print("Please enter 'y' or 'n'")

    return HITLCallback(cli_confirm)


def create_webhook_hitl_callback(webhook_url: str, secret: str = "") -> HITLCallback:
    """Create a webhook-based HITL callback."""
    import hmac
    import hashlib
    import aiohttp

    async def webhook_confirm(tool_name: str, args: dict, dry_run: DryRunResult, key: str) -> bool:
        payload = {
            "tool_name": tool_name,
            "args": args,
            "dry_run": {
                "estimated_effect": dry_run.estimated_effect,
                "side_effects": dry_run.side_effects,
                "warnings": dry_run.warnings,
            },
            "key": key,
        }

        headers = {"Content-Type": "application/json"}
        if secret:
            signature = hmac.new(
                secret.encode(),
                json.dumps(payload).encode(),
                hashlib.sha256
            ).hexdigest()
            headers["X-Signature"] = signature

        async with aiohttp.ClientSession() as session:
            async with session.post(webhook_url, json=payload, headers=headers) as resp:
                result = await resp.json()
                return result.get("confirmed", False)

    return HITLCallback(webhook_confirm)