"""
P19-T1: Webhook Listener
FastAPI-based webhook server with signature verification, retry logic, and dead letter queue.
Supports integration with n8n, Activepieces, and Temporal.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from urllib.parse import urlparse

import aiohttp
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class WebhookEventType(str, Enum):
    """Supported webhook event types."""
    N8N = "n8n"
    ACTIVEPIECES = "activepieces"
    TEMPORAL = "temporal"
    GENERIC = "generic"


class WebhookStatus(str, Enum):
    """Webhook delivery status."""
    PENDING = "pending"
    DELIVERED = "delivered"
    FAILED = "failed"
    RETRYING = "retrying"
    DEAD_LETTER = "dead_letter"


@dataclass
class WebhookPayload:
    """Webhook payload container."""
    id: str
    event_type: WebhookEventType
    path: str
    headers: Dict[str, str]
    body: Dict[str, Any]
    signature: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)
    retry_count: int = 0
    status: WebhookStatus = WebhookStatus.PENDING
    error: Optional[str] = None


@dataclass
class WebhookRegistration:
    """Webhook endpoint registration."""
    path: str
    handler: Callable
    secret: Optional[str] = None
    event_types: Set[WebhookEventType] = field(default_factory=lambda: {WebhookEventType.GENERIC})
    verify_signature: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    timeout: float = 30.0


class SignatureVerifier:
    """Signature verification for webhook payloads."""

    @staticmethod
    def verify_hmac_sha256(payload: bytes, signature: str, secret: str) -> bool:
        """Verify HMAC-SHA256 signature."""
        expected = hmac.new(
            secret.encode(),
            payload,
            hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(f"sha256={expected}", signature)

    @staticmethod
    def verify_hmac_sha1(payload: bytes, signature: str, secret: str) -> bool:
        """Verify HMAC-SHA1 signature (GitHub style)."""
        expected = hmac.new(
            secret.encode(),
            payload,
            hashlib.sha1
        ).hexdigest()
        return hmac.compare_digest(f"sha1={expected}", signature)

    @staticmethod
    def verify_github(payload: bytes, signature: str, secret: str) -> bool:
        """Verify GitHub webhook signature."""
        return SignatureVerifier.verify_hmac_sha1(payload, signature, secret)

    @staticmethod
    def verify_gitlab(payload: bytes, signature: str, secret: str) -> bool:
        """Verify GitLab webhook signature."""
        return SignatureVerifier.verify_hmac_sha256(payload, signature, secret)

    @staticmethod
    def verify_stripe(payload: bytes, signature: str, secret: str) -> bool:
        """Verify Stripe webhook signature."""
        # Stripe uses a timestamped signature scheme
        try:
            elements = signature.split(",")
            timestamp = None
            signatures = []
            for elem in elements:
                if elem.startswith("t="):
                    timestamp = elem[2:]
                elif elem.startswith("v1="):
                    signatures.append(elem[3:])

            if not timestamp or not signatures:
                return False

            # Check timestamp tolerance (5 minutes)
            if abs(time.time() - int(timestamp)) > 300:
                return False

            signed_payload = f"{timestamp}.{payload.decode()}".encode()
            expected = hmac.new(
                secret.encode(),
                signed_payload,
                hashlib.sha256
            ).hexdigest()

            return any(hmac.compare_digest(expected, sig) for sig in signatures)
        except Exception:
            return False


class DeadLetterQueue:
    """Dead letter queue for failed webhook deliveries."""

    def __init__(self, max_size: int = 10000, ttl_hours: int = 168):  # 7 days default
        self.max_size = max_size
        self.ttl = timedelta(hours=ttl_hours)
        self._queue: List[WebhookPayload] = []
        self._lock = asyncio.Lock()

    async def add(self, payload: WebhookPayload, error: str) -> None:
        """Add failed payload to DLQ."""
        async with self._lock:
            payload.status = WebhookStatus.DEAD_LETTER
            payload.error = error
            self._queue.append(payload)
            # Trim if over max size
            if len(self._queue) > self.max_size:
                self._queue = self._queue[-self.max_size:]

    async def get_all(self) -> List[WebhookPayload]:
        """Get all DLQ entries."""
        async with self._lock:
            return list(self._queue)

    async def retry(self, payload_id: str) -> Optional[WebhookPayload]:
        """Move payload from DLQ back to retry."""
        async with self._lock:
            for i, payload in enumerate(self._queue):
                if payload.id == payload_id:
                    payload.status = WebhookStatus.RETRYING
                    payload.retry_count = 0
                    payload.error = None
                    return self._queue.pop(i)
            return None

    async def cleanup_expired(self) -> int:
        """Remove expired entries."""
        async with self._lock:
            now = datetime.utcnow()
            original_len = len(self._queue)
            self._queue = [
                p for p in self._queue
                if now - p.timestamp < self.ttl
            ]
            return original_len - len(self._queue)


class RetryPolicy:
    """Configurable retry policy for webhook delivery."""

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter

    def get_delay(self, attempt: int) -> float:
        """Calculate delay for given attempt number."""
        delay = min(
            self.base_delay * (self.exponential_base ** attempt),
            self.max_delay
        )
        if self.jitter:
            import random
            delay *= (0.5 + random.random())  # 50-150% of calculated delay
        return delay

    def should_retry(self, attempt: int, error: Exception) -> bool:
        """Determine if should retry based on attempt and error."""
        if attempt >= self.max_retries:
            return False
        # Don't retry on client errors (4xx)
        if isinstance(error, aiohttp.ClientResponseError) and 400 <= error.status < 500:
            return False
        return True


class WebhookListener:
    """
    FastAPI-based webhook server with signature verification, retry logic, and DLQ.
    
    Features:
    - Multiple webhook endpoint registration
    - Signature verification (HMAC-SHA256, HMAC-SHA1, GitHub, GitLab, Stripe)
    - Configurable retry with exponential backoff
    - Dead letter queue for failed deliveries
    - Integration with n8n, Activepieces, Temporal
    - Async handler execution
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        dlq_max_size: int = 10000,
        dlq_ttl_hours: int = 168,
        default_retry_policy: Optional[RetryPolicy] = None
    ):
        self.host = host
        self.port = port
        self.app = FastAPI(title="Webhook Listener", version="1.0.0")
        self._registrations: Dict[str, WebhookRegistration] = {}
        self._dlq = DeadLetterQueue(dlq_max_size, dlq_ttl_hours)
        self._retry_policy = default_retry_policy or RetryPolicy()
        self._running = False
        self._server_task: Optional[asyncio.Task] = None
        self._cleanup_task: Optional[asyncio.Task] = None

        # Setup routes
        self._setup_routes()

    def _setup_routes(self) -> None:
        """Setup FastAPI routes."""

        @self.app.post("/webhook/{path:path}")
        async def handle_webhook(
            path: str,
            request: Request,
            background_tasks: BackgroundTasks,
            x_signature: Optional[str] = Header(None, alias="X-Signature"),
            x_hub_signature: Optional[str] = Header(None, alias="X-Hub-Signature"),
            x_hub_signature_256: Optional[str] = Header(None, alias="X-Hub-Signature-256"),
            x_gitlab_token: Optional[str] = Header(None, alias="X-Gitlab-Token"),
            stripe_signature: Optional[str] = Header(None, alias="Stripe-Signature"),
            user_agent: Optional[str] = Header(None, alias="User-Agent")
        ):
            full_path = f"/{path}"
            registration = self._registrations.get(full_path)
            if not registration:
                raise HTTPException(status_code=404, detail=f"No handler registered for {full_path}")

            # Read body
            body_bytes = await request.body()
            try:
                body = json.loads(body_bytes) if body_bytes else {}
            except json.JSONDecodeError:
                body = {"raw": body_bytes.decode(errors="replace")}

            # Collect headers
            headers = dict(request.headers)

            # Determine signature
            signature = (
                x_signature or
                x_hub_signature or
                x_hub_signature_256 or
                x_gitlab_token or
                stripe_signature
            )

            # Create payload
            payload = WebhookPayload(
                id=str(uuid.uuid4()),
                event_type=self._detect_event_type(headers, user_agent),
                path=full_path,
                headers=headers,
                body=body,
                signature=signature
            )

            # Verify signature if required
            if registration.verify_signature and registration.secret:
                if not self._verify_signature(payload, registration.secret):
                    logger.warning(f"Invalid signature for {full_path}")
                    raise HTTPException(status_code=401, detail="Invalid signature")

            # Execute handler in background
            background_tasks.add_task(self._execute_handler, registration, payload)

            return JSONResponse({"status": "accepted", "id": payload.id})

        @self.app.get("/health")
        async def health_check():
            return {"status": "healthy", "registrations": len(self._registrations)}

        @self.app.get("/dlq")
        async def get_dlq():
            entries = await self._dlq.get_all()
            return {
                "count": len(entries),
                "entries": [
                    {
                        "id": e.id,
                        "path": e.path,
                        "timestamp": e.timestamp.isoformat(),
                        "retry_count": e.retry_count,
                        "error": e.error
                    }
                    for e in entries
                ]
            }

        @self.app.post("/dlq/retry/{payload_id}")
        async def retry_dlq(payload_id: str):
            payload = await self._dlq.retry(payload_id)
            if not payload:
                raise HTTPException(status_code=404, detail="Payload not found in DLQ")
            # Re-queue for delivery
            registration = self._registrations.get(payload.path)
            if registration:
                asyncio.create_task(self._execute_handler(registration, payload))
            return {"status": "retrying", "id": payload_id}

        @self.app.delete("/dlq/{payload_id}")
        async def delete_dlq(payload_id: str):
            async with self._dlq._lock:
                for i, p in enumerate(self._dlq._queue):
                    if p.id == payload_id:
                        self._dlq._queue.pop(i)
                        return {"status": "deleted"}
            raise HTTPException(status_code=404, detail="Payload not found")

    def _detect_event_type(self, headers: Dict[str, str], user_agent: Optional[str]) -> WebhookEventType:
        """Detect webhook source from headers/user-agent."""
        ua = (user_agent or "").lower()
        if "n8n" in ua:
            return WebhookEventType.N8N
        if "activepieces" in ua:
            return WebhookEventType.ACTIVEPIECES
        if "temporal" in ua:
            return WebhookEventType.TEMPORAL
        # Check specific headers
        if "x-n8n-webhook" in headers:
            return WebhookEventType.N8N
        if "x-activepieces-signature" in headers:
            return WebhookEventType.ACTIVEPIECES
        return WebhookEventType.GENERIC

    def _verify_signature(self, payload: WebhookPayload, secret: str) -> bool:
        """Verify payload signature based on event type."""
        if not payload.signature:
            return False

        body_bytes = json.dumps(payload.body, separators=(",", ":"), sort_keys=True).encode()

        if payload.event_type == WebhookEventType.N8N:
            return SignatureVerifier.verify_hmac_sha256(body_bytes, payload.signature, secret)
        elif payload.event_type == WebhookEventType.ACTIVEPIECES:
            return SignatureVerifier.verify_hmac_sha256(body_bytes, payload.signature, secret)
        elif payload.event_type == WebhookEventType.TEMPORAL:
            return SignatureVerifier.verify_hmac_sha256(body_bytes, payload.signature, secret)
        # Try common formats
        for verifier in [
            SignatureVerifier.verify_github,
            SignatureVerifier.verify_gitlab,
            SignatureVerifier.verify_stripe,
            SignatureVerifier.verify_hmac_sha256,
            SignatureVerifier.verify_hmac_sha1
        ]:
            if verifier(body_bytes, payload.signature, secret):
                return True
        return False

    async def _execute_handler(self, registration: WebhookRegistration, payload: WebhookPayload) -> None:
        """Execute webhook handler with retry logic."""
        attempt = 0
        while attempt <= registration.max_retries:
            try:
                # Call handler
                if asyncio.iscoroutinefunction(registration.handler):
                    await asyncio.wait_for(
                        registration.handler(payload),
                        timeout=registration.timeout
                    )
                else:
                    await asyncio.wait_for(
                        asyncio.to_thread(registration.handler, payload),
                        timeout=registration.timeout
                    )
                payload.status = WebhookStatus.DELIVERED
                logger.info(f"Webhook {payload.id} delivered successfully")
                return
            except asyncio.TimeoutError:
                error = f"Handler timeout after {registration.timeout}s"
            except Exception as e:
                error = str(e)

            attempt += 1
            payload.retry_count = attempt
            payload.status = WebhookStatus.RETRYING

            if attempt <= registration.max_retries and self._retry_policy.should_retry(attempt, Exception(error)):
                delay = self._retry_policy.get_delay(attempt)
                logger.warning(f"Webhook {payload.id} failed (attempt {attempt}): {error}. Retrying in {delay:.1f}s")
                await asyncio.sleep(delay)
            else:
                payload.status = WebhookStatus.FAILED
                payload.error = error
                logger.error(f"Webhook {payload.id} failed permanently: {error}")
                await self._dlq.add(payload, error)
                return

    def register_webhook(
        self,
        path: str,
        handler: Callable,
        secret: Optional[str] = None,
        event_types: Optional[Set[WebhookEventType]] = None,
        verify_signature: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        timeout: float = 30.0
    ) -> None:
        """
        Register a webhook endpoint.
        
        Args:
            path: URL path (e.g., "/github", "/n8n/webhook")
            handler: Async or sync function accepting WebhookPayload
            secret: Shared secret for signature verification
            event_types: Set of expected event types
            verify_signature: Whether to verify signatures
            max_retries: Maximum retry attempts
            retry_delay: Base retry delay in seconds
            timeout: Handler timeout in seconds
        """
        if not path.startswith("/"):
            path = f"/{path}"

        registration = WebhookRegistration(
            path=path,
            handler=handler,
            secret=secret,
            event_types=event_types or {WebhookEventType.GENERIC},
            verify_signature=verify_signature,
            max_retries=max_retries,
            retry_delay=retry_delay,
            timeout=timeout
        )
        self._registrations[path] = registration
        logger.info(f"Registered webhook: {path}")

    def verify_signature(self, payload: bytes, signature: str, secret: str) -> bool:
        """
        Standalone signature verification.
        
        Args:
            payload: Raw request body
            signature: Signature header value
            secret: Shared secret
            
        Returns:
            True if signature is valid
        """
        for verifier in [
            SignatureVerifier.verify_github,
            SignatureVerifier.verify_gitlab,
            SignatureVerifier.verify_stripe,
            SignatureVerifier.verify_hmac_sha256,
            SignatureVerifier.verify_hmac_sha1
        ]:
            if verifier(payload, signature, secret):
                return True
        return False

    async def start(self) -> None:
        """Start the webhook server."""
        if self._running:
            return

        import uvicorn
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info"
        )
        server = uvicorn.Server(config)
        self._server_task = asyncio.create_task(server.serve())
        self._cleanup_task = asyncio.create_task(self._periodic_cleanup())
        self._running = True
        logger.info(f"Webhook listener started on {self.host}:{self.port}")

        # Wait for server to start
        await asyncio.sleep(0.5)

    async def stop(self) -> None:
        """Stop the webhook server."""
        if not self._running:
            return

        self._running = False
        if self._server_task:
            self._server_task.cancel()
            try:
                await self._server_task
            except asyncio.CancelledError:
                pass
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        logger.info("Webhook listener stopped")

    async def _periodic_cleanup(self) -> None:
        """Periodic DLQ cleanup."""
        while self._running:
            try:
                await asyncio.sleep(3600)  # Every hour
                removed = await self._dlq.cleanup_expired()
                if removed:
                    logger.info(f"Cleaned up {removed} expired DLQ entries")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"DLQ cleanup error: {e}")

    # Integration helpers for n8n, Activepieces, Temporal

    def register_n8n_webhook(self, path: str, handler: Callable, secret: str) -> None:
        """Register n8n webhook with proper signature verification."""
        self.register_webhook(
            path=path,
            handler=handler,
            secret=secret,
            event_types={WebhookEventType.N8N},
            verify_signature=True
        )

    def register_activepieces_webhook(self, path: str, handler: Callable, secret: str) -> None:
        """Register Activepieces webhook."""
        self.register_webhook(
            path=path,
            handler=handler,
            secret=secret,
            event_types={WebhookEventType.ACTIVEPIECES},
            verify_signature=True
        )

    def register_temporal_webhook(self, path: str, handler: Callable, secret: str) -> None:
        """Register Temporal webhook."""
        self.register_webhook(
            path=path,
            handler=handler,
            secret=secret,
            event_types={WebhookEventType.TEMPORAL},
            verify_signature=True
        )

    async def forward_to_n8n(self, webhook_url: str, payload: Dict[str, Any], secret: str) -> bool:
        """Forward webhook to n8n instance."""
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
        signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        headers = {
            "Content-Type": "application/json",
            "X-Signature": f"sha256={signature}"
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(webhook_url, data=body, headers=headers) as resp:
                    return resp.status < 400
        except Exception as e:
            logger.error(f"Failed to forward to n8n: {e}")
            return False

    async def forward_to_activepieces(self, webhook_url: str, payload: Dict[str, Any], secret: str) -> bool:
        """Forward webhook to Activepieces instance."""
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
        signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        headers = {
            "Content-Type": "application/json",
            "X-Activepieces-Signature": f"sha256={signature}"
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(webhook_url, data=body, headers=headers) as resp:
                    return resp.status < 400
        except Exception as e:
            logger.error(f"Failed to forward to Activepieces: {e}")
            return False


# Convenience function for quick setup
async def create_webhook_listener(
    host: str = "0.0.0.0",
    port: int = 8080,
    **kwargs
) -> WebhookListener:
    """Create and start a webhook listener."""
    listener = WebhookListener(host=host, port=port, **kwargs)
    await listener.start()
    return listener