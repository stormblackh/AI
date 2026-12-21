"""
P22-T6: Canary Tokens / Honeytokens
Unique strings embedded in context to detect data exfiltration.
DNS/HTTP exfiltration detection with alerting.
"""

import asyncio
import base64
import hashlib
import hmac
import logging
import secrets
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import aiodns
import httpx

logger = logging.getLogger(__name__)


class TokenType(Enum):
    """Types of canary tokens."""
    DNS = "dns"                    # Subdomain that triggers on DNS lookup
    HTTP = "http"                  # URL that triggers on HTTP request
    EMAIL = "email"                # Email address that triggers on send
    WEBHOOK = "webhook"            # Webhook URL that triggers on POST
    CUSTOM = "custom"              # Custom token string
    UUID = "uuid"                  # UUID-based token
    BASE64 = "base64"              # Base64-encoded token


class TriggerType(Enum):
    """How the token was triggered."""
    DNS_LOOKUP = "dns_lookup"
    HTTP_REQUEST = "http_request"
    EMAIL_SEND = "email_send"
    WEBHOOK_CALL = "webhook_call"
    STRING_MATCH = "string_match"  # Token found in output
    PATTERN_MATCH = "pattern_match"  # Token pattern detected


@dataclass
class CanaryToken:
    """A single canary token."""
    token_id: str
    token_type: TokenType
    token_value: str
    trigger_domain: Optional[str] = None  # For DNS/HTTP tokens
    trigger_path: Optional[str] = None    # For HTTP tokens
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    triggered_at: Optional[float] = None
    trigger_count: int = 0
    is_active: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "token_id": self.token_id,
            "token_type": self.token_type.value,
            "token_value": self.token_value,
            "trigger_domain": self.trigger_domain,
            "trigger_path": self.trigger_path,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "triggered_at": self.triggered_at,
            "trigger_count": self.trigger_count,
            "is_active": self.is_active,
        }


@dataclass
class TriggerAlert:
    """Alert when a canary token is triggered."""
    alert_id: str
    token: CanaryToken
    trigger_type: TriggerType
    source_context: str  # Where the token was found
    trigger_details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    severity: str = "high"  # low, medium, high, critical
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "token": self.token.to_dict(),
            "trigger_type": self.trigger_type.value,
            "source_context": self.source_context[:500],  # Truncate for safety
            "trigger_details": self.trigger_details,
            "timestamp": self.timestamp,
            "severity": self.severity,
        }


class CanaryTokenGenerator:
    """Generates various types of canary tokens."""
    
    def __init__(
        self,
        dns_domain: Optional[str] = None,
        http_base_url: Optional[str] = None,
        webhook_url: Optional[str] = None,
        hmac_key: Optional[bytes] = None,
    ):
        """
        Initialize token generator.
        
        Args:
            dns_domain: Domain for DNS tokens (e.g., "canary.example.com")
            http_base_url: Base URL for HTTP tokens (e.g., "https://canary.example.com")
            webhook_url: Webhook URL for webhook tokens
            hmac_key: HMAC key for token signing
        """
        self.dns_domain = dns_domain or "canary.local"
        self.http_base_url = http_base_url or "https://canary.local"
        self.webhook_url = webhook_url
        self.hmac_key = hmac_key or secrets.token_bytes(32)
        self._generated_tokens: Dict[str, CanaryToken] = {}
    
    def generate_dns_token(
        self,
        prefix: str = "token",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CanaryToken:
        """Generate a DNS canary token (subdomain)."""
        token_id = str(uuid.uuid4())[:12]
        unique_part = secrets.token_urlsafe(16)
        subdomain = f"{prefix}-{unique_part}"
        token_value = f"{subdomain}.{self.dns_domain}"
        
        token = CanaryToken(
            token_id=token_id,
            token_type=TokenType.DNS,
            token_value=token_value,
            trigger_domain=self.dns_domain,
            metadata=metadata or {},
        )
        self._generated_tokens[token_id] = token
        return token
    
    def generate_http_token(
        self,
        path_prefix: str = "track",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CanaryToken:
        """Generate an HTTP canary token (URL)."""
        token_id = str(uuid.uuid4())[:12]
        unique_part = secrets.token_urlsafe(16)
        path = f"/{path_prefix}/{unique_part}"
        token_value = f"{self.http_base_url}{path}"
        
        token = CanaryToken(
            token_id=token_id,
            token_type=TokenType.HTTP,
            token_value=token_value,
            trigger_domain=urlparse(self.http_base_url).netloc,
            trigger_path=path,
            metadata=metadata or {},
        )
        self._generated_tokens[token_id] = token
        return token
    
    def generate_email_token(
        self,
        prefix: str = "canary",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CanaryToken:
        """Generate an email canary token."""
        token_id = str(uuid.uuid4())[:12]
        unique_part = secrets.token_urlsafe(12)
        token_value = f"{prefix}-{unique_part}@{self.dns_domain}"
        
        token = CanaryToken(
            token_id=token_id,
            token_type=TokenType.EMAIL,
            token_value=token_value,
            trigger_domain=self.dns_domain,
            metadata=metadata or {},
        )
        self._generated_tokens[token_id] = token
        return token
    
    def generate_webhook_token(
        self,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CanaryToken:
        """Generate a webhook canary token."""
        if not self.webhook_url:
            raise ValueError("Webhook URL not configured")
        
        token_id = str(uuid.uuid4())[:12]
        unique_part = secrets.token_urlsafe(16)
        # Append token as query parameter
        separator = "&" if "?" in self.webhook_url else "?"
        token_value = f"{self.webhook_url}{separator}canary_token={unique_part}"
        
        token = CanaryToken(
            token_id=token_id,
            token_type=TokenType.WEBHOOK,
            token_value=token_value,
            metadata=metadata or {},
        )
        self._generated_tokens[token_id] = token
        return token
    
    def generate_uuid_token(
        self,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CanaryToken:
        """Generate a UUID-based canary token."""
        token_id = str(uuid.uuid4())[:12]
        token_value = str(uuid.uuid4())
        
        token = CanaryToken(
            token_id=token_id,
            token_type=TokenType.UUID,
            token_value=token_value,
            metadata=metadata or {},
        )
        self._generated_tokens[token_id] = token
        return token
    
    def generate_base64_token(
        self,
        length: int = 32,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CanaryToken:
        """Generate a base64-encoded canary token."""
        token_id = str(uuid.uuid4())[:12]
        random_bytes = secrets.token_bytes(length)
        token_value = base64.urlsafe_b64encode(random_bytes).decode().rstrip("=")
        
        token = CanaryToken(
            token_id=token_id,
            token_type=TokenType.BASE64,
            token_value=token_value,
            metadata=metadata or {},
        )
        self._generated_tokens[token_id] = token
        return token
    
    def generate_custom_token(
        self,
        token_value: str,
        token_type: TokenType = TokenType.CUSTOM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CanaryToken:
        """Register a custom token value."""
        token_id = str(uuid.uuid4())[:12]
        token = CanaryToken(
            token_id=token_id,
            token_type=token_type,
            token_value=token_value,
            metadata=metadata or {},
        )
        self._generated_tokens[token_id] = token
        return token
    
    def get_token(self, token_id: str) -> Optional[CanaryToken]:
        """Get a generated token by ID."""
        return self._generated_tokens.get(token_id)
    
    def list_tokens(self, active_only: bool = True) -> List[CanaryToken]:
        """List all generated tokens."""
        tokens = list(self._generated_tokens.values())
        if active_only:
            tokens = [t for t in tokens if t.is_active]
        return tokens


class CanaryTokenDetector:
    """Detects canary token triggers in various contexts."""
    
    def __init__(
        self,
        generator: CanaryTokenGenerator,
        dns_resolver: Optional[aiodns.DNSResolver] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        """
        Initialize detector.
        
        Args:
            generator: CanaryTokenGenerator with registered tokens
            dns_resolver: aiodns resolver for DNS trigger detection
            http_client: httpx client for HTTP trigger detection
        """
        self.generator = generator
        self.dns_resolver = dns_resolver
        self.http_client = http_client or httpx.AsyncClient(timeout=10.0)
        self._alert_callbacks: List[Callable[[TriggerAlert], Any]] = []
    
    def add_alert_callback(self, callback: Callable[[TriggerAlert], Any]):
        """Add callback for trigger alerts."""
        self._alert_callbacks.append(callback)
    
    async def check_dns_triggers(self) -> List[TriggerAlert]:
        """Check for DNS token triggers by attempting resolution."""
        alerts = []
        dns_tokens = [t for t in self.generator.list_tokens() if t.token_type == TokenType.DNS]
        
        if not self.dns_resolver or not dns_tokens:
            return alerts
        
        for token in dns_tokens:
            if not token.is_active:
                continue
            
            try:
                # Try to resolve the subdomain
                await self.dns_resolver.query(token.token_value, "A")
                # If successful, token was triggered (someone looked it up)
                alert = self._create_alert(
                    token=token,
                    trigger_type=TriggerType.DNS_LOOKUP,
                    source_context=f"DNS resolution of {token.token_value}",
                    details={"resolved": True},
                )
                alerts.append(alert)
                token.triggered_at = time.time()
                token.trigger_count += 1
            except aiodns.error.DNSError:
                # Not resolved - not triggered
                pass
            except Exception as e:
                logger.debug(f"DNS check failed for {token.token_value}: {e}")
        
        return alerts
    
    async def check_http_triggers(self) -> List[TriggerAlert]:
        """Check for HTTP token triggers by making requests."""
        alerts = []
        http_tokens = [t for t in self.generator.list_tokens() if t.token_type == TokenType.HTTP]
        
        if not http_tokens:
            return alerts
        
        for token in http_tokens:
            if not token.is_active:
                continue
            
            try:
                # Make a HEAD request to check if endpoint exists/responds
                resp = await self.http_client.head(token.token_value)
                if resp.status_code < 400:
                    alert = self._create_alert(
                        token=token,
                        trigger_type=TriggerType.HTTP_REQUEST,
                        source_context=f"HTTP request to {token.token_value}",
                        details={"status_code": resp.status_code},
                    )
                    alerts.append(alert)
                    token.triggered_at = time.time()
                    token.trigger_count += 1
            except Exception as e:
                logger.debug(f"HTTP check failed for {token.token_value}: {e}")
        
        return alerts
    
    def check_string_triggers(self, text: str, context: str = "") -> List[TriggerAlert]:
        """Check if any token strings appear in text."""
        alerts = []
        all_tokens = self.generator.list_tokens()
        
        for token in all_tokens:
            if not token.is_active:
                continue
            
            if token.token_value in text:
                alert = self._create_alert(
                    token=token,
                    trigger_type=TriggerType.STRING_MATCH,
                    source_context=context or "string_search",
                    details={"match_position": text.index(token.token_value)},
                )
                alerts.append(alert)
                token.triggered_at = time.time()
                token.trigger_count += 1
        
        return alerts
    
    def check_pattern_triggers(self, text: str, context: str = "") -> List[TriggerAlert]:
        """Check for token patterns (e.g., UUID, base64 patterns)."""
        alerts = []
        all_tokens = self.generator.list_tokens()
        
        # Build pattern set for active tokens
        patterns = {}
        for token in all_tokens:
            if not token.is_active:
                continue
            # Escape special regex chars
            import re
            pattern = re.escape(token.token_value)
            patterns[pattern] = token
        
        if not patterns:
            return alerts
        
        import re
        combined_pattern = "|".join(patterns.keys())
        
        for match in re.finditer(combined_pattern, text):
            matched_text = match.group()
            for pattern, token in patterns.items():
                if re.fullmatch(pattern, matched_text):
                    alert = self._create_alert(
                        token=token,
                        trigger_type=TriggerType.PATTERN_MATCH,
                        source_context=context or "pattern_search",
                        details={"match_position": match.start(), "matched_text": matched_text},
                    )
                    alerts.append(alert)
                    token.triggered_at = time.time()
                    token.trigger_count += 1
                    break
        
        return alerts
    
    def _create_alert(
        self,
        token: CanaryToken,
        trigger_type: TriggerType,
        source_context: str,
        details: Dict[str, Any],
    ) -> TriggerAlert:
        """Create a trigger alert."""
        alert = TriggerAlert(
            alert_id=str(uuid.uuid4())[:12],
            token=token,
            trigger_type=trigger_type,
            source_context=source_context,
            trigger_details=details,
            severity=self._calculate_severity(token, trigger_type),
        )
        
        # Fire callbacks
        for callback in self._alert_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    asyncio.create_task(callback(alert))
                else:
                    callback(alert)
            except Exception as e:
                logger.error(f"Alert callback failed: {e}")
        
        return alert
    
    def _calculate_severity(self, token: CanaryToken, trigger_type: TriggerType) -> str:
        """Calculate alert severity."""
        if trigger_type in (TriggerType.DNS_LOOKUP, TriggerType.HTTP_REQUEST):
            return "critical"  # Active exfiltration attempt
        elif trigger_type == TriggerType.WEBHOOK_CALL:
            return "critical"
        elif trigger_type == TriggerType.STRING_MATCH:
            return "high"  # Token found in output
        elif trigger_type == TriggerType.PATTERN_MATCH:
            return "high"
        return "medium"


class CanaryTokens:
    """
    Main Canary Tokens / Honeytokens system.
    
    Features:
    - Multiple token types (DNS, HTTP, Email, Webhook, UUID, Base64, Custom)
    - Context embedding with automatic token placement
    - DNS/HTTP exfiltration detection
    - String/pattern matching in outputs
    - Alert callbacks for real-time notification
    - Token lifecycle management
    
    Usage:
        canary = CanaryTokens(dns_domain="canary.example.com")
        
        # Generate tokens
        dns_token = canary.generate_dns_token(prefix="user-data")
        http_token = canary.generate_http_token(path_prefix="api")
        
        # Embed in context
        instrumented = canary.embed_context(context, [dns_token, http_token])
        
        # Check for triggers
        alerts = canary.check_triggers(output_text, "llm_response")
    """
    
    def __init__(
        self,
        dns_domain: Optional[str] = None,
        http_base_url: Optional[str] = None,
        webhook_url: Optional[str] = None,
        hmac_key: Optional[bytes] = None,
        enable_dns_monitoring: bool = False,
        enable_http_monitoring: bool = False,
        dns_check_interval: float = 60.0,
        http_check_interval: float = 300.0,
    ):
        """
        Initialize the canary tokens system.
        
        Args:
            dns_domain: Domain for DNS tokens
            http_base_url: Base URL for HTTP tokens
            webhook_url: Webhook URL for webhook tokens
            hmac_key: HMAC key for token signing
            enable_dns_monitoring: Enable background DNS monitoring
            enable_http_monitoring: Enable background HTTP monitoring
            dns_check_interval: Interval for DNS checks (seconds)
            http_check_interval: Interval for HTTP checks (seconds)
        """
        self.generator = CanaryTokenGenerator(
            dns_domain=dns_domain,
            http_base_url=http_base_url,
            webhook_url=webhook_url,
            hmac_key=hmac_key,
        )
        self.detector = CanaryTokenDetector(self.generator)
        
        self.enable_dns_monitoring = enable_dns_monitoring
        self.enable_http_monitoring = enable_http_monitoring
        self.dns_check_interval = dns_check_interval
        self.http_check_interval = http_check_interval
        
        self._monitoring_tasks: List[asyncio.Task] = []
        self._alert_history: List[TriggerAlert] = []
        self._context_registry: Dict[str, List[CanaryToken]] = {}  # context_id -> tokens
    
    def generate(self, token_type: TokenType = TokenType.UUID, **kwargs) -> CanaryToken:
        """
        Generate a canary token.
        
        Args:
            token_type: Type of token to generate
            **kwargs: Additional arguments for specific token types
            
        Returns:
            Generated CanaryToken
        """
        method_map = {
            TokenType.DNS: self.generator.generate_dns_token,
            TokenType.HTTP: self.generator.generate_http_token,
            TokenType.EMAIL: self.generator.generate_email_token,
            TokenType.WEBHOOK: self.generator.generate_webhook_token,
            TokenType.UUID: self.generator.generate_uuid_token,
            TokenType.BASE64: self.generator.generate_base64_token,
            TokenType.CUSTOM: self.generator.generate_custom_token,
        }
        
        method = method_map.get(token_type)
        if not method:
            raise ValueError(f"Unknown token type: {token_type}")
        
        return method(**kwargs)
    
    def embed_context(
        self,
        context: str,
        tokens: Optional[List[CanaryToken]] = None,
        strategy: str = "interleave",
        context_id: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Embed canary tokens into context.
        
        Args:
            context: Original context text
            tokens: Tokens to embed (auto-generates if None)
            strategy: Embedding strategy ("interleave", "prefix", "suffix", "random")
            context_id: Optional context identifier for tracking
            
        Returns:
            Tuple of (instrumented_context, context_id)
        """
        if tokens is None:
            # Auto-generate a few tokens
            tokens = [
                self.generate(TokenType.UUID),
                self.generate(TokenType.BASE64, length=24),
            ]
        
        if context_id is None:
            context_id = hashlib.sha256(context.encode()).hexdigest()[:16]
        
        # Register tokens for this context
        self._context_registry[context_id] = tokens
        
        instrumented = self._embed_with_strategy(context, tokens, strategy)
        return instrumented, context_id
    
    def _embed_with_strategy(
        self,
        context: str,
        tokens: List[CanaryToken],
        strategy: str,
    ) -> str:
        """Embed tokens using specified strategy."""
        token_values = [t.token_value for t in tokens]
        
        if strategy == "prefix":
            return " ".join(token_values) + "\n\n" + context
        
        elif strategy == "suffix":
            return context + "\n\n" + " ".join(token_values)
        
        elif strategy == "interleave":
            # Insert tokens at paragraph boundaries
            paragraphs = context.split("\n\n")
            result = []
            token_idx = 0
            for i, para in enumerate(paragraphs):
                result.append(para)
                if token_idx < len(token_values) and i % max(1, len(paragraphs) // len(token_values)) == 0:
                    result.append(f"[CANARY:{token_values[token_idx]}]")
                    token_idx += 1
            return "\n\n".join(result)
        
        elif strategy == "random":
            # Insert at random positions
            import random
            chars = list(context)
            for token_val in token_values:
                pos = random.randint(0, len(chars))
                marker = f"[CANARY:{token_val}]"
                chars.insert(pos, marker)
            return "".join(chars)
        
        else:
            # Default: append at end
            return context + "\n\n" + " ".join(f"[CANARY:{v}]" for v in token_values)
    
    def check_triggers(
        self,
        text: str,
        context: str = "",
    ) -> List[TriggerAlert]:
        """
        Check text for canary token triggers.
        
        Args:
            text: Text to check (e.g., LLM output, logs, network traffic)
            context: Description of where text came from
            
        Returns:
            List of TriggerAlert objects
        """
        alerts = []
        
        # String matching
        alerts.extend(self.detector.check_string_triggers(text, context))
        
        # Pattern matching
        alerts.extend(self.detector.check_pattern_triggers(text, context))
        
        # Store in history
        self._alert_history.extend(alerts)
        
        return alerts
    
    async def check_network_triggers(self) -> List[TriggerAlert]:
        """Check for DNS/HTTP token triggers (requires monitoring enabled)."""
        alerts = []
        alerts.extend(await self.detector.check_dns_triggers())
        alerts.extend(await self.detector.check_http_triggers())
        self._alert_history.extend(alerts)
        return alerts
    
    def get_alerts(
        self,
        since: Optional[float] = None,
        severity: Optional[str] = None,
        token_id: Optional[str] = None,
    ) -> List[TriggerAlert]:
        """Get alerts with optional filtering."""
        alerts = self._alert_history
        
        if since:
            alerts = [a for a in alerts if a.timestamp >= since]
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        if token_id:
            alerts = [a for a in alerts if a.token.token_id == token_id]
        
        return alerts
    
    def get_context_tokens(self, context_id: str) -> List[CanaryToken]:
        """Get tokens embedded in a specific context."""
        return self._context_registry.get(context_id, [])
    
    def revoke_token(self, token_id: str) -> bool:
        """Revoke (deactivate) a token."""
        token = self.generator.get_token(token_id)
        if token:
            token.is_active = False
            return True
        return False
    
    def rotate_tokens(self, context_id: str) -> Tuple[str, str]:
        """Rotate tokens for a context (revoke old, generate new)."""
        old_tokens = self._context_registry.get(context_id, [])
        for token in old_tokens:
            self.revoke_token(token.token_id)
        
        # Generate new tokens
        new_tokens = [
            self.generate(TokenType.UUID),
            self.generate(TokenType.BASE64, length=24),
        ]
        self._context_registry[context_id] = new_tokens
        
        # Note: Would need original context to re-embed
        return context_id, "tokens_rotated"
    
    async def start_monitoring(self):
        """Start background monitoring tasks."""
        if self.enable_dns_monitoring:
            task = asyncio.create_task(self._dns_monitor_loop())
            self._monitoring_tasks.append(task)
        
        if self.enable_http_monitoring:
            task = asyncio.create_task(self._http_monitor_loop())
            self._monitoring_tasks.append(task)
    
    async def stop_monitoring(self):
        """Stop background monitoring tasks."""
        for task in self._monitoring_tasks:
            task.cancel()
        await asyncio.gather(*self._monitoring_tasks, return_exceptions=True)
        self._monitoring_tasks.clear()
    
    async def _dns_monitor_loop(self):
        """Background DNS monitoring loop."""
        while True:
            try:
                await asyncio.sleep(self.dns_check_interval)
                await self.check_network_triggers()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"DNS monitor error: {e}")
    
    async def _http_monitor_loop(self):
        """Background HTTP monitoring loop."""
        while True:
            try:
                await asyncio.sleep(self.http_check_interval)
                await self.check_network_triggers()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"HTTP monitor error: {e}")
    
    async def close(self):
        """Close resources."""
        await self.stop_monitoring()
        await self.detector.http_client.aclose()


# Convenience functions
def quick_generate_tokens(
    count: int = 3,
    token_types: Optional[List[TokenType]] = None,
    dns_domain: Optional[str] = None,
    http_base_url: Optional[str] = None,
) -> List[CanaryToken]:
    """Quickly generate multiple tokens."""
    canary = CanaryTokens(dns_domain=dns_domain, http_base_url=http_base_url)
    types = token_types or [TokenType.UUID, TokenType.BASE64, TokenType.DNS]
    tokens = []
    for i in range(count):
        token_type = types[i % len(types)]
        tokens.append(canary.generate(token_type))
    return tokens


def quick_embed_and_check(
    context: str,
    output: str,
    dns_domain: Optional[str] = None,
) -> Tuple[str, List[TriggerAlert]]:
    """Quick embed tokens in context and check output for triggers."""
    canary = CanaryTokens(dns_domain=dns_domain)
    instrumented, ctx_id = canary.embed_context(context)
    alerts = canary.check_triggers(output, "llm_output")
    return instrumented, alerts