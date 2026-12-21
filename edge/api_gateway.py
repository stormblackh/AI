#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API Gateway - LiteLLM/OpenRouter compatible multi-provider gateway.

Features:
- Multi-provider: OpenAI, Anthropic, Google, Cohere, Together, Groq, Ollama, Local
- Load balancing: round-robin, least-latency, weighted
- Key rotation: multiple keys per provider, auto-switch on rate limit
- Fallbacks: chain providers (local → cloud)
- Budget tracking: cost per request, daily/monthly limits
- Request/response logging, metrics (Prometheus)
- Compatible with OpenAI API format

API:
    complete(messages, model?, **kwargs) -> response
    stream(messages, model?, **kwargs) -> async iterator
"""

import asyncio
import hashlib
import json
import logging
import os
import random
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple, Union

import httpx
import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger("api-gateway")


# ==================== Data Models ====================

class ProviderType(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    COHERE = "cohere"
    TOGETHER = "together"
    GROQ = "groq"
    OLLAMA = "ollama"
    LOCAL = "local"
    OPENROUTER = "openrouter"
    LITELLM = "litellm"


class LoadBalancerStrategy(str, Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_LATENCY = "least_latency"
    WEIGHTED = "weighted"
    RANDOM = "random"


class ModelCapabilities(BaseModel):
    """Model capabilities and limits."""
    max_tokens: int = 4096
    max_context: int = 128000
    supports_streaming: bool = True
    supports_functions: bool = False
    supports_vision: bool = False
    supports_json_mode: bool = False
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0


class ProviderConfig(BaseModel):
    """Configuration for a single provider."""
    name: str
    type: ProviderType
    base_url: str
    api_keys: List[str] = Field(default_factory=list)  # Multiple keys for rotation
    models: Dict[str, ModelCapabilities] = Field(default_factory=dict)
    default_model: Optional[str] = None
    weight: int = 1  # For weighted load balancing
    priority: int = 0  # Lower = higher priority for fallback chain
    timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    headers: Dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    zdr_compliant: bool = False  # Zero-Data-Retention compliant
    rate_limit_rpm: int = 60  # Requests per minute
    rate_limit_tpm: int = 100000  # Tokens per minute
    
    def get_model_caps(self, model: str) -> ModelCapabilities:
        """Get capabilities for a model, return default if not found."""
        return self.models.get(model, ModelCapabilities())


class BudgetConfig(BaseModel):
    """Budget tracking configuration."""
    daily_limit_usd: float = 100.0
    monthly_limit_usd: float = 1000.0
    per_request_limit_usd: float = 10.0
    alert_threshold: float = 0.8  # Alert at 80% of limit
    currency: str = "USD"


class RequestLogEntry(BaseModel):
    """Request/response log entry."""
    timestamp: str
    request_id: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    latency_ms: float
    status: str  # success, error, rate_limited
    error: Optional[str] = None
    client_id: Optional[str] = None


class GatewayMetrics(BaseModel):
    """Aggregated metrics."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    by_provider: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    by_model: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


# ==================== Load Balancer ====================

class LoadBalancer:
    """Load balancer for provider selection."""
    
    def __init__(self, strategy: LoadBalancerStrategy = LoadBalancerStrategy.LEAST_LATENCY):
        self.strategy = strategy
        self._latencies: Dict[str, List[float]] = defaultdict(list)
        self._round_robin_index: Dict[str, int] = defaultdict(int)
        self._lock = asyncio.Lock()
    
    def record_latency(self, provider: str, latency_ms: float):
        """Record latency for provider."""
        self._latencies[provider].append(latency_ms)
        # Keep last 100 measurements
        if len(self._latencies[provider]) > 100:
            self._latencies[provider] = self._latencies[provider][-100:]
    
    def get_avg_latency(self, provider: str) -> float:
        """Get average latency for provider."""
        latencies = self._latencies.get(provider, [])
        if not latencies:
            return 0.0
        return sum(latencies) / len(latencies)
    
    async def select(
        self,
        providers: List[ProviderConfig],
        model: Optional[str] = None
    ) -> Optional[ProviderConfig]:
        """Select a provider based on strategy."""
        async with self._lock:
            # Filter enabled providers that support the model
            available = [
                p for p in providers
                if p.enabled and (model is None or model in p.models or not p.models)
            ]
            
            if not available:
                return None
            
            if self.strategy == LoadBalancerStrategy.ROUND_ROBIN:
                return self._round_robin_select(available)
            elif self.strategy == LoadBalancerStrategy.LEAST_LATENCY:
                return self._least_latency_select(available)
            elif self.strategy == LoadBalancerStrategy.WEIGHTED:
                return self._weighted_select(available)
            elif self.strategy == LoadBalancerStrategy.RANDOM:
                return random.choice(available)
            
            return available[0]
    
    def _round_robin_select(self, providers: List[ProviderConfig]) -> ProviderConfig:
        """Round-robin selection."""
        key = "default"
        idx = self._round_robin_index[key] % len(providers)
        self._round_robin_index[key] = idx + 1
        return providers[idx]
    
    def _least_latency_select(self, providers: List[ProviderConfig]) -> ProviderConfig:
        """Select provider with lowest average latency."""
        best = None
        best_latency = float('inf')
        
        for p in providers:
            latency = self.get_avg_latency(p.name)
            if latency < best_latency:
                best_latency = latency
                best = p
        
        return best or providers[0]
    
    def _weighted_select(self, providers: List[ProviderConfig]) -> ProviderConfig:
        """Weighted random selection."""
        weights = [p.weight for p in providers]
        total = sum(weights)
        if total == 0:
            return providers[0]
        
        r = random.uniform(0, total)
        cumulative = 0
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                return providers[i]
        return providers[-1]


# ==================== Key Rotator ====================

class KeyRotator:
    """API key rotation with automatic failover on rate limits."""
    
    def __init__(self):
        self._key_indices: Dict[str, int] = defaultdict(int)
        self._key_failures: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._key_last_used: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._lock = asyncio.Lock()
        self._cooldown_seconds = 60  # Cooldown after rate limit
    
    async def get_key(self, provider_name: str, keys: List[str]) -> Optional[str]:
        """Get next available key for provider."""
        async with self._lock:
            if not keys:
                return None
            
            # Check if current key is in cooldown
            current_idx = self._key_indices[provider_name]
            current_key = keys[current_idx] if current_idx < len(keys) else keys[0]
            
            # If current key has recent failures, try next
            if self._should_skip_key(provider_name, current_key):
                return await self._rotate_key(provider_name, keys)
            
            return current_key
    
    def _should_skip_key(self, provider_name: str, key: str) -> bool:
        """Check if key should be skipped due to recent failures."""
        failures = self._key_failures[provider_name].get(key, 0)
        last_used = self._key_last_used[provider_name].get(key, 0)
        
        # Skip if too many failures recently
        if failures >= 3 and (time.time() - last_used) < self._cooldown_seconds:
            return True
        return False
    
    async def _rotate_key(self, provider_name: str, keys: List[str]) -> Optional[str]:
        """Rotate to next available key."""
        current_idx = self._key_indices[provider_name]
        
        for i in range(1, len(keys) + 1):
            next_idx = (current_idx + i) % len(keys)
            key = keys[next_idx]
            
            if not self._should_skip_key(provider_name, key):
                self._key_indices[provider_name] = next_idx
                return key
        
        # All keys in cooldown, return least recently used
        return keys[self._key_indices[provider_name]]
    
    async def record_success(self, provider_name: str, key: str):
        """Record successful request."""
        async with self._lock:
            self._key_failures[provider_name][key] = 0
            self._key_last_used[provider_name][key] = time.time()
    
    async def record_failure(self, provider_name: str, key: str, is_rate_limit: bool = False):
        """Record failed request."""
        async with self._lock:
            if is_rate_limit:
                self._key_failures[provider_name][key] += 2  # Weight rate limits more
            else:
                self._key_failures[provider_name][key] += 1
            self._key_last_used[provider_name][key] = time.time()


# ==================== Budget Tracker ====================

class BudgetTracker:
    """Track costs and enforce budget limits."""
    
    def __init__(self, config: BudgetConfig):
        self.config = config
        self._daily_spend: Dict[str, float] = defaultdict(float)  # date -> spend
        self._monthly_spend: Dict[str, float] = defaultdict(float)  # YYYY-MM -> spend
        self._request_costs: List[Tuple[float, float]] = []  # (timestamp, cost)
        self._lock = asyncio.Lock()
        self._alerts_sent: Dict[str, bool] = {}
    
    def _get_date_key(self) -> str:
        return datetime.utcnow().strftime("%Y-%m-%d")
    
    def _get_month_key(self) -> str:
        return datetime.utcnow().strftime("%Y-%m")
    
    async def check_budget(self, estimated_cost: float) -> Tuple[bool, Optional[str]]:
        """Check if request would exceed budget."""
        async with self._lock:
            date_key = self._get_date_key()
            month_key = self._get_month_key()
            
            daily_spend = self._daily_spend[date_key]
            monthly_spend = self._monthly_spend[month_key]
            
            # Check per-request limit
            if estimated_cost > self.config.per_request_limit_usd:
                return False, f"Request cost ${estimated_cost:.4f} exceeds per-request limit ${self.config.per_request_limit_usd}"
            
            # Check daily limit
            if daily_spend + estimated_cost > self.config.daily_limit_usd:
                return False, f"Daily budget exceeded: ${daily_spend:.2f} + ${estimated_cost:.4f} > ${self.config.daily_limit_usd}"
            
            # Check monthly limit
            if monthly_spend + estimated_cost > self.config.monthly_limit_usd:
                return False, f"Monthly budget exceeded: ${monthly_spend:.2f} + ${estimated_cost:.4f} > ${self.config.monthly_limit_usd}"
            
            # Check alert thresholds
            daily_pct = (daily_spend + estimated_cost) / self.config.daily_limit_usd
            monthly_pct = (monthly_spend + estimated_cost) / self.config.monthly_limit_usd
            
            if daily_pct >= self.config.alert_threshold:
                alert_key = f"daily_{date_key}"
                if not self._alerts_sent.get(alert_key):
                    logger.warning(f"Daily budget alert: {daily_pct*100:.1f}% used")
                    self._alerts_sent[alert_key] = True
            
            if monthly_pct >= self.config.alert_threshold:
                alert_key = f"monthly_{month_key}"
                if not self._alerts_sent.get(alert_key):
                    logger.warning(f"Monthly budget alert: {monthly_pct*100:.1f}% used")
                    self._alerts_sent[alert_key] = True
            
            return True, None
    
    async def record_spend(self, cost: float, tokens: int = 0):
        """Record actual spend after request."""
        async with self._lock:
            date_key = self._get_date_key()
            month_key = self._get_month_key()
            
            self._daily_spend[date_key] += cost
            self._monthly_spend[month_key] += cost
            self._request_costs.append((time.time(), cost))
            
            # Cleanup old entries (keep last 30 days)
            cutoff = time.time() - (30 * 24 * 3600)
            self._request_costs = [(ts, c) for ts, c in self._request_costs if ts > cutoff]
    
    async def get_spend_summary(self) -> Dict[str, Any]:
        """Get current spend summary."""
        async with self._lock:
            date_key = self._get_date_key()
            month_key = self._get_month_key()
            
            return {
                "daily_spend_usd": round(self._daily_spend[date_key], 4),
                "daily_limit_usd": self.config.daily_limit_usd,
                "daily_remaining_usd": round(self.config.daily_limit_usd - self._daily_spend[date_key], 4),
                "monthly_spend_usd": round(self._monthly_spend[month_key], 4),
                "monthly_limit_usd": self.config.monthly_limit_usd,
                "monthly_remaining_usd": round(self.config.monthly_limit_usd - self._monthly_spend[month_key], 4),
                "total_requests_30d": len(self._request_costs),
                "total_cost_30d": round(sum(c for _, c in self._request_costs), 4),
            }


# ==================== Request/Response Logger ====================

class RequestLogger:
    """Log requests and responses to JSONL file."""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "gateway_requests.jsonl"
        self._lock = asyncio.Lock()
    
    async def log(self, entry: RequestLogEntry):
        """Log request/response entry."""
        async with self._lock:
            with open(self.log_file, "a") as f:
                f.write(entry.model_dump_json() + "\n")


# ==================== Metrics Collector ====================

class MetricsCollector:
    """Collect and expose Prometheus metrics."""
    
    def __init__(self):
        self._counters: Dict[str, int] = defaultdict(int)
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._gauges: Dict[str, float] = {}
        self._lock = asyncio.Lock()
    
    def increment(self, name: str, labels: Dict[str, str] = None, value: int = 1):
        key = self._make_key(name, labels)
        self._counters[key] += value
    
    def observe(self, name: str, value: float, labels: Dict[str, str] = None):
        key = self._make_key(name, labels)
        self._histograms[key].append(value)
        if len(self._histograms[key]) > 1000:
            self._histograms[key] = self._histograms[key][-1000:]
    
    def set_gauge(self, name: str, value: float, labels: Dict[str, str] = None):
        key = self._make_key(name, labels)
        self._gauges[key] = value
    
    def _make_key(self, name: str, labels: Dict[str, str] = None) -> str:
        if not labels:
            return name
        label_str = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        return f'{name}{{{label_str}}}'
    
    def generate_prometheus(self) -> str:
        """Generate Prometheus exposition format."""
        lines = []
        
        # Counters
        for key, value in self._counters.items():
            base_name = key.split('{')[0]
            lines.append(f"# TYPE {base_name} counter")
            lines.append(f"{key} {value}")
        
        # Histograms
        for key, values in self._histograms.items():
            if not values:
                continue
            base_name = key.split('{')[0]
            lines.append(f"# TYPE {base_name} histogram")
            
            sorted_values = sorted(values)
            count = len(sorted_values)
            sum_values = sum(sorted_values)
            
            lines.append(f'{key}_count {count}')
            lines.append(f'{key}_sum {sum_values}')
            
            for quantile in [0.5, 0.9, 0.95, 0.99]:
                idx = int(count * quantile)
                idx = min(idx, count - 1)
                lines.append(f'{key}{{quantile="{quantile}"}} {sorted_values[idx]}')
        
        # Gauges
        for key, value in self._gauges.items():
            base_name = key.split('{')[0]
            lines.append(f"# TYPE {base_name} gauge")
            lines.append(f"{key} {value}")
        
        return "\n".join(lines) + "\n"


# ==================== Provider Adapters ====================

class ProviderAdapter:
    """Base class for provider-specific request/response handling."""
    
    def __init__(self, config: ProviderConfig):
        self.config = config
    
    def prepare_request(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        stream: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """Prepare request payload for provider."""
        raise NotImplementedError
    
    def parse_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Parse provider response to standard format."""
        raise NotImplementedError
    
    def parse_stream_chunk(self, chunk: str) -> Optional[Dict[str, Any]]:
        """Parse streaming chunk."""
        raise NotImplementedError
    
    def calculate_cost(self, prompt_tokens: int, completion_tokens: int, model: str) -> float:
        """Calculate cost for request."""
        caps = self.config.get_model_caps(model)
        input_cost = (prompt_tokens / 1000) * caps.cost_per_1k_input
        output_cost = (completion_tokens / 1000) * caps.cost_per_1k_output
        return input_cost + output_cost


class OpenAIAdapter(ProviderAdapter):
    """OpenAI API adapter."""
    
    def prepare_request(self, messages, model, stream=False, **kwargs):
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            **{k: v for k, v in kwargs.items() if v is not None}
        }
    
    def parse_response(self, response):
        choice = response.get("choices", [{}])[0]
        usage = response.get("usage", {})
        return {
            "content": choice.get("message", {}).get("content", ""),
            "role": choice.get("message", {}).get("role", "assistant"),
            "finish_reason": choice.get("finish_reason"),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            "model": response.get("model"),
            "id": response.get("id"),
        }
    
    def parse_stream_chunk(self, chunk):
        if not chunk.startswith("data: "):
            return None
        data = chunk[6:].strip()
        if data == "[DONE]":
            return {"done": True}
        try:
            parsed = json.loads(data)
            choice = parsed.get("choices", [{}])[0]
            delta = choice.get("delta", {})
            if "content" in delta:
                return {"content": delta["content"], "done": False}
            return {"done": choice.get("finish_reason") is not None}
        except json.JSONDecodeError:
            return None


class AnthropicAdapter(ProviderAdapter):
    """Anthropic API adapter."""
    
    def prepare_request(self, messages, model, stream=False, **kwargs):
        # Convert OpenAI format to Anthropic
        system_msg = None
        anthropic_messages = []
        
        for msg in messages:
            if msg["role"] == "system":
                system_msg = msg["content"]
            else:
                anthropic_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        
        payload = {
            "model": model,
            "messages": anthropic_messages,
            "stream": stream,
            "max_tokens": kwargs.get("max_tokens", 4096),
        }
        
        if system_msg:
            payload["system"] = system_msg
        
        # Add other params
        for k, v in kwargs.items():
            if k not in ["max_tokens", "messages", "model", "stream"] and v is not None:
                payload[k] = v
        
        return payload
    
    def parse_response(self, response):
        usage = response.get("usage", {})
        return {
            "content": response.get("content", [{}])[0].get("text", ""),
            "role": "assistant",
            "finish_reason": response.get("stop_reason"),
            "usage": {
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            },
            "model": response.get("model"),
            "id": response.get("id"),
        }
    
    def parse_stream_chunk(self, chunk):
        if not chunk.startswith("data: "):
            return None
        data = chunk[6:].strip()
        if not data:
            return None
        try:
            parsed = json.loads(data)
            if parsed.get("type") == "content_block_delta":
                return {"content": parsed.get("delta", {}).get("text", ""), "done": False}
            elif parsed.get("type") == "message_stop":
                return {"done": True}
            return {"done": False}
        except json.JSONDecodeError:
            return None


class GoogleAdapter(ProviderAdapter):
    """Google Gemini API adapter."""
    
    def prepare_request(self, messages, model, stream=False, **kwargs):
        # Convert to Gemini format
        contents = []
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
        
        return {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": kwargs.get("max_tokens", 4096),
                "temperature": kwargs.get("temperature", 0.7),
                "topP": kwargs.get("top_p", 0.95),
            },
        }
    
    def parse_response(self, response):
        candidate = response.get("candidates", [{}])[0]
        usage = response.get("usageMetadata", {})
        return {
            "content": candidate.get("content", {}).get("parts", [{}])[0].get("text", ""),
            "role": "assistant",
            "finish_reason": candidate.get("finishReason"),
            "usage": {
                "prompt_tokens": usage.get("promptTokenCount", 0),
                "completion_tokens": usage.get("candidatesTokenCount", 0),
                "total_tokens": usage.get("totalTokenCount", 0),
            },
            "model": response.get("modelVersion"),
            "id": response.get("name"),
        }
    
    def parse_stream_chunk(self, chunk):
        # Gemini streaming is different - simplified
        return None


class OllamaAdapter(ProviderAdapter):
    """Ollama local API adapter."""
    
    def prepare_request(self, messages, model, stream=False, **kwargs):
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "top_p": kwargs.get("top_p", 0.9),
                "num_predict": kwargs.get("max_tokens", 4096),
            }
        }
    
    def parse_response(self, response):
        return {
            "content": response.get("message", {}).get("content", ""),
            "role": "assistant",
            "finish_reason": "stop" if response.get("done") else "length",
            "usage": {
                "prompt_tokens": response.get("prompt_eval_count", 0),
                "completion_tokens": response.get("eval_count", 0),
                "total_tokens": response.get("prompt_eval_count", 0) + response.get("eval_count", 0),
            },
            "model": response.get("model"),
            "id": str(uuid.uuid4())[:8],
        }
    
    def parse_stream_chunk(self, chunk):
        try:
            parsed = json.loads(chunk)
            if "message" in parsed and "content" in parsed["message"]:
                return {"content": parsed["message"]["content"], "done": parsed.get("done", False)}
            return {"done": parsed.get("done", False)}
        except json.JSONDecodeError:
            return None


class LocalAdapter(ProviderAdapter):
    """Local model adapter (e.g., llama.cpp, vLLM)."""
    
    def prepare_request(self, messages, model, stream=False, **kwargs):
        # OpenAI-compatible format for local servers
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            "max_tokens": kwargs.get("max_tokens", 4096),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
        }
    
    def parse_response(self, response):
        choice = response.get("choices", [{}])[0]
        usage = response.get("usage", {})
        return {
            "content": choice.get("message", {}).get("content", ""),
            "role": choice.get("message", {}).get("role", "assistant"),
            "finish_reason": choice.get("finish_reason"),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            "model": response.get("model"),
            "id": response.get("id"),
        }
    
    def parse_stream_chunk(self, chunk):
        return OpenAIAdapter(self.config).parse_stream_chunk(chunk)


class OpenRouterAdapter(ProviderAdapter):
    """OpenRouter API adapter (OpenAI-compatible with extra headers)."""
    
    def prepare_request(self, messages, model, stream=False, **kwargs):
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            **{k: v for k, v in kwargs.items() if v is not None}
        }
        return payload
    
    def parse_response(self, response):
        return OpenAIAdapter(self.config).parse_response(response)
    
    def parse_stream_chunk(self, chunk):
        return OpenAIAdapter(self.config).parse_stream_chunk(chunk)


# ==================== Main Gateway Class ====================

class APIGateway:
    """
    Multi-provider API Gateway for LLM inference.
    
    Features:
    - Multi-provider support (OpenAI, Anthropic, Google, Cohere, Together, Groq, Ollama, Local, OpenRouter)
    - Load balancing (round-robin, least-latency, weighted, random)
    - Key rotation with automatic failover on rate limits
    - Fallback chains (local → cloud)
    - Budget tracking with daily/monthly limits
    - Request/response logging (JSONL)
    - Prometheus metrics
    - OpenAI-compatible API
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        log_dir: str = "logs",
        budget_config: Optional[BudgetConfig] = None,
        load_balancer_strategy: LoadBalancerStrategy = LoadBalancerStrategy.LEAST_LATENCY,
    ):
        self.config_path = Path(config_path) if config_path else None
        self.log_dir = log_dir
        
        # Components
        self.providers: List[ProviderConfig] = []
        self.adapters: Dict[ProviderType, type] = {
            ProviderType.OPENAI: OpenAIAdapter,
            ProviderType.ANTHROPIC: AnthropicAdapter,
            ProviderType.GOOGLE: GoogleAdapter,
            ProviderType.COHERE: OpenAIAdapter,  # Cohere uses OpenAI-compatible API
            ProviderType.TOGETHER: OpenAIAdapter,  # Together uses OpenAI-compatible API
            ProviderType.GROQ: OpenAIAdapter,  # Groq uses OpenAI-compatible API
            ProviderType.OLLAMA: OllamaAdapter,
            ProviderType.LOCAL: LocalAdapter,
            ProviderType.OPENROUTER: OpenRouterAdapter,
            ProviderType.LITELLM: OpenAIAdapter,  # LiteLLM proxy uses OpenAI format
        }
        
        self.load_balancer = LoadBalancer(load_balancer_strategy)
        self.key_rotator = KeyRotator()
        self.budget_tracker = BudgetTracker(budget_config or BudgetConfig())
        self.request_logger = RequestLogger(log_dir)
        self.metrics = MetricsCollector()
        
        # HTTP client
        self._client: Optional[httpx.AsyncClient] = None
        self._provider_instances: Dict[str, ProviderAdapter] = {}
        
        # Stats
        self._start_time = time.time()
        
        # Load config if provided
        if self.config_path and self.config_path.exists():
            self.load_config(str(self.config_path))
    
    def load_config(self, config_path: str):
        """Load provider configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f) or {}
        
        for provider_config in config.get("providers", []):
            # Convert string enums
            provider_config["type"] = ProviderType(provider_config["type"])
            
            # Convert model capabilities
            models = {}
            for model_name, caps in provider_config.get("models", {}).items():
                models[model_name] = ModelCapabilities(**caps)
            provider_config["models"] = models
            
            provider = ProviderConfig(**provider_config)
            self.add_provider(provider)
    
    def add_provider(self, provider: ProviderConfig):
        """Add a provider to the gateway."""
        self.providers.append(provider)
        # Sort by priority for fallback chain
        self.providers.sort(key=lambda p: p.priority)
        
        # Create adapter instance
        adapter_class = self.adapters.get(provider.type, OpenAIAdapter)
        self._provider_instances[provider.name] = adapter_class(provider)
        
        logger.info(f"Added provider: {provider.name} ({provider.type.value})")
    
    def remove_provider(self, provider_name: str):
        """Remove a provider."""
        self.providers = [p for p in self.providers if p.name != provider_name]
        self._provider_instances.pop(provider_name, None)
    
    async def start(self):
        """Start the gateway (initialize HTTP client)."""
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
        )
        logger.info("API Gateway started")
    
    async def stop(self):
        """Stop the gateway (close HTTP client)."""
        if self._client:
            await self._client.aclose()
        logger.info("API Gateway stopped")
    
    # ==================== Core API ====================
    
    async def complete(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        provider: Optional[str] = None,
        stream: bool = False,
        client_id: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Complete a chat request.
        
        Args:
            messages: List of message dicts with role and content
            model: Model name (optional, uses provider default)
            provider: Specific provider name (optional, uses load balancer)
            stream: Whether to stream response
            client_id: Client identifier for logging/budget
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
        
        Returns:
            Standardized response dict with content, usage, model, etc.
        """
        if stream:
            raise ValueError("Use stream_complete() for streaming responses")
        
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        # Select provider
        selected_provider = await self._select_provider(model, provider)
        if not selected_provider:
            raise Exception("No available provider")
        
        # Get API key
        api_key = await self.key_rotator.get_key(selected_provider.name, selected_provider.api_keys)
        if not api_key and selected_provider.type not in [ProviderType.OLLAMA, ProviderType.LOCAL]:
            raise Exception(f"No available API key for {selected_provider.name}")
        
        # Prepare request
        adapter = self._provider_instances[selected_provider.name]
        request_payload = adapter.prepare_request(messages, model or selected_provider.default_model or "", **kwargs)
        
        # Estimate cost for budget check
        estimated_tokens = self._estimate_tokens(messages) + kwargs.get("max_tokens", 1000)
        estimated_cost = self._estimate_cost(selected_provider, model or selected_provider.default_model, estimated_tokens)
        
        # Check budget
        budget_ok, budget_error = await self.budget_tracker.check_budget(estimated_cost)
        if not budget_ok:
            raise Exception(f"Budget exceeded: {budget_error}")
        
        # Execute request with retries
        response = await self._execute_with_retry(
            selected_provider,
            api_key,
            request_payload,
            model or selected_provider.default_model
        )
        
        # Parse response
        parsed = adapter.parse_response(response)
        
        # Calculate actual cost
        usage = parsed.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        actual_cost = adapter.calculate_cost(prompt_tokens, completion_tokens, model or selected_provider.default_model)
        
        # Record metrics
        latency_ms = (time.time() - start_time) * 1000
        await self._record_success(
            request_id, selected_provider, model or selected_provider.default_model,
            prompt_tokens, completion_tokens, actual_cost, latency_ms, client_id
        )
        
        await self.key_rotator.record_success(selected_provider.name, api_key or "")
        
        return {
            **parsed,
            "provider": selected_provider.name,
            "cost_usd": round(actual_cost, 6),
            "latency_ms": round(latency_ms, 2),
        }
    
    async def stream_complete(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        provider: Optional[str] = None,
        client_id: Optional[str] = None,
        **kwargs
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Stream a chat completion.
        
        Yields:
            Dict with content, done flag, and metadata
        """
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        # Select provider
        selected_provider = await self._select_provider(model, provider)
        if not selected_provider:
            raise Exception("No available provider")
        
        # Get API key
        api_key = await self.key_rotator.get_key(selected_provider.name, selected_provider.api_keys)
        if not api_key and selected_provider.type not in [ProviderType.OLLAMA, ProviderType.LOCAL]:
            raise Exception(f"No available API key for {selected_provider.name}")
        
        # Prepare request
        adapter = self._provider_instances[selected_provider.name]
        request_payload = adapter.prepare_request(
            messages, model or selected_provider.default_model or "", stream=True, **kwargs
        )
        
        # Execute streaming request
        async for chunk in self._execute_stream(
            selected_provider,
            api_key,
            request_payload,
            adapter,
            model or selected_provider.default_model,
            request_id,
            client_id,
            start_time
        ):
            yield chunk
    
    # ==================== Internal Methods ====================
    
    async def _select_provider(
        self,
        model: Optional[str],
        preferred_provider: Optional[str]
    ) -> Optional[ProviderConfig]:
        """Select provider using load balancer or preference."""
        # If specific provider requested, use it if available
        if preferred_provider:
            for p in self.providers:
                if p.name == preferred_provider and p.enabled:
                    return p
        
        # Use load balancer
        return await self.load_balancer.select(self.providers, model)
    
    async def _execute_with_retry(
        self,
        provider: ProviderConfig,
        api_key: str,
        payload: Dict[str, Any],
        model: str
    ) -> Dict[str, Any]:
        """Execute request with retry logic."""
        last_error = None
        
        for attempt in range(provider.max_retries + 1):
            try:
                response = await self._make_request(provider, api_key, payload)
                
                # Check for rate limit
                if response.get("error", {}).get("code") == "rate_limit_exceeded":
                    await self.key_rotator.record_failure(provider.name, api_key, is_rate_limit=True)
                    
                    # Try next key
                    if attempt < provider.max_retries:
                        api_key = await self.key_rotator.get_key(provider.name, provider.api_keys)
                        if not api_key:
                            break
                        await asyncio.sleep(provider.retry_delay * (attempt + 1))
                        continue
                
                return response
                
            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code == 429:  # Rate limited
                    await self.key_rotator.record_failure(provider.name, api_key, is_rate_limit=True)
                    if attempt < provider.max_retries:
                        api_key = await self.key_rotator.get_key(provider.name, provider.api_keys)
                        if not api_key:
                            break
                        await asyncio.sleep(provider.retry_delay * (attempt + 1))
                        continue
                elif e.response.status_code >= 500:
                    # Server error, retry
                    await asyncio.sleep(provider.retry_delay * (attempt + 1))
                    continue
                else:
                    # Client error, don't retry
                    raise
                    
            except Exception as e:
                last_error = e
                await self.key_rotator.record_failure(provider.name, api_key)
                if attempt < provider.max_retries:
                    await asyncio.sleep(provider.retry_delay * (attempt + 1))
                    continue
        
        raise Exception(f"Request failed after {provider.max_retries + 1} attempts: {last_error}")
    
    async def _make_request(
        self,
        provider: ProviderConfig,
        api_key: str,
        payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Make HTTP request to provider."""
        headers = {
            "Content-Type": "application/json",
            **provider.headers,
        }
        
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        
        # Special headers for OpenRouter
        if provider.type == ProviderType.OPENROUTER:
            headers["HTTP-Referer"] = "https://github.com/ai-swarm"
            headers["X-Title"] = "AI Swarm"
        
        url = f"{provider.base_url.rstrip('/')}/chat/completions"
        
        response = await self._client.post(
            url,
            json=payload,
            headers=headers,
            timeout=provider.timeout
        )
        response.raise_for_status()
        return response.json()
    
    async def _execute_stream(
        self,
        provider: ProviderConfig,
        api_key: str,
        payload: Dict[str, Any],
        adapter: ProviderAdapter,
        model: str,
        request_id: str,
        client_id: Optional[str],
        start_time: float
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute streaming request."""
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **provider.headers,
        }
        
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        
        if provider.type == ProviderType.OPENROUTER:
            headers["HTTP-Referer"] = "https://github.com/ai-swarm"
            headers["X-Title"] = "AI Swarm"
        
        url = f"{provider.base_url.rstrip('/')}/chat/completions"
        
        total_content = ""
        prompt_tokens = 0
        completion_tokens = 0
        
        try:
            async with self._client.stream(
                "POST", url, json=payload, headers=headers, timeout=provider.timeout
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    
                    chunk = adapter.parse_stream_chunk(line)
                    if chunk:
                        if chunk.get("done"):
                            # Stream complete
                            completion_tokens = len(total_content.split())  # Rough estimate
                            actual_cost = adapter.calculate_cost(prompt_tokens, completion_tokens, model)
                            latency_ms = (time.time() - start_time) * 1000
                            
                            await self._record_success(
                                request_id, provider, model,
                                prompt_tokens, completion_tokens, actual_cost, latency_ms, client_id
                            )
                            
                            yield {
                                "content": "",
                                "done": True,
                                "provider": provider.name,
                                "model": model,
                                "cost_usd": round(actual_cost, 6),
                                "latency_ms": round(latency_ms, 2),
                            }
                            return
                        
                        content = chunk.get("content", "")
                        if content:
                            total_content += content
                            completion_tokens += len(content.split())
                            yield {
                                "content": content,
                                "done": False,
                                "provider": provider.name,
                                "model": model,
                            }
        
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            await self._record_error(request_id, provider, model, str(e), latency_ms, client_id)
            raise
    
    def _estimate_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Rough token estimation."""
        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        return total_chars // 4  # Rough approximation
    
    def _estimate_cost(self, provider: ProviderConfig, model: Optional[str], tokens: int) -> float:
        """Estimate cost for budget check."""
        if not model:
            model = provider.default_model
        caps = provider.get_model_caps(model or "")
        # Assume 50/50 split for estimation
        input_tokens = tokens // 2
        output_tokens = tokens // 2
        return (input_tokens / 1000) * caps.cost_per_1k_input + (output_tokens / 1000) * caps.cost_per_1k_output
    
    async def _record_success(
        self,
        request_id: str,
        provider: ProviderConfig,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
        latency_ms: float,
        client_id: Optional[str]
    ):
        """Record successful request."""
        total_tokens = prompt_tokens + completion_tokens
        
        # Log request
        entry = RequestLogEntry(
            timestamp=datetime.utcnow().isoformat() + "Z",
            request_id=request_id,
            provider=provider.name,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            status="success",
            client_id=client_id,
        )
        await self.request_logger.log(entry)
        
        # Update budget
        await self.budget_tracker.record_spend(cost, total_tokens)
        
        # Update metrics
        self.metrics.increment("gateway_requests_total", {"provider": provider.name, "model": model, "status": "success"})
        self.metrics.observe("gateway_request_latency_ms", latency_ms, {"provider": provider.name, "model": model})
        self.metrics.increment("gateway_tokens_total", {"provider": provider.name, "type": "prompt"}, prompt_tokens)
        self.metrics.increment("gateway_tokens_total", {"provider": provider.name, "type": "completion"}, completion_tokens)
        self.metrics.increment("gateway_cost_usd_total", {"provider": provider.name}, int(cost * 1000000))  # Microdollars
        
        # Record latency for load balancer
        self.load_balancer.record_latency(provider.name, latency_ms)
    
    async def _record_error(
        self,
        request_id: str,
        provider: ProviderConfig,
        model: str,
        error: str,
        latency_ms: float,
        client_id: Optional[str]
    ):
        """Record failed request."""
        entry = RequestLogEntry(
            timestamp=datetime.utcnow().isoformat() + "Z",
            request_id=request_id,
            provider=provider.name,
            model=model,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            latency_ms=latency_ms,
            status="error",
            error=error,
            client_id=client_id,
        )
        await self.request_logger.log(entry)
        
        self.metrics.increment("gateway_requests_total", {"provider": provider.name, "model": model, "status": "error"})
    
    # ==================== Utility Methods ====================
    
    async def get_models(self) -> List[Dict[str, Any]]:
        """Get list of all available models across providers."""
        models = []
        for provider in self.providers:
            if not provider.enabled:
                continue
            for model_name, caps in provider.models.items():
                models.append({
                    "id": model_name,
                    "provider": provider.name,
                    "provider_type": provider.type.value,
                    "capabilities": caps.model_dump(),
                    "default": model_name == provider.default_model,
                })
        return models
    
    async def get_provider_status(self) -> List[Dict[str, Any]]:
        """Get status of all providers."""
        status = []
        for provider in self.providers:
            avg_latency = self.load_balancer.get_avg_latency(provider.name)
            status.append({
                "name": provider.name,
                "type": provider.type.value,
                "enabled": provider.enabled,
                "models": list(provider.models.keys()),
                "default_model": provider.default_model,
                "avg_latency_ms": round(avg_latency, 2),
                "key_count": len(provider.api_keys),
                "zdr_compliant": provider.zdr_compliant,
                "priority": provider.priority,
            })
        return status
    
    async def get_budget_status(self) -> Dict[str, Any]:
        """Get current budget status."""
        return await self.budget_tracker.get_spend_summary()
    
    async def get_metrics(self) -> str:
        """Get Prometheus metrics."""
        # Update gauges
        self.metrics.set_gauge("gateway_uptime_seconds", time.time() - self._start_time)
        self.metrics.set_gauge("gateway_providers_total", len(self.providers))
        self.metrics.set_gauge("gateway_providers_enabled", sum(1 for p in self.providers if p.enabled))
        
        budget = await self.budget_tracker.get_spend_summary()
        self.metrics.set_gauge("gateway_budget_daily_spend_usd", budget["daily_spend_usd"])
        self.metrics.set_gauge("gateway_budget_daily_limit_usd", budget["daily_limit_usd"])
        self.metrics.set_gauge("gateway_budget_monthly_spend_usd", budget["monthly_spend_usd"])
        self.metrics.set_gauge("gateway_budget_monthly_limit_usd", budget["monthly_limit_usd"])
        
        return self.metrics.generate_prometheus()
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check endpoint."""
        healthy_providers = sum(1 for p in self.providers if p.enabled)
        return {
            "status": "healthy" if healthy_providers > 0 else "degraded",
            "gateway": "api-gateway",
            "uptime_seconds": time.time() - self._start_time,
            "providers": {
                "total": len(self.providers),
                "enabled": healthy_providers,
            },
        }


# ==================== Factory Functions ====================

def create_gateway_from_env() -> APIGateway:
    """Create gateway from environment variables."""
    gateway = APIGateway()
    
    # OpenAI
    if os.getenv("OPENAI_API_KEY"):
        gateway.add_provider(ProviderConfig(
            name="openai",
            type=ProviderType.OPENAI,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_keys=[os.getenv("OPENAI_API_KEY")],
            default_model=os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini"),
            models={
                "gpt-4o": ModelCapabilities(max_tokens=4096, max_context=128000, cost_per_1k_input=0.005, cost_per_1k_output=0.015),
                "gpt-4o-mini": ModelCapabilities(max_tokens=4096, max_context=128000, cost_per_1k_input=0.00015, cost_per_1k_output=0.0006),
                "gpt-4-turbo": ModelCapabilities(max_tokens=4096, max_context=128000, cost_per_1k_input=0.01, cost_per_1k_output=0.03),
                "gpt-3.5-turbo": ModelCapabilities(max_tokens=4096, max_context=16384, cost_per_1k_input=0.0005, cost_per_1k_output=0.0015),
            },
            priority=10,
        ))
    
    # Anthropic
    if os.getenv("ANTHROPIC_API_KEY"):
        gateway.add_provider(ProviderConfig(
            name="anthropic",
            type=ProviderType.ANTHROPIC,
            base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            api_keys=[os.getenv("ANTHROPIC_API_KEY")],
            default_model=os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-3-5-sonnet-20241022"),
            models={
                "claude-3-5-sonnet-20241022": ModelCapabilities(max_tokens=8192, max_context=200000, cost_per_1k_input=0.003, cost_per_1k_output=0.015),
                "claude-3-5-haiku-20241022": ModelCapabilities(max_tokens=8192, max_context=200000, cost_per_1k_input=0.0008, cost_per_1k_output=0.004),
                "claude-3-opus-20240229": ModelCapabilities(max_tokens=4096, max_context=200000, cost_per_1k_input=0.015, cost_per_1k_output=0.075),
            },
            priority=20,
        ))
    
    # Google
    if os.getenv("GOOGLE_API_KEY"):
        gateway.add_provider(ProviderConfig(
            name="google",
            type=ProviderType.GOOGLE,
            base_url=os.getenv("GOOGLE_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
            api_keys=[os.getenv("GOOGLE_API_KEY")],
            default_model=os.getenv("GOOGLE_DEFAULT_MODEL", "gemini-1.5-flash"),
            models={
                "gemini-1.5-pro": ModelCapabilities(max_tokens=8192, max_context=2000000, cost_per_1k_input=0.00125, cost_per_1k_output=0.005),
                "gemini-1.5-flash": ModelCapabilities(max_tokens=8192, max_context=2000000, cost_per_1k_input=0.000075, cost_per_1k_output=0.0003),
            },
            priority=30,
        ))
    
    # Ollama (local)
    if os.getenv("OLLAMA_BASE_URL"):
        gateway.add_provider(ProviderConfig(
            name="ollama",
            type=ProviderType.OLLAMA,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            api_keys=[],  # No API key needed
            default_model=os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.1"),
            models={
                "llama3.1": ModelCapabilities(max_tokens=4096, max_context=128000),
                "llama3.1:70b": ModelCapabilities(max_tokens=4096, max_context=128000),
                "mistral": ModelCapabilities(max_tokens=4096, max_context=32768),
                "codellama": ModelCapabilities(max_tokens=4096, max_context=16384),
            },
            priority=0,  # Highest priority for local-first
            zdr_compliant=True,
        ))
    
    # Together AI
    if os.getenv("TOGETHER_API_KEY"):
        gateway.add_provider(ProviderConfig(
            name="together",
            type=ProviderType.TOGETHER,
            base_url=os.getenv("TOGETHER_BASE_URL", "https://api.together.xyz/v1"),
            api_keys=[os.getenv("TOGETHER_API_KEY")],
            default_model=os.getenv("TOGETHER_DEFAULT_MODEL", "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"),
            models={
                "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": ModelCapabilities(max_tokens=4096, max_context=128000, cost_per_1k_input=0.00088, cost_per_1k_output=0.00088),
                "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo": ModelCapabilities(max_tokens=4096, max_context=128000, cost_per_1k_input=0.005, cost_per_1k_output=0.005),
                "mistralai/Mixtral-8x7B-Instruct-v0.1": ModelCapabilities(max_tokens=4096, max_context=32768, cost_per_1k_input=0.0006, cost_per_1k_output=0.0006),
            },
            priority=40,
        ))
    
    # Groq
    if os.getenv("GROQ_API_KEY"):
        gateway.add_provider(ProviderConfig(
            name="groq",
            type=ProviderType.GROQ,
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            api_keys=[os.getenv("GROQ_API_KEY")],
            default_model=os.getenv("GROQ_DEFAULT_MODEL", "llama-3.1-70b-versatile"),
            models={
                "llama-3.1-70b-versatile": ModelCapabilities(max_tokens=8192, max_context=131072, cost_per_1k_input=0.00059, cost_per_1k_output=0.00079),
                "llama-3.1-8b-instant": ModelCapabilities(max_tokens=8192, max_context=131072, cost_per_1k_input=0.00005, cost_per_1k_output=0.00008),
                "mixtral-8x7b-32768": ModelCapabilities(max_tokens=8192, max_context=32768, cost_per_1k_input=0.00024, cost_per_1k_output=0.00024),
            },
            priority=50,
        ))
    
    # OpenRouter
    if os.getenv("OPENROUTER_API_KEY"):
        gateway.add_provider(ProviderConfig(
            name="openrouter",
            type=ProviderType.OPENROUTER,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_keys=[os.getenv("OPENROUTER_API_KEY")],
            default_model=os.getenv("OPENROUTER_DEFAULT_MODEL", "openai/gpt-4o-mini"),
            models={},  # Dynamic from OpenRouter
            priority=60,
        ))
    
    return gateway


# ==================== CLI ====================

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="API Gateway")
    parser.add_argument("--config", help="Path to config YAML")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--budget-daily", type=float, default=100.0)
    parser.add_argument("--budget-monthly", type=float, default=1000.0)
    parser.add_argument("--strategy", choices=["round_robin", "least_latency", "weighted", "random"], default="least_latency")
    args = parser.parse_args()
    
    budget_config = BudgetConfig(
        daily_limit_usd=args.budget_daily,
        monthly_limit_usd=args.budget_monthly,
    )
    
    strategy = LoadBalancerStrategy(args.strategy)
    
    gateway = APIGateway(
        config_path=args.config,
        log_dir=args.log_dir,
        budget_config=budget_config,
        load_balancer_strategy=strategy,
    )
    
    # If no config, create from env
    if not args.config or not Path(args.config).exists():
        gateway = create_gateway_from_env()
    
    await gateway.start()
    
    # Create FastAPI app for HTTP API
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse, PlainTextResponse
    from pydantic import BaseModel
    from typing import List, Optional
    import uvicorn
    
    app = FastAPI(title="AI Swarm API Gateway")
    
    class ChatRequest(BaseModel):
        messages: List[Dict[str, Any]]
        model: Optional[str] = None
        provider: Optional[str] = None
        stream: bool = False
        temperature: Optional[float] = 0.7
        max_tokens: Optional[int] = None
        top_p: Optional[float] = None
    
    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatRequest):
        try:
            if request.stream:
                async def stream_generator():
                    async for chunk in gateway.stream_complete(
                        request.messages,
                        model=request.model,
                        provider=request.provider,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens,
                        top_p=request.top_p,
                    ):
                        yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                
                return StreamingResponse(stream_generator(), media_type="text/event-stream")
            else:
                result = await gateway.complete(
                    request.messages,
                    model=request.model,
                    provider=request.provider,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    top_p=request.top_p,
                )
                return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/v1/models")
    async def list_models():
        return {"data": await gateway.get_models()}
    
    @app.get("/health")
    async def health():
        return await gateway.health_check()
    
    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(await gateway.get_metrics())
    
    @app.get("/admin/providers")
    async def providers():
        return await gateway.get_provider_status()
    
    @app.get("/admin/budget")
    async def budget():
        return await gateway.get_budget_status()
    
    logger.info(f"Starting HTTP server on {args.host}:{args.port}")
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    asyncio.run(main())