"""
P8-T7: Telemetry - OpenTelemetry Integration

Provides comprehensive observability:
- Distributed traces with spans
- Metrics (tokens, latency, cost, errors)
- Structured logging
- Multiple exporters (OTLP, Jaeger, Prometheus, Console)
- GenAI semantic conventions
"""

import asyncio
import contextvars
import json
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, Generator, List, Optional, Union
from functools import wraps

# OpenTelemetry imports
try:
    from opentelemetry import trace, metrics, baggage
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import (
        PeriodicExportingMetricReader,
        ConsoleMetricExporter,
    )
    from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.jaeger.thrift import JaegerExporter
    from opentelemetry.exporter.prometheus import PrometheusMetricReader
    from opentelemetry.propagate import set_global_textmap
    from opentelemetry.propagators.b3 import B3MultiFormat
    from opentelemetry.propagators.composite import CompositeHTTPPropagator
    from opentelemetry.trace import Status, StatusCode, SpanKind
    from opentelemetry.metrics import CallbackOptions, Observation
    HAS_OTEL = True
except ImportError:
    HAS_OTEL = False
    # Mock classes for type hints
    trace = None
    metrics = None
    
    class SpanKind:
        INTERNAL = "internal"
        SERVER = "server"
        CLIENT = "client"
        PRODUCER = "producer"
        CONSUMER = "consumer"
    
    class StatusCode:
        OK = "ok"
        ERROR = "error"
        UNSET = "unset"
    
    class Status:
        def __init__(self, status_code, description=None):
            self.status_code = status_code
            self.description = description

logger = logging.getLogger(__name__)


class ExporterType(Enum):
    """Supported exporter types."""
    CONSOLE = "console"
    OTLP = "otlp"
    JAEGER = "jaeger"
    PROMETHEUS = "prometheus"


@dataclass
class TelemetryConfig:
    """Telemetry configuration."""
    service_name: str = "ai-swarm"
    service_version: str = "1.0.0"
    environment: str = "development"
    
    # Exporters
    exporters: List[ExporterType] = field(default_factory=lambda: [ExporterType.CONSOLE])
    
    # OTLP
    otlp_endpoint: str = "http://localhost:4317"
    otlp_headers: Dict[str, str] = field(default_factory=dict)
    
    # Jaeger
    jaeger_agent_host: str = "localhost"
    jaeger_agent_port: int = 6831
    jaeger_collector_endpoint: Optional[str] = None
    
    # Prometheus
    prometheus_port: int = 9464
    
    # Sampling
    trace_sample_rate: float = 1.0
    
    # Resource attributes
    resource_attributes: Dict[str, str] = field(default_factory=dict)


@dataclass
class TraceContext:
    """Context for trace propagation."""
    trace_id: str
    span_id: str
    trace_flags: int = 1
    baggage: Dict[str, str] = field(default_factory=dict)
    
    def to_headers(self) -> Dict[str, str]:
        """Convert to W3C traceparent header."""
        return {
            "traceparent": f"00-{self.trace_id}-{self.span_id}-{self.trace_flags:02x}",
            "baggage": ",".join(f"{k}={v}" for k, v in self.baggage.items()) if self.baggage else "",
        }
    
    @classmethod
    def from_headers(cls, headers: Dict[str, str]) -> "TraceContext":
        """Extract from headers."""
        traceparent = headers.get("traceparent", "")
        parts = traceparent.split("-")
        if len(parts) >= 3:
            return cls(
                trace_id=parts[1],
                span_id=parts[2],
                trace_flags=int(parts[3], 16) if len(parts) > 3 else 1,
            )
        return cls(
            trace_id=uuid.uuid4().hex,
            span_id=uuid.uuid4().hex[:16],
        )


@dataclass
class MetricData:
    """Structured metric data."""
    name: str
    value: Union[int, float]
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    metric_type: str = "gauge"  # gauge, counter, histogram
    
    def to_otel_attributes(self) -> Dict[str, Any]:
        return {**self.labels, "value": self.value}


# GenAI Semantic Convention Attributes
class GenAIAttributes:
    """GenAI semantic convention attribute names."""
    
    # System
    SYSTEM = "gen_ai.system"
    MODEL = "gen_ai.model"
    PROVIDER = "gen_ai.provider"
    
    # Request
    PROMPT = "gen_ai.prompt"
    PROMPT_TOKENS = "gen_ai.prompt_tokens"
    COMPLETION = "gen_ai.completion"
    COMPLETION_TOKENS = "gen_ai.completion_tokens"
    TOTAL_TOKENS = "gen_ai.total_tokens"
    
    # Parameters
    TEMPERATURE = "gen_ai.temperature"
    TOP_P = "gen_ai.top_p"
    MAX_TOKENS = "gen_ai.max_tokens"
    FREQUENCY_PENALTY = "gen_ai.frequency_penalty"
    PRESENCE_PENALTY = "gen_ai.presence_penalty"
    STOP_SEQUENCES = "gen_ai.stop_sequences"
    
    # Response
    RESPONSE_ID = "gen_ai.response_id"
    RESPONSE_MODEL = "gen_ai.response_model"
    FINISH_REASON = "gen_ai.finish_reason"
    
    # Cost
    COST = "gen_ai.cost"
    COST_CURRENCY = "gen_ai.cost_currency"
    
    # Tool/Function calling
    TOOL_CALLS = "gen_ai.tool_calls"
    TOOL_CALL_ID = "gen_ai.tool_call.id"
    TOOL_CALL_NAME = "gen_ai.tool_call.name"
    TOOL_CALL_ARGS = "gen_ai.tool_call.arguments"
    
    # RAG
    RETRIEVAL_QUERY = "gen_ai.retrieval.query"
    RETRIEVAL_TOP_K = "gen_ai.retrieval.top_k"
    RETRIEVAL_DOCUMENTS = "gen_ai.retrieval.documents"
    
    # Agent
    AGENT_ID = "gen_ai.agent.id"
    AGENT_NAME = "gen_ai.agent.name"
    AGENT_STEP = "gen_ai.agent.step"


class Telemetry:
    """
    Main telemetry class for OpenTelemetry integration.
    
    Provides:
    - Distributed tracing with span management
    - Metrics collection (counters, histograms, gauges)
    - Structured logging
    - Multiple exporter support
    - GenAI semantic conventions
    """
    
    _instance: Optional["Telemetry"] = None
    _initialized: bool = False
    
    def __new__(cls, config: Optional[TelemetryConfig] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, config: Optional[TelemetryConfig] = None):
        if self._initialized:
            return
        
        self.config = config or TelemetryConfig()
        self._tracer_provider: Optional[Any] = None
        self._meter_provider: Optional[Any] = None
        self._tracer: Optional[Any] = None
        self._meter: Optional[Any] = None
        self._initialized = False
        
        # Metric instruments cache
        self._counters: Dict[str, Any] = {}
        self._histograms: Dict[str, Any] = {}
        self._gauges: Dict[str, Any] = {}
        self._up_down_counters: Dict[str, Any] = {}
        
        # Context variable for current span
        self._current_span: contextvars.ContextVar = contextvars.ContextVar("current_span", default=None)
        
        if HAS_OTEL:
            self._setup()
        else:
            logger.warning("OpenTelemetry not installed, telemetry disabled")
    
    def _setup(self):
        """Initialize OpenTelemetry SDK."""
        # Create resource
        resource_attrs = {
            SERVICE_NAME: self.config.service_name,
            SERVICE_VERSION: self.config.service_version,
            "deployment.environment": self.config.environment,
            **self.config.resource_attributes,
        }
        resource = Resource.create(resource_attrs)
        
        # Setup tracing
        self._tracer_provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(self._tracer_provider)
        
        # Add span processors for each exporter
        for exporter_type in self.config.exporters:
            self._add_span_exporter(exporter_type)
        
        # Setup metrics
        readers = []
        for exporter_type in self.config.exporters:
            reader = self._create_metric_reader(exporter_type)
            if reader:
                readers.append(reader)
        
        if readers:
            self._meter_provider = MeterProvider(resource=resource, metric_readers=readers)
            metrics.set_meter_provider(self._meter_provider)
        
        # Get tracer and meter
        self._tracer = trace.get_tracer(self.config.service_name, self.config.service_version)
        self._meter = metrics.get_meter(self.config.service_name, self.config.service_version)
        
        # Setup propagation
        propagators = []
        # Add B3 for compatibility
        propagators.append(B3MultiFormat())
        # Add W3C tracecontext
        from opentelemetry.propagators.tracecontext import TraceContextTextMapPropagator
        propagators.append(TraceContextTextMapPropagator())
        
        set_global_textmap(CompositeHTTPPropagator(propagators))
        
        self._initialized = True
        logger.info(f"Telemetry initialized with exporters: {[e.value for e in self.config.exporters]}")
    
    def _add_span_exporter(self, exporter_type: ExporterType):
        """Add span exporter to tracer provider."""
        if exporter_type == ExporterType.CONSOLE:
            exporter = ConsoleSpanExporter()
            processor = SimpleSpanProcessor(exporter)
        elif exporter_type == ExporterType.OTLP:
            exporter = OTLPSpanExporter(
                endpoint=self.config.otlp_endpoint,
                headers=self.config.otlp_headers,
            )
            processor = BatchSpanProcessor(exporter)
        elif exporter_type == ExporterType.JAEGER:
            if self.config.jaeger_collector_endpoint:
                exporter = JaegerExporter(
                    collector_endpoint=self.config.jaeger_collector_endpoint,
                )
            else:
                exporter = JaegerExporter(
                    agent_host_name=self.config.jaeger_agent_host,
                    agent_port=self.config.jaeger_agent_port,
                )
            processor = BatchSpanProcessor(exporter)
        else:
            return
        
        self._tracer_provider.add_span_processor(processor)
    
    def _create_metric_reader(self, exporter_type: ExporterType):
        """Create metric reader for exporter."""
        if exporter_type == ExporterType.CONSOLE:
            exporter = ConsoleMetricExporter()
            return PeriodicExportingMetricReader(exporter, export_interval_millis=30000)
        elif exporter_type == ExporterType.OTLP:
            exporter = OTLPMetricExporter(
                endpoint=self.config.otlp_endpoint,
                headers=self.config.otlp_headers,
            )
            return PeriodicExportingMetricReader(exporter, export_interval_millis=30000)
        elif exporter_type == ExporterType.PROMETHEUS:
            return PrometheusMetricReader()
        return None
    
    # ==================== Tracing ====================
    
    @contextmanager
    def span(
        self,
        name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Optional[Dict[str, Any]] = None,
        parent_context: Optional[TraceContext] = None,
    ) -> Generator[Any, None, None]:
        """Create and manage a span."""
        if not self._initialized or not self._tracer:
            yield None
            return
        
        # Start span
        context = trace.set_span_in_context(trace.get_current_span())
        if parent_context:
            # Create parent span context
            pass  # Would need to reconstruct span context from trace context
        
        span = self._tracer.start_span(name, kind=kind, context=context)
        
        # Set attributes
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        
        # Set as current
        token = self._current_span.set(span)
        
        try:
            with trace.use_span(span, end_on_exit=True):
                yield span
        except Exception as e:
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR, str(e)))
            raise
        finally:
            self._current_span.reset(token)
    
    def start_span(
        self,
        name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Start a span manually (must call end())."""
        if not self._initialized or not self._tracer:
            return None
        
        span = self._tracer.start_span(name, kind=kind)
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        return span
    
    def end_span(self, span: Any, status: StatusCode = StatusCode.OK, error: Optional[Exception] = None):
        """End a manually started span."""
        if span:
            if error:
                span.record_exception(error)
                span.set_status(Status(status, str(error)))
            elif status != StatusCode.OK:
                span.set_status(Status(status))
            span.end()
    
    def get_current_span(self) -> Optional[Any]:
        """Get current active span."""
        return self._current_span.get()
    
    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """Add event to current span."""
        span = self.get_current_span()
        if span:
            span.add_event(name, attributes or {})
    
    def set_attribute(self, key: str, value: Any):
        """Set attribute on current span."""
        span = self.get_current_span()
        if span:
            span.set_attribute(key, value)
    
    def set_attributes(self, attributes: Dict[str, Any]):
        """Set multiple attributes on current span."""
        span = self.get_current_span()
        if span:
            for k, v in attributes.items():
                span.set_attribute(k, v)
    
    # ==================== GenAI Span Helpers ====================
    
    @contextmanager
    def llm_span(
        self,
        operation: str,
        model: str,
        provider: str,
        prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **extra_attrs
    ) -> Generator[Any, None, None]:
        """Create a span for LLM operation with GenAI attributes."""
        attributes = {
            GenAIAttributes.SYSTEM: provider,
            GenAIAttributes.MODEL: model,
            GenAIAttributes.PROVIDER: provider,
            **extra_attrs
        }
        
        if prompt:
            attributes[GenAIAttributes.PROMPT] = prompt[:1000]  # Truncate
        if temperature is not None:
            attributes[GenAIAttributes.TEMPERATURE] = temperature
        if max_tokens is not None:
            attributes[GenAIAttributes.MAX_TOKENS] = max_tokens
        
        with self.span(f"llm.{operation}", SpanKind.CLIENT, attributes) as span:
            yield span
    
    def record_llm_response(
        self,
        span: Any,
        completion: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        finish_reason: Optional[str] = None,
        response_id: Optional[str] = None,
        cost: Optional[float] = None,
    ):
        """Record LLM response attributes on span."""
        if not span:
            return
        
        span.set_attribute(GenAIAttributes.COMPLETION, completion[:2000])
        span.set_attribute(GenAIAttributes.PROMPT_TOKENS, prompt_tokens)
        span.set_attribute(GenAIAttributes.COMPLETION_TOKENS, completion_tokens)
        span.set_attribute(GenAIAttributes.TOTAL_TOKENS, total_tokens)
        
        if finish_reason:
            span.set_attribute(GenAIAttributes.FINISH_REASON, finish_reason)
        if response_id:
            span.set_attribute(GenAIAttributes.RESPONSE_ID, response_id)
        if cost is not None:
            span.set_attribute(GenAIAttributes.COST, cost)
            span.set_attribute(GenAIAttributes.COST_CURRENCY, "USD")
    
    @contextmanager
    def rag_span(
        self,
        operation: str,
        query: str,
        top_k: Optional[int] = None,
        **extra_attrs
    ) -> Generator[Any, None, None]:
        """Create a span for RAG operation."""
        attributes = {
            GenAIAttributes.RETRIEVAL_QUERY: query[:500],
            **extra_attrs
        }
        if top_k:
            attributes[GenAIAttributes.RETRIEVAL_TOP_K] = top_k
        
        with self.span(f"rag.{operation}", SpanKind.INTERNAL, attributes) as span:
            yield span
    
    def record_rag_retrieval(
        self,
        span: Any,
        documents: List[Dict[str, Any]],
    ):
        """Record retrieved documents on RAG span."""
        if not span:
            return
        
        # Store as JSON string
        import json
        span.set_attribute(GenAIAttributes.RETRIEVAL_DOCUMENTS, json.dumps(documents)[:5000])
    
    @contextmanager
    def agent_span(
        self,
        agent_id: str,
        agent_name: str,
        step: int,
        **extra_attrs
    ) -> Generator[Any, None, None]:
        """Create a span for agent step."""
        attributes = {
            GenAIAttributes.AGENT_ID: agent_id,
            GenAIAttributes.AGENT_NAME: agent_name,
            GenAIAttributes.AGENT_STEP: step,
            **extra_attrs
        }
        
        with self.span(f"agent.step", SpanKind.INTERNAL, attributes) as span:
            yield span
    
    @contextmanager
    def tool_span(
        self,
        tool_name: str,
        tool_call_id: Optional[str] = None,
        **extra_attrs
    ) -> Generator[Any, None, None]:
        """Create a span for tool/function call."""
        attributes = {
            GenAIAttributes.TOOL_CALL_NAME: tool_name,
            **extra_attrs
        }
        if tool_call_id:
            attributes[GenAIAttributes.TOOL_CALL_ID] = tool_call_id
        
        with self.span(f"tool.{tool_name}", SpanKind.CLIENT, attributes) as span:
            yield span
    
    def record_tool_call(
        self,
        span: Any,
        arguments: Dict[str, Any],
        result: Any,
    ):
        """Record tool call details."""
        if not span:
            return
        
        import json
        span.set_attribute(GenAIAttributes.TOOL_CALL_ARGS, json.dumps(arguments)[:2000])
        span.set_attribute("tool.result", str(result)[:2000])
    
    # ==================== Metrics ====================
    
    def _get_counter(self, name: str, description: str = "", unit: str = "1") -> Any:
        """Get or create counter."""
        if name not in self._counters and self._meter:
            self._counters[name] = self._meter.create_counter(
                name, description=description, unit=unit
            )
        return self._counters.get(name)
    
    def _get_histogram(self, name: str, description: str = "", unit: str = "ms") -> Any:
        """Get or create histogram."""
        if name not in self._histograms and self._meter:
            self._histograms[name] = self._meter.create_histogram(
                name, description=description, unit=unit
            )
        return self._histograms.get(name)
    
    def _get_gauge(self, name: str, description: str = "", unit: str = "1") -> Any:
        """Get or create gauge (observable gauge)."""
        if name not in self._gauges and self._meter:
            self._gauges[name] = self._meter.create_gauge(
                name, description=description, unit=unit
            )
        return self._gauges.get(name)
    
    def _get_up_down_counter(self, name: str, description: str = "", unit: str = "1") -> Any:
        """Get or create up-down counter."""
        if name not in self._up_down_counters and self._meter:
            self._up_down_counters[name] = self._meter.create_up_down_counter(
                name, description=description, unit=unit
            )
        return self._up_down_counters.get(name)
    
    def increment_counter(
        self,
        name: str,
        value: Union[int, float] = 1,
        labels: Optional[Dict[str, str]] = None,
    ):
        """Increment a counter."""
        counter = self._get_counter(name)
        if counter:
            counter.add(value, labels or {})
    
    def record_histogram(
        self,
        name: str,
        value: Union[int, float],
        labels: Optional[Dict[str, str]] = None,
    ):
        """Record a histogram value."""
        histogram = self._get_histogram(name)
        if histogram:
            histogram.record(value, labels or {})
    
    def set_gauge(
        self,
        name: str,
        value: Union[int, float],
        labels: Optional[Dict[str, str]] = None,
    ):
        """Set a gauge value."""
        gauge = self._get_gauge(name)
        if gauge:
            gauge.set(value, labels or {})
    
    def increment_up_down(
        self,
        name: str,
        value: Union[int, float],
        labels: Optional[Dict[str, str]] = None,
    ):
        """Increment/decrement an up-down counter."""
        counter = self._get_up_down_counter(name)
        if counter:
            counter.add(value, labels or {})
    
    # ==================== Predefined Metrics ====================
    
    def record_llm_metrics(
        self,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        latency_ms: float,
        cost: Optional[float] = None,
        error: bool = False,
    ):
        """Record standard LLM metrics."""
        labels = {"model": model, "provider": provider}
        
        self.increment_counter("gen_ai.requests.total", 1, {**labels, "error": str(error).lower()})
        self.record_histogram("gen_ai.latency", latency_ms, labels)
        self.increment_counter("gen_ai.tokens.prompt", prompt_tokens, labels)
        self.increment_counter("gen_ai.tokens.completion", completion_tokens, labels)
        self.increment_counter("gen_ai.tokens.total", total_tokens, labels)
        
        if cost is not None:
            self.increment_counter("gen_ai.cost", cost, {**labels, "currency": "USD"})
    
    def record_rag_metrics(
        self,
        query_length: int,
        retrieved_count: int,
        latency_ms: float,
        error: bool = False,
    ):
        """Record RAG metrics."""
        self.increment_counter("rag.queries.total", 1, {"error": str(error).lower()})
        self.record_histogram("rag.query_length", query_length)
        self.record_histogram("rag.retrieved_count", retrieved_count)
        self.record_histogram("rag.latency", latency_ms)
    
    def record_agent_metrics(
        self,
        agent_name: str,
        step: int,
        latency_ms: float,
        tokens_used: int,
        error: bool = False,
    ):
        """Record agent metrics."""
        labels = {"agent": agent_name, "step": str(step)}
        self.increment_counter("agent.steps.total", 1, {**labels, "error": str(error).lower()})
        self.record_histogram("agent.step_latency", latency_ms, labels)
        self.increment_counter("agent.tokens.total", tokens_used, labels)
    
    def record_cache_metrics(
        self,
        hit: bool,
        latency_ms: float,
    ):
        """Record cache metrics."""
        self.increment_counter("cache.requests.total", 1, {"result": "hit" if hit else "miss"})
        self.record_histogram("cache.latency", latency_ms)
    
    def record_guardrail_metrics(
        self,
        check_type: str,
        violated: bool,
        latency_ms: float,
    ):
        """Record guardrail metrics."""
        self.increment_counter("guardrail.checks.total", 1, {"type": check_type, "violated": str(violated).lower()})
        self.record_histogram("guardrail.latency", latency_ms, {"type": check_type})
    
    # ==================== Logging ====================
    
    def log(
        self,
        level: int,
        message: str,
        attributes: Optional[Dict[str, Any]] = None,
    ):
        """Structured logging with trace correlation."""
        span = self.get_current_span()
        trace_id = span.get_span_context().trace_id if span else None
        
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": logging.getLevelName(level),
            "message": message,
            "trace_id": f"{trace_id:032x}" if trace_id else None,
            **(attributes or {}),
        }
        
        # Remove None values
        log_data = {k: v for k, v in log_data.items() if v is not None}
        
        # Use Python logging
        logger.log(level, json.dumps(log_data))
    
    def info(self, message: str, **attrs):
        self.log(logging.INFO, message, attrs)
    
    def warning(self, message: str, **attrs):
        self.log(logging.WARNING, message, attrs)
    
    def error(self, message: str, **attrs):
        self.log(logging.ERROR, message, attrs)
    
    def debug(self, message: str, **attrs):
        self.log(logging.DEBUG, message, attrs)
    
    # ==================== Decorators ====================
    
    def trace_function(
        self,
        name: Optional[str] = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Optional[Dict[str, Any]] = None,
    ):
        """Decorator to trace a function."""
        def decorator(func: Callable):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                span_name = name or f"{func.__module__}.{func.__qualname__}"
                with self.span(span_name, kind, attributes) as span:
                    try:
                        result = await func(*args, **kwargs)
                        return result
                    except Exception as e:
                        if span:
                            span.record_exception(e)
                        raise
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                span_name = name or f"{func.__module__}.{func.__qualname__}"
                with self.span(span_name, kind, attributes) as span:
                    try:
                        result = func(*args, **kwargs)
                        return result
                    except Exception as e:
                        if span:
                            span.record_exception(e)
                        raise
            
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            return sync_wrapper
        return decorator
    
    def trace_llm_call(
        self,
        model: str,
        provider: str,
    ):
        """Decorator to trace LLM calls with metrics."""
        def decorator(func: Callable):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                start_time = time.time()
                prompt = kwargs.get("prompt") or (args[0] if args else "")
                
                with self.llm_span(
                    "call", model, provider,
                    prompt=prompt,
                    temperature=kwargs.get("temperature"),
                    max_tokens=kwargs.get("max_tokens"),
                ) as span:
                    try:
                        result = await func(*args, **kwargs)
                        
                        # Extract metrics from result
                        if hasattr(result, "usage"):
                            usage = result.usage
                            prompt_tokens = getattr(usage, "prompt_tokens", 0)
                            completion_tokens = getattr(usage, "completion_tokens", 0)
                            total_tokens = getattr(usage, "total_tokens", 0)
                            
                            latency_ms = (time.time() - start_time) * 1000
                            
                            self.record_llm_metrics(
                                model, provider,
                                prompt_tokens, completion_tokens, total_tokens,
                                latency_ms,
                            )
                            
                            self.record_llm_response(
                                span,
                                result.choices[0].message.content if result.choices else "",
                                prompt_tokens, completion_tokens, total_tokens,
                                finish_reason=result.choices[0].finish_reason if result.choices else None,
                                response_id=getattr(result, "id", None),
                            )
                        
                        return result
                    except Exception as e:
                        latency_ms = (time.time() - start_time) * 1000
                        self.record_llm_metrics(model, provider, 0, 0, 0, latency_ms, error=True)
                        raise
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                start_time = time.time()
                prompt = kwargs.get("prompt") or (args[0] if args else "")
                
                with self.llm_span(
                    "call", model, provider,
                    prompt=prompt,
                ) as span:
                    try:
                        result = func(*args, **kwargs)
                        latency_ms = (time.time() - start_time) * 1000
                        self.record_llm_metrics(model, provider, 0, 0, 0, latency_ms)
                        return result
                    except Exception as e:
                        latency_ms = (time.time() - start_time) * 1000
                        self.record_llm_metrics(model, provider, 0, 0, 0, latency_ms, error=True)
                        raise
            
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            return sync_wrapper
        return decorator
    
    # ==================== Lifecycle ====================
    
    def shutdown(self):
        """Shutdown telemetry providers."""
        if self._tracer_provider:
            self._tracer_provider.shutdown()
        if self._meter_provider:
            self._meter_provider.shutdown()
        self._initialized = False
        logger.info("Telemetry shutdown")


# Global instance getter
def get_telemetry(config: Optional[TelemetryConfig] = None) -> Telemetry:
    """Get or create global telemetry instance."""
    return Telemetry(config)


# Convenience functions
def init_telemetry(
    service_name: str = "ai-swarm",
    exporters: Optional[List[ExporterType]] = None,
    **kwargs
) -> Telemetry:
    """Initialize global telemetry."""
    config = TelemetryConfig(
        service_name=service_name,
        exporters=exporters or [ExporterType.CONSOLE],
        **kwargs
    )
    return Telemetry(config)


if __name__ == "__main__":
    import json
    
    # Demo
    telemetry = init_telemetry(
        service_name="demo-service",
        exporters=[ExporterType.CONSOLE],
    )
    
    # Trace a function
    @telemetry.trace_function("process_request")
    async def process_request(query: str):
        with telemetry.llm_span("generate", "gpt-4", "openai", prompt=query) as span:
            await asyncio.sleep(0.1)
            return "Generated response"
    
    async def main():
        # Test tracing
        result = await process_request("What is AI?")
        print(f"Result: {result}")
        
        # Test metrics
        telemetry.record_llm_metrics(
            model="gpt-4",
            provider="openai",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_ms=1200,
            cost=0.003,
        )
        
        telemetry.record_rag_metrics(
            query_length=50,
            retrieved_count=5,
            latency_ms=200,
        )
        
        # Test logging
        telemetry.info("Request processed", user_id="123", latency_ms=1200)
        
        # Wait for exports
        await asyncio.sleep(1)
        
        telemetry.shutdown()
    
    asyncio.run(main())