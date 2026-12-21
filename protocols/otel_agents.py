"""
OpenTelemetry for Agents Protocol Implementation (P20-T5)

Provides telemetry instrumentation for AI agents following semantic conventions
for generative AI (gen_ai) including spans, metrics, baggage propagation,
and multiple exporter support (OTLP, Jaeger, Zipkin).
"""

from __future__ import annotations

import contextlib
import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Union

try:
    from opentelemetry import baggage, trace
    from opentelemetry.exporter.jaeger.proto.grpc import JaegerExporter
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.exporter.zipkin.proto.http import ZipkinExporter
    from opentelemetry.metrics import Counter, Histogram, Meter, get_meter_provider, set_meter_provider
    from opentelemetry.propagate import extract, inject
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor
    from opentelemetry.trace import Span, SpanContext, Tracer, get_tracer_provider, set_tracer_provider
    OTEL_AVAILABLE = True
except ImportError:
    OTEL_AVAILABLE = False
    trace = None
    baggage = None
    Span = Any
    Tracer = Any
    Meter = Any
    Resource = Any
    TracerProvider = Any
    MeterProvider = Any
    SpanProcessor = Any
    OTLPSpanExporter = Any
    JaegerExporter = Any
    ZipkinExporter = Any
    ConsoleSpanExporter = Any
    BatchSpanProcessor = Any
    SimpleSpanProcessor = Any
    PeriodicExportingMetricReader = Any
    Counter = Any
    Histogram = Any
    get_tracer_provider = None
    set_tracer_provider = None
    get_meter_provider = None
    set_meter_provider = None
    extract = None
    inject = None

    # Dummy enums for when OTEL not available
    class _DummyTrace:
        class SpanKind:
            INTERNAL = "internal"
            SERVER = "server"
            CLIENT = "client"
            PRODUCER = "producer"
            CONSUMER = "consumer"
        class StatusCode:
            OK = "ok"
            ERROR = "error"
        class Status:
            def __init__(self, code, description=None):
                self.code = code
                self.description = description
    trace = _DummyTrace()


class ExporterType(str, Enum):
    """Supported exporter types."""

    OTLP = "otlp"
    JAEGER = "jaeger"
    ZIPKIN = "zipkin"
    CONSOLE = "console"


class AgentOperation(str, Enum):
    """Standard agent operation names."""

    RUN = "run"
    STREAM = "stream"
    HANDOFF = "handoff"
    TOOL_CALL = "tool.call"
    TOOL_RESULT = "tool.result"
    LLM_CALL = "llm.call"
    LLM_STREAM = "llm.stream"
    EMBEDDING = "embedding"
    RETRIEVAL = "retrieval"
    AGENT_CREATE = "agent.create"
    AGENT_DESTROY = "agent.destroy"


# Context variable for current agent context
_current_agent_context: ContextVar[Optional["AgentContext"]] = ContextVar(
    "current_agent_context", default=None
)


@dataclass
class AgentContext:
    """Context for the currently executing agent."""

    agent_id: str
    agent_name: str
    session_id: str
    trace_id: str
    parent_span_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_baggage(self) -> dict[str, str]:
        """Convert to baggage format for propagation."""
        return {
            "agent.id": self.agent_id,
            "agent.name": self.agent_name,
            "session.id": self.session_id,
            "trace.id": self.trace_id,
            **{
                f"agent.metadata.{k}": str(v)
                for k, v in self.metadata.items()
            },
        }

    @classmethod
    def from_baggage(cls, baggage_dict: dict[str, str]) -> "AgentContext":
        """Create from baggage dict."""
        metadata = {}
        for k, v in baggage_dict.items():
            if k.startswith("agent.metadata."):
                metadata[k[len("agent.metadata.") :]] = v
        return cls(
            agent_id=baggage_dict.get("agent.id", ""),
            agent_name=baggage_dict.get("agent.name", ""),
            session_id=baggage_dict.get("session.id", ""),
            trace_id=baggage_dict.get("trace.id", ""),
            metadata=metadata,
        )


@dataclass
class TelemetryConfig:
    """Configuration for agent telemetry."""

    service_name: str = "ai-swarm"
    service_version: str = "1.0.0"
    environment: str = "development"
    exporters: list[ExporterType] = field(default_factory=lambda: [ExporterType.CONSOLE])
    otlp_endpoint: str = "http://localhost:4317"
    jaeger_endpoint: str = "http://localhost:14250"
    zipkin_endpoint: str = "http://localhost:9411/api/v2/spans"
    sample_rate: float = 1.0
    export_interval_ms: int = 5000
    enable_metrics: bool = True
    enable_tracing: bool = True


class AgentTelemetry:
    """
    OpenTelemetry instrumentation for AI agents.

    Provides:
    - Semantic conventions for gen_ai spans
    - Span creation with standard attributes
    - Metrics recording (counters, histograms)
    - Baggage propagation across agent boundaries
    - Multiple exporter support (OTLP, Jaeger, Zipkin, Console)
    """

    _instance: Optional["AgentTelemetry"] = None
    _initialized: bool = False

    def __new__(cls, config: Optional[TelemetryConfig] = None) -> "AgentTelemetry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: Optional[TelemetryConfig] = None):
        if self._initialized:
            if config:
                self._reconfigure(config)
            return

        if not OTEL_AVAILABLE:
            raise ImportError(
                "opentelemetry packages required. "
                "Install with: pip install opentelemetry-api opentelemetry-sdk "
                "opentelemetry-exporter-otlp opentelemetry-exporter-jaeger "
                "opentelemetry-exporter-zipkin"
            )

        self.config = config or TelemetryConfig()
        self._tracer: Optional[Tracer] = None
        self._meter: Optional[Meter] = None
        self._span_processors: list[SpanProcessor] = []
        self._metric_readers: list[PeriodicExportingMetricReader] = []
        self._counters: dict[str, Counter] = {}
        self._histograms: dict[str, Histogram] = {}

        self._setup_tracing()
        self._setup_metrics()
        self._initialized = True

    def _setup_tracing(self) -> None:
        """Initialize tracing with configured exporters."""
        resource = Resource.create(
            {
                "service.name": self.config.service_name,
                "service.version": self.config.service_version,
                "deployment.environment": self.config.environment,
            }
        )

        provider = TracerProvider(resource=resource)

        for exporter_type in self.config.exporters:
            exporter = self._create_exporter(exporter_type)
            if exporter:
                processor = BatchSpanProcessor(
                    exporter,
                    export_interval_millis=self.config.export_interval_ms,
                )
                provider.add_span_processor(processor)
                self._span_processors.append(processor)

        set_tracer_provider(provider)
        self._tracer = get_tracer_provider().get_tracer(
            "ai.swarm.agents", self.config.service_version
        )

    def _create_exporter(self, exporter_type: ExporterType) -> Any:
        """Create exporter based on type."""
        if exporter_type == ExporterType.OTLP:
            return OTLPSpanExporter(endpoint=self.config.otlp_endpoint)
        elif exporter_type == ExporterType.JAEGER:
            return JaegerExporter(
                collector_endpoint=self.config.jaeger_endpoint,
            )
        elif exporter_type == ExporterType.ZIPKIN:
            return ZipkinExporter(endpoint=self.config.zipkin_endpoint)
        elif exporter_type == ExporterType.CONSOLE:
            return ConsoleSpanExporter()
        return None

    def _setup_metrics(self) -> None:
        """Initialize metrics with configured exporters."""
        if not self.config.enable_metrics:
            return

        readers = []
        for exporter_type in self.config.exporters:
            exporter = self._create_metric_exporter(exporter_type)
            if exporter:
                reader = PeriodicExportingMetricReader(
                    exporter, export_interval_millis=self.config.export_interval_ms
                )
                readers.append(reader)
                self._metric_readers.append(reader)

        provider = MeterProvider(metric_readers=readers)
        set_meter_provider(provider)
        self._meter = get_meter_provider().get_meter(
            "ai.swarm.agents", self.config.service_version
        )

    def _create_metric_exporter(self, exporter_type: ExporterType) -> Any:
        """Create metric exporter based on type."""
        try:
            if exporter_type == ExporterType.OTLP:
                from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                    OTLPMetricExporter,
                )
                return OTLPMetricExporter(endpoint=self.config.otlp_endpoint)
            elif exporter_type == ExporterType.CONSOLE:
                from opentelemetry.sdk.metrics.export import ConsoleMetricExporter
                return ConsoleMetricExporter()
        except ImportError:
            pass
        return None

    def _reconfigure(self, config: TelemetryConfig) -> None:
        """Reconfigure with new settings."""
        self.config = config
        # Would need to shutdown and reinitialize providers
        # For simplicity, just update config

    @property
    def tracer(self) -> Tracer:
        """Get the tracer instance."""
        if self._tracer is None:
            self._setup_tracing()
        return self._tracer

    @property
    def meter(self) -> Meter:
        """Get the meter instance."""
        if self._meter is None:
            self._setup_metrics()
        return self._meter

    def span(
        self,
        operation: Union[str, AgentOperation],
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        attributes: Optional[dict[str, Any]] = None,
        kind: trace.SpanKind = trace.SpanKind.INTERNAL,
    ) -> "AgentSpan":
        """
        Create a new span for an agent operation.

        Args:
            operation: Operation name (use AgentOperation enum)
            agent_name: Name of the agent
            agent_id: Unique agent identifier
            attributes: Additional span attributes
            kind: Span kind

        Returns:
            AgentSpan context manager
        """
        op_name = operation.value if isinstance(operation, AgentOperation) else operation
        span_name = f"agent.{op_name}"

        span = self.tracer.start_span(span_name, kind=kind)

        # Set standard gen_ai attributes
        span.set_attribute("gen_ai.operation.name", op_name)
        if agent_name:
            span.set_attribute("gen_ai.agent.name", agent_name)
        if agent_id:
            span.set_attribute("gen_ai.agent.id", agent_id)

        # Add standard attributes
        span.set_attribute("gen_ai.system", "openai")
        span.set_attribute("swarm.framework", "nai")

        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)

        return AgentSpan(span, self)

    def record_metric(
        self,
        name: str,
        value: Union[int, float],
        attributes: Optional[dict[str, Any]] = None,
        metric_type: str = "counter",
    ) -> None:
        """
        Record a metric value.

        Args:
            name: Metric name
            value: Value to record
            attributes: Metric attributes
            metric_type: "counter" or "histogram"
        """
        if not self.config.enable_metrics or self._meter is None:
            return

        attrs = attributes or {}
        key = f"{metric_type}.{name}"

        if metric_type == "counter":
            counter = self._counters.get(key)
            if counter is None:
                counter = self._meter.create_counter(
                    name=name,
                    description=f"Counter for {name}",
                    unit="1",
                )
                self._counters[key] = counter
            counter.add(value, attrs)
        elif metric_type == "histogram":
            histogram = self._histograms.get(key)
            if histogram is None:
                histogram = self._meter.create_histogram(
                    name=name,
                    description=f"Histogram for {name}",
                    unit="ms",
                )
                self._histograms[key] = histogram
            histogram.record(value, attrs)

    def inject_context(self, carrier: Optional[dict[str, str]] = None) -> dict[str, str]:
        """
        Inject current trace context into carrier for propagation.

        Args:
            carrier: Optional carrier dict to inject into

        Returns:
            Carrier with injected context
        """
        if carrier is None:
            carrier = {}

        # Inject trace context
        inject(carrier)

        # Inject agent context if available
        agent_ctx = _current_agent_context.get()
        if agent_ctx:
            for k, v in agent_ctx.to_baggage().items():
                carrier[f"baggage.{k}"] = v

        return carrier

    def extract_context(self, carrier: dict[str, str]) -> Optional[AgentContext]:
        """
        Extract trace and agent context from carrier.

        Args:
            carrier: Carrier dict with injected context

        Returns:
            Extracted AgentContext or None
        """
        # Extract trace context
        ctx = extract(carrier)

        # Extract agent context from baggage
        baggage_entries = {}
        for k, v in carrier.items():
            if k.startswith("baggage."):
                baggage_entries[k[8:]] = v

        if baggage_entries:
            agent_ctx = AgentContext.from_baggage(baggage_entries)
            # Set as current context
            _current_agent_context.set(agent_ctx)
            return agent_ctx

        return None

    @contextlib.contextmanager
    def agent_context(
        self,
        agent_name: str,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Iterator[AgentContext]:
        """
        Context manager for setting agent context.

        Args:
            agent_name: Name of the agent
            agent_id: Unique agent ID (generated if not provided)
            session_id: Session ID (generated if not provided)
            metadata: Additional metadata

        Yields:
            AgentContext for the current agent
        """
        ctx = AgentContext(
            agent_id=agent_id or str(uuid.uuid4()),
            agent_name=agent_name,
            session_id=session_id or str(uuid.uuid4()),
            trace_id="",  # Will be filled from current span
            metadata=metadata or {},
        )

        # Get trace ID from current span if available
        current_span = trace.get_current_span()
        if current_span and current_span.get_span_context().trace_id:
            ctx.trace_id = format(current_span.get_span_context().trace_id, "032x")

        token = _current_agent_context.set(ctx)
        try:
            yield ctx
        finally:
            _current_agent_context.reset(token)

    def get_current_context(self) -> Optional[AgentContext]:
        """Get the current agent context."""
        return _current_agent_context.get()

    def shutdown(self) -> None:
        """Shutdown telemetry and flush exports."""
        for processor in self._span_processors:
            processor.shutdown()
        for reader in self._metric_readers:
            reader.shutdown()


class AgentSpan:
    """Wrapper around OpenTelemetry Span with agent-specific helpers."""

    def __init__(self, span: Span, telemetry: AgentTelemetry):
        self._span = span
        self._telemetry = telemetry

    def __enter__(self) -> "AgentSpan":
        self._span.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        self._span.__exit__(*args)

    @property
    def span(self) -> Span:
        """Get the underlying span."""
        return self._span

    def set_attribute(self, key: str, value: Any) -> "AgentSpan":
        """Set a span attribute."""
        self._span.set_attribute(key, value)
        return self

    def set_attributes(self, attributes: dict[str, Any]) -> "AgentSpan":
        """Set multiple span attributes."""
        for k, v in attributes.items():
            self._span.set_attribute(k, v)
        return self

    def add_event(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
        timestamp: Optional[int] = None,
    ) -> "AgentSpan":
        """Add an event to the span."""
        self._span.add_event(name, attributes or {}, timestamp)
        return self

    def record_exception(
        self,
        exception: BaseException,
        attributes: Optional[dict[str, Any]] = None,
        escaped: bool = True,
    ) -> "AgentSpan":
        """Record an exception on the span."""
        self._span.record_exception(exception, attributes, escaped)
        self._span.set_status(trace.Status(trace.StatusCode.ERROR, str(exception)))
        return self

    def set_status(self, status: trace.Status) -> "AgentSpan":
        """Set span status."""
        self._span.set_status(status)
        return self

    def end(self, end_time: Optional[int] = None) -> None:
        """End the span."""
        self._span.end(end_time)

    # GenAI semantic convention helpers
    def set_llm_request(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> "AgentSpan":
        """Set LLM request attributes."""
        self.set_attributes(
            {
                "gen_ai.request.model": model,
                "gen_ai.request.temperature": temperature,
                "gen_ai.request.max_tokens": max_tokens,
                "gen_ai.request.messages": str(len(messages)),
            }
        )
        return self

    def set_llm_response(
        self,
        model: str,
        completion_tokens: int,
        prompt_tokens: int,
        total_tokens: int,
        finish_reason: Optional[str] = None,
    ) -> "AgentSpan":
        """Set LLM response attributes."""
        self.set_attributes(
            {
                "gen_ai.response.model": model,
                "gen_ai.usage.completion_tokens": completion_tokens,
                "gen_ai.usage.prompt_tokens": prompt_tokens,
                "gen_ai.usage.total_tokens": total_tokens,
            }
        )
        if finish_reason:
            self.set_attribute("gen_ai.response.finish_reason", finish_reason)
        return self

    def set_tool_call(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> "AgentSpan":
        """Set tool call attributes."""
        self.set_attributes(
            {
                "gen_ai.tool.name": tool_name,
                "gen_ai.tool.args": str(tool_args),
            }
        )
        return self

    def set_tool_result(
        self,
        tool_name: str,
        result: Any,
        error: Optional[str] = None,
    ) -> "AgentSpan":
        """Set tool result attributes."""
        attrs = {"gen_ai.tool.name": tool_name}
        if error:
            attrs["gen_ai.tool.error"] = error
        else:
            attrs["gen_ai.tool.result"] = str(result)[:1000]  # Truncate
        self.set_attributes(attrs)
        return self

    def set_handoff(
        self,
        from_agent: str,
        to_agent: str,
        reason: str,
    ) -> "AgentSpan":
        """Set handoff attributes."""
        self.set_attributes(
            {
                "swarm.handoff.from": from_agent,
                "swarm.handoff.to": to_agent,
                "swarm.handoff.reason": reason,
            }
        )
        return self


# Convenience functions for global telemetry instance
_global_telemetry: Optional[AgentTelemetry] = None


def init_telemetry(config: Optional[TelemetryConfig] = None) -> AgentTelemetry:
    """Initialize global telemetry instance."""
    global _global_telemetry
    _global_telemetry = AgentTelemetry(config)
    return _global_telemetry


def get_telemetry() -> Optional[AgentTelemetry]:
    """Get global telemetry instance."""
    return _global_telemetry


def span(
    operation: Union[str, AgentOperation],
    agent_name: Optional[str] = None,
    agent_id: Optional[str] = None,
    **attributes: Any,
) -> AgentSpan:
    """Create a span using global telemetry."""
    if _global_telemetry is None:
        init_telemetry()
    return _global_telemetry.span(operation, agent_name, agent_id, attributes)


def record_metric(
    name: str,
    value: Union[int, float],
    attributes: Optional[dict[str, Any]] = None,
    metric_type: str = "counter",
) -> None:
    """Record metric using global telemetry."""
    if _global_telemetry is None:
        init_telemetry()
    _global_telemetry.record_metric(name, value, attributes, metric_type)


def inject_context(carrier: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Inject context using global telemetry."""
    if _global_telemetry is None:
        init_telemetry()
    return _global_telemetry.inject_context(carrier)


def extract_context(carrier: dict[str, str]) -> Optional[AgentContext]:
    """Extract context using global telemetry."""
    if _global_telemetry is None:
        init_telemetry()
    return _global_telemetry.extract_context(carrier)


__all__ = [
    "AgentTelemetry",
    "TelemetryConfig",
    "AgentContext",
    "AgentSpan",
    "AgentOperation",
    "ExporterType",
    "init_telemetry",
    "get_telemetry",
    "span",
    "record_metric",
    "inject_context",
    "extract_context",
]