"""
Observability Module - Built-in structured logging, metrics, and tracing.

Features:
- Structured JSONL logging for every tool call, plan, decision
- Metrics: latency, success_rate, token_usage, cost, errors
- Distributed traces: plan_id → step_id → tool_call → result
- Exporters: stdout, file, Prometheus, OTLP
- Dashboard data endpoint
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
from enum import Enum
import atexit

logger = logging.getLogger(__name__)


class LogLevel(Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class EventType(Enum):
    """Types of observability events."""
    PLAN_CREATED = "plan_created"
    PLAN_STARTED = "plan_started"
    PLAN_COMPLETED = "plan_completed"
    PLAN_FAILED = "plan_failed"
    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    TOOL_CALLED = "tool_called"
    TOOL_COMPLETED = "tool_completed"
    TOOL_FAILED = "tool_failed"
    DECISION_MADE = "decision_made"
    CORRECTION_ATTEMPTED = "correction_attempted"
    BUDGET_ALERT = "budget_alert"
    BUDGET_PAUSED = "budget_paused"
    BUDGET_EXCEEDED = "budget_exceeded"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_GRANTED = "approval_granted"
    APPROVAL_DENIED = "approval_denied"
    CHECKPOINT_SAVED = "checkpoint_saved"
    CHECKPOINT_RESTORED = "checkpoint_restored"


@dataclass
class ObservabilityEvent:
    """A single observability event."""
    event_id: str
    event_type: EventType
    timestamp: float
    plan_id: Optional[str] = None
    step_id: Optional[str] = None
    tool_name: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_json(self) -> str:
        return json.dumps({
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp,
            "timestamp_iso": datetime.fromtimestamp(self.timestamp).isoformat(),
            "plan_id": self.plan_id,
            "step_id": self.step_id,
            "tool_name": self.tool_name,
            "data": self.data,
            "metadata": self.metadata
        }, default=str)


@dataclass
class Span:
    """A trace span representing an operation."""
    span_id: str
    trace_id: str
    parent_span_id: Optional[str]
    operation: str
    start_time: float
    end_time: Optional[float] = None
    status: str = "running"  # running, success, error
    tags: Dict[str, Any] = field(default_factory=dict)
    logs: List[Dict[str, Any]] = field(default_factory=list)
    
    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time:
            return (self.end_time - self.start_time) * 1000
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "operation": self.operation,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "tags": self.tags,
            "logs": self.logs
        }


@dataclass
class Trace:
    """A distributed trace."""
    trace_id: str
    root_span_id: str
    spans: Dict[str, Span] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_span(self, span: Span) -> None:
        self.spans[span.span_id] = span
    
    def get_span(self, span_id: str) -> Optional[Span]:
        return self.spans.get(span_id)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "root_span_id": self.root_span_id,
            "spans": {sid: span.to_dict() for sid, span in self.spans.items()},
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": (self.end_time - self.start_time) * 1000 if self.end_time else None,
            "metadata": self.metadata
        }


class MetricType(Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


@dataclass
class Metric:
    """A metric data point."""
    name: str
    type: MetricType
    value: float
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class MetricsCollector:
    """Collects and aggregates metrics."""
    
    def __init__(self):
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._summaries: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.RLock()
    
    def counter(self, name: str, value: float = 1, labels: Optional[Dict[str, str]] = None) -> None:
        """Increment a counter."""
        key = self._make_key(name, labels)
        with self._lock:
            self._counters[key] += value
    
    def gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        """Set a gauge value."""
        key = self._make_key(name, labels)
        with self._lock:
            self._gauges[key] = value
    
    def histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        """Record a histogram value."""
        key = self._make_key(name, labels)
        with self._lock:
            self._histograms[key].append(value)
            # Keep only last 1000 values
            if len(self._histograms[key]) > 1000:
                self._histograms[key] = self._histograms[key][-1000:]
    
    def summary(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        """Record a summary value."""
        key = self._make_key(name, labels)
        with self._lock:
            self._summaries[key].append(value)
            if len(self._summaries[key]) > 1000:
                self._summaries[key] = self._summaries[key][-1000:]
    
    def _make_key(self, name: str, labels: Optional[Dict[str, str]]) -> str:
        if not labels:
            return name
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{label_str}}}"
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get all metrics as dictionary."""
        with self._lock:
            result = {}
            
            # Counters
            for key, value in self._counters.items():
                result[key] = {"type": "counter", "value": value}
            
            # Gauges
            for key, value in self._gauges.items():
                result[key] = {"type": "gauge", "value": value}
            
            # Histograms (compute percentiles)
            for key, values in self._histograms.items():
                if values:
                    sorted_values = sorted(values)
                    result[key] = {
                        "type": "histogram",
                        "count": len(values),
                        "sum": sum(values),
                        "min": min(values),
                        "max": max(values),
                        "p50": sorted_values[len(values) // 2],
                        "p90": sorted_values[int(len(values) * 0.9)],
                        "p95": sorted_values[int(len(values) * 0.95)],
                        "p99": sorted_values[int(len(values) * 0.99)]
                    }
            
            # Summaries
            for key, values in self._summaries.items():
                if values:
                    sorted_values = sorted(values)
                    result[key] = {
                        "type": "summary",
                        "count": len(values),
                        "sum": sum(values),
                        "p50": sorted_values[len(values) // 2],
                        "p90": sorted_values[int(len(values) * 0.9)],
                        "p95": sorted_values[int(len(values) * 0.95)],
                        "p99": sorted_values[int(len(values) * 0.99)]
                    }
            
            return result
    
    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._summaries.clear()


class Exporter(ABC):
    """Abstract exporter for observability data."""
    
    @abstractmethod
    def export_event(self, event: ObservabilityEvent) -> None:
        pass
    
    @abstractmethod
    def export_metrics(self, metrics: Dict[str, Any]) -> None:
        pass
    
    @abstractmethod
    def export_trace(self, trace: Trace) -> None:
        pass
    
    @abstractmethod
    def flush(self) -> None:
        pass
    
    @abstractmethod
    def close(self) -> None:
        pass


class StdoutExporter(Exporter):
    """Export to stdout."""
    
    def __init__(self, pretty: bool = False):
        self.pretty = pretty
    
    def export_event(self, event: ObservabilityEvent) -> None:
        if self.pretty:
            print(json.dumps(json.loads(event.to_json()), indent=2))
        else:
            print(event.to_json())
    
    def export_metrics(self, metrics: Dict[str, Any]) -> None:
        print(json.dumps({"type": "metrics", "data": metrics}, indent=2 if self.pretty else None))
    
    def export_trace(self, trace: Trace) -> None:
        print(json.dumps({"type": "trace", "data": trace.to_dict()}, indent=2 if self.pretty else None))
    
    def flush(self) -> None:
        pass
    
    def close(self) -> None:
        pass


class FileExporter(Exporter):
    """Export to JSONL files."""
    
    def __init__(self, base_path: str = "~/.config/kilo-swarm/observability"):
        self.base_path = Path(base_path).expanduser()
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        self.events_file = self.base_path / "events.jsonl"
        self.metrics_file = self.base_path / "metrics.jsonl"
        self.traces_file = self.base_path / "traces.jsonl"
        
        self._events_buffer: List[str] = []
        self._metrics_buffer: List[str] = []
        self._traces_buffer: List[str] = []
        self._lock = threading.RLock()
        self._flush_interval = 5  # seconds
        self._last_flush = time.time()
    
    def export_event(self, event: ObservabilityEvent) -> None:
        with self._lock:
            self._events_buffer.append(event.to_json())
            self._maybe_flush()
    
    def export_metrics(self, metrics: Dict[str, Any]) -> None:
        with self._lock:
            self._metrics_buffer.append(json.dumps({
                "timestamp": time.time(),
                "metrics": metrics
            }))
            self._maybe_flush()
    
    def export_trace(self, trace: Trace) -> None:
        with self._lock:
            self._traces_buffer.append(json.dumps({
                "type": "trace",
                "data": trace.to_dict()
            }))
            self._maybe_flush()
    
    def _maybe_flush(self) -> None:
        if time.time() - self._last_flush >= self._flush_interval:
            self.flush()
    
    def flush(self) -> None:
        with self._lock:
            if self._events_buffer:
                with open(self.events_file, 'a') as f:
                    f.write("\n".join(self._events_buffer) + "\n")
                self._events_buffer.clear()
            
            if self._metrics_buffer:
                with open(self.metrics_file, 'a') as f:
                    f.write("\n".join(self._metrics_buffer) + "\n")
                self._metrics_buffer.clear()
            
            if self._traces_buffer:
                with open(self.traces_file, 'a') as f:
                    f.write("\n".join(self._traces_buffer) + "\n")
                self._traces_buffer.clear()
            
            self._last_flush = time.time()
    
    def close(self) -> None:
        self.flush()


class PrometheusExporter(Exporter):
    """Export metrics in Prometheus format."""
    
    def __init__(self, port: int = 9090):
        self.port = port
        self._metrics: Dict[str, Any] = {}
        self._server = None
        self._start_server()
    
    def _start_server(self) -> None:
        try:
            from http.server import HTTPServer, BaseHTTPRequestHandler
            
            class MetricsHandler(BaseHTTPRequestHandler):
                exporter = None
                
                def do_GET(self):
                    if self.path == "/metrics":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/plain; version=0.0.4")
                        self.end_headers()
                        output = self.exporter._generate_prometheus()
                        self.wfile.write(output.encode())
                    else:
                        self.send_response(404)
                        self.end_headers()
                
                def log_message(self, format, *args):
                    pass  # Suppress default logging
            
            MetricsHandler.exporter = self
            self._server = HTTPServer(("", self.port), MetricsHandler)
            self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._server_thread.start()
            logger.info(f"Prometheus exporter started on port {self.port}")
        except Exception as e:
            logger.warning(f"Failed to start Prometheus server: {e}")
    
    def _generate_prometheus(self) -> str:
        lines = []
        for key, metric in self._metrics.items():
            if metric.get("type") == "counter":
                lines.append(f"# TYPE {key} counter")
                lines.append(f"{key} {metric['value']}")
            elif metric.get("type") == "gauge":
                lines.append(f"# TYPE {key} gauge")
                lines.append(f"{key} {metric['value']}")
            elif metric.get("type") == "histogram":
                lines.append(f"# TYPE {key} histogram")
                lines.append(f"{key}_count {metric['count']}")
                lines.append(f"{key}_sum {metric['sum']}")
        return "\n".join(lines) + "\n"
    
    def export_event(self, event: ObservabilityEvent) -> None:
        pass  # Events not exported to Prometheus
    
    def export_metrics(self, metrics: Dict[str, Any]) -> None:
        self._metrics = metrics
    
    def export_trace(self, trace: Trace) -> None:
        pass
    
    def flush(self) -> None:
        pass
    
    def close(self) -> None:
        if self._server:
            self._server.shutdown()


class OTLPExporter(Exporter):
    """Export to OTLP (OpenTelemetry Protocol) endpoint."""
    
    def __init__(self, endpoint: str, headers: Optional[Dict[str, str]] = None):
        self.endpoint = endpoint
        self.headers = headers or {"Content-Type": "application/json"}
        self._buffer: List[Dict] = []
        self._lock = threading.RLock()
    
    def export_event(self, event: ObservabilityEvent) -> None:
        with self._lock:
            self._buffer.append({
                "type": "event",
                "data": json.loads(event.to_json())
            })
    
    def export_metrics(self, metrics: Dict[str, Any]) -> None:
        with self._lock:
            self._buffer.append({
                "type": "metrics",
                "data": metrics
            })
    
    def export_trace(self, trace: Trace) -> None:
        with self._lock:
            self._buffer.append({
                "type": "trace",
                "data": trace.to_dict()
            })
    
    def flush(self) -> None:
        with self._lock:
            if not self._buffer:
                return
            
            try:
                import requests
                payload = {"batch": self._buffer}
                response = requests.post(
                    self.endpoint,
                    json=payload,
                    headers=self.headers,
                    timeout=10
                )
                response.raise_for_status()
                self._buffer.clear()
            except Exception as e:
                logger.error(f"OTLP export failed: {e}")
    
    def close(self) -> None:
        self.flush()


class Observability:
    """
    Main observability class integrating logging, metrics, and tracing.
    """
    
    def __init__(self, config: Optional[Any] = None):
        self.config = config
        
        # Configuration
        if config and hasattr(config, 'observability'):
            obs = config.observability
            self.log_level = getattr(LogLevel, obs.log_level.upper(), LogLevel.INFO)
            self.log_format = obs.log_format
            self.log_file = os.path.expanduser(obs.log_file)
            self.enable_metrics = obs.enable_metrics
            self.enable_tracing = obs.enable_tracing
            self.trace_sample_rate = obs.trace_sample_rate
            self.exporter_names = obs.exporters
            self.prometheus_port = obs.prometheus_port
            self.otlp_endpoint = obs.otlp_endpoint
        else:
            self.log_level = LogLevel.INFO
            self.log_format = "json"
            self.log_file = os.path.expanduser("~/.config/kilo-swarm/automation.log")
            self.enable_metrics = True
            self.enable_tracing = True
            self.trace_sample_rate = 0.1
            self.exporter_names = ["stdout", "file"]
            self.prometheus_port = 9090
            self.otlp_endpoint = ""
        
        # Initialize components
        self._metrics = MetricsCollector()
        self._traces: Dict[str, Trace] = {}
        self._active_spans: Dict[str, Span] = {}  # thread_id -> span
        self._exporters: List[Exporter] = []
        self._event_queue: queue.Queue = queue.Queue(maxsize=10000)
        self._lock = threading.RLock()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        
        # Setup exporters
        self._setup_exporters()
        
        # Setup logging
        self._setup_logging()
        
        # Start worker
        self.start()
        
        # Register shutdown
        atexit.register(self.stop)
    
    def _setup_exporters(self) -> None:
        """Initialize exporters based on config."""
        for name in self.exporter_names:
            if name == "stdout":
                self._exporters.append(StdoutExporter(pretty=False))
            elif name == "file":
                self._exporters.append(FileExporter())
            elif name == "prometheus":
                self._exporters.append(PrometheusExporter(self.prometheus_port))
            elif name == "otlp" and self.otlp_endpoint:
                self._exporters.append(OTLPExporter(self.otlp_endpoint))
        
        logger.info(f"Initialized exporters: {[type(e).__name__ for e in self._exporters]}")
    
    def _setup_logging(self) -> None:
        """Setup structured logging."""
        # Create log directory
        Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
        
        # Configure file handler
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(self.log_level.value)
        
        if self.log_format == "json":
            formatter = logging.Formatter('%(message)s')
        else:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        file_handler.setFormatter(formatter)
        
        # Add to root logger
        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)
        root_logger.setLevel(self.log_level.value)
    
    def start(self) -> None:
        """Start the observability worker."""
        if self._running:
            return
        
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        logger.info("Observability started")
    
    def stop(self) -> None:
        """Stop observability and flush all exporters."""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5)
        
        # Flush all exporters
        for exporter in self._exporters:
            try:
                exporter.flush()
                exporter.close()
            except Exception as e:
                logger.error(f"Exporter close failed: {e}")
        
        logger.info("Observability stopped")
    
    def _worker_loop(self) -> None:
        """Background worker to process events."""
        while self._running:
            try:
                event = self._event_queue.get(timeout=1)
                self._process_event(event)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Observability worker error: {e}")
    
    def _process_event(self, event: ObservabilityEvent) -> None:
        """Process an event through all exporters."""
        for exporter in self._exporters:
            try:
                exporter.export_event(event)
            except Exception as e:
                logger.error(f"Exporter {type(exporter).__name__} failed: {e}")
    
    # ==================== Event Recording ====================
    
    def record_event(
        self,
        event_type: EventType,
        plan_id: Optional[str] = None,
        step_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Record an observability event."""
        event = ObservabilityEvent(
            event_id=str(uuid.uuid4())[:8],
            event_type=event_type,
            timestamp=time.time(),
            plan_id=plan_id,
            step_id=step_id,
            tool_name=tool_name,
            data=data or {},
            metadata=metadata or {}
        )
        
        try:
            self._event_queue.put_nowait(event)
        except queue.Full:
            logger.warning("Event queue full, dropping event")
        
        # Also record metrics
        if self.enable_metrics:
            self._record_event_metrics(event)
    
    def _record_event_metrics(self, event: ObservabilityEvent) -> None:
        """Record metrics from event."""
        labels = {}
        if event.plan_id:
            labels["plan_id"] = event.plan_id[:8]
        if event.tool_name:
            labels["tool"] = event.tool_name
        
        if event.event_type in (EventType.TOOL_CALLED, EventType.STEP_STARTED):
            self._metrics.counter("operations_started_total", 1, labels)
        elif event.event_type in (EventType.TOOL_COMPLETED, EventType.STEP_COMPLETED):
            self._metrics.counter("operations_completed_total", 1, labels)
            if "duration_ms" in event.data:
                self._metrics.histogram("operation_duration_ms", event.data["duration_ms"], labels)
        elif event.event_type in (EventType.TOOL_FAILED, EventType.STEP_FAILED):
            self._metrics.counter("operations_failed_total", 1, labels)
        
        if event.event_type == EventType.BUDGET_ALERT:
            self._metrics.counter("budget_alerts_total", 1, labels)
        elif event.event_type == EventType.BUDGET_EXCEEDED:
            self._metrics.counter("budget_exceeded_total", 1, labels)
    
    def log_tool_call(
        self,
        tool_name: str,
        args: Dict[str, Any],
        plan_id: Optional[str] = None,
        step_id: Optional[str] = None
    ) -> None:
        """Log a tool call."""
        self.record_event(
            EventType.TOOL_CALLED,
            plan_id=plan_id,
            step_id=step_id,
            tool_name=tool_name,
            data={"args": args}
        )
    
    def log_tool_result(
        self,
        tool_name: str,
        result: Any,
        duration_ms: float,
        success: bool,
        plan_id: Optional[str] = None,
        step_id: Optional[str] = None,
        error: Optional[str] = None
    ) -> None:
        """Log a tool result."""
        event_type = EventType.TOOL_COMPLETED if success else EventType.TOOL_FAILED
        data = {
            "result": result if success else None,
            "duration_ms": duration_ms,
            "success": success
        }
        if error:
            data["error"] = error
        
        self.record_event(
            event_type,
            plan_id=plan_id,
            step_id=step_id,
            tool_name=tool_name,
            data=data
        )
    
    def log_plan(self, plan_id: str, plan: Dict[str, Any], event_type: EventType) -> None:
        """Log a plan event."""
        self.record_event(
            event_type,
            plan_id=plan_id,
            data={"plan": plan}
        )
    
    def log_decision(
        self,
        decision: str,
        context: Dict[str, Any],
        plan_id: Optional[str] = None,
        step_id: Optional[str] = None
    ) -> None:
        """Log a decision made during execution."""
        self.record_event(
            EventType.DECISION_MADE,
            plan_id=plan_id,
            step_id=step_id,
            data={"decision": decision, "context": context}
        )
    
    # ==================== Metrics ====================
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics."""
        return self._metrics.get_metrics()
    
    def export_metrics(self) -> None:
        """Export metrics to all exporters."""
        metrics = self.get_metrics()
        for exporter in self._exporters:
            try:
                exporter.export_metrics(metrics)
            except Exception as e:
                logger.error(f"Metrics export failed: {e}")
    
    def record_metric(
        self,
        name: str,
        value: float,
        metric_type: MetricType = MetricType.GAUGE,
        labels: Optional[Dict[str, str]] = None
    ) -> None:
        """Record a custom metric."""
        if metric_type == MetricType.COUNTER:
            self._metrics.counter(name, value, labels)
        elif metric_type == MetricType.GAUGE:
            self._metrics.gauge(name, value, labels)
        elif metric_type == MetricType.HISTOGRAM:
            self._metrics.histogram(name, value, labels)
        elif metric_type == MetricType.SUMMARY:
            self._metrics.summary(name, value, labels)
    
    # ==================== Tracing ====================
    
    @contextmanager
    def trace(self, operation: str, trace_id: Optional[str] = None, metadata: Optional[Dict] = None):
        """Context manager for tracing an operation."""
        if not self.enable_tracing:
            yield None
            return
        
        # Sample traces
        import random
        if random.random() > self.trace_sample_rate:
            yield None
            return
        
        tid = trace_id or str(uuid.uuid4())[:12]
        span_id = str(uuid.uuid4())[:8]
        parent_span_id = self._active_spans.get(threading.get_ident())
        
        span = Span(
            span_id=span_id,
            trace_id=tid,
            parent_span_id=parent_span_id.span_id if parent_span_id else None,
            operation=operation,
            start_time=time.time()
        )
        
        if metadata:
            span.tags.update(metadata)
        
        # Add to trace
        with self._lock:
            if tid not in self._traces:
                self._traces[tid] = Trace(trace_id=tid, root_span_id=span_id)
            self._traces[tid].add_span(span)
        
        # Set as active span for this thread
        thread_id = threading.get_ident()
        self._active_spans[thread_id] = span
        
        try:
            yield span
            span.status = "success"
        except Exception as e:
            span.status = "error"
            span.tags["error"] = str(e)
            raise
        finally:
            span.end_time = time.time()
            
            # Remove from active spans
            self._active_spans.pop(thread_id, None)
            
            # Export trace if root span
            if not parent_span_id:
                trace = self._traces.get(tid)
                if trace:
                    trace.end_time = time.time()
                    for exporter in self._exporters:
                        try:
                            exporter.export_trace(trace)
                        except Exception as e:
                            logger.error(f"Trace export failed: {e}")
    
    def start_span(self, operation: str, trace_id: Optional[str] = None, parent_span_id: Optional[str] = None) -> Span:
        """Start a new span manually."""
        tid = trace_id or str(uuid.uuid4())[:12]
        span_id = str(uuid.uuid4())[:8]
        
        span = Span(
            span_id=span_id,
            trace_id=tid,
            parent_span_id=parent_span_id,
            operation=operation,
            start_time=time.time()
        )
        
        with self._lock:
            if tid not in self._traces:
                self._traces[tid] = Trace(trace_id=tid, root_span_id=span_id)
            self._traces[tid].add_span(span)
        
        thread_id = threading.get_ident()
        self._active_spans[thread_id] = span
        
        return span
    
    def end_span(self, span: Span, status: str = "success", error: Optional[str] = None) -> None:
        """End a span."""
        span.end_time = time.time()
        span.status = status
        if error:
            span.tags["error"] = error
        
        thread_id = threading.get_ident()
        self._active_spans.pop(thread_id, None)
        
        # Export if root span
        if not span.parent_span_id:
            trace = self._traces.get(span.trace_id)
            if trace:
                trace.end_time = time.time()
                for exporter in self._exporters:
                    try:
                        exporter.export_trace(trace)
                    except Exception as e:
                        logger.error(f"Trace export failed: {e}")
    
    def get_trace(self, trace_id: str) -> Optional[Trace]:
        """Get a trace by ID."""
        with self._lock:
            return self._traces.get(trace_id)
    
    def get_all_traces(self) -> List[Trace]:
        """Get all traces."""
        with self._lock:
            return list(self._traces.values())
    
    # ==================== Dashboard Data ====================
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data for dashboard."""
        return {
            "metrics": self.get_metrics(),
            "recent_traces": [
                t.to_dict() for t in list(self._traces.values())[-10:]
            ],
            "active_spans": len(self._active_spans),
            "total_traces": len(self._traces),
            "timestamp": time.time()
        }
    
    def query_events(
        self,
        event_type: Optional[EventType] = None,
        plan_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        since: Optional[float] = None,
        limit: int = 100
    ) -> List[ObservabilityEvent]:
        """Query events (requires file exporter with persisted events)."""
        # This would need to read from the events file
        # For now, return empty - implement if needed
        return []


# Global observability instance
_default_observability: Optional[Observability] = None


def get_observability(config: Optional[Any] = None) -> Observability:
    """Get or create default observability."""
    global _default_observability
    if _default_observability is None:
        _default_observability = Observability(config)
    return _default_observability


def reset_observability() -> None:
    """Reset default observability (for testing)."""
    global _default_observability
    if _default_observability:
        _default_observability.stop()
    _default_observability = None


# CLI for observability
def main():
    """CLI for observability."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Observability CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # metrics command
    metrics_parser = subparsers.add_parser('metrics', help='Show metrics')
    metrics_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # traces command
    traces_parser = subparsers.add_parser('traces', help='Show traces')
    traces_parser.add_argument('--trace-id', help='Specific trace ID')
    traces_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    # dashboard command
    dash_parser = subparsers.add_parser('dashboard', help='Show dashboard data')
    dash_parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    obs = get_observability()
    
    if args.command == 'metrics':
        metrics = obs.get_metrics()
        if args.json:
            print(json.dumps(metrics, indent=2))
        else:
            for key, metric in metrics.items():
                print(f"{key}: {metric}")
    
    elif args.command == 'traces':
        if args.trace_id:
            trace = obs.get_trace(args.trace_id)
            if trace:
                if args.json:
                    print(json.dumps(trace.to_dict(), indent=2))
                else:
                    print(f"Trace: {trace.trace_id}")
                    print(f"  Duration: {trace.to_dict()['duration_ms']}ms")
                    print(f"  Spans: {len(trace.spans)}")
                    for sid, span in trace.spans.items():
                        print(f"    {sid}: {span['operation']} ({span['status']}, {span['duration_ms']}ms)")
            else:
                print(f"Trace not found: {args.trace_id}")
        else:
            traces = obs.get_all_traces()
            if args.json:
                print(json.dumps([t.to_dict() for t in traces], indent=2))
            else:
                for trace in traces[-10:]:
                    d = trace.to_dict()
                    print(f"{d['trace_id']}: {len(d['spans'])} spans, {d['duration_ms']:.0f}ms")
    
    elif args.command == 'dashboard':
        data = obs.get_dashboard_data()
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            print(f"Active spans: {data['active_spans']}")
            print(f"Total traces: {data['total_traces']}")
            print(f"Metrics: {len(data['metrics'])}")


if __name__ == "__main__":
    main()