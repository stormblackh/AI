"""
AI-Swarm Phase 20 Agent Protocols Package

This package provides protocol implementations for:
- P20-T4: OpenAI Swarm / Responses API (openai_swarm)
- P20-T5: OpenTelemetry for Agents (otel_agents)
- P20-T6: WASI Sandbox (wasi_sandbox)
"""

from .openai_swarm import (
    OpenAISwarmClient,
    Agent,
    FunctionDefinition,
    SwarmState,
    SwarmResult,
    AgentRole,
    create_agent,
    create_function,
)

from .otel_agents import (
    AgentTelemetry,
    TelemetryConfig,
    AgentContext,
    AgentSpan,
    AgentOperation,
    ExporterType,
    init_telemetry,
    get_telemetry,
    span,
    record_metric,
    inject_context,
    extract_context,
)

from .wasi_sandbox import (
    WASISandbox,
    WasmEngine,
    ValueType,
    WITInterface,
    WITFunction,
    WITType,
    HostFunction,
    SandboxLimits,
    CompiledModule,
    InstanceHandle,
    create_sandbox,
    wat2wasm,
    wasm2wat,
)

__version__ = "20.0.0"

__all__ = [
    # OpenAI Swarm (P20-T4)
    "OpenAISwarmClient",
    "Agent",
    "FunctionDefinition",
    "SwarmState",
    "SwarmResult",
    "AgentRole",
    "create_agent",
    "create_function",
    # OTEL Agents (P20-T5)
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
    # WASI Sandbox (P20-T6)
    "WASISandbox",
    "WasmEngine",
    "ValueType",
    "WITInterface",
    "WITFunction",
    "WITType",
    "HostFunction",
    "SandboxLimits",
    "CompiledModule",
    "InstanceHandle",
    "create_sandbox",
    "wat2wasm",
    "wasm2wat",
]


def get_protocol_versions() -> dict[str, str]:
    """Get versions of all protocols."""
    return {
        "openai_swarm": "20.4.0",
        "otel_agents": "20.5.0",
        "wasi_sandbox": "20.6.0",
    }


def check_dependencies() -> dict[str, bool]:
    """Check if optional dependencies are available."""
    deps = {}

    try:
        import openai
        deps["openai"] = True
    except ImportError:
        deps["openai"] = False

    try:
        import opentelemetry
        deps["opentelemetry"] = True
    except ImportError:
        deps["opentelemetry"] = False

    try:
        import wasmtime
        deps["wasmtime"] = True
    except ImportError:
        deps["wasmtime"] = False

    try:
        import wasmer
        deps["wasmer"] = True
    except ImportError:
        deps["wasmer"] = False

    return deps