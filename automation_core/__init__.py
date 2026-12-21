"""
Kilo-Swarm Automation Core

A unified orchestration layer for AI-driven automation.

This package provides:
- Tool Registry: Unified tool discovery and management
- Auto Planner: Goal-to-plan generation with reasoning engines
- Auto Executor: Plan execution with self-correction
- Agent Memory: Cross-session persistent memory with vector search
- Budget Manager: Resource budget enforcement and tracking
- Observability: Structured logging, metrics, and distributed tracing
- MCP Auto-Discovery: Automatic MCP server management
- Main Automation: High-level orchestration API

Quick Start:
    from automation_core import KiloSwarmAutomation, achieve_sync
    
    # Simple one-shot
    result = achieve_sync("build a REST API with authentication")
    
    # Or full control
    automation = KiloSwarmAutomation()
    await automation.initialize()
    result = await automation.achieve("refactor legacy code")
    await automation.shutdown()

Components:
    - config: AutomationConfig, BudgetConfig, ApprovalConfig, etc.
    - registry: ToolRegistry, ToolSpec, ToolSource, ToolCapability
    - memory: AgentMemory, ExecutionRecord, LearnedPattern
    - budget: BudgetManager, BudgetType, BudgetAction
    - observability: Observability, EventType, MetricsCollector
    - planner: AutoPlanner, ExecutionPlan, PlanStep, PlanningStrategy
    - executor: AutoExecutor, ExecutionResult, StepResult, CorrectionStrategy
    - mcp_auto: MCPAutoDiscovery, MCPServerConfig, OAuthConfig
    - automation: KiloSwarmAutomation, SystemStatus, AutomationMetrics
"""

from .config import (
    AutomationConfig,
    BudgetConfig,
    ApprovalConfig,
    ToolPreferencesConfig,
    ModelRouterConfig,
    MemoryConfig,
    ObservabilityConfig,
    MCPConfig,
    ApprovalPolicy,
    ToolPreference,
    RiskLevel,
    get_config,
    reset_config,
)

from .registry import (
    ToolRegistry,
    ToolSpec,
    ToolParameter,
    ToolSource,
    ToolCapability,
    ToolProvider,
    get_registry,
    reset_registry,
    tool,
)

from .memory import (
    AgentMemory,
    MemoryEntry,
    MemoryType,
    ExecutionRecord,
    LearnedPattern,
    get_memory,
    reset_memory,
)

from .budget import (
    BudgetManager,
    BudgetLimit,
    BudgetUsage,
    BudgetType,
    BudgetAction,
    ProjectQuota,
    UserQuota,
    get_budget_manager,
    reset_budget_manager,
)

from .observability import (
    Observability,
    ObservabilityEvent,
    EventType,
    Span,
    Trace,
    Metric,
    MetricType,
    MetricsCollector,
    Exporter,
    StdoutExporter,
    FileExporter,
    PrometheusExporter,
    OTLPExporter,
    get_observability,
    reset_observability,
)

from .planner import (
    AutoPlanner,
    ExecutionPlan,
    PlanStep,
    StepStatus,
    RiskLevel,
    PlanningContext,
    PlanningStrategy,
    PlanValidator,
    get_planner,
    reset_planner,
)

from .executor import (
    AutoExecutor,
    ExecutionResult,
    StepResult,
    ExecutionContext,
    ExecutionStatus,
    CorrectionStrategy,
    CircuitBreakerState,
    get_executor,
    reset_executor,
    execute_plan,
)

from .mcp_auto import (
    MCPAutoDiscovery,
    MCPServerConfig,
    MCPServerStatus,
    MCPTransport,
    OAuthConfig,
    OAuthProvider,
    OAuthHandler,
    get_mcp_auto,
    reset_mcp_auto,
)

from .automation import (
    KiloSwarmAutomation,
    SystemStatus,
    AutomationMetrics,
    get_automation,
    reset_automation,
    achieve,
    achieve_sync,
)

__version__ = "1.0.0"
__author__ = "Kilo-Swarm Team"
__license__ = "MIT"

__all__ = [
    # Version
    "__version__",
    "__author__",
    "__license__",
    
    # Config
    "AutomationConfig",
    "BudgetConfig",
    "ApprovalConfig",
    "ToolPreferencesConfig",
    "ModelRouterConfig",
    "MemoryConfig",
    "ObservabilityConfig",
    "MCPConfig",
    "ApprovalPolicy",
    "ToolPreference",
    "RiskLevel",
    "get_config",
    "reset_config",
    
    # Registry
    "ToolRegistry",
    "ToolSpec",
    "ToolParameter",
    "ToolSource",
    "ToolCapability",
    "ToolProvider",
    "get_registry",
    "reset_registry",
    "tool",
    
    # Memory
    "AgentMemory",
    "MemoryEntry",
    "MemoryType",
    "MemoryScope",
    "ExecutionRecord",
    "LearnedPattern",
    "get_memory",
    "reset_memory",
    
    # Budget
    "BudgetManager",
    "BudgetLimit",
    "BudgetUsage",
    "BudgetType",
    "BudgetAction",
    "ProjectQuota",
    "UserQuota",
    "get_budget_manager",
    "reset_budget_manager",
    
    # Observability
    "Observability",
    "ObservabilityEvent",
    "EventType",
    "Span",
    "Trace",
    "Metric",
    "MetricType",
    "MetricsCollector",
    "Exporter",
    "StdoutExporter",
    "FileExporter",
    "PrometheusExporter",
    "OTLPExporter",
    "get_observability",
    "reset_observability",
    
    # Planner
    "AutoPlanner",
    "ExecutionPlan",
    "PlanStep",
    "StepStatus",
    "PlanningContext",
    "PlanningStrategy",
    "PlanValidator",
    "get_planner",
    "reset_planner",
    
    # Executor
    "AutoExecutor",
    "ExecutionResult",
    "StepResult",
    "ExecutionContext",
    "ExecutionStatus",
    "CorrectionStrategy",
    "CircuitBreakerState",
    "get_executor",
    "reset_executor",
    "execute_plan",
    
    # MCP Auto
    "MCPAutoDiscovery",
    "MCPServerConfig",
    "MCPServerStatus",
    "MCPTransport",
    "OAuthConfig",
    "OAuthProvider",
    "OAuthHandler",
    "get_mcp_auto",
    "reset_mcp_auto",
    
    # Automation
    "KiloSwarmAutomation",
    "SystemStatus",
    "AutomationMetrics",
    "get_automation",
    "reset_automation",
    "achieve",
    "achieve_sync",
]


# Convenience function for quick start
async def quick_achieve(goal: str, **kwargs) -> "ExecutionResult":
    """Quick one-shot goal achievement."""
    return await achieve(goal, **kwargs)


def quick_achieve_sync(goal: str, **kwargs) -> "ExecutionResult":
    """Synchronous quick goal achievement."""
    return achieve_sync(goal, **kwargs)


# Add to exports
__all__.extend(["quick_achieve", "quick_achieve_sync"])