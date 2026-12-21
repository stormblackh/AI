"""
Phase 12 Tool Use & Computer Use
=================================

This package provides advanced tool execution capabilities:
- Parallel/batch tool execution with concurrency control
- Code-Act: LLM writes Python, executes in sandbox
- Dynamic tool discovery with semantic search (RAG)
- Schema minification for token optimization
- Idempotency keys + dry-run + HITL confirmation
"""

from .parallel_tools import (
    ParallelToolExecutor,
    ToolExecutor,
    ToolCall,
    ToolResult,
    BatchResult,
    ToolStatus,
)

from .code_act import (
    CodeActExecutor,
    SyncCodeActExecutor,
    SandboxConfig,
    ExecutionResult,
)

from .tool_rag import (
    ToolRAG,
    ToolInfo,
    EmbeddingProvider,
    DummyEmbeddingProvider,
    MCPToolRAG,
)

from .tool_minification import (
    SchemaMinifier,
    ProgressiveMinifier,
    MinificationConfig,
    MinificationResult,
    MinificationStrategy,
    TokenEstimator,
    create_openai_function_schema,
    minify_for_openai,
)

from .idempotency import (
    IdempotencyManager,
    IdempotencyKey,
    DryRunResult,
    ExecutionRecord,
    ExecutionStatus,
    StorageBackend,
    LocalStorage,
    RedisStorage,
    HITLCallback,
    create_cli_hitl_callback,
    create_webhook_hitl_callback,
)

__version__ = "1.0.0"

__all__ = [
    # parallel_tools
    "ParallelToolExecutor",
    "ToolExecutor",
    "ToolCall",
    "ToolResult",
    "BatchResult",
    "ToolStatus",
    # code_act
    "CodeActExecutor",
    "SyncCodeActExecutor",
    "SandboxConfig",
    "ExecutionResult",
    # tool_rag
    "ToolRAG",
    "ToolInfo",
    "EmbeddingProvider",
    "DummyEmbeddingProvider",
    "MCPToolRAG",
    # tool_minification
    "SchemaMinifier",
    "ProgressiveMinifier",
    "MinificationConfig",
    "MinificationResult",
    "MinificationStrategy",
    "TokenEstimator",
    "create_openai_function_schema",
    "minify_for_openai",
    # idempotency
    "IdempotencyManager",
    "IdempotencyKey",
    "DryRunResult",
    "ExecutionRecord",
    "ExecutionStatus",
    "StorageBackend",
    "LocalStorage",
    "RedisStorage",
    "HITLCallback",
    "create_cli_hitl_callback",
    "create_webhook_hitl_callback",
]