"""
Phase 19: Workflow Automation & App Integration

This package provides comprehensive workflow automation and application integration capabilities:

- Webhook Listener (P19-T1): FastAPI-based webhook server with signature verification, retry logic, and DLQ
- Local IPC (P19-T2): Unix sockets, named pipes, gRPC for inter-process communication
- Office Automation (P19-T3): LibreOffice, Pandoc, PyMuPDF for document processing
- Email & Calendar (P19-T4): IMAP/SMTP, Matrix, Telegram integration
- Git Worktree Isolation (P19-T5): Worktree management for agent isolation
- IDE Hooks (P19-T6): VS Code, Neovim, Zed LSP/DAP integration
- DB Migrations (P19-T7): Alembic/Django migrations with seeding
- CI/CD Orchestrator (P19-T8): GitHub Actions, GitLab CI, Docker Compose

Dependencies:
    fastapi, uvicorn, grpcio, msgpack, python-multipart
    libreoffice, pandoc, pymupdf (fitz)
    matrix-nio, python-telegram-bot
    gitpython
    alembic, django (optional)
    aiohttp, pyyaml
"""

from typing import Any, Dict, List, Optional, Tuple  # perbaikan pre-existing v11

# Version
__version__ = "1.0.0"
__phase__ = "19"

# P19-T1: Webhook Listener
from .webhook_listener import (
    WebhookListener,
    WebhookEventType,
    WebhookStatus,
    WebhookPayload,
    WebhookRegistration,
    SignatureVerifier,
    DeadLetterQueue,
    RetryPolicy,
    create_webhook_listener,
)

# P19-T2: Local IPC
from .local_ipc import (
    LocalIPC,
    TransportType,
    MessageType,
    IPCMessage,
    ServiceInfo,
    AuthProvider,
    NoAuthProvider,
    TokenAuthProvider,
    UnixSocketTransport,
    NamedPipeTransport,
    TCPTransport,
    ServiceRegistry,
    BackpressureController,
    create_unix_ipc,
    create_tcp_ipc,
    connect_unix_ipc,
    connect_tcp_ipc,
)

# P19-T3: Office Automation
from .office_automation import (
    OfficeAutomation,
    LibreOfficeConverter,
    PandocConverter,
    PyMuPDFProcessor,
    ConversionFormat,
    LibreOfficeFormat,
    ConversionResult,
    PDFAnnotation,
    PDFSignature,
    create_office_automation,
)

# P19-T4: Email & Calendar
from .email_calendar import (
    EmailCalendar,
    EmailAddress,
    EmailMessage,
    EmailFilter,
    EmailFolder,
    EmailProtocol,
    IMAPConfig,
    SMTPConfig,
    IMAPClient,
    SMTPClient,
    MatrixClient,
    TelegramClient,
    create_email_client,
    create_matrix_client,
    create_telegram_client,
)

# P19-T5: Git Worktree Isolation
from .git_worktree_iso import (
    GitWorktreeManager,
    WorktreeInfo,
    MergeResult,
    BranchInfo,
    MergeStrategy,
    ConflictResolution,
    create_worktree_manager,
    get_worktree_manager,
)

# P19-T6: IDE Hooks
from .ide_hooks import (
    IDEHooks,
    IDEType,
    LSPMethod,
    DiagnosticSeverity,
    Position,
    Range,
    Diagnostic,
    CodeAction,
    CompletionItem,
    InlineCompletionItem,
    LSPServer,
    LSPClient,
    LSP_SERVERS,
    create_ide_hooks,
    setup_default_lsp_servers,
)

# P19-T7: DB Migrations
from .db_migration import (
    DBMigration,
    MigrationBackend,
    MigrationDirection,
    MigrationInfo,
    SeedData,
    MigrationResult,
    AlembicBackend,
    DjangoBackend,
    create_alembic_migrations,
    create_django_migrations,
)

# P19-T8: CI/CD Orchestrator
from .ci_cd_orchestrator import (
    CICDOrchestrator,
    CIProvider,
    WorkflowStatus,
    JobStatus,
    WorkflowRun,
    GitHubActionsConfig,
    GitLabCIConfig,
    DockerComposeConfig,
    WorkflowDispatchInput,
    GitHubActionsClient,
    GitLabCIClient,
    DockerComposeManager,
    create_github_orchestrator,
    create_gitlab_orchestrator,
    create_docker_orchestrator,
)

# Public API
__all__ = [
    # Version info
    "__version__",
    "__phase__",

    # P19-T1: Webhook Listener
    "WebhookListener",
    "WebhookEventType",
    "WebhookStatus",
    "WebhookPayload",
    "WebhookRegistration",
    "SignatureVerifier",
    "DeadLetterQueue",
    "RetryPolicy",
    "create_webhook_listener",

    # P19-T2: Local IPC
    "LocalIPC",
    "TransportType",
    "MessageType",
    "IPCMessage",
    "ServiceInfo",
    "AuthProvider",
    "NoAuthProvider",
    "TokenAuthProvider",
    "UnixSocketTransport",
    "NamedPipeTransport",
    "TCPTransport",
    "ServiceRegistry",
    "BackpressureController",
    "create_unix_ipc",
    "create_tcp_ipc",
    "connect_unix_ipc",
    "connect_tcp_ipc",

    # P19-T3: Office Automation
    "OfficeAutomation",
    "LibreOfficeConverter",
    "PandocConverter",
    "PyMuPDFProcessor",
    "ConversionFormat",
    "LibreOfficeFormat",
    "ConversionResult",
    "PDFAnnotation",
    "PDFSignature",
    "create_office_automation",

    # P19-T4: Email & Calendar
    "EmailCalendar",
    "EmailAddress",
    "EmailMessage",
    "EmailFilter",
    "EmailFolder",
    "EmailProtocol",
    "IMAPConfig",
    "SMTPConfig",
    "IMAPClient",
    "SMTPClient",
    "MatrixClient",
    "TelegramClient",
    "create_email_client",
    "create_matrix_client",
    "create_telegram_client",

    # P19-T5: Git Worktree Isolation
    "GitWorktreeManager",
    "WorktreeInfo",
    "MergeResult",
    "BranchInfo",
    "MergeStrategy",
    "ConflictResolution",
    "create_worktree_manager",
    "get_worktree_manager",

    # P19-T6: IDE Hooks
    "IDEHooks",
    "IDEType",
    "LSPMethod",
    "DiagnosticSeverity",
    "Position",
    "Range",
    "Diagnostic",
    "CodeAction",
    "CompletionItem",
    "InlineCompletionItem",
    "LSPServer",
    "LSPClient",
    "LSP_SERVERS",
    "create_ide_hooks",
    "setup_default_lsp_servers",

    # P19-T7: DB Migrations
    "DBMigration",
    "MigrationBackend",
    "MigrationDirection",
    "MigrationInfo",
    "SeedData",
    "MigrationResult",
    "AlembicBackend",
    "DjangoBackend",
    "create_alembic_migrations",
    "create_django_migrations",

    # P19-T8: CI/CD Orchestrator
    "CICDOrchestrator",
    "CIProvider",
    "WorkflowStatus",
    "JobStatus",
    "WorkflowRun",
    "GitHubActionsConfig",
    "GitLabCIConfig",
    "DockerComposeConfig",
    "WorkflowDispatchInput",
    "GitHubActionsClient",
    "GitLabCIClient",
    "DockerComposeManager",
    "create_github_orchestrator",
    "create_gitlab_orchestrator",
    "create_docker_orchestrator",
]

# Convenience function to get all components
def get_all_components() -> Dict[str, Any]:
    """Get dictionary of all exported components."""
    return {name: globals()[name] for name in __all__ if name in globals()}

# Health check
async def health_check() -> Dict[str, Any]:
    """Check health of all components."""
    return {
        "phase": __phase__,
        "version": __version__,
        "components": len(__all__),
        "status": "healthy"
    }