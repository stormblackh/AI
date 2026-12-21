"""
Phase 35: Resilient Automation, Self-Healing & Disaster Recovery

This package provides core infrastructure for building resilient, self-healing AI systems.

Modules:
- durable_checkpointing: SQLite WAL-based checkpointing for task state persistence
- semantic_cache: Embedding-based semantic cache with similarity matching
- quota_orchestrator: Multi-provider LLM quota management with failover and budget tracking
- systemd_inhibit: Systemd inhibit locks to prevent sleep during long tasks
- immutable_backup: Encrypted, append-only backups with restic/borg
"""

from typing import Dict  # fix pre-existing NameError (anotasi check_dependencies)

from .durable_checkpointing import (
    DurableCheckpointing,
    Checkpoint,
    create_checkpointing,
)

from .semantic_cache import (
    SemanticCache,
    CacheEntry,
    InMemoryCache,
    RedisCache,
    EmbeddingProvider,
    SentenceTransformerEmbedding,
    HashEmbedding,
    CacheBackend,
    cosine_similarity,
    create_semantic_cache,
)

from .quota_orchestrator import (
    QuotaOrchestrator,
    ProviderConfig,
    ProviderState,
    ProviderPriority,
    ProviderStatus,
    BudgetStatus,
    create_quota_orchestrator,
    create_default_providers,
)

from .systemd_inhibit import (
    SystemdInhibit,
    InhibitHandle,
    acquire_inhibit,
    release_inhibit,
    inhibit_context,
    get_inhibit_manager,
)

from .immutable_backup import (
    ImmutableBackup,
    BackupConfig,
    BackupBackend,
    SnapshotInfo,
    BackupResult,
    VerifyResult,
    PruneResult,
    PrunePolicy,
    create_backup,
    DEFAULT_POLICY,
)

__version__ = "35.0.0"

__all__ = [
    # durable_checkpointing
    "DurableCheckpointing",
    "Checkpoint",
    "create_checkpointing",
    
    # semantic_cache
    "SemanticCache",
    "CacheEntry",
    "InMemoryCache",
    "RedisCache",
    "EmbeddingProvider",
    "SentenceTransformerEmbedding",
    "HashEmbedding",
    "CacheBackend",
    "cosine_similarity",
    "create_semantic_cache",
    
    # quota_orchestrator
    "QuotaOrchestrator",
    "ProviderConfig",
    "ProviderState",
    "ProviderPriority",
    "ProviderStatus",
    "BudgetStatus",
    "create_quota_orchestrator",
    "create_default_providers",
    
    # systemd_inhibit
    "SystemdInhibit",
    "InhibitHandle",
    "acquire_inhibit",
    "release_inhibit",
    "inhibit_context",
    "get_inhibit_manager",
    
    # immutable_backup
    "ImmutableBackup",
    "BackupConfig",
    "BackupBackend",
    "SnapshotInfo",
    "BackupResult",
    "VerifyResult",
    "PruneResult",
    "PrunePolicy",
    "create_backup",
    "DEFAULT_POLICY",
]


def get_version() -> str:
    """Get package version."""
    return __version__


def check_dependencies() -> Dict[str, bool]:
    """Check availability of optional dependencies."""
    deps = {}
    
    # Check redis
    try:
        import redis
        deps["redis"] = True
    except ImportError:
        deps["redis"] = False
    
    # Check sentence-transformers
    try:
        import sentence_transformers
        deps["sentence_transformers"] = True
    except ImportError:
        deps["sentence_transformers"] = False
    
    # Check litellm
    try:
        import litellm
        deps["litellm"] = True
    except ImportError:
        deps["litellm"] = False
    
    # Check restic
    try:
        subprocess.run(["restic", "version"], capture_output=True, timeout=2)
        deps["restic"] = True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        deps["restic"] = False
    
    # Check borg
    try:
        subprocess.run(["borg", "--version"], capture_output=True, timeout=2)
        deps["borg"] = True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        deps["borg"] = False
    
    # Check systemd-inhibit
    try:
        subprocess.run(["systemd-inhibit", "--help"], capture_output=True, timeout=2)
        deps["systemd_inhibit"] = True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        deps["systemd_inhibit"] = False
    
    # Check btrfs
    try:
        subprocess.run(["btrfs", "version"], capture_output=True, timeout=2)
        deps["btrfs"] = True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        deps["btrfs"] = False
    
    return deps


# Import subprocess here for check_dependencies
import subprocess
from typing import Dict