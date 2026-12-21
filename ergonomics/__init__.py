"""
Phase 36: Human-AI Ergonomics, Audit & Kill-Switch UX

This package provides:
- desktop_hud: Desktop HUD for Waybar/AGS/eww displaying agent metrics
- crypto_ledger: Cryptographic daily digest with git diff, command log, network log
- progressive_trust: Progressive trust level system (RO -> Sandbox -> Supervised -> Auto)

Integration with:
- P21: Endpoint protection (path allowlist, egress filter, read-only rootfs)
- P24: Sandbox security (risk tiering, circuit breaker, AST parser)
- P2-T17: HITL checkpoints (human-in-the-loop approval gates)
"""

from .desktop_hud import (
    DesktopHUD,
    HUDConfig,
    HUDFormat,
    TrustLevel,
    AgentMetrics,
    SystemMetrics,
    create_hud,
)

from .crypto_ledger import (
    CryptoLedger,
    CryptoLedgerConfig,
    DailyDigest,
    GitDiffEntry,
    CommandEntry,
    NetworkEntry,
    MetadataEntry,
    EntryType,
    create_ledger,
)

from .progressive_trust import (
    ProgressiveTrust,
    ProgressiveTrustConfig,
    TrustPolicy,
    AuditEntry,
    TrustLevel,
    EscalationReason,
    create_progressive_trust,
)

__all__ = [
    # desktop_hud
    "DesktopHUD",
    "HUDConfig",
    "HUDFormat",
    "TrustLevel",
    "AgentMetrics",
    "SystemMetrics",
    "create_hud",
    
    # crypto_ledger
    "CryptoLedger",
    "CryptoLedgerConfig",
    "DailyDigest",
    "GitDiffEntry",
    "CommandEntry",
    "NetworkEntry",
    "MetadataEntry",
    "EntryType",
    "create_ledger",
    
    # progressive_trust
    "ProgressiveTrust",
    "ProgressiveTrustConfig",
    "TrustPolicy",
    "AuditEntry",
    "TrustLevel",
    "EscalationReason",
    "create_progressive_trust",
]

__version__ = "1.0.0"
__phase__ = "36"