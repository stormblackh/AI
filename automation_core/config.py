"""
Automation Core Configuration Module

Provides AutomationConfig with budgets, approvals, tool preferences, model router.
Persistent config at ~/.config/kilo-swarm/automation.yaml with schema validation.
"""

from __future__ import annotations

import os
import yaml
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from threading import Lock

logger = logging.getLogger(__name__)


class ApprovalPolicy(Enum):
    """Approval policy for high-risk operations."""
    NEVER = "never"           # Auto-approve all
    HIGH_RISK = "high_risk"   # Approve high-risk steps only
    ALL = "all"               # Require approval for all steps


class ToolPreference(Enum):
    """Tool selection preference."""
    LOCAL_FIRST = "local_first"       # Prefer local tools
    MCP_FIRST = "mcp_first"           # Prefer MCP servers
    SKILL_FIRST = "skill_first"       # Prefer skills
    COST_OPTIMIZED = "cost_optimized" # Prefer cheapest option
    PERFORMANCE = "performance"       # Prefer fastest option


class RiskLevel(Enum):
    """Risk level for operations."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class BudgetConfig:
    """Resource budget configuration."""
    # Token budgets
    max_tokens_per_day: int = 1_000_000
    max_tokens_per_request: int = 100_000
    max_tokens_per_minute: int = 50_000
    
    # Cost budgets (USD)
    max_cost_per_day: float = 100.0
    max_cost_per_request: float = 10.0
    max_cost_per_month: float = 2000.0
    
    # API call limits
    max_api_calls_per_minute: int = 100
    max_api_calls_per_day: int = 10_000
    max_concurrent_requests: int = 10
    
    # Alert thresholds (0.0-1.0)
    alert_threshold: float = 0.8
    pause_threshold: float = 0.95
    
    # Per-project quotas
    project_quotas: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Per-user quotas
    user_quotas: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class ApprovalConfig:
    """Approval workflow configuration."""
    policy: ApprovalPolicy = ApprovalPolicy.HIGH_RISK
    approvers: List[str] = field(default_factory=list)  # User IDs or roles
    timeout_seconds: int = 300  # Auto-reject after timeout
    auto_approve_low_risk: bool = True
    require_reason: bool = True


@dataclass
class ToolPreferencesConfig:
    """Tool selection preferences."""
    preference: ToolPreference = ToolPreference.COST_OPTIMIZED
    preferred_mcp_servers: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    blocked_tools: List[str] = field(default_factory=list)
    max_parallel_tools: int = 5
    tool_timeout_seconds: int = 180
    retry_attempts: int = 3
    retry_backoff_seconds: float = 1.0


@dataclass
class ModelRouterConfig:
    """Model router configuration."""
    default_model: str = "auto"
    fallback_models: List[str] = field(default_factory=lambda: ["gpt-4o-mini", "claude-3-haiku"])
    routing_strategy: str = "cost_optimized"  # cost_optimized, performance, quality
    max_model_cost_per_1k: float = 0.05
    enable_caching: bool = True
    cache_ttl_seconds: int = 3600


@dataclass
class MemoryConfig:
    """Memory system configuration."""
    enable_persistent: bool = True
    enable_vector: bool = True
    vector_dimension: int = 384
    max_entries: int = 10000
    max_context_entries: int = 100
    summary_threshold: int = 50  # Summarize after N entries
    db_path: str = "~/.config/kilo-swarm/memory.db"
    vector_db_path: str = "~/.config/kilo-swarm/vector_db"


@dataclass
class ObservabilityConfig:
    """Observability configuration."""
    enable_logging: bool = True
    log_level: str = "INFO"
    log_format: str = "json"  # json, text
    log_file: str = "~/.config/kilo-swarm/automation.log"
    enable_metrics: bool = True
    enable_tracing: bool = True
    trace_sample_rate: float = 0.1
    exporters: List[str] = field(default_factory=lambda: ["stdout", "file"])
    prometheus_port: int = 9090
    otlp_endpoint: str = ""


@dataclass
class MCPConfig:
    """MCP server configuration."""
    servers_dir: str = "mcp_servers"
    config_file: str = "mcp_config.yaml"
    auto_start: bool = True
    health_check_interval: int = 30
    restart_on_failure: bool = True
    max_restart_attempts: int = 3
    default_timeout: int = 60


@dataclass
class AutomationConfig:
    """
    Main automation configuration.
    
    Persistent at ~/.config/kilo-swarm/automation.yaml
    """
    # Core settings
    project_name: str = "default"
    working_directory: str = "."
    
    # Sub-configurations
    budgets: BudgetConfig = field(default_factory=BudgetConfig)
    approvals: ApprovalConfig = field(default_factory=ApprovalConfig)
    tool_preferences: ToolPreferencesConfig = field(default_factory=ToolPreferencesConfig)
    model_router: ModelRouterConfig = field(default_factory=ModelRouterConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    
    # Advanced
    max_plan_steps: int = 50
    max_execution_time_seconds: int = 3600
    enable_self_correction: bool = True
    max_correction_attempts: int = 3
    enable_checkpointing: bool = True
    checkpoint_interval_steps: int = 5
    
    # Custom metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Internal
    _config_path: Optional[Path] = field(default=None, repr=False)
    _lock: Lock = field(default_factory=Lock, repr=False)
    
    def __post_init__(self):
        """Expand paths after initialization."""
        self._expand_paths()
    
    def _expand_paths(self):
        """Expand ~ and environment variables in paths."""
        home = Path.home()
        
        # Memory paths
        self.memory.db_path = os.path.expanduser(self.memory.db_path)
        self.memory.vector_db_path = os.path.expanduser(self.memory.vector_db_path)
        
        # Observability paths
        self.observability.log_file = os.path.expanduser(self.observability.log_file)
        
        # Config path
        if self._config_path:
            self._config_path = Path(os.path.expanduser(str(self._config_path)))
    
    @classmethod
    def load(cls, config_path: Optional[Union[str, Path]] = None) -> "AutomationConfig":
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path.home() / ".config" / "kilo-swarm" / "automation.yaml"
        else:
            config_path = Path(config_path)
        
        config_path = Path(os.path.expanduser(str(config_path)))
        
        if not config_path.exists():
            logger.info(f"Config file not found at {config_path}, creating default")
            config = cls()
            config._config_path = config_path
            config.save()
            return config
        
        try:
            with open(config_path, 'r') as f:
                data = yaml.safe_load(f) or {}
            
            config = cls._from_dict(data)
            config._config_path = config_path
            logger.info(f"Loaded config from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config from {config_path}: {e}")
            config = cls()
            config._config_path = config_path
            return config
    
    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "AutomationConfig":
        """Create config from dictionary."""
        # Handle nested configs
        budgets_data = data.get("budgets", {})
        approvals_data = data.get("approvals", {})
        tool_prefs_data = data.get("tool_preferences", {})
        model_router_data = data.get("model_router", {})
        memory_data = data.get("memory", {})
        observability_data = data.get("observability", {})
        mcp_data = data.get("mcp", {})
        
        # Convert enums
        if "policy" in approvals_data:
            approvals_data["policy"] = ApprovalPolicy(approvals_data["policy"])
        if "preference" in tool_prefs_data:
            tool_prefs_data["preference"] = ToolPreference(tool_prefs_data["preference"])
        
        return cls(
            project_name=data.get("project_name", "default"),
            working_directory=data.get("working_directory", "."),
            budgets=BudgetConfig(**budgets_data),
            approvals=ApprovalConfig(**approvals_data),
            tool_preferences=ToolPreferencesConfig(**tool_prefs_data),
            model_router=ModelRouterConfig(**model_router_data),
            memory=MemoryConfig(**memory_data),
            observability=ObservabilityConfig(**observability_data),
            mcp=MCPConfig(**mcp_data),
            max_plan_steps=data.get("max_plan_steps", 50),
            max_execution_time_seconds=data.get("max_execution_time_seconds", 3600),
            enable_self_correction=data.get("enable_self_correction", True),
            max_correction_attempts=data.get("max_correction_attempts", 3),
            enable_checkpointing=data.get("enable_checkpointing", True),
            checkpoint_interval_steps=data.get("checkpoint_interval_steps", 5),
            metadata=data.get("metadata", {}),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        # Manually construct dict to avoid deepcopy issues with locks
        data = {
            "project_name": self.project_name,
            "working_directory": self.working_directory,
            "budgets": asdict(self.budgets),
            "approvals": asdict(self.approvals),
            "tool_preferences": asdict(self.tool_preferences),
            "model_router": asdict(self.model_router),
            "memory": asdict(self.memory),
            "observability": asdict(self.observability),
            "mcp": asdict(self.mcp),
            "max_plan_steps": self.max_plan_steps,
            "max_execution_time_seconds": self.max_execution_time_seconds,
            "enable_self_correction": self.enable_self_correction,
            "max_correction_attempts": self.max_correction_attempts,
            "enable_checkpointing": self.enable_checkpointing,
            "checkpoint_interval_steps": self.checkpoint_interval_steps,
            "metadata": self.metadata,
        }
        
        # Convert enums to strings
        data["approvals"]["policy"] = self.approvals.policy.value
        data["tool_preferences"]["preference"] = self.tool_preferences.preference.value
        
        return data
    
    def save(self, config_path: Optional[Union[str, Path]] = None) -> None:
        """Save configuration to YAML file."""
        if config_path:
            self._config_path = Path(config_path)
        
        if not self._config_path:
            self._config_path = Path.home() / ".config" / "kilo-swarm" / "automation.yaml"
        
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with self._lock:
            try:
                with open(self._config_path, 'w') as f:
                    yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
                logger.info(f"Saved config to {self._config_path}")
            except Exception as e:
                logger.error(f"Failed to save config: {e}")
                raise
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of errors."""
        errors = []
        
        # Validate budgets
        if self.budgets.max_tokens_per_day <= 0:
            errors.append("max_tokens_per_day must be positive")
        if self.budgets.max_cost_per_day <= 0:
            errors.append("max_cost_per_day must be positive")
        if not 0 <= self.budgets.alert_threshold <= 1:
            errors.append("alert_threshold must be between 0 and 1")
        if not 0 <= self.budgets.pause_threshold <= 1:
            errors.append("pause_threshold must be between 0 and 1")
        if self.budgets.alert_threshold >= self.budgets.pause_threshold:
            errors.append("alert_threshold must be less than pause_threshold")
        
        # Validate approvals
        if self.approvals.timeout_seconds <= 0:
            errors.append("approval timeout must be positive")
        
        # Validate tool preferences
        if self.tool_preferences.max_parallel_tools <= 0:
            errors.append("max_parallel_tools must be positive")
        if self.tool_preferences.tool_timeout_seconds <= 0:
            errors.append("tool_timeout_seconds must be positive")
        
        # Validate model router
        if self.model_router.max_model_cost_per_1k < 0:
            errors.append("max_model_cost_per_1k must be non-negative")
        
        # Validate memory
        if self.memory.max_entries <= 0:
            errors.append("memory max_entries must be positive")
        if self.memory.vector_dimension <= 0:
            errors.append("vector_dimension must be positive")
        
        # Validate observability
        if not 0 <= self.observability.trace_sample_rate <= 1:
            errors.append("trace_sample_rate must be between 0 and 1")
        
        # Validate MCP
        if self.mcp.health_check_interval <= 0:
            errors.append("health_check_interval must be positive")
        
        # Validate execution limits
        if self.max_plan_steps <= 0:
            errors.append("max_plan_steps must be positive")
        if self.max_execution_time_seconds <= 0:
            errors.append("max_execution_time_seconds must be positive")
        if self.max_correction_attempts < 0:
            errors.append("max_correction_attempts must be non-negative")
        
        return errors
    
    def get_project_quota(self, project: str) -> Optional[Dict[str, float]]:
        """Get quota for a specific project."""
        return self.budgets.project_quotas.get(project)
    
    def set_project_quota(self, project: str, quota: Dict[str, float]) -> None:
        """Set quota for a specific project."""
        self.budgets.project_quotas[project] = quota
    
    def get_user_quota(self, user: str) -> Optional[Dict[str, float]]:
        """Get quota for a specific user."""
        return self.budgets.user_quotas.get(user)
    
    def set_user_quota(self, user: str, quota: Dict[str, float]) -> None:
        """Set quota for a specific user."""
        self.budgets.user_quotas[user] = quota


# Default config instance
_default_config: Optional[AutomationConfig] = None


def get_config(config_path: Optional[Union[str, Path]] = None) -> AutomationConfig:
    """Get or create default automation config."""
    global _default_config
    if _default_config is None:
        _default_config = AutomationConfig.load(config_path)
    return _default_config


def reset_config() -> None:
    """Reset default config (for testing)."""
    global _default_config
    _default_config = None


# CLI for config management
def main():
    """CLI for config management."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Automation Config CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # show command
    show_parser = subparsers.add_parser('show', help='Show current config')
    show_parser.add_argument('--json', action='store_true', help='Output as JSON')
    show_parser.add_argument('--config', help='Config file path')
    
    # validate command
    validate_parser = subparsers.add_parser('validate', help='Validate config')
    validate_parser.add_argument('--config', help='Config file path')
    
    # set command
    set_parser = subparsers.add_parser('set', help='Set config value')
    set_parser.add_argument('key', help='Config key (dot notation)')
    set_parser.add_argument('value', help='Config value')
    set_parser.add_argument('--config', help='Config file path')
    
    # reset command
    reset_parser = subparsers.add_parser('reset', help='Reset to defaults')
    reset_parser.add_argument('--config', help='Config file path')
    reset_parser.add_argument('--force', action='store_true', help='Force reset without confirmation')
    
    args = parser.parse_args()
    
    config = get_config(args.config if hasattr(args, 'config') else None)
    
    if args.command == 'show':
        if args.json:
            print(json.dumps(config.to_dict(), indent=2))
        else:
            print(yaml.dump(config.to_dict(), default_flow_style=False))
    
    elif args.command == 'validate':
        errors = config.validate()
        if errors:
            print("Validation errors:")
            for err in errors:
                print(f"  - {err}")
            exit(1)
        else:
            print("Config is valid!")
    
    elif args.command == 'set':
        # Set nested key using dot notation
        keys = args.key.split('.')
        data = config.to_dict()
        target = data
        for key in keys[:-1]:
            if key not in target:
                target[key] = {}
            target = target[key]
        
        # Try to parse value as JSON, fallback to string
        try:
            value = json.loads(args.value)
        except json.JSONDecodeError:
            value = args.value
        
        target[keys[-1]] = value
        
        # Reload from modified dict
        new_config = AutomationConfig._from_dict(data)
        new_config._config_path = config._config_path
        new_config.save()
        print(f"Set {args.key} = {value}")
    
    elif args.command == 'reset':
        if not args.force:
            confirm = input("Reset config to defaults? (y/N): ")
            if confirm.lower() != 'y':
                print("Cancelled")
                return
        
        new_config = AutomationConfig()
        new_config._config_path = config._config_path
        new_config.save()
        print("Config reset to defaults")


if __name__ == "__main__":
    main()