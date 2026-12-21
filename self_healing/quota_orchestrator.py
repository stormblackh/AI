"""
P35-T3: Quota Orchestration
Multi-provider (litellm), priority, failover (local → cloud), budget tracking, alert on 80%
Integration: P15-T5
"""

import time
import threading
import json
import os
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
import logging

try:
    import litellm
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False

logger = logging.getLogger(__name__)


class ProviderPriority(Enum):
    LOCAL = 0      # Highest priority (local models)
    CACHED = 1     # Cached responses
    CHEAP_CLOUD = 2  # Cheap cloud (e.g., GPT-3.5, Haiku)
    PREMIUM_CLOUD = 3  # Premium (GPT-4, Opus)
    FALLBACK = 4   # Last resort


class ProviderStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXCEEDED = "quota_exceeded"
    ERROR = "error"
    UNKNOWN = "unknown"


@dataclass
class ProviderConfig:
    name: str
    model: str
    priority: ProviderPriority
    max_tokens_per_minute: int = 60000
    max_tokens_per_day: int = 1000000
    cost_per_1k_tokens: float = 0.0
    enabled: bool = True
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderState:
    config: ProviderConfig
    status: ProviderStatus = ProviderStatus.UNKNOWN
    tokens_used_minute: int = 0
    tokens_used_day: int = 0
    requests_minute: int = 0
    requests_day: int = 0
    total_cost: float = 0.0
    last_reset_minute: float = field(default_factory=time.time)
    last_reset_day: float = field(default_factory=time.time)
    consecutive_errors: int = 0
    last_error: Optional[str] = None
    last_success: Optional[float] = None


@dataclass
class BudgetStatus:
    daily_budget: float
    daily_spent: float
    daily_remaining: float
    monthly_budget: float
    monthly_spent: float
    monthly_remaining: float
    alert_triggered: bool
    providers: Dict[str, Dict[str, Any]]


class QuotaOrchestrator:
    """
    Multi-provider quota orchestration with priority failover and budget tracking.
    
    Features:
    - Multi-provider support (litellm compatible)
    - Priority-based provider selection (local → cloud)
    - Failover on quota/rate limit errors
    - Budget tracking with 80% alert
    - Per-minute and per-day rate limiting
    - Cost tracking per provider
    """
    
    def __init__(
        self,
        providers: List[ProviderConfig],
        daily_budget: float = 100.0,
        monthly_budget: float = 1000.0,
        alert_threshold: float = 0.8,
        state_file: str = "quota_state.json",
        enable_litellm: bool = True
    ):
        self.daily_budget = daily_budget
        self.monthly_budget = monthly_budget
        self.alert_threshold = alert_threshold
        self.state_file = Path(state_file)
        self.enable_litellm = enable_litellm and LITELLM_AVAILABLE
        
        self._providers: Dict[str, ProviderState] = {}
        self._lock = threading.RLock()
        self._alert_callback: Optional[callable] = None
        self._alert_triggered = False
        
        # Initialize providers
        for config in providers:
            self._providers[config.name] = ProviderState(config=config)
        
        # Load persisted state
        self._load_state()
        
        # Start background budget monitor
        self._monitor_thread = threading.Thread(target=self._budget_monitor, daemon=True)
        self._monitor_thread.start()
    
    def _load_state(self):
        """Load persisted state from file."""
        if self.state_file.exists():
            try:
                with open(self.state_file) as f:
                    data = json.load(f)
                
                for name, state_data in data.get("providers", {}).items():
                    if name in self._providers:
                        state = self._providers[name]
                        state.tokens_used_minute = state_data.get("tokens_used_minute", 0)
                        state.tokens_used_day = state_data.get("tokens_used_day", 0)
                        state.requests_minute = state_data.get("requests_minute", 0)
                        state.requests_day = state_data.get("requests_day", 0)
                        state.total_cost = state_data.get("total_cost", 0.0)
                        state.last_reset_minute = state_data.get("last_reset_minute", time.time())
                        state.last_reset_day = state_data.get("last_reset_day", time.time())
                        state.consecutive_errors = state_data.get("consecutive_errors", 0)
                        state.last_error = state_data.get("last_error")
                        state.last_success = state_data.get("last_success")
                
                self._alert_triggered = data.get("alert_triggered", False)
                logger.info(f"Loaded quota state from {self.state_file}")
            except Exception as e:
                logger.warning(f"Failed to load quota state: {e}")
    
    def _save_state(self):
        """Persist state to file."""
        try:
            data = {
                "providers": {},
                "alert_triggered": self._alert_triggered,
                "saved_at": time.time()
            }
            for name, state in self._providers.items():
                data["providers"][name] = {
                    "tokens_used_minute": state.tokens_used_minute,
                    "tokens_used_day": state.tokens_used_day,
                    "requests_minute": state.requests_minute,
                    "requests_day": state.requests_day,
                    "total_cost": state.total_cost,
                    "last_reset_minute": state.last_reset_minute,
                    "last_reset_day": state.last_reset_day,
                    "consecutive_errors": state.consecutive_errors,
                    "last_error": state.last_error,
                    "last_success": state.last_success
                }
            
            with open(self.state_file, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            logger.warning(f"Failed to save quota state: {e}")
    
    def _reset_counters_if_needed(self, state: ProviderState):
        """Reset minute/day counters if time window passed."""
        now = time.time()
        
        # Reset minute counter
        if now - state.last_reset_minute >= 60:
            state.tokens_used_minute = 0
            state.requests_minute = 0
            state.last_reset_minute = now
        
        # Reset day counter
        if now - state.last_reset_day >= 86400:
            state.tokens_used_day = 0
            state.requests_day = 0
            state.last_reset_day = now
    
    def _check_provider_quota(self, state: ProviderState, estimated_tokens: int) -> bool:
        """Check if provider has quota for estimated tokens."""
        self._reset_counters_if_needed(state)
        config = state.config
        
        if not config.enabled:
            return False
        
        if state.status in (ProviderStatus.QUOTA_EXCEEDED, ProviderStatus.ERROR):
            return False
        
        # Check minute quota
        if state.tokens_used_minute + estimated_tokens > config.max_tokens_per_minute:
            state.status = ProviderStatus.RATE_LIMITED
            return False
        
        # Check day quota
        if state.tokens_used_day + estimated_tokens > config.max_tokens_per_day:
            state.status = ProviderStatus.QUOTA_EXCEEDED
            return False
        
        return True
    
    def _select_provider(self, estimated_tokens: int) -> Optional[ProviderState]:
        """Select best available provider by priority."""
        with self._lock:
            # Sort by priority
            sorted_providers = sorted(
                self._providers.values(),
                key=lambda s: s.config.priority.value
            )
            
            for state in sorted_providers:
                if self._check_provider_quota(state, estimated_tokens):
                    return state
            
            return None
    
    def request_tokens(
        self,
        model: str,
        estimated_tokens: int,
        preferred_provider: Optional[str] = None
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Request token allocation for a model.
        
        Args:
            model: Model name (e.g., "gpt-4", "claude-3-haiku")
            estimated_tokens: Estimated tokens needed
            preferred_provider: Optional preferred provider name
            
        Returns:
            Tuple of (success, provider_name, error_message)
        """
        with self._lock:
            # Try preferred provider first
            if preferred_provider and preferred_provider in self._providers:
                state = self._providers[preferred_provider]
                if self._check_provider_quota(state, estimated_tokens):
                    return True, preferred_provider, None
            
            # Find provider that supports this model
            for state in sorted(self._providers.values(), key=lambda s: s.config.priority.value):
                if model in state.config.model or state.config.model in model:
                    if self._check_provider_quota(state, estimated_tokens):
                        return True, state.config.name, None
            
            # Fallback: any provider with quota
            provider = self._select_provider(estimated_tokens)
            if provider:
                return True, provider.config.name, None
            
            return False, None, "No provider available with sufficient quota"
    
    def record_usage(
        self,
        provider_name: str,
        tokens_used: int,
        cost: float = 0.0,
        success: bool = True,
        error: Optional[str] = None
    ) -> bool:
        """
        Record actual token usage after a request.
        
        Args:
            provider_name: Name of provider used
            tokens_used: Actual tokens consumed
            cost: Cost in USD
            success: Whether request succeeded
            error: Error message if failed
            
        Returns:
            True if recorded successfully
        """
        with self._lock:
            if provider_name not in self._providers:
                return False
            
            state = self._providers[provider_name]
            self._reset_counters_if_needed(state)
            
            if success:
                state.tokens_used_minute += tokens_used
                state.tokens_used_day += tokens_used
                state.requests_minute += 1
                state.requests_day += 1
                state.total_cost += cost
                state.consecutive_errors = 0
                state.last_success = time.time()
                state.status = ProviderStatus.HEALTHY
            else:
                state.consecutive_errors += 1
                state.last_error = error
                if state.consecutive_errors >= 3:
                    state.status = ProviderStatus.ERROR
            
            self._save_state()
            self._check_budget_alert()
            
            return True
    
    def _check_budget_alert(self):
        """Check if budget alert threshold reached."""
        status = self.get_budget_status()
        
        daily_pct = status.daily_spent / status.daily_budget if status.daily_budget > 0 else 0
        monthly_pct = status.monthly_spent / status.monthly_budget if status.monthly_budget > 0 else 0
        
        should_alert = daily_pct >= self.alert_threshold or monthly_pct >= self.alert_threshold
        
        if should_alert and not self._alert_triggered:
            self._alert_triggered = True
            if self._alert_callback:
                try:
                    self._alert_callback(status)
                except Exception as e:
                    logger.error(f"Alert callback failed: {e}")
            logger.warning(
                f"Budget alert: daily={daily_pct:.1%}, monthly={monthly_pct:.1%}"
            )
        elif not should_alert:
            self._alert_triggered = False
    
    def get_budget_status(self) -> BudgetStatus:
        """Get current budget status across all providers."""
        with self._lock:
            daily_spent = sum(s.total_cost for s in self._providers.values())
            monthly_spent = daily_spent  # Simplified: same as daily for now
            
            provider_details = {}
            for name, state in self._providers.items():
                provider_details[name] = {
                    "model": state.config.model,
                    "priority": state.config.priority.name,
                    "status": state.status.value,
                    "tokens_minute": state.tokens_used_minute,
                    "tokens_day": state.tokens_used_day,
                    "requests_minute": state.requests_minute,
                    "requests_day": state.requests_day,
                    "total_cost": state.total_cost,
                    "consecutive_errors": state.consecutive_errors
                }
            
            return BudgetStatus(
                daily_budget=self.daily_budget,
                daily_spent=daily_spent,
                daily_remaining=max(0, self.daily_budget - daily_spent),
                monthly_budget=self.monthly_budget,
                monthly_spent=monthly_spent,
                monthly_remaining=max(0, self.monthly_budget - monthly_spent),
                alert_triggered=self._alert_triggered,
                providers=provider_details
            )
    
    def set_alert_callback(self, callback: callable):
        """Set callback for budget alerts."""
        self._alert_callback = callback
    
    def get_provider_status(self, provider_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed status for a specific provider."""
        with self._lock:
            if provider_name not in self._providers:
                return None
            
            state = self._providers[provider_name]
            self._reset_counters_if_needed(state)
            
            config = state.config
            return {
                "name": config.name,
                "model": config.model,
                "priority": config.priority.name,
                "status": state.status.value,
                "quota_minute": {
                    "used": state.tokens_used_minute,
                    "limit": config.max_tokens_per_minute,
                    "remaining": max(0, config.max_tokens_per_minute - state.tokens_used_minute)
                },
                "quota_day": {
                    "used": state.tokens_used_day,
                    "limit": config.max_tokens_per_day,
                    "remaining": max(0, config.max_tokens_per_day - state.tokens_used_day)
                },
                "costs": {
                    "total": state.total_cost,
                    "per_1k": config.cost_per_1k_tokens
                },
                "health": {
                    "consecutive_errors": state.consecutive_errors,
                    "last_error": state.last_error,
                    "last_success": state.last_success
                }
            }
    
    def enable_provider(self, provider_name: str, enabled: bool = True) -> bool:
        """Enable or disable a provider."""
        with self._lock:
            if provider_name in self._providers:
                self._providers[provider_name].config.enabled = enabled
                if not enabled:
                    self._providers[provider_name].status = ProviderStatus.ERROR
                return True
            return False
    
    def update_provider_config(self, provider_name: str, **kwargs) -> bool:
        """Update provider configuration."""
        with self._lock:
            if provider_name not in self._providers:
                return False
            
            config = self._providers[provider_name].config
            for key, value in kwargs.items():
                if hasattr(config, key):
                    setattr(config, key, value)
            return True
    
    def _budget_monitor(self):
        """Background thread to monitor budget and reset counters."""
        while True:
            time.sleep(30)  # Check every 30 seconds
            try:
                with self._lock:
                    self._check_budget_alert()
                    # Reset any rate-limited providers that have cooled down
                    for state in self._providers.values():
                        if state.status == ProviderStatus.RATE_LIMITED:
                            self._reset_counters_if_needed(state)
                            if state.tokens_used_minute == 0:
                                state.status = ProviderStatus.HEALTHY
            except Exception as e:
                logger.error(f"Budget monitor error: {e}")
    
    def estimate_cost(self, model: str, tokens: int) -> float:
        """Estimate cost for a request."""
        with self._lock:
            for state in self._providers.values():
                if model in state.config.model or state.config.model in model:
                    return (tokens / 1000) * state.config.cost_per_1k_tokens
            return 0.0
    
    def get_available_providers(self, model: str) -> List[Dict[str, Any]]:
        """Get list of providers that can serve a model, sorted by priority."""
        with self._lock:
            result = []
            for state in sorted(self._providers.values(), key=lambda s: s.config.priority.value):
                if model in state.config.model or state.config.model in model:
                    self._reset_counters_if_needed(state)
                    result.append({
                        "name": state.config.name,
                        "priority": state.config.priority.name,
                        "status": state.status.value,
                        "quota_available": (
                            state.config.max_tokens_per_minute - state.tokens_used_minute
                        )
                    })
            return result


# Default provider configurations
def create_default_providers() -> List[ProviderConfig]:
    """Create default provider configs for local → cloud failover."""
    return [
        ProviderConfig(
            name="local-llama",
            model="llama3",
            priority=ProviderPriority.LOCAL,
            max_tokens_per_minute=100000,
            max_tokens_per_day=10000000,
            cost_per_1k_tokens=0.0,
            api_key_env=None
        ),
        ProviderConfig(
            name="local-mistral",
            model="mistral",
            priority=ProviderPriority.LOCAL,
            max_tokens_per_minute=100000,
            max_tokens_per_day=10000000,
            cost_per_1k_tokens=0.0,
            api_key_env=None
        ),
        ProviderConfig(
            name="groq-llama",
            model="llama3-8b-8192",
            priority=ProviderPriority.CHEAP_CLOUD,
            max_tokens_per_minute=30000,
            max_tokens_per_day=500000,
            cost_per_1k_tokens=0.0,
            api_key_env="GROQ_API_KEY"
        ),
        ProviderConfig(
            name="openai-gpt35",
            model="gpt-3.5-turbo",
            priority=ProviderPriority.CHEAP_CLOUD,
            max_tokens_per_minute=60000,
            max_tokens_per_day=1000000,
            cost_per_1k_tokens=0.0015,
            api_key_env="OPENAI_API_KEY"
        ),
        ProviderConfig(
            name="anthropic-haiku",
            model="claude-3-haiku",
            priority=ProviderPriority.CHEAP_CLOUD,
            max_tokens_per_minute=40000,
            max_tokens_per_day=500000,
            cost_per_1k_tokens=0.00025,
            api_key_env="ANTHROPIC_API_KEY"
        ),
        ProviderConfig(
            name="openai-gpt4",
            model="gpt-4",
            priority=ProviderPriority.PREMIUM_CLOUD,
            max_tokens_per_minute=20000,
            max_tokens_per_day=200000,
            cost_per_1k_tokens=0.03,
            api_key_env="OPENAI_API_KEY"
        ),
        ProviderConfig(
            name="anthropic-opus",
            model="claude-3-opus",
            priority=ProviderPriority.PREMIUM_CLOUD,
            max_tokens_per_minute=10000,
            max_tokens_per_day=100000,
            cost_per_1k_tokens=0.015,
            api_key_env="ANTHROPIC_API_KEY"
        ),
    ]


def create_quota_orchestrator(
    daily_budget: float = 100.0,
    monthly_budget: float = 1000.0,
    alert_threshold: float = 0.8,
    **kwargs
) -> QuotaOrchestrator:
    """Factory to create QuotaOrchestrator with default providers."""
    providers = create_default_providers()
    return QuotaOrchestrator(
        providers=providers,
        daily_budget=daily_budget,
        monthly_budget=monthly_budget,
        alert_threshold=alert_threshold,
        **kwargs
    )


if __name__ == "__main__":
    # Demo
    logging.basicConfig(level=logging.INFO)
    
    orchestrator = create_quota_orchestrator(daily_budget=10.0, monthly_budget=100.0)
    
    # Test request
    success, provider, error = orchestrator.request_tokens("gpt-3.5-turbo", 1000)
    print(f"Request: success={success}, provider={provider}, error={error}")
    
    if success:
        orchestrator.record_usage(provider, 1000, cost=0.0015)
    
    # Check status
    print("Budget:", orchestrator.get_budget_status())
    print("Provider status:", orchestrator.get_provider_status("openai-gpt35"))