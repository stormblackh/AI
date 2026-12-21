"""
Budget Manager - Resource budget enforcement with real-time tracking.

Features:
- Token budgets (per day, per request, per minute)
- Cost budgets (per day, per request, per month)
- API call limits (per minute, per day)
- Concurrent task limits
- Per-project and per-user quotas
- Real-time tracking with hard stops
- Alerting at 80%, auto-pause at 95%
- Integration with quota_orchestrator
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
from enum import Enum
import json

logger = logging.getLogger(__name__)


class BudgetType(Enum):
    """Type of budget limit."""
    TOKENS_DAY = "tokens_day"
    TOKENS_REQUEST = "tokens_request"
    TOKENS_MINUTE = "tokens_minute"
    COST_DAY = "cost_day"
    COST_REQUEST = "cost_request"
    COST_MONTH = "cost_month"
    API_CALLS_MINUTE = "api_calls_minute"
    API_CALLS_DAY = "api_calls_day"
    CONCURRENT_TASKS = "concurrent_tasks"


class BudgetAction(Enum):
    """Action to take when budget is exceeded."""
    WARN = "warn"           # Log warning
    ALERT = "alert"         # Trigger alert callback
    PAUSE = "pause"         # Pause new tasks
    REJECT = "reject"       # Reject the request
    THROTTLE = "throttle"   # Slow down processing


@dataclass
class BudgetLimit:
    """A single budget limit."""
    budget_type: BudgetType
    limit: float
    window_seconds: int = 86400  # Default 1 day
    action: BudgetAction = BudgetAction.REJECT
    alert_threshold: float = 0.8
    pause_threshold: float = 0.95
    
    def is_exceeded(self, current: float) -> bool:
        return current >= self.limit
    
    def is_alert(self, current: float) -> bool:
        return current >= self.limit * self.alert_threshold
    
    def is_pause(self, current: float) -> bool:
        return current >= self.limit * self.pause_threshold
    
    def utilization(self, current: float) -> float:
        return current / self.limit if self.limit > 0 else 0.0


@dataclass
class BudgetUsage:
    """Current budget usage."""
    budget_type: BudgetType
    current: float
    limit: float
    window_start: float
    window_end: float
    
    @property
    def utilization(self) -> float:
        return self.current / self.limit if self.limit > 0 else 0.0
    
    @property
    def remaining(self) -> float:
        return max(0, self.limit - self.current)
    
    @property
    def is_alert(self) -> bool:
        return self.utilization >= 0.8
    
    @property
    def is_pause(self) -> bool:
        return self.utilization >= 0.95
    
    @property
    def is_exceeded(self) -> bool:
        return self.utilization >= 1.0


@dataclass
class ProjectQuota:
    """Per-project quota."""
    project: str
    limits: Dict[BudgetType, float] = field(default_factory=dict)
    usage: Dict[BudgetType, float] = field(default_factory=dict)


@dataclass
class UserQuota:
    """Per-user quota."""
    user: str
    limits: Dict[BudgetType, float] = field(default_factory=dict)
    usage: Dict[BudgetType, float] = field(default_factory=dict)


class BudgetManager:
    """
    Resource budget manager with real-time tracking and enforcement.
    
    Features:
    - Multiple budget types (tokens, cost, API calls, concurrency)
    - Sliding window tracking
    - Per-project and per-user quotas
    - Alert callbacks at thresholds
    - Hard stops on limits
    - Persistent state
    """
    
    def __init__(
        self,
        config: Optional[Any] = None,
        state_file: Optional[str] = None
    ):
        self.config = config
        self.state_file = Path(state_file) if state_file else Path("~/.config/kilo-swarm/budget_state.json").expanduser()
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Budget limits
        self._limits: Dict[BudgetType, BudgetLimit] = {}
        self._lock = threading.RLock()
        self._default_limits()
        
        # Current usage (sliding windows)
        self._usage: Dict[BudgetType, List[Tuple[float, float]]] = defaultdict(list)  # (timestamp, amount)
        self._current_totals: Dict[BudgetType, float] = defaultdict(float)
        
        # Project quotas
        self._project_quotas: Dict[str, ProjectQuota] = {}
        self._project_usage: Dict[str, Dict[BudgetType, List[Tuple[float, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        
        # User quotas
        self._user_quotas: Dict[str, UserQuota] = {}
        self._user_usage: Dict[str, Dict[BudgetType, List[Tuple[float, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        
        # Alert callbacks
        self._alert_callbacks: List[Callable[[BudgetUsage], None]] = []
        self._pause_callbacks: List[Callable[[BudgetUsage], None]] = []
        self._reject_callbacks: List[Callable[[BudgetUsage], None]] = []
        
        # State
        self._paused: Set[BudgetType] = set()
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        
        # Load persisted state
        self._load_state()
        
        # Start monitor thread
        self.start()
    
    def _default_limits(self) -> None:
        """Set default budget limits from config."""
        if self.config and hasattr(self.config, 'budgets'):
            b = self.config.budgets
            self.set_limit(BudgetType.TOKENS_DAY, b.max_tokens_per_day, window_seconds=86400)
            self.set_limit(BudgetType.TOKENS_REQUEST, b.max_tokens_per_request)
            self.set_limit(BudgetType.TOKENS_MINUTE, b.max_tokens_per_minute, window_seconds=60)
            self.set_limit(BudgetType.COST_DAY, b.max_cost_per_day, window_seconds=86400)
            self.set_limit(BudgetType.COST_REQUEST, b.max_cost_per_request)
            self.set_limit(BudgetType.COST_MONTH, b.max_cost_per_month, window_seconds=86400*30)
            self.set_limit(BudgetType.API_CALLS_MINUTE, b.max_api_calls_per_minute, window_seconds=60)
            self.set_limit(BudgetType.API_CALLS_DAY, b.max_api_calls_per_day, window_seconds=86400)
            self.set_limit(BudgetType.CONCURRENT_TASKS, b.max_concurrent_requests)
        else:
            # Hardcoded defaults
            self.set_limit(BudgetType.TOKENS_DAY, 1_000_000, window_seconds=86400)
            self.set_limit(BudgetType.TOKENS_REQUEST, 100_000)
            self.set_limit(BudgetType.TOKENS_MINUTE, 50_000, window_seconds=60)
            self.set_limit(BudgetType.COST_DAY, 100.0, window_seconds=86400)
            self.set_limit(BudgetType.COST_REQUEST, 10.0)
            self.set_limit(BudgetType.COST_MONTH, 2000.0, window_seconds=86400*30)
            self.set_limit(BudgetType.API_CALLS_MINUTE, 100, window_seconds=60)
            self.set_limit(BudgetType.API_CALLS_DAY, 10_000, window_seconds=86400)
            self.set_limit(BudgetType.CONCURRENT_TASKS, 10)
    
    def set_limit(
        self,
        budget_type: BudgetType,
        limit: float,
        window_seconds: int = 86400,
        action: BudgetAction = BudgetAction.REJECT,
        alert_threshold: float = 0.8,
        pause_threshold: float = 0.95
    ) -> None:
        """Set a budget limit."""
        with self._lock:
            self._limits[budget_type] = BudgetLimit(
                budget_type=budget_type,
                limit=limit,
                window_seconds=window_seconds,
                action=action,
                alert_threshold=alert_threshold,
                pause_threshold=pause_threshold
            )
            logger.info(f"Set budget limit: {budget_type.value} = {limit} (window: {window_seconds}s)")
    
    def set_project_quota(self, project: str, quotas: Dict[BudgetType, float]) -> None:
        """Set quota for a project."""
        with self._lock:
            if project not in self._project_quotas:
                self._project_quotas[project] = ProjectQuota(project=project)
            self._project_quotas[project].limits = quotas
    
    def set_user_quota(self, user: str, quotas: Dict[BudgetType, float]) -> None:
        """Set quota for a user."""
        with self._lock:
            if user not in self._user_quotas:
                self._user_quotas[user] = UserQuota(user=user)
            self._user_quotas[user].limits = quotas
    
    def register_alert_callback(self, callback: Callable[[BudgetUsage], None]) -> None:
        """Register callback for budget alerts (80%)."""
        self._alert_callbacks.append(callback)
    
    def register_pause_callback(self, callback: Callable[[BudgetUsage], None]) -> None:
        """Register callback for budget pause (95%)."""
        self._pause_callbacks.append(callback)
    
    def register_reject_callback(self, callback: Callable[[BudgetUsage], None]) -> None:
        """Register callback for budget rejection (100%)."""
        self._reject_callbacks.append(callback)
    
    # ==================== Core Tracking ====================
    
    def check_budget(
        self,
        budget_type: BudgetType,
        amount: float = 1,
        project: Optional[str] = None,
        user: Optional[str] = None
    ) -> Tuple[bool, Optional[BudgetUsage]]:
        """
        Check if budget allows the request.
        
        Returns:
            (allowed, usage_info)
        """
        with self._lock:
            self._cleanup_windows()
            
            # Check global limit
            limit = self._limits.get(budget_type)
            if not limit:
                return True, None
            
            current = self._current_totals.get(budget_type, 0)
            projected = current + amount
            
            usage = BudgetUsage(
                budget_type=budget_type,
                current=projected,
                limit=limit.limit,
                window_start=time.time() - limit.window_seconds,
                window_end=time.time()
            )
            
            # Check project quota
            if project and project in self._project_quotas:
                proj_limit = self._project_quotas[project].limits.get(budget_type)
                if proj_limit is not None:
                    proj_current = self._get_project_current(project, budget_type)
                    if proj_current + amount > proj_limit:
                        usage.limit = proj_limit
                        usage.current = proj_current + amount
                        self._trigger_reject(usage)
                        return False, usage
            
            # Check user quota
            if user and user in self._user_quotas:
                user_limit = self._user_quotas[user].limits.get(budget_type)
                if user_limit is not None:
                    user_current = self._get_user_current(user, budget_type)
                    if user_current + amount > user_limit:
                        usage.limit = user_limit
                        usage.current = user_current + amount
                        self._trigger_reject(usage)
                        return False, usage
            
            # Check global limit
            if limit.is_exceeded(projected):
                self._trigger_reject(usage)
                return False, usage
            
            # Check pause threshold
            if limit.is_pause(projected) and budget_type not in self._paused:
                self._paused.add(budget_type)
                self._trigger_pause(usage)
            
            # Check alert threshold
            if limit.is_alert(projected):
                self._trigger_alert(usage)
            
            return True, usage
    
    def record_usage(
        self,
        budget_type: BudgetType,
        amount: float,
        project: Optional[str] = None,
        user: Optional[str] = None
    ) -> BudgetUsage:
        """
        Record actual usage after a request.
        
        Returns:
            Updated usage info
        """
        with self._lock:
            now = time.time()
            limit = self._limits.get(budget_type)
            
            # Record in global usage
            self._usage[budget_type].append((now, amount))
            self._current_totals[budget_type] += amount
            
            # Record in project usage
            if project:
                self._project_usage[project][budget_type].append((now, amount))
            
            # Record in user usage
            if user:
                self._user_usage[user][budget_type].append((now, amount))
            
            # Create usage info
            current = self._current_totals[budget_type]
            usage = BudgetUsage(
                budget_type=budget_type,
                current=current,
                limit=limit.limit if limit else float('inf'),
                window_start=now - (limit.window_seconds if limit else 86400),
                window_end=now
            )
            
            # Check thresholds after recording
            if limit:
                if limit.is_exceeded(current):
                    self._trigger_reject(usage)
                elif limit.is_pause(current) and budget_type not in self._paused:
                    self._paused.add(budget_type)
                    self._trigger_pause(usage)
                elif limit.is_alert(current):
                    self._trigger_alert(usage)
            
            return usage
    
    def _get_project_current(self, project: str, budget_type: BudgetType) -> float:
        """Get current usage for a project."""
        window = self._limits.get(budget_type)
        if not window:
            return 0.0
        
        cutoff = time.time() - window.window_seconds
        total = 0.0
        for ts, amount in self._project_usage[project].get(budget_type, []):
            if ts >= cutoff:
                total += amount
        return total
    
    def _get_user_current(self, user: str, budget_type: BudgetType) -> float:
        """Get current usage for a user."""
        window = self._limits.get(budget_type)
        if not window:
            return 0.0
        
        cutoff = time.time() - window.window_seconds
        total = 0.0
        for ts, amount in self._user_usage[user].get(budget_type, []):
            if ts >= cutoff:
                total += amount
        return total
    
    def _cleanup_windows(self) -> None:
        """Remove expired entries from sliding windows."""
        now = time.time()
        
        # Global usage
        for budget_type, limit in self._limits.items():
            cutoff = now - limit.window_seconds
            entries = self._usage[budget_type]
            # Remove expired
            while entries and entries[0][0] < cutoff:
                _, amount = entries.pop(0)
                self._current_totals[budget_type] -= amount
            
            # Check if we can unpause
            if budget_type in self._paused:
                current = self._current_totals[budget_type]
                if not limit.is_pause(current):
                    self._paused.discard(budget_type)
        
        # Project usage
        for project, usage_dict in self._project_usage.items():
            for budget_type, limit in self._limits.items():
                cutoff = now - limit.window_seconds
                entries = usage_dict.get(budget_type, [])
                while entries and entries[0][0] < cutoff:
                    entries.pop(0)
        
        # User usage
        for user, usage_dict in self._user_usage.items():
            for budget_type, limit in self._limits.items():
                cutoff = now - limit.window_seconds
                entries = usage_dict.get(budget_type, [])
                while entries and entries[0][0] < cutoff:
                    entries.pop(0)
    
    def _trigger_alert(self, usage: BudgetUsage) -> None:
        """Trigger alert callbacks."""
        for callback in self._alert_callbacks:
            try:
                callback(usage)
            except Exception as e:
                logger.error(f"Alert callback failed: {e}")
    
    def _trigger_pause(self, usage: BudgetUsage) -> None:
        """Trigger pause callbacks."""
        logger.warning(f"Budget pause triggered: {usage.budget_type.value} at {usage.utilization:.1%}")
        for callback in self._pause_callbacks:
            try:
                callback(usage)
            except Exception as e:
                logger.error(f"Pause callback failed: {e}")
    
    def _trigger_reject(self, usage: BudgetUsage) -> None:
        """Trigger reject callbacks."""
        logger.error(f"Budget exceeded: {usage.budget_type.value} at {usage.utilization:.1%}")
        for callback in self._reject_callbacks:
            try:
                callback(usage)
            except Exception as e:
                logger.error(f"Reject callback failed: {e}")
    
    # ==================== Query Methods ====================
    
    def get_usage(self, budget_type: BudgetType) -> BudgetUsage:
        """Get current usage for a budget type."""
        with self._lock:
            self._cleanup_windows()
            limit = self._limits.get(budget_type)
            current = self._current_totals.get(budget_type, 0)
            
            return BudgetUsage(
                budget_type=budget_type,
                current=current,
                limit=limit.limit if limit else float('inf'),
                window_start=time.time() - (limit.window_seconds if limit else 86400),
                window_end=time.time()
            )
    
    def get_all_usage(self) -> Dict[BudgetType, BudgetUsage]:
        """Get current usage for all budget types."""
        with self._lock:
            self._cleanup_windows()
            return {
                bt: self.get_usage(bt)
                for bt in self._limits.keys()
            }
    
    def get_project_usage(self, project: str) -> Dict[BudgetType, BudgetUsage]:
        """Get current usage for a project."""
        with self._lock:
            self._cleanup_windows()
            result = {}
            for budget_type, limit in self._limits.items():
                current = self._get_project_current(project, budget_type)
                proj_limit = self._project_quotas.get(project, ProjectQuota(project)).limits.get(budget_type, limit.limit)
                result[budget_type] = BudgetUsage(
                    budget_type=budget_type,
                    current=current,
                    limit=proj_limit,
                    window_start=time.time() - limit.window_seconds,
                    window_end=time.time()
                )
            return result
    
    def get_user_usage(self, user: str) -> Dict[BudgetType, BudgetUsage]:
        """Get current usage for a user."""
        with self._lock:
            self._cleanup_windows()
            result = {}
            for budget_type, limit in self._limits.items():
                current = self._get_user_current(user, budget_type)
                user_limit = self._user_quotas.get(user, UserQuota(user)).limits.get(budget_type, limit.limit)
                result[budget_type] = BudgetUsage(
                    budget_type=budget_type,
                    current=current,
                    limit=user_limit,
                    window_start=time.time() - limit.window_seconds,
                    window_end=time.time()
                )
            return result
    
    def is_paused(self, budget_type: BudgetType) -> bool:
        """Check if a budget type is paused."""
        with self._lock:
            return budget_type in self._paused
    
    def get_status(self) -> Dict[str, Any]:
        """Get overall budget status."""
        with self._lock:
            self._cleanup_windows()
            
            global_usage = {}
            for bt, usage in self.get_all_usage().items():
                global_usage[bt.value] = {
                    "current": usage.current,
                    "limit": usage.limit,
                    "utilization": usage.utilization,
                    "remaining": usage.remaining,
                    "is_alert": usage.is_alert,
                    "is_pause": usage.is_pause,
                    "is_exceeded": usage.is_exceeded
                }
            
            projects = {}
            for project in self._project_quotas:
                projects[project] = {
                    bt.value: {
                        "current": u.current,
                        "limit": u.limit,
                        "utilization": u.utilization
                    }
                    for bt, u in self.get_project_usage(project).items()
                }
            
            users = {}
            for user in self._user_quotas:
                users[user] = {
                    bt.value: {
                        "current": u.current,
                        "limit": u.limit,
                        "utilization": u.utilization
                    }
                    for bt, u in self.get_user_usage(user).items()
                }
            
            return {
                "global": global_usage,
                "projects": projects,
                "users": users,
                "paused": [bt.value for bt in self._paused],
                "timestamp": time.time()
            }
    
    # ==================== Persistence ====================
    
    def _load_state(self) -> None:
        """Load persisted state from file."""
        if not self.state_file.exists():
            return
        
        try:
            with open(self.state_file, 'r') as f:
                data = json.load(f)
            
            # Load global usage
            for bt_str, entries in data.get("global_usage", {}).items():
                bt = BudgetType(bt_str)
                self._usage[bt] = [(e[0], e[1]) for e in entries]
                self._current_totals[bt] = sum(e[1] for e in entries)
            
            # Load project usage
            for project, usage_dict in data.get("project_usage", {}).items():
                for bt_str, entries in usage_dict.items():
                    bt = BudgetType(bt_str)
                    self._project_usage[project][bt] = [(e[0], e[1]) for e in entries]
            
            # Load user usage
            for user, usage_dict in data.get("user_usage", {}).items():
                for bt_str, entries in usage_dict.items():
                    bt = BudgetType(bt_str)
                    self._user_usage[user][bt] = [(e[0], e[1]) for e in entries]
            
            logger.info(f"Loaded budget state from {self.state_file}")
        except Exception as e:
            logger.warning(f"Failed to load budget state: {e}")
    
    def _save_state(self) -> None:
        """Save state to file."""
        try:
            data = {
                "global_usage": {},
                "project_usage": {},
                "user_usage": {},
                "saved_at": time.time()
            }
            
            for bt, entries in self._usage.items():
                data["global_usage"][bt.value] = entries
            
            for project, usage_dict in self._project_usage.items():
                data["project_usage"][project] = {
                    bt.value: entries for bt, entries in usage_dict.items()
                }
            
            for user, usage_dict in self._user_usage.items():
                data["user_usage"][user] = {
                    bt.value: entries for bt, entries in usage_dict.items()
                }
            
            with open(self.state_file, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            logger.warning(f"Failed to save budget state: {e}")
    
    # ==================== Monitor Thread ====================
    
    def start(self) -> None:
        """Start the budget monitor thread."""
        if self._running:
            return
        
        self._running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("Budget monitor started")
    
    def stop(self) -> None:
        """Stop the budget monitor thread."""
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        self._save_state()
        logger.info("Budget monitor stopped")
    
    def _monitor_loop(self) -> None:
        """Background monitor loop."""
        while self._running:
            time.sleep(10)  # Check every 10 seconds
            
            try:
                with self._lock:
                    self._cleanup_windows()
                    self._save_state()
                    
                    # Check for alert/pause conditions
                    for bt, limit in self._limits.items():
                        current = self._current_totals.get(bt, 0)
                        if limit.is_pause(current) and bt not in self._paused:
                            self._paused.add(bt)
                            usage = BudgetUsage(
                                budget_type=bt,
                                current=current,
                                limit=limit.limit,
                                window_start=time.time() - limit.window_seconds,
                                window_end=time.time()
                            )
                            self._trigger_pause(usage)
            except Exception as e:
                logger.error(f"Budget monitor error: {e}")
    
    def __enter__(self) -> "BudgetManager":
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


# Global budget manager
_default_budget: Optional[BudgetManager] = None


def get_budget_manager(config: Optional[Any] = None, state_file: Optional[str] = None) -> BudgetManager:
    """Get or create default budget manager."""
    global _default_budget
    if _default_budget is None:
        _default_budget = BudgetManager(config, state_file)
    return _default_budget


def reset_budget_manager() -> None:
    """Reset default budget manager (for testing)."""
    global _default_budget
    if _default_budget:
        _default_budget.stop()
    _default_budget = None


# CLI for budget management
def main():
    """CLI for budget management."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Budget Manager CLI")
    subparsers = parser.add_subparsers(dest='command', required=True)
    
    # status command
    status_parser = subparsers.add_parser('status', help='Show budget status')
    status_parser.add_argument('--json', action='store_true', help='Output as JSON')
    status_parser.add_argument('--project', help='Show project status')
    status_parser.add_argument('--user', help='Show user status')
    
    # set-limit command
    limit_parser = subparsers.add_parser('set-limit', help='Set budget limit')
    limit_parser.add_argument('type', help='Budget type (e.g., tokens_day, cost_day)')
    limit_parser.add_argument('limit', type=float, help='Limit value')
    limit_parser.add_argument('--window', type=int, help='Window in seconds')
    
    # set-project command
    proj_parser = subparsers.add_parser('set-project', help='Set project quota')
    proj_parser.add_argument('project', help='Project name')
    proj_parser.add_argument('quotas', help='Quotas as JSON')
    
    # set-user command
    user_parser = subparsers.add_parser('set-user', help='Set user quota')
    user_parser.add_argument('user', help='User name')
    user_parser.add_argument('quotas', help='Quotas as JSON')
    
    # check command
    check_parser = subparsers.add_parser('check', help='Check budget')
    check_parser.add_argument('type', help='Budget type')
    check_parser.add_argument('amount', type=float, help='Amount to check')
    check_parser.add_argument('--project', help='Project name')
    check_parser.add_argument('--user', help='User name')
    
    args = parser.parse_args()
    
    budget = get_budget_manager()
    
    if args.command == 'status':
        if args.project:
            usage = budget.get_project_usage(args.project)
            status = {bt.value: {"current": u.current, "limit": u.limit, "utilization": u.utilization} 
                     for bt, u in usage.items()}
        elif args.user:
            usage = budget.get_user_usage(args.user)
            status = {bt.value: {"current": u.current, "limit": u.limit, "utilization": u.utilization} 
                     for bt, u in usage.items()}
        else:
            status = budget.get_status()
        
        if args.json:
            print(json.dumps(status, indent=2))
        else:
            print("=== Global Budget ===")
            for bt, info in status.get("global", {}).items():
                bar = "#" * int(info["utilization"] * 20) + "-" * (20 - int(info["utilization"] * 20))
                alert = " ⚠" if info["is_alert"] else ""
                pause = " ⏸" if info["is_pause"] else ""
                print(f"  {bt}: {bar} {info['utilization']:.1%} ({info['current']:.0f}/{info['limit']:.0f}){alert}{pause}")
            
            if status.get("paused"):
                print(f"\nPaused: {', '.join(status['paused'])}")
    
    elif args.command == 'set-limit':
        try:
            bt = BudgetType(args.type)
        except ValueError:
            print(f"Invalid budget type: {args.type}")
            print(f"Valid types: {[bt.value for bt in BudgetType]}")
            exit(1)
        
        window = args.window or 86400
        budget.set_limit(bt, args.limit, window_seconds=window)
        print(f"Set {bt.value} = {args.limit} (window: {window}s)")
    
    elif args.command == 'set-project':
        try:
            quotas = {BudgetType(k): v for k, v in json.loads(args.quotas).items()}
        except Exception as e:
            print(f"Invalid quotas JSON: {e}")
            exit(1)
        
        budget.set_project_quota(args.project, quotas)
        print(f"Set quota for project: {args.project}")
    
    elif args.command == 'set-user':
        try:
            quotas = {BudgetType(k): v for k, v in json.loads(args.quotas).items()}
        except Exception as e:
            print(f"Invalid quotas JSON: {e}")
            exit(1)
        
        budget.set_user_quota(args.user, quotas)
        print(f"Set quota for user: {args.user}")
    
    elif args.command == 'check':
        try:
            bt = BudgetType(args.type)
        except ValueError:
            print(f"Invalid budget type: {args.type}")
            exit(1)
        
        allowed, usage = budget.check_budget(bt, args.amount, args.project, args.user)
        print(f"Allowed: {allowed}")
        if usage:
            print(f"Projected utilization: {usage.utilization:.1%}")


if __name__ == "__main__":
    main()