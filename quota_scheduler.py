#!/usr/bin/env python3
"""Deterministic request-budget scheduler for kilo-swarm.

Usage is pre-charged at acquire time and never refunded on HTTP failure: providers
may count rejected attempts. release() only releases the in-flight reservation.
No credentials or prompts are stored here.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import threading
import time
import uuid
from typing import Any, Deque, Dict, Iterable, Optional


@dataclass(frozen=True)
class WindowPolicy:
    name: str
    provider: str
    limit: int
    seconds: float
    scope: str = "provider"  # provider = shared account, key = independent key
    calendar_utc: bool = False
    pacing: bool = False
    burst: int = 0
    free_only: bool = False
    source: str = "configured"

    def __post_init__(self) -> None:
        if self.limit <= 0 or self.seconds <= 0:
            raise ValueError("limit dan seconds harus positif")
        if self.scope not in ("provider", "key"):
            raise ValueError("scope harus provider atau key")
        if self.burst < 0:
            raise ValueError("burst tidak boleh negatif")


@dataclass
class Decision:
    allowed: bool
    token: Optional[str] = None
    retry_after_s: float = 0.0
    reason: str = ""
    provider: str = ""
    key_id: str = ""


@dataclass
class _State:
    events: Deque[float]
    used: int
    period: int
    blocked_until: float


class QuotaScheduler:
    """Thread-safe sliding/calendar windows with atomic pre-charge reservation."""

    def __init__(self, policies: Iterable[WindowPolicy] = (),
                 provider_scopes: Optional[Dict[str, str]] = None):
        self.policies = list(policies)
        self.provider_scopes = {"nvidia": "key", "openrouter": "provider"}
        self.provider_scopes.update(provider_scopes or {})
        self._states: Dict[tuple[str, str], _State] = {}
        self._blocks: Dict[tuple[str, str], float] = {}
        self._active: Dict[tuple[str, str], int] = {}
        self._reservations: Dict[str, tuple[str, str]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _period(policy: WindowPolicy, now: float) -> int:
        return int(now // policy.seconds) if policy.calendar_utc else 0

    @staticmethod
    def _period_start(policy: WindowPolicy, now: float) -> float:
        return QuotaScheduler._period(policy, now) * policy.seconds

    def _scope(self, policy: WindowPolicy, key_id: str) -> str:
        return policy.provider if policy.scope == "provider" else f"{policy.provider}:{key_id}"

    def _applies(self, policy: WindowPolicy, provider: str, model: str) -> bool:
        return policy.provider == provider and (not policy.free_only or model.endswith(":free"))

    def _state(self, policy: WindowPolicy, key_id: str, now: float) -> _State:
        scope = self._scope(policy, key_id)
        identity = (policy.name, scope)
        period = self._period(policy, now)
        state = self._states.get(identity)
        if state is None:
            state = _State(events=deque(), used=0, period=period, blocked_until=0.0)
            self._states[identity] = state
        if policy.calendar_utc and state.period != period:
            state.events.clear()
            state.used = 0
            state.period = period
            state.blocked_until = 0.0
        if not policy.calendar_utc:
            cutoff = now - policy.seconds
            while state.events and state.events[0] <= cutoff:
                state.events.popleft()
        return state

    def _usage(self, policy: WindowPolicy, state: _State) -> int:
        return state.used if policy.calendar_utc else len(state.events)

    def _denial(self, policy: WindowPolicy, state: _State, now: float) -> tuple[float, str]:
        used = self._usage(policy, state)
        if state.blocked_until > now:
            return state.blocked_until - now, f"observed:{policy.name}"
        if used >= policy.limit:
            if policy.calendar_utc:
                end = (state.period + 1) * policy.seconds
                return max(0.001, end - now), f"exhausted:{policy.name}"
            return max(0.001, state.events[0] + policy.seconds - now), f"exhausted:{policy.name}"
        if policy.pacing:
            interval = policy.seconds / policy.limit
            if policy.calendar_utc:
                # Spread the daily allowance across the UTC window, allowing catch-up.
                earliest = self._period_start(policy, now) + max(0, used - policy.burst + 1) * interval
            elif used >= policy.burst and state.events:
                # Sliding windows pace from the latest event; epoch zero is wrong here.
                earliest = state.events[-1] + interval
            else:
                earliest = 0.0
            if earliest > now:
                return earliest - now, f"pacing:{policy.name}"
        return 0.0, ""

    def try_acquire(self, provider: str, key_id: str, model: str,
                    now: Optional[float] = None) -> Decision:
        now = time.time() if now is None else float(now)
        with self._lock:
            block_scope = provider if self.provider_scopes.get(provider) == "provider" else f"{provider}:{key_id}"
            checks = [(provider, block_scope)]
            if block_scope != provider:
                checks.append((provider, provider))
            blocked = max((self._blocks.get(identity, 0.0) for identity in checks), default=0.0)
            if blocked > now:
                return Decision(False, retry_after_s=blocked - now,
                                reason="observed_rate_limit", provider=provider, key_id=key_id)
            applicable = [p for p in self.policies if self._applies(p, provider, model)]
            states = [(p, self._state(p, key_id, now)) for p in applicable]
            denials = []
            for policy, state in states:
                delay, reason = self._denial(policy, state, now)
                if delay > 0:
                    denials.append((delay, reason))
            if denials:
                delay, reason = max(denials, key=lambda item: item[0])
                return Decision(False, retry_after_s=delay, reason=reason,
                                provider=provider, key_id=key_id)
            # All checks precede every mutation: no partial reservation on denial.
            for policy, state in states:
                if policy.calendar_utc:
                    state.used += 1
                else:
                    state.events.append(now)
            token = uuid.uuid4().hex
            identity = (provider, key_id)
            self._reservations[token] = identity
            self._active[identity] = self._active.get(identity, 0) + 1
            return Decision(True, token=token, provider=provider, key_id=key_id)

    def release(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._lock:
            identity = self._reservations.pop(token, None)
            if identity is None:
                return
            remaining = max(0, self._active.get(identity, 0) - 1)
            if remaining:
                self._active[identity] = remaining
            else:
                self._active.pop(identity, None)

    @staticmethod
    def retry_delay(headers: Dict[str, Any], now: float,
                    metadata: Optional[Dict[str, Any]] = None) -> Optional[float]:
        lower = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        value = lower.get("retry-after")
        if value is not None:
            try:
                seconds = float(value)
                if math.isfinite(seconds) and seconds >= 0:
                    return seconds
            except ValueError:
                try:
                    dt = parsedate_to_datetime(value)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return max(0.0, dt.timestamp() - now)
                except (TypeError, ValueError, OverflowError):
                    pass
        reset = lower.get("x-ratelimit-reset")
        if reset is not None:
            try:
                numeric = float(reset)
                if numeric > 1e12:  # milliseconds since Unix epoch
                    return max(0.0, numeric / 1000.0 - now)
                if numeric > 1e9:  # seconds since Unix epoch
                    return max(0.0, numeric - now)
                if numeric >= 0:  # some providers use a duration
                    return numeric
            except ValueError:
                try:
                    dt = datetime.fromisoformat(reset.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return max(0.0, dt.timestamp() - now)
                except (ValueError, TypeError, OverflowError):
                    pass
        resets_at = (metadata or {}).get("resets_at")
        if resets_at:
            try:
                dt = datetime.fromisoformat(str(resets_at).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return max(0.0, dt.timestamp() - now)
            except (ValueError, TypeError, OverflowError):
                pass
        return None

    @staticmethod
    def _metadata(payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            return {}
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("metadata"), dict):
            return error["metadata"]
        if isinstance(payload.get("metadata"), dict):
            return payload["metadata"]
        return {}

    def observe(self, provider: str, key_id: str, model: str, status: int,
                headers: Dict[str, Any], payload: Any = None,
                now: Optional[float] = None) -> Optional[float]:
        """Learn retry timing without inventing an unknown provider's quota."""
        now = time.time() if now is None else float(now)
        metadata = self._metadata(payload)
        source = str(metadata.get("limit_source") or "")
        retryable = status == 429 or (status == 503 and "retry-after" in {k.lower() for k in headers})
        retryable = retryable or (status == 402 and source == "openrouter_in_flight_budget")
        retryable = retryable or (status == 403 and bool(metadata.get("resets_at")))
        if not retryable:
            return None
        delay = self.retry_delay(headers, now, metadata)
        if delay is None:
            # Conservative fallback; existing exponential/per-key cooldown still applies.
            delay = 60.0 if status == 429 else 30.0
        account_limit = provider == "openrouter" or any(tag in source for tag in ("per_day", "per_minute", "budget", "credits"))
        scope = provider if account_limit or self.provider_scopes.get(provider) == "provider" else f"{provider}:{key_id}"
        with self._lock:
            identity = (provider, scope)
            self._blocks[identity] = max(self._blocks.get(identity, 0.0), now + delay)
            # Record observed limits on matching states as hard blocks as well.
            for policy in self.policies:
                if not self._applies(policy, provider, model):
                    continue
                if ("day" in source and not policy.calendar_utc) or ("minute" in source and policy.calendar_utc):
                    continue
                state = self._state(policy, key_id, now)
                state.blocked_until = max(state.blocked_until, now + delay)
        return delay

    def update_daily(self, policy_name: str, limit: int, used: int,
                     source: str = "observed_api", now: Optional[float] = None) -> bool:
        """Merge authoritative daily usage without lowering conservative local use."""
        now = time.time() if now is None else float(now)
        with self._lock:
            for index, policy in enumerate(self.policies):
                if policy.name != policy_name or not policy.calendar_utc:
                    continue
                updated = replace(policy, limit=limit, source=source)
                self.policies[index] = updated
                identities = [scope for name, scope in self._states if name == policy.name]
                if not identities:
                    identities = [policy.provider] if policy.scope == "provider" else []
                for scope in identities:
                    key_id = scope.split(":", 1)[1] if ":" in scope and policy.scope == "key" else scope
                    state = self._state(updated, key_id, now)
                    state.used = max(state.used, used)
                return True
            return False

    def reset_observed(self) -> None:
        """Clear learned cooldowns only; committed window usage is preserved."""
        with self._lock:
            self._blocks.clear()
            for state in self._states.values():
                state.blocked_until = 0.0

    def snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = time.time() if now is None else float(now)
        with self._lock:
            rows = []
            for policy in self.policies:
                identities = sorted(scope for name, scope in self._states if name == policy.name)
                if not identities:
                    identities = [policy.provider] if policy.scope == "provider" else []
                for scope in identities:
                    key_id = scope.split(":", 1)[1] if ":" in scope and policy.scope == "key" else scope
                    state = self._state(policy, key_id, now)
                    used = self._usage(policy, state)
                    rows.append({
                        "window": policy.name, "provider": policy.provider, "scope": scope,
                        "limit": policy.limit, "used": used,
                        "remaining": max(0, policy.limit - used),
                        "seconds": policy.seconds, "source": policy.source,
                        "blocked_s": round(max(0.0, state.blocked_until - now), 3),
                    })
            return {"windows": rows,
                    "active": {f"{provider}:{key_id}": count for (provider, key_id), count in self._active.items()},
                    "policy_scope": dict(self.provider_scopes)}

    def capacity(self, amplification: float = 1.0) -> Dict[str, Any]:
        """Long-run upstream/client capacity; unknown providers are not invented."""
        amplification = max(0.01, float(amplification))
        result = []
        for policy in self.policies:
            upstream_per_hour = policy.limit * 3600.0 / policy.seconds
            result.append({
                "provider": policy.provider, "window": policy.name,
                "upstream_requests_per_hour": upstream_per_hour,
                "client_requests_per_hour_at_amplification": upstream_per_hour / amplification,
                "source": policy.source,
            })
        return {"amplification": amplification, "capacity": result,
                "formula": "client_rate = upstream_limit / (window_seconds * amplification)"}
