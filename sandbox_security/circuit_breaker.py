"""
P24-T7: Circuit Breaker

Implements circuit breaker pattern for sandbox execution:
- Token bucket rate limiting
- Budget cap (cost tracking)
- Infinite-loop detector (step count, time)
"""

import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"      # Normal operation, requests allowed
    OPEN = "open"          # Tripped, requests blocked
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class TokenBucket:
    """Token bucket for rate limiting"""
    capacity: int
    refill_rate: float  # tokens per second
    tokens: float = 0
    last_refill: float = field(default_factory=time.monotonic)
    
    def __post_init__(self):
        self.tokens = float(self.capacity)
    
    def consume(self, tokens: int = 1) -> bool:
        """Try to consume tokens, return True if successful"""
        self._refill()
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False
    
    def _refill(self) -> None:
        """Refill tokens based on elapsed time"""
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now
    
    def available_tokens(self) -> float:
        """Get current available tokens"""
        self._refill()
        return self.tokens
    
    def time_until_ready(self, tokens: int = 1) -> float:
        """Seconds until enough tokens available"""
        self._refill()
        if self.tokens >= tokens:
            return 0.0
        return (tokens - self.tokens) / self.refill_rate


@dataclass
class BudgetTracker:
    """Budget cap tracker for cost control"""
    max_budget: float
    spent: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)
    
    def spend(self, cost: float) -> bool:
        """Try to spend budget, return True if within budget"""
        with self.lock:
            if self.spent + cost <= self.max_budget:
                self.spent += cost
                return True
            return False
    
    def remaining(self) -> float:
        """Get remaining budget"""
        with self.lock:
            return max(0.0, self.max_budget - self.spent)
    
    def reset(self) -> None:
        """Reset budget (e.g., at period boundary)"""
        with self.lock:
            self.spent = 0.0


@dataclass
class LoopDetector:
    """Infinite-loop detector using step count and time"""
    max_steps: int
    max_duration_seconds: float
    steps: int = 0
    start_time: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)
    
    def record_step(self) -> bool:
        """Record a step, return True if still within limits"""
        with self.lock:
            self.steps += 1
            elapsed = time.monotonic() - self.start_time
            return self.steps <= self.max_steps and elapsed <= self.max_duration_seconds
    
    def is_exceeded(self) -> bool:
        """Check if limits exceeded"""
        with self.lock:
            elapsed = time.monotonic() - self.start_time
            return self.steps > self.max_steps or elapsed > self.max_duration_seconds
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current detector stats"""
        with self.lock:
            elapsed = time.monotonic() - self.start_time
            return {
                "steps": self.steps,
                "max_steps": self.max_steps,
                "elapsed_seconds": elapsed,
                "max_duration_seconds": self.max_duration_seconds,
                "exceeded": self.steps > self.max_steps or elapsed > self.max_duration_seconds
            }
    
    def reset(self) -> None:
        """Reset detector"""
        with self.lock:
            self.steps = 0
            self.start_time = time.monotonic()


@dataclass
class CircuitBreakerStatus:
    """Status snapshot of circuit breaker"""
    state: CircuitState
    failure_count: int
    success_count: int
    last_failure_time: Optional[float]
    last_success_time: Optional[float]
    next_attempt_time: Optional[float]
    rate_limit: Dict[str, Any]
    budget: Dict[str, Any]
    loop_detector: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


class CircuitBreaker:
    """
    Circuit breaker with token bucket rate limiting, budget cap, and infinite-loop detection.
    
    Usage:
        cb = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=30.0,
            rate_limit_tokens=100,
            rate_limit_refill=10.0,
            max_budget=1000.0,
            max_steps=10000,
            max_duration=60.0
        )
        
        if cb.allow():
            try:
                result = do_work()
                cb.record_success()
            except Exception as e:
                cb.record_failure()
                raise
        else:
            raise CircuitBreakerOpenError("Circuit breaker is open")
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 3,
        rate_limit_tokens: int = 100,
        rate_limit_refill: float = 10.0,
        max_budget: float = 1000.0,
        max_steps: int = 10000,
        max_duration_seconds: float = 60.0,
        expected_exception: type = Exception
    ):
        """
        Initialize circuit breaker.
        
        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds before attempting recovery (half-open)
            half_open_max_calls: Max calls allowed in half-open state
            rate_limit_tokens: Token bucket capacity
            rate_limit_refill: Tokens per second refill rate
            max_budget: Maximum budget (cost units)
            max_steps: Maximum execution steps before loop detection
            max_duration_seconds: Maximum execution time before loop detection
            expected_exception: Exception type that counts as failure
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.expected_exception = expected_exception
        
        # State
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None
        self._last_success_time: Optional[float] = None
        self._half_open_calls = 0
        self._lock = threading.RLock()
        
        # Components
        self._rate_limiter = TokenBucket(rate_limit_tokens, rate_limit_refill)
        self._budget = BudgetTracker(max_budget)
        self._loop_detector = LoopDetector(max_steps, max_duration_seconds)
        
        logger.info(f"CircuitBreaker initialized: threshold={failure_threshold}, "
                   f"recovery={recovery_timeout}s, rate={rate_limit_refill}/s, "
                   f"budget={max_budget}, steps={max_steps}, duration={max_duration_seconds}s")
    
    @property
    def state(self) -> CircuitState:
        """Get current circuit state"""
        with self._lock:
            self._update_state()
            return self._state
    
    def _update_state(self) -> None:
        """Update circuit state based on time and counts"""
        if self._state == CircuitState.OPEN:
            if self._last_failure_time and \
               time.monotonic() - self._last_failure_time >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_calls = 0
                logger.info("Circuit breaker transitioned to HALF_OPEN")
    
    def allow(self, cost: float = 1.0) -> bool:
        """
        Check if operation is allowed.
        
        Args:
            cost: Budget cost for this operation
            
        Returns:
            True if allowed, False if blocked
        """
        with self._lock:
            self._update_state()
            
            # Check circuit state
            if self._state == CircuitState.OPEN:
                logger.debug("Circuit breaker OPEN - request denied")
                return False
            
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_calls >= self.half_open_max_calls:
                    logger.debug("Half-open max calls reached - request denied")
                    return False
                self._half_open_calls += 1
            
            # Check rate limit
            if not self._rate_limiter.consume(1):
                logger.debug("Rate limit exceeded - request denied")
                return False
            
            # Check budget
            if not self._budget.spend(cost):
                logger.debug("Budget exceeded - request denied")
                return False
            
            # Check loop detector (will be checked during execution via record_step)
            if self._loop_detector.is_exceeded():
                logger.warning("Loop detector triggered - request denied")
                return False
            
            return True
    
    def record_success(self) -> None:
        """Record successful operation"""
        with self._lock:
            self._success_count += 1
            self._last_success_time = time.monotonic()
            
            if self._state == CircuitState.HALF_OPEN:
                # Successful call in half-open - close circuit
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                self._half_open_calls = 0
                logger.info("Circuit breaker CLOSED after successful recovery")
            elif self._state == CircuitState.CLOSED:
                # Reset failure count on success in closed state
                self._failure_count = 0
    
    def record_failure(self, exception: Optional[Exception] = None) -> None:
        """
        Record failed operation.
        
        Args:
            exception: The exception that caused failure (for logging)
        """
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.monotonic()
            
            if exception:
                logger.warning(f"Circuit breaker recorded failure: {type(exception).__name__}: {exception}")
            else:
                logger.warning(f"Circuit breaker recorded failure (count: {self._failure_count})")
            
            if self._state == CircuitState.HALF_OPEN:
                # Failure in half-open - reopen circuit
                self._state = CircuitState.OPEN
                self._half_open_calls = 0
                logger.warning("Circuit breaker REOPENED after half-open failure")
            elif self._state == CircuitState.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    self._state = CircuitState.OPEN
                    logger.warning(f"Circuit breaker OPENED after {self._failure_count} failures")
    
    def record_step(self) -> bool:
        """
        Record an execution step for loop detection.
        
        Returns:
            True if within limits, False if loop detected
        """
        return self._loop_detector.record_step()
    
    def get_status(self) -> CircuitBreakerStatus:
        """Get comprehensive status snapshot"""
        with self._lock:
            self._update_state()
            
            next_attempt = None
            if self._state == CircuitState.OPEN and self._last_failure_time:
                next_attempt = self._last_failure_time + self.recovery_timeout
            
            return CircuitBreakerStatus(
                state=self._state,
                failure_count=self._failure_count,
                success_count=self._success_count,
                last_failure_time=self._last_failure_time,
                last_success_time=self._last_success_time,
                next_attempt_time=next_attempt,
                rate_limit={
                    "capacity": self._rate_limiter.capacity,
                    "refill_rate": self._rate_limiter.refill_rate,
                    "available_tokens": self._rate_limiter.available_tokens(),
                    "time_until_ready": self._rate_limiter.time_until_ready()
                },
                budget={
                    "max_budget": self._budget.max_budget,
                    "spent": self._budget.spent,
                    "remaining": self._budget.remaining()
                },
                loop_detector=self._loop_detector.get_stats(),
                metadata={
                    "failure_threshold": self.failure_threshold,
                    "recovery_timeout": self.recovery_timeout,
                    "half_open_max_calls": self.half_open_max_calls
                }
            )
    
    def reset(self) -> None:
        """Reset circuit breaker to initial state"""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._success_count = 0
            self._last_failure_time = None
            self._last_success_time = None
            self._half_open_calls = 0
            self._rate_limiter = TokenBucket(
                self._rate_limiter.capacity, 
                self._rate_limiter.refill_rate
            )
            self._budget.reset()
            self._loop_detector.reset()
            logger.info("Circuit breaker reset")
    
    def is_open(self) -> bool:
        """Check if circuit is open"""
        return self.state == CircuitState.OPEN
    
    def is_closed(self) -> bool:
        """Check if circuit is closed"""
        return self.state == CircuitState.CLOSED
    
    def is_half_open(self) -> bool:
        """Check if circuit is half-open"""
        return self.state == CircuitState.HALF_OPEN
    
    def __enter__(self):
        """Context manager entry"""
        if not self.allow():
            raise CircuitBreakerOpenError("Circuit breaker is open")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        if exc_type is None:
            self.record_success()
        elif issubclass(exc_type, self.expected_exception):
            self.record_failure(exc_val)
        return False  # Don't suppress exceptions


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open and request is denied"""
    pass


# Convenience functions
def create_circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 30.0,
    rate_limit: float = 10.0,
    max_budget: float = 1000.0,
    max_steps: int = 10000,
    max_duration: float = 60.0
) -> CircuitBreaker:
    """Create circuit breaker with common defaults"""
    return CircuitBreaker(
        failure_threshold=failure_threshold,
        recovery_timeout=recovery_timeout,
        rate_limit_refill=rate_limit,
        max_budget=max_budget,
        max_steps=max_steps,
        max_duration_seconds=max_duration
    )


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    # Test basic circuit breaker
    cb = CircuitBreaker(
        failure_threshold=3,
        recovery_timeout=1.0,
        rate_limit_tokens=5,
        rate_limit_refill=2.0,
        max_budget=10.0,
        max_steps=100,
        max_duration_seconds=5.0
    )
    
    print("=== Circuit Breaker Test ===")
    
    # Test allow/record_success
    for i in range(5):
        if cb.allow():
            print(f"Request {i+1}: ALLOWED")
            cb.record_success()
        else:
            print(f"Request {i+1}: DENIED")
    
    print(f"Status: {cb.get_status()}")
    
    # Test failures
    for i in range(3):
        cb.record_failure(Exception("Test failure"))
        print(f"Failure {i+1} recorded")
    
    print(f"State after failures: {cb.state}")
    print(f"Status: {cb.get_status()}")
    
    # Test rate limiting
    print("\n=== Rate Limit Test ===")
    cb2 = CircuitBreaker(rate_limit_tokens=3, rate_limit_refill=1.0)
    for i in range(5):
        allowed = cb2.allow()
        print(f"Request {i+1}: {'ALLOWED' if allowed else 'DENIED (rate limited)'}")
    
    # Test budget
    print("\n=== Budget Test ===")
    cb3 = CircuitBreaker(max_budget=5.0)
    for i in range(3):
        allowed = cb3.allow(cost=2.0)
        print(f"Request {i+1} (cost=2): {'ALLOWED' if allowed else 'DENIED (budget)'}")
    
    # Test loop detector
    print("\n=== Loop Detector Test ===")
    cb4 = CircuitBreaker(max_steps=5, max_duration_seconds=1.0)
    for i in range(7):
        allowed = cb4.allow()
        step_ok = cb4.record_step()
        print(f"Step {i+1}: allow={'ALLOWED' if allowed else 'DENIED'}, step_ok={step_ok}")
    
    print("\n=== All Tests Complete ===")