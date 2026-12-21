"""
Rencana Upgrade — Aspek 3 (Self-Healing & Resilience),
Teknik 3.11: Adaptive Exponential Backoff with Jitter

Backoff eksponensial adaptif dengan jitter:
- strategi full / equal / decorrelated jitter (AWS-style),
- base & cap, penghitung attempt,
- durasi sleep deterministik di test via rng yang bisa disuntik,
- decorator retry dengan max attempts + filter exception,
- helper integrasi HTTP status (429/503 → boleh retry).
"""

from __future__ import annotations

import functools
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Tuple, Type, TypeVar, Union

__all__ = ["Backoff", "retry", "retryable_status", "sleep_for_status"]

T = TypeVar("T")
ExcTypes = Union[Type[BaseException], Tuple[Type[BaseException], ...]]


@dataclass
class Backoff:
    """
    Kalkulator delay backoff.

    Usage:
        bo = Backoff(base=0.5, cap=30.0, strategy="decorrelated", rng=random.Random(7))
        delay = bo.next_delay()   # attempt bertambah otomatis
    """
    base: float = 1.0
    cap: float = 30.0
    strategy: str = "full"            # full | equal | decorrelated
    attempt: int = 0
    _prev: float = field(default=0.0, repr=False)
    rng: Optional[random.Random] = None  # None = random global (non-deterministik)

    def __post_init__(self) -> None:
        if self.strategy not in ("full", "equal", "decorrelated"):
            raise ValueError(f"strategi tidak dikenal: {self.strategy!r}")
        if self.base <= 0 or self.cap <= 0:
            raise ValueError("base dan cap harus > 0")

    # ---------------- internals ----------------
    def _random(self) -> float:
        """Sumber random (bisa disuntik untuk determinisme)."""
        if isinstance(self.rng, random.Random):
            return self.rng.random()
        if self.rng is not None:          # callable kustom
            return float(self.rng())
        return random.random()

    def _exp(self) -> float:
        """Eksponensial murni: base * 2^attempt (di-cap)."""
        return min(self.cap, self.base * (2 ** self.attempt))

    # ---------------- API ----------------
    def next_delay(self) -> float:
        """Hitung delay untuk attempt berikutnya (attempt bertambah)."""
        self.attempt += 1
        exp = self._exp()
        if self.strategy == "full":
            # full jitter: uniform [0, exp)
            delay = self._random() * exp
        elif self.strategy == "equal":
            # equal jitter: (exp/2) + uniform [0, exp/2)
            delay = exp / 2 + self._random() * (exp / 2)
        else:
            # decorrelated: uniform [base, prev*3) di-cap
            prev = self._prev if self._prev else self.base
            delay = min(self.cap, self.base + self._random() *
                        (prev * 3 - self.base))
        self._prev = delay
        return round(delay, 6)

    def peek(self) -> float:
        """Lihat delay attempt berikutnya TANPA menambah attempt."""
        snapshot = Backoff(base=self.base, cap=self.cap, strategy=self.strategy,
                           attempt=self.attempt, _prev=self._prev,
                           rng=self.rng)
        return snapshot.next_delay()

    def reset(self) -> None:
        """Reset attempt (misal setelah sukses)."""
        self.attempt = 0
        self._prev = 0.0

    def sleep(self) -> float:
        """Hitung delay lalu benar-benar tidur; return durasinya."""
        delay = self.next_delay()
        time.sleep(delay)
        return delay


def retry(func: Optional[Callable[..., T]] = None, *,
          max_attempts: int = 3,
          exceptions: ExcTypes = Exception,
          strategy: str = "equal",
          base: float = 0.05,
          cap: float = 5.0,
          rng: Optional[random.Random] = None,
          on_retry: Optional[Callable[[int, BaseException], None]] = None,
          sleep: bool = True) -> Callable[..., T]:
    """
    Decorator retry dengan backoff + filter exception.

    Usage:
        @retry(max_attempts=3, exceptions=(ConnectionError,))
        def fetch(): ...
    """
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bo = Backoff(base=base, cap=cap, strategy=strategy, rng=rng)
            last_exc: BaseException = RuntimeError("tidak terjangkau")
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except BaseException as exc:  # filter di bawah
                    if not isinstance(exc, exceptions):
                        raise
                    last_exc = exc
                    if on_retry:
                        on_retry(attempt, exc)
                    if attempt < max_attempts:
                        delay = bo.next_delay()
                        if sleep:
                            time.sleep(delay)
            raise last_exc
        return wrapper

    if func is not None:            # dipakai tanpa argumen: @retry
        return decorator(func)
    return decorator


# ---------------- helper HTTP ----------------

_RETRYABLE_STATUS = {429, 502, 503, 504}


def retryable_status(status_code: int) -> bool:
    """True bila status HTTP layak retry (429 rate-limit, 5xx seleksi)."""
    return status_code in _RETRYABLE_STATUS


def sleep_for_status(status_code: int, backoff: Optional[Backoff] = None,
                     retry_after: Optional[float] = None) -> float:
    """
    Tidur sesuai status: hormati Retry-Over header bila ada,
    selain itu pakai backoff. Return durasi tidur.
    """
    if not retryable_status(status_code):
        return 0.0
    if retry_after is not None and retry_after > 0:
        time.sleep(retry_after)
        return retry_after
    bo = backoff or Backoff(base=0.5, cap=30.0, strategy="equal")
    delay = bo.next_delay()
    time.sleep(delay)
    return delay
