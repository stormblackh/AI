"""
Rencana Upgrade — Aspek 3 (Self-Healing & Resilience),
Teknik 3.8: Watchdog Heartbeat & Deadlock Recovery

Watchdog + pemulihan deadlock:
- worker thread register dengan interval heartbeat + timestamp,
- monitor loop mendeteksi beat terlewat dan stuck state (progress token
  tidak berubah selama N pemeriksaan),
- tangga recovery: signal → cancel task → restart worker (respawn via
  factory) → escalate log,
- deadlock detector: graf menunggu-lock (thread → owner lock → thread owner),
  deteksi siklus via DFS.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Set, Tuple

__all__ = ["WorkerState", "WorkerHandle", "Watchdog", "LockWaitGraph", "RecoveryAction"]


class WorkerState(Enum):
    """State worker yang diawasi."""
    HEALTHY = "healthy"
    MISSED_BEAT = "missed_beat"     # heartbeat terlewat
    STUCK = "stuck"                 # progress token tak berubah
    RECOVERING = "recovering"       # sedang di-restart
    DEAD = "dead"


@dataclass
class WorkerHandle:
    """Registrasi satu worker di watchdog."""
    worker_id: str
    interval: float                          # periode heartbeat yang dijanjikan
    heartbeat_ts: float = field(default_factory=time.time)
    progress_token: object = None
    last_change_ts: float = field(default_factory=time.time)
    state: WorkerState = WorkerState.HEALTHY
    missed_checks: int = 0
    restart_count: int = 0
    respawn: Optional[Callable[[str], object]] = None   # factory thread baru
    on_signal: Optional[Callable[[str], None]] = None
    cancelled: bool = False
    escalated: bool = False


class RecoveryAction(Enum):
    """Tangga aksi pemulihan (dari paling ringan)."""
    SIGNAL = "signal"          # kirim sinyal ke worker (on_signal)
    CANCEL = "cancel"          # tandai task dibatalkan
    RESTART = "restart"        # respawn thread via factory
    ESCALATE = "escalate"      # eskalasi ke log supervisor


class Watchdog:
    """
    Monitor heartbeat worker + tangga recovery.

    Usage:
        wd = Watchdog(missed_limit=2, stuck_checks=3)
        wd.register("w1", interval=0.2, respawn=spawn_fn)
        wd.heartbeat("w1", token="step-3")
        report = wd.monitor_once()      # atau wd.start(period=...) untuk loop
    """

    def __init__(self, missed_limit: int = 2, stuck_checks: int = 3,
                 max_restarts: int = 3, on_escalate: Optional[Callable[[str], None]] = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.missed_limit = missed_limit
        self.stuck_checks = stuck_checks
        self.max_restarts = max_restarts
        self.on_escalate = on_escalate
        self.clock = clock
        self.workers: Dict[str, WorkerHandle] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.escalation_log: List[str] = []
        self._stuck_counts: Dict[str, int] = {}

    # ---------------- registrasi & heartbeat ----------------
    def register(self, worker_id: str, interval: float,
                 respawn: Optional[Callable[[str], object]] = None,
                 on_signal: Optional[Callable[[str], None]] = None) -> WorkerHandle:
        """Daftarkan worker baru ke watchdog."""
        handle = WorkerHandle(worker_id=worker_id, interval=interval,
                              respawn=respawn, on_signal=on_signal,
                              heartbeat_ts=self.clock(), last_change_ts=self.clock())
        with self._lock:
            self.workers[worker_id] = handle
        return handle

    def heartbeat(self, worker_id: str, progress_token: object = None) -> None:
        """Worker melaporkan heartbeat (+ progress token baru).

        Catatan: beat segar menyembuhkan MISSED_BEAT, tapi STUCK hanya
        sembuh lewat progress token baru (liveness ≠ progress).
        """
        with self._lock:
            h = self.workers.get(worker_id)
            if h is None:
                return
            now = self.clock()
            h.heartbeat_ts = now
            if progress_token is not None and progress_token != h.progress_token:
                h.progress_token = progress_token
                h.last_change_ts = now
                h.state = WorkerState.HEALTHY       # ada progress baru
                self._stuck_counts[worker_id] = 0
            h.missed_checks = 0
            if h.state is WorkerState.MISSED_BEAT:
                h.state = WorkerState.HEALTHY

    # ---------------- deteksi & recovery ----------------
    def monitor_once(self) -> Dict[str, WorkerState]:
        """Satu pass deteksi + tangga recovery; return state terbaru."""
        now = self.clock()
        with self._lock:
            for h in self.workers.values():
                beat_age = now - h.heartbeat_ts
                if beat_age > h.interval * 2:
                    h.missed_checks += 1
                    h.state = WorkerState.MISSED_BEAT
                    self._recover(h)               # tangga missed-beat
                elif (now - h.last_change_ts) > h.interval * self.stuck_checks \
                        and h.progress_token is not None:
                    h.state = WorkerState.STUCK
                    self._recover_stuck(h)         # tangga stuck (lebih lembut)
        return {w: h.state.value for w, h in self.workers.items()}

    def _recover_stuck(self, h: WorkerHandle) -> None:
        """
        Tangga recovery stuck (progress beku): pass pertama hanya sinyal,
        pass kedua restart, berikutnya eskalasi.
        """
        count = self._stuck_counts.get(h.worker_id, 0) + 1
        self._stuck_counts[h.worker_id] = count
        if count == 1:
            if h.on_signal is not None:
                try:
                    h.on_signal(h.worker_id)       # 1) sinyal lembut saja
                except Exception:
                    pass
            return  # tetap STUCK; beri kesempatan pulih sendiri
        if h.restart_count < self.max_restarts and h.respawn is not None:
            h.restart_count += 1                   # 2) respawn worker
            h.state = WorkerState.RECOVERING
            try:
                h.respawn(h.worker_id)
                h.heartbeat_ts = self.clock()
                h.last_change_ts = self.clock()
                h.missed_checks = 0
                h.cancelled = False
                h.state = WorkerState.HEALTHY
                self._stuck_counts[h.worker_id] = 0
                return
            except Exception:
                pass
        if not h.escalated:                       # 3) eskalasi
            h.escalated = True
            h.state = WorkerState.DEAD
            msg = f"[watchdog] ESCALATE worker={h.worker_id} state=stuck"
            self.escalation_log.append(msg)
            if self.on_escalate:
                try:
                    self.on_escalate(msg)
                except Exception:
                    pass

    def _recover(self, h: WorkerHandle) -> None:
        """Tangga recovery missed-beat: signal → cancel → restart → escalate."""
        if h.missed_checks == 1 and h.on_signal is not None:
            try:
                h.on_signal(h.worker_id)          # 1) sinyal lembut
                return
            except Exception:
                pass
        if h.missed_checks == 2 and not h.cancelled:
            h.cancelled = True                    # 2) batalkan task
            return
        if h.restart_count < self.max_restarts and h.respawn is not None:
            h.restart_count += 1                  # 3) respawn worker
            h.state = WorkerState.RECOVERING
            try:
                h.respawn(h.worker_id)
                h.heartbeat_ts = self.clock()
                h.last_change_ts = self.clock()
                h.missed_checks = 0
                h.cancelled = False
                h.state = WorkerState.HEALTHY
                return
            except Exception:
                pass
        if not h.escalated:                       # 4) eskalasi
            h.escalated = True
            h.state = WorkerState.DEAD
            msg = f"[watchdog] ESCALATE worker={h.worker_id} state={h.state.value}"
            self.escalation_log.append(msg)
            if self.on_escalate:
                try:
                    self.on_escalate(msg)
                except Exception:
                    pass

    # ---------------- background loop ----------------
    def start(self, period: float = 0.5) -> None:
        """Mulai thread monitor loop di background."""
        if self._thread is not None:
            return

        def loop() -> None:
            while not self._stop.is_set():
                self.monitor_once()
                time.sleep(period)

        self._thread = threading.Thread(target=loop, daemon=True, name="watchdog")
        self._thread.start()

    def stop(self) -> None:
        """Hentikan loop monitor."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class LockWaitGraph:
    """
    Detektor deadlock via graf menunggu-lock:
    thread T menunggu lock L yang dimiliki thread owner(L).
    Siklus dalam graf T → L → T' → ... = deadlock.
    """

    def __init__(self) -> None:
        self._lock_owners: Dict[str, str] = {}      # lock_id -> thread_id
        self._waiting: Dict[str, str] = {}           # thread_id -> lock_id
        self._lock = threading.Lock()

    def acquired(self, thread_id: str, lock_id: str) -> None:
        """Catat: thread memegang lock."""
        with self._lock:
            self._lock_owners[lock_id] = thread_id

    def released(self, thread_id: str, lock_id: str) -> None:
        """Catat: thread melepas lock."""
        with self._lock:
            if self._lock_owners.get(lock_id) == thread_id:
                del self._lock_owners[lock_id]
            if self._waiting.get(thread_id) == lock_id:
                del self._waiting[thread_id]

    def waiting_for(self, thread_id: str, lock_id: str) -> None:
        """Catat: thread menunggu lock."""
        with self._lock:
            self._waiting[thread_id] = lock_id

    def wait_graph(self) -> Dict[str, str]:
        """Graf thread → thread yang ditunggu (via lock owner)."""
        graph: Dict[str, str] = {}
        with self._lock:
            for thread_id, lock_id in self._waiting.items():
                owner = self._lock_owners.get(lock_id)
                if owner and owner != thread_id:
                    graph[thread_id] = owner
        return graph

    def detect_cycle(self) -> Optional[List[str]]:
        """
        Deteksi siklus (deadlock) via DFS; return daftar thread membentuk
        siklus, None bila bebas deadlock.
        """
        graph = self.wait_graph()
        visited: Set[str] = set()
        stack: List[str] = []
        on_stack: Set[str] = set()

        def dfs(node: str) -> Optional[List[str]]:
            visited.add(node)
            stack.append(node)
            on_stack.add(node)
            nxt = graph.get(node)
            if nxt is not None:
                if nxt in on_stack:
                    idx = stack.index(nxt)
                    return stack[idx:] + [nxt]  # siklus ditemukan
                if nxt not in visited:
                    result = dfs(nxt)
                    if result:
                        return result
            stack.pop()
            on_stack.discard(node)
            return None

        for node in graph:
            if node not in visited:
                cycle = dfs(node)
                if cycle:
                    return cycle
        return None
