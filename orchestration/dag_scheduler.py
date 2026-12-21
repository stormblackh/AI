"""
Rencana Upgrade — Aspek 1 (Orkestrasi Multi-Agent),
Teknik 1.14: Dependency-DAG Execution Scheduler

Scheduler eksekusi berbasis DAG dependensi:
- bangun DAG dari task spec ber-deps,
- validasi topologis (deteksi siklus via Kahn),
- eksekusi level-paralel dengan worker pool (ThreadPoolExecutor)
  + batas paralelisme,
- propagasi kegagalan: dependen dari node gagal → SKIPPED (transitif),
- retry policy per node,
- progress callback, laporan run + critical path.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

__all__ = ["NodeStatus", "TaskNode", "DagScheduler", "RunReport", "validate_dag",
           "critical_path"]


class NodeStatus(Enum):
    """Status satu node saat eksekusi."""
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class TaskNode:
    """Node DAG: id, dependensi, callable, retry policy."""
    id: str
    deps: List[str] = field(default_factory=list)
    fn: Optional[Callable[[], object]] = None
    retries: int = 0                       # percobaan ulang setelah gagal
    retry_delay: float = 0.0
    status: NodeStatus = NodeStatus.PENDING
    result: object = None
    error: Optional[str] = None
    duration: float = 0.0


def validate_dag(nodes: Sequence[TaskNode]) -> Tuple[bool, List[str]]:
    """
    Validasi DAG: semua deps ada + tidak ada siklus (Kahn).
    Return (ok, daftar_error).
    """
    ids = {n.id for n in nodes}
    errors: List[str] = []
    for n in nodes:
        for d in n.deps:
            if d not in ids:
                errors.append(f"dep tak dikenal: {n.id} -> {d}")
    if errors:
        return False, errors

    # Kahn: hapus node tanpa deps berulang; sisa = siklus
    indeg: Dict[str, int] = {n.id: len(set(n.deps)) for n in nodes}
    children: Dict[str, List[str]] = {n.id: [] for n in nodes}
    for n in nodes:
        for d in set(n.deps):
            children[d].append(n.id)
    queue = [nid for nid, deg in indeg.items() if deg == 0]
    seen = 0
    while queue:
        cur = queue.pop()
        seen += 1
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                queue.append(ch)
    if seen != len(nodes):
        cyclic = sorted(nid for nid, deg in indeg.items() if deg > 0)
        errors.append(f"siklus terdeteksi melibatkan: {cyclic}")
        return False, errors
    return True, []


def levels(nodes: Sequence[TaskNode]) -> List[List[str]]:
    """Kelompokkan node per level topologis (level 0 = tanpa deps)."""
    by_id = {n.id: n for n in nodes}
    done_level: Dict[str, int] = {}
    out: List[List[str]] = []
    remaining = {n.id for n in nodes}
    while remaining:
        ready = [nid for nid in remaining
                 if all(d in done_level for d in by_id[nid].deps)]
        if not ready:  # seharusnya tak terjadi setelah validate
            out.append(sorted(remaining))
            break
        for nid in ready:
            done_level[nid] = len(out)
        out.append(sorted(ready))
        remaining -= set(ready)
    return out


def critical_path(nodes: Sequence[TaskNode]) -> List[str]:
    """Critical path: jalur terpanjang berdasarkan durasi kumulatif."""
    by_id = {n.id: n for n in nodes}
    memo: Dict[str, Tuple[float, List[str]]] = {}

    def walk(nid: str) -> Tuple[float, List[str]]:
        if nid in memo:
            return memo[nid]
        node = by_id[nid]
        best = (0.0, [])
        for d in node.deps:
            cost, path = walk(d)
            if cost > best[0]:
                best = (cost, path)
        val = (best[0] + node.duration, best[1] + [nid])
        memo[nid] = val
        return val

    best_overall: Tuple[float, List[str]] = (0.0, [])
    for n in nodes:
        cost, path = walk(n.id)
        if cost > best_overall[0]:
            best_overall = (cost, path)
    return best_overall[1]


@dataclass
class RunReport:
    """Laporan satu eksekusi DAG."""
    statuses: Dict[str, str] = field(default_factory=dict)
    total_duration: float = 0.0
    critical_path: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True bila tidak ada node gagal."""
        return not self.failed

    def summary(self) -> str:
        """Ringkasan satu baris."""
        done = sum(1 for s in self.statuses.values() if s == "done")
        return (f"DAG: {done}/{len(self.statuses)} done, "
                f"{len(self.failed)} failed, {len(self.skipped)} skipped, "
                f"cp=[{' -> '.join(self.critical_path) or '-'}]")


ProgressCb = Callable[[str, NodeStatus], None]


class DagScheduler:
    """
    Eksekutor DAG level-paralel.

    Usage:
        sched = DagScheduler([TaskNode('a', fn=...), TaskNode('b', deps=['a'])])
        report = sched.run(max_parallel=4)
    """

    def __init__(self, nodes: Sequence[TaskNode],
                 progress: Optional[ProgressCb] = None) -> None:
        self.nodes = list(nodes)
        self.by_id: Dict[str, TaskNode] = {n.id: n for n in self.nodes}
        self.progress = progress
        self._statuses: Dict[str, NodeStatus] = {n.id: NodeStatus.PENDING
                                                 for n in self.nodes}

    # ---------------- helpers ----------------
    def _set(self, node_id: str, status: NodeStatus) -> None:
        self._statuses[node_id] = status
        self.by_id[node_id].status = status
        if self.progress:
            self.progress(node_id, status)

    def _run_node(self, node: TaskNode) -> None:
        """Eksekusi satu node dengan retry; catat durasi + error."""
        attempts = node.retries + 1
        for attempt in range(attempts):
            t0 = time.perf_counter()
            try:
                if node.fn is None:
                    node.result = None
                else:
                    node.result = node.fn()
                node.duration = time.perf_counter() - t0
                self._set(node.id, NodeStatus.DONE)
                return
            except Exception as exc:
                node.duration = time.perf_counter() - t0
                node.error = f"{type(exc).__name__}: {exc} (attempt {attempt + 1})"
                if attempt < attempts - 1 and node.retry_delay > 0:
                    time.sleep(node.retry_delay)
        self._set(node.id, NodeStatus.FAILED)

    def _skip_dependents(self, failed_id: str) -> Set[str]:
        """Tandai SKIPPED semua dependen transitif dari node gagal."""
        skipped: Set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in self.nodes:
                if node.id in skipped or self._statuses[node.id] is not NodeStatus.PENDING:
                    continue
                if any(d in skipped or self._statuses[d] is NodeStatus.FAILED
                       for d in node.deps):
                    self._set(node.id, NodeStatus.SKIPPED)
                    skipped.add(node.id)
                    changed = True
        return skipped

    # ---------------- utama ----------------
    def run(self, max_parallel: int = 4) -> RunReport:
        """Jalankan seluruh DAG; return RunReport."""
        ok, errors = validate_dag(self.nodes)
        if not ok:
            report = RunReport(statuses={n.id: "invalid" for n in self.nodes})
            report.failed = list(self.by_id)
            report.skipped = []
            for n in self.nodes:
                n.error = "; ".join(errors)
            return report

        t_start = time.perf_counter()
        report = RunReport()
        for level_ids in levels(self.nodes):
            runnable = [self.by_id[nid] for nid in level_ids
                        if self._statuses[nid] is NodeStatus.PENDING]
            # node yang deps-nya SKIPPED juga di-skip sebelum masuk pool
            for node in list(runnable):
                if any(self._statuses[d] in (NodeStatus.FAILED, NodeStatus.SKIPPED)
                       for d in node.deps):
                    self._set(node.id, NodeStatus.SKIPPED)
                    runnable.remove(node)
            if not runnable:
                continue
            with ThreadPoolExecutor(max_workers=max_parallel) as pool:
                futures = {pool.submit(self._run_node, node): node
                           for node in runnable}
                for fut in as_completed(futures):
                    fut.result()  # _run_node menangani exception sendiri
            # propagasi kegagalan setelah level selesai
            for node in runnable:
                if self._statuses[node.id] is NodeStatus.FAILED:
                    report.failed.append(node.id)
                    self._skip_dependents(node.id)

        report.total_duration = time.perf_counter() - t_start
        report.statuses = {nid: st.value for nid, st in self._statuses.items()}
        report.failed = [nid for nid, st in self._statuses.items()
                         if st is NodeStatus.FAILED]
        report.skipped = [nid for nid, st in self._statuses.items()
                          if st is NodeStatus.SKIPPED]
        report.critical_path = critical_path(self.nodes)
        return report
