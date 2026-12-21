"""
Rencana Upgrade — Aspek 3 (Self-Healing & Resilience),
Teknik 3.15: Experiment Matrix Tracking

Pelacakan matriks eksperimen berbasis SQLite:
- tabel experiments (params json, metrics json, status, started/ended, notes),
- dedup berbasis hash (params+data sama → reuse, tidak dijalankan ulang),
- query best-metric (max/min),
- export pareto (non-dominated solutions),
- export CSV gaya MLflow-lite.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["ExperimentMatrix", "params_hash", "pareto_front"]


def params_hash(params: Dict[str, Any], data_ref: str = "") -> str:
    """Hash kanonik params (+ referensi data) untuk dedup."""
    payload = json.dumps({"params": params, "data": data_ref},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pareto_front(points: List[Tuple[float, float]]) -> List[int]:
    """
    Indeks titik pareto-optimal (maksimasi kedua sumbu).
    Titik didominasi bila ada titik lain ≥ di kedua sumbu dan > di salah satu.
    """
    front: List[int] = []
    for i, (x1, y1) in enumerate(points):
        dominated = False
        for j, (x2, y2) in enumerate(points):
            if i == j:
                continue
            if x2 >= x1 and y2 >= y1 and (x2 > x1 or y2 > y1):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return sorted(front)


class ExperimentMatrix:
    """
    Store eksperimen SQLite (satu file DB, thread-safe via koneksi per operasi).

    Usage:
        mx = ExperimentMatrix("runs.db")
        exp_id = mx.start(params={"lr": 0.1}, data_ref="ds-v1")
        mx.finish(exp_id, metrics={"acc": 0.91})
        print(mx.best("acc"))
    """

    def __init__(self, db_path: str = "experiments.db") -> None:
        self.db_path = str(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Buat skema bila belum ada."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    params_hash TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    metrics_json TEXT,
                    status TEXT NOT NULL DEFAULT 'running',
                    started_ts REAL NOT NULL,
                    ended_ts REAL,
                    notes TEXT DEFAULT ''
                )""")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_params_hash "
                         "ON experiments(params_hash)")

    # ---------------- CRUD ----------------
    def start(self, params: Dict[str, Any], data_ref: str = "",
              notes: str = "") -> Optional[int]:
        """
        Mulai eksperimen; return experiment id ATAU None bila params+data
        identik sudah pernah dijalankan (dedup: reuse, jangan rerun).
        """
        ph = params_hash(params, data_ref)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, status FROM experiments WHERE params_hash=?",
                (ph,)).fetchone()
            if row is not None:
                return None  # dedup: sudah ada
            cur = conn.execute(
                "INSERT INTO experiments (params_hash, params_json, status,"
                " started_ts, notes) VALUES (?, ?, 'running', ?, ?)",
                (ph, json.dumps(params, sort_keys=True), time.time(), notes))
            return int(cur.lastrowid)

    def finish(self, exp_id: int, metrics: Dict[str, Any],
               status: str = "done") -> bool:
        """Tandai eksperimen selesai dengan metrics."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE experiments SET metrics_json=?, status=?, ended_ts=? "
                "WHERE id=?",
                (json.dumps(metrics, sort_keys=True), status, time.time(), exp_id))
            return cur.rowcount > 0

    def find_duplicate(self, params: Dict[str, Any],
                       data_ref: str = "") -> Optional[Dict[str, Any]]:
        """Cari eksperimen duplikat (params+data identik)."""
        ph = params_hash(params, data_ref)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE params_hash=?",
                               (ph,)).fetchone()
            return dict(row) if row else None

    # ---------------- query ----------------
    def all(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Semua eksperimen (opsional filter status)."""
        query = "SELECT * FROM experiments"
        args: Tuple = ()
        if status:
            query += " WHERE status=?"
            args = (status,)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query + " ORDER BY id", args)]

    def best(self, metric: str, mode: str = "max") -> Optional[Dict[str, Any]]:
        """Eksperimen dengan metric terbaik (max/min)."""
        rows = [r for r in self.all(status="done")
                if metric in json.loads(r["metrics_json"] or "{}")]
        if not rows:
            return None
        pick = max if mode == "max" else min
        return pick(rows, key=lambda r: json.loads(r["metrics_json"])[metric])

    def pareto(self, metric_a: str, metric_b: str) -> List[Dict[str, Any]]:
        """Eksperimen di pareto front dua metric (keduanya dimaksimasi)."""
        rows = [r for r in self.all(status="done")
                if metric_a in json.loads(r["metrics_json"] or "{}")
                and metric_b in json.loads(r["metrics_json"] or "{}")]
        points = [(json.loads(r["metrics_json"])[metric_a],
                   json.loads(r["metrics_json"])[metric_b]) for r in rows]
        idx = pareto_front(points)
        return [rows[i] for i in idx]

    # ---------------- export ----------------
    def export_csv(self, path: Path) -> int:
        """
        Export CSV gaya MLflow-lite:
        kolom = experiment_id + key params + key metrics + status + timestamps.
        """
        rows = self.all()
        if not rows:
            path.write_text("", encoding="utf-8")
            return 0
        param_keys: List[str] = []
        metric_keys: List[str] = []
        for r in rows:
            for k in json.loads(r["params_json"]):
                if k not in param_keys:
                    param_keys.append(k)
            for k in json.loads(r["metrics_json"] or "{}"):
                if k not in metric_keys:
                    metric_keys.append(k)
        header = (["experiment_id", "status", "started_ts", "ended_ts"]
                  + [f"param.{k}" for k in param_keys]
                  + [f"metric.{k}" for k in metric_keys])
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for r in rows:
                params = json.loads(r["params_json"])
                metrics = json.loads(r["metrics_json"] or "{}")
                writer.writerow([r["id"], r["status"], r["started_ts"],
                                 r["ended_ts"]]
                                + [params.get(k, "") for k in param_keys]
                                + [metrics.get(k, "") for k in metric_keys])
        return len(rows)
