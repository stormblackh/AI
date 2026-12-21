"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.7: Automated Fuzzing & Edge-Case Synthesis

Fuzzer generik dengan target callable python atau perintah subprocess:
- generator input: int (nilai batas ±0/1/max/min/overflow), string
  (kosong/unicode/biner/raksasa), list (nested/kosong), mutasi JSON
  (drop field / flip boolean / type-confusion), semuanya seeded,
- runner dengan timeout (thread untuk callable, subprocess untuk cmd),
- triage crash: klaster berdasarkan tipe exception,
- dedup berdasarkan signature stack trace,
- laporan ringkas.
"""

from __future__ import annotations

import json
import random
import subprocess
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

__all__ = ["int_boundary", "string_zoo", "list_zoo", "json_mutations", "FuzzResult",
           "Fuzzer", "cluster_crashes", "fuzz_report"]


# ------------------------- generator input -------------------------

def int_boundary(rng: random.Random) -> int:
    """Integer nilai batas: 0, ±1, ±max, overflow di luar batas 64-bit."""
    picks = [0, 1, -1, 2**31 - 1, -2**31, 2**63 - 1, -2**63,
             2**63, -(2**63) - 1, 10**18]
    return rng.choice(picks)


def string_zoo(rng: random.Random) -> str:
    """String edge-case: kosong, unicode, biner, raksasa, null-byte."""
    choices: List[Callable[[], str]] = [
        lambda: "",
        lambda: " ",
        lambda: "héllo wörld 日本語 🚀",
        lambda: "".join(chr(rng.randint(0, 255)) for _ in range(rng.randint(1, 32))),
        lambda: "A" * rng.choice([1_000, 10_000]),
        lambda: "line\nwith\x00null",
        lambda: "'; DROP TABLE users; --",
        lambda: "%s%s%s%n%d",
    ]
    return rng.choice(choices)()


def list_zoo(rng: random.Random) -> List[Any]:
    """List edge-case: kosong, nested dalam, heterogen, berisi None."""
    if rng.random() < 0.2:
        return []
    depth = rng.randint(1, 4)
    def make(level: int) -> Any:
        if level <= 0:
            return rng.choice([None, 0, "x", [], {}, True])
        return [make(level - 1) for _ in range(rng.randint(0, 3))]
    return [make(depth) for _ in range(rng.randint(1, 4))]


def json_mutations(doc: Union[dict, list], rng: random.Random) -> List[Any]:
    """Mutasi dokumen JSON: drop key, flip boolean, type-confusion, truncate list."""
    mutants: List[Any] = []
    if isinstance(doc, dict):
        for key in list(doc.keys()):
            m = dict(doc); del m[key]
            mutants.append(m)                                  # drop field
        for key, val in doc.items():
            if isinstance(val, bool):
                m = dict(doc); m[key] = not val
                mutants.append(m)                              # flip boolean
            m = dict(doc); m[key] = f"{val!r}-confused"
            mutants.append(m)                                  # type confusion
    elif isinstance(doc, list) and doc:
        mutants.append(doc[: len(doc) // 2])                   # truncate
        mutants.append(list(reversed(doc)))                    # reorder
        mutants.append(doc + doc)                              # duplikasi
    return mutants


# ------------------------- hasil fuzz -------------------------

@dataclass
class FuzzResult:
    """Hasil satu eksekusi fuzz."""
    args: Tuple[Any, ...]
    crashed: bool
    exc_type: Optional[str] = None
    stack_signature: Optional[str] = None      # frame terakhir + tipe exc
    message: Optional[str] = None
    timed_out: bool = False
    duration_ms: float = 0.0


class _TimeoutError_(Exception):
    """Penanda internal timeout thread (tidak dipakai lintas thread secara langsung)."""


class Fuzzer:
    """
    Runner fuzz.

    Usage:
        fz = Fuzzer(seed=42)
        results = fz.fuzz_callable(parse_fn, arg_gens=[string_zoo], runs=50)
    """

    def __init__(self, seed: int = 0, timeout: float = 2.0) -> None:
        self.rng = random.Random(seed)
        self.timeout = timeout

    # ----- callable path -----
    def fuzz_callable(self, fn: Callable[..., Any],
                       arg_gens: Sequence[Callable[[random.Random], Any]],
                       runs: int = 20) -> List[FuzzResult]:
        """Fungsi python dengan argumen dari generator; timeout via thread join."""
        results: List[FuzzResult] = []
        for _ in range(runs):
            args = tuple(gen(self.rng) for gen in arg_gens)
            results.append(self._run_callable(fn, args))
        return results

    def _run_callable(self, fn: Callable[..., Any], args: Tuple[Any, ...]) -> FuzzResult:
        holder: Dict[str, Any] = {"done": False, "exc": None}

        def target() -> None:
            try:
                fn(*args)
            except BaseException as exc:  # tangkap semua, termasuk KeyboardInterrupt
                holder["exc"] = exc
            finally:
                holder["done"] = True

        import time as _t
        t0 = _t.perf_counter()
        th = threading.Thread(target=target, daemon=True)
        th.start()
        th.join(self.timeout)
        dur = (_t.perf_counter() - t0) * 1000
        if not holder["done"]:
            return FuzzResult(args=args, crashed=False, timed_out=True, duration_ms=dur)
        exc = holder["exc"]
        if exc is None:
            return FuzzResult(args=args, crashed=False, duration_ms=dur)
        return FuzzResult(args=args, crashed=True, exc_type=type(exc).__name__,
                          stack_signature=_stack_signature(exc),
                          message=str(exc)[:200], duration_ms=dur)

    # ----- subprocess path -----
    def fuzz_command(self, cmd: Union[str, Sequence[str]],
                     payload_stdins: Optional[List[str]] = None,
                     runs: int = 5) -> List[FuzzResult]:
        """Perintah subprocess; crash = exit code != 0.

        Null-byte pada payload dibuang karena subprocess tidak menerima
        argumen/stdin berisi byte 0.
        """
        argv = [cmd] if isinstance(cmd, str) else list(cmd)
        results: List[FuzzResult] = []
        payloads = payload_stdins or [string_zoo(self.rng) for _ in range(runs)]
        for payload in payloads[:runs]:
            safe = payload.replace("\x00", "")
            try:
                proc = subprocess.run(argv, input=safe, capture_output=True,
                                      text=True, timeout=self.timeout)
                crashed = proc.returncode != 0
                results.append(FuzzResult(
                    args=(payload,), crashed=crashed,
                    exc_type="ExitCode" if crashed else None,
                    message=proc.stderr.strip()[-200:] if crashed else None))
            except subprocess.TimeoutExpired:
                results.append(FuzzResult(args=(payload,), crashed=False, timed_out=True))
            except OSError as exc:
                results.append(FuzzResult(args=(payload,), crashed=True,
                                          exc_type=type(exc).__name__, message=str(exc)))
        return results


def _stack_signature(exc: BaseException) -> str:
    """Signature dedup: tipe exception + frame terdalam file:baris."""
    tb = traceback.extract_tb(exc.__traceback__)
    if tb:
        last = tb[-1]
        return f"{type(exc).__name__}@{last.filename.split('/')[-1]}:{last.lineno}:{last.name}"
    return type(exc).__name__


def cluster_crashes(results: List[FuzzResult]) -> Dict[str, List[FuzzResult]]:
    """Kelompokkan crash unik berdasarkan signature stack (dedup)."""
    clusters: Dict[str, List[FuzzResult]] = {}
    for res in results:
        if not res.crashed:
            continue
        key = res.stack_signature or res.exc_type or "unknown"
        clusters.setdefault(key, []).append(res)
    return clusters


def fuzz_report(results: List[FuzzResult]) -> str:
    """Laporan fuzz multi-baris: total, crash unik, dan klaster teratas."""
    crashes = [r for r in results if r.crashed]
    timeouts = [r for r in results if r.timed_out]
    clusters = cluster_crashes(results)
    lines = [
        "=== Laporan Fuzz ===",
        f"total run     : {len(results)}",
        f"crash         : {len(crashes)}",
        f"crash unik    : {len(clusters)} (dedup stack signature)",
        f"timeout       : {len(timeouts)}",
    ]
    for sig, items in sorted(clusters.items(), key=lambda kv: -len(kv[1]))[:5]:
        lines.append(f"  [{len(items):3d}x] {sig} :: {items[0].message or ''}")
    return "\n".join(lines)
