"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.9: Parametric Sweep Optimization.

Sapuan parameter → optimasi (murni):
- tabel desain: rentang parameter → sampling grid & Latin Hypercube (murni,
  deterministik dengan seed)
- fungsi objektif pluggable (contoh: minimasi volume truss dengan batasan
  kekakuan — memakai solver FEA solvers.py)
- ekstraksi pareto front 2D + laporan konfigurasi terbaik.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad


@dataclass
class ParamRange:
    """Rentang satu parameter; values eksplisit (untuk grid) opsional."""
    name: str
    lo: float
    hi: float
    values: Optional[List[float]] = None

    def cek(self) -> None:
        if self.hi < self.lo:
            raise ValueError(f"{self.name}: hi < lo")

    def nilai_grid(self) -> List[float]:
        if self.values:
            return list(self.values)
        return [self.lo, (self.lo + self.hi) / 2.0, self.hi]


@require_cad
def grid_samples(ranges: Sequence[ParamRange]) -> List[Dict[str, float]]:
    """Sampling grid: produk kartesian nilai grid tiap parameter."""
    for r in ranges:
        r.cek()
    kolom = [[(r.name, v) for v in r.nilai_grid()] for r in ranges]
    out: List[Dict[str, float]] = []
    for combo in itertools.product(*kolom):
        out.append(dict(combo))
    return out


@require_cad
def lhs_samples(ranges: Sequence[ParamRange], n: int, seed: int = 42) -> List[Dict[str, float]]:
    """Latin Hypercube: per parameter, stratifikasi [0..n) diacak → titik tengah strata."""
    if n < 1:
        raise ValueError("n harus >= 1")
    for r in ranges:
        r.cek()
    per_param: Dict[str, List[float]] = {}
    for idx, r in enumerate(ranges):
        rng = random.Random(seed * 1009 + idx)   # deterministik per parameter
        strata = list(range(n))
        rng.shuffle(strata)
        lebar = (r.hi - r.lo) / n
        per_param[r.name] = [r.lo + (s + 0.5) * lebar for s in strata]
    return [{r.name: per_param[r.name][i] for r in ranges} for i in range(n)]


# ---------------------------------------------------------------------------
# Objektif contoh: truss 2-batang — volume vs perpindahan (batasan kekakuan)
# ---------------------------------------------------------------------------
def truss_objective(E: float = 1000.0, P: float = 1000.0, luas_rentang: float = 2.0,
                    batas_ukur: float = 2.0,
                    disp_limit: float = 0.3) -> Callable[[Dict[str, float]], Dict[str, object]]:
    """Objektif pluggable: config {h, A} → volume & simpangan (pakai FEA murni)."""

    def fn(config: Dict[str, float]) -> Dict[str, object]:
        from .solvers import TrussElement, solve_truss
        h = float(config["h"])
        A = float(config["A"])
        nodes = [(0.0, 0.0), (luas_rentang, 0.0), (luas_rentang / 2.0, h)]
        els = [TrussElement(0, 2, E, A), TrussElement(1, 2, E, A)]
        fixed = [0, 1, 2, 3]
        loads = {5: -P}
        try:
            res = solve_truss(nodes, els, fixed, loads)
        except ValueError as e:
            return {"objectives": {"volume": float("inf"), "disp": float("inf")},
                    "feasible": False, "error": str(e)}
        L = (luas_rentang ** 2 / 4.0 + h ** 2) ** 0.5
        volume = 2.0 * A * L
        disp = abs(res.displacements[5])
        return {"objectives": {"volume": volume, "disp": disp},
                "feasible": disp <= disp_limit}
    return fn


@require_cad
def evaluate(samples: Sequence[Dict[str, float]],
             objective: Callable[[Dict[str, float]], Dict[str, object]]) -> List[Dict[str, object]]:
    """Evaluasi tiap sampel → baris hasil {config, objectives, feasible}."""
    hasil: List[Dict[str, object]] = []
    for cfg in samples:
        r = objective(cfg)
        hasil.append({"config": dict(cfg), "objectives": r["objectives"],
                      "feasible": r["feasible"], "error": r.get("error")})
    return hasil


@require_cad
def pareto_front(points: Sequence[Tuple[float, float]]) -> List[int]:
    """Indeks titik 2D tak-terdominasi (min-min)."""
    out: List[int] = []
    for i, (a1, a2) in enumerate(points):
        dom = False
        for j, (b1, b2) in enumerate(points):
            if i == j:
                continue
            if b1 <= a1 and b2 <= a2 and (b1 < a1 or b2 < a2):
                dom = True
                break
        if not dom:
            out.append(i)
    return out


@require_cad
def best_config(results: Sequence[Dict[str, object]], primary: str = "volume"
                ) -> Optional[Dict[str, object]]:
    """Konfigurasi terbaik: layak (feasible) lalu minim objektif primer."""
    layak = [r for r in results if r["feasible"]]
    if not layak:
        return None
    return min(layak, key=lambda r: float(r["objectives"][primary]))  # type: ignore[index]


@require_cad
def sweep_report(results: Sequence[Dict[str, object]], primary: str = "volume",
                 sekunder: str = "disp") -> str:
    """Tabel laporan sapuan (teks)."""
    kepala = f"{'config':<22} {primary:>10} {sekunder:>10} layak"
    baris = [kepala, "-" * len(kepala)]
    for r in results:
        cfg = " ".join(f"{k}={v:.3g}" for k, v in r["config"].items())
        o = r["objectives"]
        baris.append(f"{cfg:<22} {float(o[primary]):>10.4f} {float(o[sekunder]):>10.4f} "
                     f"{'ya' if r['feasible'] else 'TIDAK'}")
    return "\n".join(baris)


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        import math
        ranges = [ParamRange("h", 0.5, 1.5, values=[0.5, 1.0, 1.5]),
                  ParamRange("A", 5.0, 10.0, values=[5.0, 10.0])]
        grid = grid_samples(ranges)
        ok = len(grid) == 6 and {"h": 1.0, "A": 10.0} in grid
        hasil.append(("optimization.grid", ok, f"{len(grid)} konfigurasi grid"))

        obj = truss_objective(disp_limit=0.3)
        res = evaluate(grid, obj)
        vol = [r["objectives"]["volume"] for r in res]  # type: ignore[index]
        disp = [r["objectives"]["disp"] for r in res]  # type: ignore[index]
        # (h=0.5,A=5): simpangan -P/(2·(EA/L)·s²) = 0.5590 > 0.3 → tak layak
        ok = (sum(1 for r in res if not r["feasible"]) == 1
              and not res[0]["feasible"])  # type: ignore[index]
        hasil.append(("optimization.feasibility", ok,
                      f"tak-layak=1 (h=0.5,A=5), disp={disp[0]:.4f}"))

        idx_front = pareto_front(list(zip(vol, disp)))
        dominated = [i for i in range(len(res)) if i not in idx_front]
        ok = len(idx_front) == 5 and dominated == [1]  # (h=0.5,A=10) terdominasi
        hasil.append(("optimization.pareto", ok,
                      f"front={len(idx_front)} terdominasi={dominated}"))

        terbaik = best_config(res, "volume")
        ok = (terbaik is not None
              and terbaik["config"] == {"h": 1.0, "A": 5.0}  # type: ignore[index]
              and abs(float(terbaik["objectives"]["volume"])  # type: ignore[index]
                      - 2.0 * 5.0 * math.sqrt(2.0)) < 1e-9
              and terbaik["feasible"])  # type: ignore[index]
        hasil.append(("optimization.best", ok,
                      f"terbaik={terbaik['config']}, vol={terbaik['objectives']['volume']:.4f}"))  # type: ignore[index]

        lhs = lhs_samples(ranges, 6, seed=7)
        ok = len(lhs) == 6
        if ok:
            for r in ranges:  # sifat latin: tiap kolom memotong tiap strata sekali
                lo, hi = r.lo, r.hi
                strata = sorted(int((cfg[r.name] - lo) / ((hi - lo) / 6.0)) for cfg in lhs)
                ok = ok and strata == [0, 1, 2, 3, 4, 5]
                ok = ok and all(lo <= cfg[r.name] <= hi for cfg in lhs)
        hasil.append(("optimization.lhs", ok,
                      f"{len(lhs)} sampel LHS, strata unik per kolom"))

        rep = sweep_report(res)
        ok = "TIDAK" in rep and len(rep.splitlines()) == 8
        hasil.append(("optimization.report", ok, f"tabel {len(rep.splitlines())} baris"))
    return hasil
