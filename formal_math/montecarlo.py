"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.10: Monte Carlo Stochastic Simulation Engine.

Mesin simulasi stokastik Monte Carlo, sepenuhnya murni (tanpa dependensi):
- PRNG xorshift64* dengan seeding splitmix64 (deterministik lintas-platform).
- Distribusi: uniform, normal (Box-Muller), segitiga, eksponensial, pilihan diskrit.
- Statistik berjalan Welford (mean/varians online) + interval kepercayaan 95%.
- Eksperimen batch dengan metrik risiko VaR/CVaR (Expected Shortfall).
- Analisis sensitivitas one-at-a-time (elastisitas parameter).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["XorShift64", "Rng", "RunningStats", "quantile", "risk_metrics",
           "sensitivity_oat", "Experiment"]

_MASK = (1 << 64) - 1
_Z95 = 1.959963984540054  # kuantil normal 0.975


class XorShift64:
    """Generator xorshift64* (Marsaglia) dengan seeding splitmix64; periode 2^64-1."""

    def __init__(self, seed: int = 1) -> None:
        self._state = self._splitmix(seed & _MASK) & _MASK or 0x9E3779B97F4A7C15

    @staticmethod
    def _splitmix(x: int) -> int:
        x = (x + 0x9E3779B97F4A7C15) & _MASK
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return (z ^ (z >> 31)) & _MASK

    def next_u64(self) -> int:
        x = self._state
        x ^= (x >> 12) & _MASK
        x = (x ^ (x << 25)) & _MASK
        x ^= (x >> 27) & _MASK
        self._state = x
        return (x * 2685821657736338717) & _MASK


class Rng:
    """API sampling di atas XorShift64: uniform, normal, segitiga, eksponensial, diskrit."""

    def __init__(self, seed: int = 1) -> None:
        self._g = XorShift64(seed)
        self._spare: Optional[float] = None

    def uniform(self, lo: float = 0.0, hi: float = 1.0) -> float:
        """Uniform [lo, hi)."""
        u = (self._g.next_u64() >> 11) * 2.0 ** -53
        return lo + (hi - lo) * u

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Normal via Box-Muller (nilai cadangan di-cache)."""
        if self._spare is not None:
            z, self._spare = self._spare, None
            return mu + sigma * z
        u1 = 1.0 - self.uniform()  # hindari log(0)
        u2 = self.uniform()
        r = math.sqrt(-2.0 * math.log(u1))
        z1, z2 = r * math.cos(2 * math.pi * u2), r * math.sin(2 * math.pi * u2)
        self._spare = z2
        return mu + sigma * z1

    def triangular(self, a: float, c: float, b: float) -> float:
        """Segitiga dengan modus c di [a, b] (invers CDF)."""
        if not (a <= c <= b):
            raise ValueError("harus a <= c <= b")
        u = self.uniform()
        fc = (c - a) / (b - a) if b > a else 1.0
        if u < fc:
            return a + math.sqrt(u * (b - a) * (c - a))
        return b - math.sqrt((1 - u) * (b - a) * (b - c))

    def exponential(self, rate: float = 1.0) -> float:
        """Eksponensial via invers CDF: -ln(1-U)/rate."""
        if rate <= 0:
            raise ValueError("rate > 0")
        return -math.log(1.0 - self.uniform()) / rate

    def randint(self, lo: int, hi: int) -> int:
        """Bilangan bulat uniform inklusif [lo, hi]."""
        return lo + int(self.uniform() * (hi - lo + 1)) if hi > lo else lo

    def choice(self, items: Sequence[Any]) -> Any:
        if not items:
            raise ValueError("items kosong")
        return items[self.randint(0, len(items) - 1)]


class RunningStats:
    """Statistik online Welford: mean, M2, min, max; varians sampel & CI95 (normal)."""

    def __init__(self) -> None:
        self.n = 0
        self._mean = 0.0
        self._m2 = 0.0
        self.lo = math.inf
        self.hi = -math.inf

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self._mean
        self._mean += d / self.n
        self._m2 += d * (x - self._mean)
        self.lo, self.hi = min(self.lo, x), max(self.hi, x)

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def variance(self) -> float:
        return self._m2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    def ci95(self) -> Tuple[float, float]:
        """Interval kepercayaan 95% untuk mean (aproksimasi normal)."""
        if self.n == 0:
            return (math.nan, math.nan)
        se = self.std / math.sqrt(self.n) if self.n > 1 else 0.0
        return (self._mean - _Z95 * se, self._mean + _Z95 * se)


def quantile(xs: Sequence[float], q: float) -> float:
    """Kuantil q (0..1) interpolasi linear (metode 'linear', numpy default)."""
    if not xs or not (0 <= q <= 1):
        raise ValueError("data kosong atau q di luar [0,1]")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[int(pos)]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def risk_metrics(returns: Sequence[float], alpha: float = 0.95) -> Dict[str, float]:
    """VaR & CVaR (Expected Shortfall) taraf `alpha` atas kerugian = -return."""
    if not returns:
        raise ValueError("data kosong")
    losses = sorted(-r for r in returns)
    var = quantile(losses, alpha)
    tail = [l for l in losses if l >= var]
    cvar = sum(tail) / len(tail) if tail else var
    return {"var": var, "cvar": cvar, "alpha": alpha, "n": len(returns),
            "mean": sum(returns) / len(returns)}


def sensitivity_oat(model: Callable[..., float], params: Dict[str, float], n: int = 200,
                    rel: float = 0.1, seed: int = 7) -> Dict[str, Dict[str, float]]:
    """Sensitivitas one-at-a-time: variasikan tiap parameter +/- `rel`, ukur delta mean."""
    base = {k: float(v) for k, v in params.items()}

    def run_once(mod_params: Dict[str, float]) -> float:
        rs = RunningStats()
        rng = Rng(seed)  # variabilitas sampling dikontrol (common random numbers)
        for _ in range(n):
            rs.add(model(rng=rng, **mod_params))
        return rs.mean

    out: Dict[str, Dict[str, float]] = {}
    for k in base:
        hi_p, lo_p = dict(base), dict(base)
        hi_p[k] = base[k] * (1 + rel)
        lo_p[k] = base[k] * (1 - rel)
        m_hi, m_lo = run_once(hi_p), run_once(lo_p)
        out[k] = {"mean_low": m_lo, "mean_high": m_hi, "delta": m_hi - m_lo,
                  "sensitivity": (m_hi - m_lo) / (2 * rel * base[k]) if base[k] else math.inf}
    return out


class Experiment:
    """Eksperimen Monte Carlo: model(rng, **params) -> nilai; jalankan batch + statistik."""

    def __init__(self, name: str, model: Callable[..., float]) -> None:
        self.name = name
        self.model = model

    def run(self, n: int, params: Optional[Dict[str, Any]] = None, batch_size: int = 1000,
            seed: int = 42) -> Dict[str, Any]:
        """Jalankan n replikasi dalam batch; kembalikan statistik + metrik risiko."""
        params = params or {}
        rs = RunningStats()
        samples: List[float] = []
        done = 0
        rng = Rng(seed)
        while done < n:
            m = min(batch_size, n - done)
            for _ in range(m):
                v = float(self.model(rng=rng, **params))
                rs.add(v)
                samples.append(v)
            done += m
        ci_lo, ci_hi = rs.ci95()
        return {"name": self.name, "n": rs.n, "mean": rs.mean, "std": rs.std,
                "ci95": (ci_lo, ci_hi), "min": rs.lo, "max": rs.hi,
                "risk": risk_metrics(samples), "samples": samples}


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, deterministik via seed)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    r1, r2 = Rng(123), Rng(123)
    chk("mc.rng.deterministic", [r1.uniform() for _ in range(5)] == [r2.uniform() for _ in range(5)],
        "dua Rng seed sama -> urutan identik")
    exp_pi = Experiment("estimasi-pi", lambda rng: 1.0 if rng.uniform() ** 2 + rng.uniform() ** 2 <= 1.0 else 0.0)
    out = exp_pi.run(30000)
    err = abs(4 * out["mean"] - math.pi)
    ok1 = err < 0.05 and out["ci95"][0] < out["mean"] < out["ci95"][1]
    chk("mc.pi", ok1, f"pi_hat={4 * out['mean']:.5f} err={err:.5f} ci95={out['ci95']}")
    rng = Rng(7)
    norms = [rng.normal(0, 1) for _ in range(4000)]
    m = sum(norms) / len(norms)
    s = (sum((x - m) ** 2 for x in norms) / (len(norms) - 1)) ** 0.5
    chk("mc.normal", abs(m) < 0.07 and 0.9 < s < 1.1, f"mean={m:.4f} std={s:.4f} (Box-Muller)")
    rng2 = Rng(11)
    exps = [rng2.exponential(2.0) for _ in range(4000)]
    m2 = sum(exps) / len(exps)
    chk("mc.exponential", abs(m2 - 0.5) < 0.05, f"mean={m2:.4f} (teoretis 1/rate=0.5)")
    rng3 = Rng(13)
    tris = [rng3.triangular(0, 1, 2) for _ in range(4000)]
    m3 = sum(tris) / len(tris)
    chk("mc.triangular", abs(m3 - 1.0) < 0.05, f"mean={m3:.4f} (teoretis (a+b+c)/3=1.0)")
    rng4 = Rng(21)
    rets = [rng4.normal(0.05, 0.2) for _ in range(5000)]
    rm = risk_metrics(rets, alpha=0.95)
    ok5 = 0.15 < rm["var"] < 0.45 and rm["cvar"] >= rm["var"]
    chk("mc.var_cvar", ok5, f"VaR95={rm['var']:.4f} CVaR95={rm['cvar']:.4f} (teor VaR ~ 0.279)")
    chk("mc.quantile", abs(quantile([1, 2, 3, 4], 0.5) - 2.5) < 1e-12
        and abs(quantile([1, 2, 3, 4], 0.0) - 1) < 1e-12, "kuantil interpolasi linear")
    sens = sensitivity_oat(lambda rng, a, b: 3.0 * a + 2.0 * b, {"a": 1.0, "b": 1.0}, n=50)
    ok6 = abs(sens["a"]["delta"] - 0.6) < 1e-9 and abs(sens["b"]["delta"] - 0.4) < 1e-9
    chk("mc.sensitivity", ok6, f"delta_a={sens['a']['delta']:.4f} delta_b={sens['b']['delta']:.4f} "
                              f"(model 3a+2b, +/-10%)")
    return res


if __name__ == "__main__":  # python3 formal_math/montecarlo.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
