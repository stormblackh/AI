"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.6: Statistical Hypothesis & A/B Significance Testing.

Uji hipotesis MURNI PYTHON (stdlib, tanpa jaringan saat import): t-test satu/
dua sampel (pooled & Welch, p-value via regularized incomplete beta),
chi-square GOF & kontingensi (regularized incomplete gamma), Mann-Whitney U
(normal-approx koreksi tie + eksak kecil), Pearson & OLS, CI95, A/B dua
proporsi + analisis daya (Fleiss), Bonferroni & Benjamini-Hochberg.
Cross-check scipy LAZY opsional ('pip install scipy'). Semua nilai p
divalidasi terhadap contoh buku teks / output R / tabel kritikal di SMOKE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["TestResult", "betainc", "gammainc_q", "norm_cdf", "norm_sf",
           "norm_ppf", "t_sf_two", "t_ppf", "chi2_sf", "one_sample_t",
           "two_sample_t", "mann_whitney_u", "chi2_gof", "chi2_independence",
           "ci95_mean", "pearson_r", "linear_regression",
           "two_proportion_test", "two_proportion_power",
           "required_n_per_group", "bonferroni", "benjamini_hochberg",
           "scipy_crosscheck", "SMOKE"]

_EPS, _TINY, _MAX_ITER = 3e-12, 1e-300, 500  # konvergensi & penjaga numerik

# ---------------------- fungsi khusus (pure) ----------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction incomplete beta (algoritma Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h, delta = d, 1.0
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),  # genap
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):  # ganjil
            d = 1.0 + aa * d
            if abs(d) < _TINY: d = _TINY
            c = 1.0 + aa / c
            if abs(c) < _TINY: c = _TINY
            d = 1.0 / d
            delta = d * c
            h *= delta
        if abs(delta - 1.0) < _EPS: break
    return h

def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if a <= 0 or b <= 0: raise ValueError("a dan b harus > 0")
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b

def _gser(a: float, x: float) -> float:
    """Deret untuk regularized lower incomplete gamma P(a, x)."""
    total, delt, ap = 1.0 / a, 1.0 / a, a
    for _ in range(_MAX_ITER):
        ap += 1.0
        delt *= x / ap
        total += delt
        if abs(delt) < abs(total) * _EPS: break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))

def _gcf(a: float, x: float) -> float:
    """Continued fraction (modified Lentz) untuk Q(a, x)."""
    b = x + 1.0 - a
    if abs(b) < _TINY: b = _TINY
    c, d, h = 1.0 / _TINY, 1.0 / b, 1.0 / b
    for i in range(1, _MAX_ITER + 1):
        an, b = -i * (i - a), b + 2.0
        d = an * d + b
        if abs(d) < _TINY: d = _TINY
        c = b + an / c
        if abs(c) < _TINY: c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS: break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h

def gammainc_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x)."""
    if a <= 0: raise ValueError("a harus > 0")
    if x < 0: raise ValueError("x harus >= 0")
    if x == 0.0: return 1.0
    return 1.0 - _gser(a, x) if x < a + 1.0 else _gcf(a, x)

# ---------------------- distribusi (pure) ----------------------

def norm_cdf(z: float) -> float:
    """CDF normal standar via erfc (eksak stdlib)."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))

def norm_sf(z: float) -> float:
    """Survival function normal standar."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))

def norm_ppf(p: float, tol: float = 1e-12) -> float:
    """Kuantil normal standar via bisection pada CDF."""
    if not 0.0 < p < 1.0: raise ValueError("p harus di (0, 1)")
    lo, hi = -40.0, 40.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if norm_cdf(mid) < p else (lo, mid)
        if hi - lo < tol: break
    return 0.5 * (lo + hi)

def t_sf_two(t: float, df: float) -> float:
    """p-value DUA SISI distribusi-t: I_{df/(df+t^2)}(df/2, 1/2)."""
    if df <= 0: raise ValueError("df harus > 0")
    t = abs(float(t))
    return 0.0 if math.isinf(t) else betainc(0.5 * df, 0.5, df / (df + t * t))

def t_ppf(p: float, df: float, tol: float = 1e-10) -> float:
    """Kuantil distribusi-t via bisection pada CDF (simetris)."""
    if not 0.0 < p < 1.0 or df <= 0: raise ValueError("p di (0,1) dan df > 0")
    def _cdf(t: float) -> float:  # CDF-t dari p dua sisi
        two_p = t_sf_two(t, df)
        return 1.0 - 0.5 * two_p if t >= 0 else 0.5 * two_p
    lo, hi = -4000.0, 4000.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _cdf(mid) < p else (lo, mid)
        if hi - lo < tol: break
    return 0.5 * (lo + hi)

def chi2_sf(x: float, df: float) -> float:
    """Survival function chi-square: Q(df/2, x/2)."""
    if df <= 0: raise ValueError("df harus > 0")
    return 1.0 if x <= 0 else gammainc_q(0.5 * df, 0.5 * x)

# ---------------------- deskriptif + wadah hasil ----------------------

def _mean(xs: Sequence[float]) -> float:
    """Rata-rata aritmetik."""
    if not xs: raise ValueError("data kosong")
    return math.fsum(xs) / len(xs)

def _var(xs: Sequence[float], ddof: int = 1) -> float:
    """Varians sampel (default ddof=1)."""
    n = len(xs)
    if n <= ddof: raise ValueError("data terlalu sedikit")
    m = _mean(xs)
    return math.fsum((v - m) ** 2 for v in xs) / (n - ddof)

@dataclass
class TestResult:
    """Wadah hasil satu uji hipotesis."""
    name: str
    statistic: float
    df: Optional[float]
    p_value: float
    detail: Dict[str, float] = field(default_factory=dict)

# ---------------------- t-tests ----------------------

def one_sample_t(x: Sequence[float], mu: float = 0.0) -> TestResult:
    """t-test satu sampel (H0: mean = mu)."""
    n = len(x)
    if n < 2: raise ValueError("butuh >= 2 observasi")
    m, s = _mean(x), math.sqrt(_var(x))
    t_stat = (m - mu) / (s / math.sqrt(n))
    return TestResult("one-sample t", t_stat, float(n - 1),
                      t_sf_two(t_stat, n - 1), {"mean": m, "sd": s})

def two_sample_t(x: Sequence[float], y: Sequence[float],
                 welch: bool = True) -> TestResult:
    """t-test dua sampel independen; welch=True -> Satterthwaite-Welch."""
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2: raise ValueError("butuh >= 2 observasi per kelompok")
    m1, m2, v1, v2 = _mean(x), _mean(y), _var(x), _var(y)
    if welch:  # Satterthwaite
        se2 = v1 / n1 + v2 / n2
        se = math.sqrt(se2)
        df = se2 * se2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        name = "Welch two-sample t"
    else:  # pooled
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
        se, df, name = (math.sqrt(sp2 * (1.0 / n1 + 1.0 / n2)),
                        float(n1 + n2 - 2), "pooled two-sample t")
    t_stat = (m1 - m2) / se
    return TestResult(name, t_stat, df, t_sf_two(t_stat, df),
                      {"mean1": m1, "mean2": m2, "se": se})

def ci95_mean(x: Sequence[float], conf: float = 0.95) -> Tuple[float, float]:
    """Interval kepercayaan mean (default 95%) memakai t-distribusi."""
    n = len(x)
    if n < 2: raise ValueError("butuh >= 2 observasi")
    se = math.sqrt(_var(x)) / math.sqrt(n)
    half = t_ppf(0.5 + conf / 2.0, n - 1) * se
    return _mean(x) - half, _mean(x) + half

# ---------------------- Mann-Whitney U ----------------------

@lru_cache(maxsize=None)
def _mw_pmf(u: int, n: int, m: int) -> float:
    """P(U = u) utk n sampel-x, m sampel-y di bawah H0 (tanpa tie).

    Rekursi: elemen terbesar gabungan adalah X (prob n/(n+m)) -> sumbang m
    ke U; adalah Y (prob m/(n+m)) -> sumbang 0.
    """
    if n == 0 or m == 0:
        return 1.0 if u == 0 else 0.0
    total = n / (n + m) * _mw_pmf(u - m, n - 1, m) if u - m >= 0 else 0.0
    return total + m / (n + m) * _mw_pmf(u, n, m - 1)

def _ranks(merged: Sequence[float]) -> List[float]:
    """Rank gabungan; tie memakai rata-rata rank."""
    order = sorted(range(len(merged)), key=lambda i: merged[i])
    ranks, i = [0.0] * len(merged), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and merged[order[j + 1]] == merged[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0  # rank 1-indexed rata-rata
        i = j + 1
    return ranks

def mann_whitney_u(x: Sequence[float], y: Sequence[float],
                   method: str = "auto") -> TestResult:
    """Uji Mann-Whitney U dua sisi; method 'exact'/'normal'/'auto'."""
    n, m = len(x), len(y)
    if n == 0 or m == 0: raise ValueError("kedua kelompok tidak boleh kosong")
    merged = list(x) + list(y)
    ranks = _ranks(merged)
    u_x = math.fsum(ranks[:n]) - n * (n + 1) / 2.0
    u_y = n * m - u_x
    has_tie = len(set(merged)) != len(merged)
    n_tot = n + m
    if has_tie:  # koreksi tie utk variansi normal-approx
        counts: Dict[float, int] = {}
        for v in merged:
            counts[v] = counts.get(v, 0) + 1
        tie_sum = math.fsum(c ** 3 - c for c in counts.values())
        var_u = (n * m / 12.0) * ((n_tot + 1) - tie_sum / (n_tot * (n_tot - 1)))
    else:
        var_u = n * m * (n_tot + 1) / 12.0
    mu_u = n * m / 2.0
    if (method in ("exact", "auto") and not has_tie and
            (method == "exact" or n_tot <= 30)):
        p = min(1.0, 2.0 * math.fsum(_mw_pmf(k, n, m)
                                     for k in range(int(min(u_x, u_y)) + 1)))
        kind = "exact"
    else:  # normal + continuity correction
        z = (abs(u_x - mu_u) - 0.5) / math.sqrt(var_u)
        p, kind = 2.0 * norm_sf(z), "normal-approx"
    return TestResult(f"Mann-Whitney U ({kind})", u_x, None, p,
                      {"u_x": u_x, "u_y": u_y, "mu_u": mu_u, "var_u": var_u})

# ---------------------- chi-square ----------------------

def chi2_gof(observed: Sequence[float],
             expected: Optional[Sequence[float]] = None) -> TestResult:
    """Uji goodness-of-fit (expected seragam bila None)."""
    k = len(observed)
    if k < 2: raise ValueError("butuh >= 2 kategori")
    if expected is None:
        expected = [math.fsum(observed) / k] * k
    if len(expected) != k or any(e <= 0 for e in expected):
        raise ValueError("expected harus > 0 dan sama panjang")
    chi2 = math.fsum((o - e) ** 2 / e for o, e in zip(observed, expected))
    return TestResult("chi-square GOF", chi2, float(k - 1),
                      chi2_sf(chi2, k - 1), {"k": float(k)})

def chi2_independence(table: Sequence[Sequence[float]],
                      yates: bool = False) -> TestResult:
    """Uji independensi tabel kontingensi r x c (Yates opsional utk 2x2)."""
    rows, cols = len(table), len(table[0]) if table else 0
    if rows < 2 or cols < 2 or any(len(r) != cols for r in table):
        raise ValueError("tabel harus r x c dengan r, c >= 2")
    rs = [math.fsum(r) for r in table]
    cs = [math.fsum(table[i][j] for i in range(rows)) for j in range(cols)]
    total = math.fsum(rs)
    if total <= 0: raise ValueError("total observasi harus > 0")
    chi2, adj = 0.0, 0.5 if (yates and rows == 2 and cols == 2) else 0.0
    for i in range(rows):
        for j in range(cols):
            e, o = rs[i] * cs[j] / total, table[i][j]
            chi2 += (abs(o - e) - adj) ** 2 / e if adj else (o - e) ** 2 / e
    df = (rows - 1) * (cols - 1)
    v = math.sqrt(chi2 / (total * (min(rows, cols) - 1)))  # Cramer's V
    return TestResult("chi-square independence", chi2, float(df),
                      chi2_sf(chi2, df), {"cramers_v": v})

# ---------------------- korelasi & regresi ----------------------

def _lsums(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, float]:
    """Kembalikan (Sxx, Sxy, Syy) untuk pasangan x-y."""
    mx, my = _mean(x), _mean(y)
    return (math.fsum((a - mx) ** 2 for a in x),
            math.fsum((a - mx) * (b - my) for a, b in zip(x, y)),
            math.fsum((b - my) ** 2 for b in y))

def pearson_r(x: Sequence[float], y: Sequence[float]) -> TestResult:
    """Korelasi Pearson + uji signifikansi via t."""
    n = len(x)
    if n != len(y) or n < 3: raise ValueError("butuh >= 3 pasangan")
    sxx, sxy, syy = _lsums(x, y)
    if sxx == 0 or syy == 0: raise ValueError("varians nol")
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    df = n - 2
    p = 0.0 if abs(r) >= 1.0 else t_sf_two(
        r * math.sqrt(df) / math.sqrt(1.0 - r * r), df)
    return TestResult("Pearson r", r, float(df), p, {"n": float(n)})

def linear_regression(x: Sequence[float], y: Sequence[float]) -> TestResult:
    """OLS regresi linear sederhana: slope, intercept, R^2, SE, t, p."""
    n = len(x)
    if n != len(y) or n < 3: raise ValueError("butuh >= 3 pasangan")
    sxx, sxy, syy = _lsums(x, y)
    slope, intercept = sxy / sxx, _mean(y) - (sxy / sxx) * _mean(x)
    sse = syy - slope * sxy
    r2 = 1.0 - sse / syy if syy > 0 else 1.0
    df = n - 2
    se_slope = math.sqrt((sse / df) / sxx)
    if se_slope == 0.0:  # fit sempurna (residu nol)
        t_stat, p = math.copysign(math.inf, slope), 0.0
    else:
        t_stat, p = slope / se_slope, t_sf_two(slope / se_slope, df)
    return TestResult("OLS linear", t_stat, float(df), p,
                      {"slope": slope, "intercept": intercept, "r2": r2,
                       "se_slope": se_slope, "sse": sse})

# ---------------------- A/B dua proporsi + daya ----------------------

def two_proportion_test(c1: int, n1: int, c2: int, n2: int) -> TestResult:
    """z-test dua proporsi (pooled) untuk eksperimen A/B."""
    if n1 <= 0 or n2 <= 0 or not (0 <= c1 <= n1) or not (0 <= c2 <= n2):
        raise ValueError("hitungan tidak valid")
    p1, p2 = c1 / n1, c2 / n2
    pooled = (c1 + c2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1.0 / n1 + 1.0 / n2))
    z = (p1 - p2) / se if se > 0 else 0.0
    return TestResult("two-proportion z", z, None, 2.0 * norm_sf(abs(z)),
                      {"p1": p1, "p2": p2, "lift": p2 - p1})

def two_proportion_power(p1: float, p2: float, n: int,
                         alpha: float = 0.05) -> float:
    """Daya (power) uji dua proporsi dua sisi, n per kelompok."""
    if n <= 0 or not (0 < p1 < 1) or not (0 < p2 < 1):
        raise ValueError("n > 0 dan p1, p2 di (0, 1)")
    pbar, delta = (p1 + p2) / 2.0, abs(p2 - p1)
    za = norm_ppf(1 - alpha / 2.0)
    s0 = math.sqrt(2 * pbar * (1 - pbar) / n)
    s1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    return norm_cdf((delta - za * s0) / s1) + norm_cdf((-delta - za * s0) / s1)

def required_n_per_group(p1: float, p2: float, power: float = 0.80,
                         alpha: float = 0.05) -> int:
    """Ukuran sampel per kelompok (formula Fleiss, tanpa koreksi CC)."""
    if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2 or not (0 < power < 1):
        raise ValueError("p1 != p2 di (0,1); power di (0,1)")
    pbar = (p1 + p2) / 2.0
    num = (norm_ppf(1 - alpha / 2.0) * math.sqrt(2 * pbar * (1 - pbar))
           + norm_ppf(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))
    return math.ceil((num / abs(p2 - p1)) ** 2)

# ---------------------- koreksi multiple testing ----------------------

def bonferroni(pvals: Sequence[float],
               alpha: float = 0.05) -> Tuple[List[bool], float]:
    """Koreksi Bonferroni: tolak H0-i bila p_i < alpha/m."""
    m = len(pvals)
    return ([p < alpha / m for p in pvals], alpha / m) if m else ([], alpha)

def benjamini_hochberg(pvals: Sequence[float],
                       q: float = 0.05) -> Tuple[List[bool], List[float]]:
    """Prosedur step-up Benjamini-Hochberg + adjusted p-value (FDR)."""
    m = len(pvals)
    if m == 0: return [], []
    idx = sorted(range(m), key=lambda i: pvals[i])
    adjusted, running = [0.0] * m, 1.0
    for rank in range(m, 0, -1):  # dari rank terbesar ke terkecil
        i = idx[rank - 1]
        running = min(running, pvals[i] * m / rank)
        adjusted[i] = min(1.0, running)
    k_max = 0  # k maksimum sehingga p_(k) <= k*q/m
    for rank in range(1, m + 1):
        if pvals[idx[rank - 1]] <= rank * q / m: k_max = rank
    rejected = [False] * m
    for rank in range(1, k_max + 1):
        rejected[idx[rank - 1]] = True
    return rejected, adjusted

# ---------------------- verifikasi silang scipy (lazy) ----------------------

def scipy_crosscheck(x: Sequence[float],
                     y: Sequence[float]) -> Dict[str, float]:
    """Bandingkan Welch-t & Mann-Whitney dengan scipy (opsional, lazy)."""
    try:
        from scipy import stats as sps  # lazy: hanya saat dipanggil
    except ImportError as exc:
        raise ImportError(
            "scipy tidak tersedia untuk cross-check — pip install scipy") from exc
    welch, ref = two_sample_t(x, y, welch=True), sps.ttest_ind(x, y, equal_var=False)
    mw = mann_whitney_u(x, y, method="normal")
    ref_mw = sps.mannwhitneyu(x, y, method="asymptotic",
                              alternative="two-sided", use_continuity=True)
    return {"welch_t": welch.statistic, "scipy_welch_t": float(ref.statistic),
            "welch_p": welch.p_value, "scipy_welch_p": float(ref.pvalue),
            "mw_p": mw.p_value, "scipy_mw_p": float(ref_mw.pvalue)}

# ---------------------- SMOKE ----------------------

def _near(a: float, b: float, tol: float) -> bool:
    """Bandingkan dua float dengan toleransi."""
    return abs(a - b) <= tol

def _mw_enum_ok() -> Tuple[bool, str]:
    """Validasi pmf eksak MW vs enumerasi brute-force seluruh susunan."""
    from itertools import combinations
    for n, m in ((3, 3), (4, 4), (5, 5)):
        dist: Dict[float, int] = {}
        for xpos in combinations(range(n + m), n):
            u = sum(p + 1 for p in xpos) - n * (n + 1) / 2
            dist[u] = dist.get(u, 0) + 1
        for u, cnt in dist.items():
            if abs(_mw_pmf(int(u), n, m) - cnt / sum(dist.values())) > 1e-12:
                return False, f"pmf MW beda dgn enumerasi (n={n},m={m},u={u})"
    return True, "pmf eksak == enumerasi C(n+m,n) utk (3,3),(4,4),(5,5)"

def _scipy_ok() -> Tuple[bool, str]:
    """Cross-check LAZY vs scipy bila tersedia; skip bila tidak ada."""
    try:
        res = scipy_crosscheck([1, 2, 3, 4, 5], [3, 4, 5, 6, 7])
    except ImportError:
        return True, "skip (scipy tidak terpasang — lazy import aman)"
    bad = [k for k, r in (("welch_t", "scipy_welch_t"), ("welch_p", "scipy_welch_p"),
                          ("mw_p", "scipy_mw_p")) if abs(res[k] - res[r]) > 1e-9]
    return (not bad, "cocok scipy hingga 1e-9" if not bad else f"beda: {bad}")

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    xr, yr = list(range(1, 11)), list(range(7, 21))  # contoh dokumentasi R
    w, pl = two_sample_t(xr, yr, welch=True), two_sample_t(xr, yr, welch=False)
    g, d = chi2_gof([55, 45]), chi2_gof([5, 8, 9, 8, 10, 20])
    c = chi2_independence([[30, 10], [20, 20]])
    r, reg = pearson_r([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]), \
        linear_regression([1, 2, 3, 4, 5], [1, 3, 2, 5, 4])
    ab = two_proportion_test(100, 1000, 130, 1000)
    r1 = mann_whitney_u([1, 2, 3], [4, 5, 6], method="exact")
    r2 = mann_whitney_u([1, 2, 3, 4, 5], [6, 7, 8, 9, 10], method="exact")
    r3 = mann_whitney_u([1, 2, 2, 3], [2, 3, 3, 4], method="normal")
    r4 = mann_whitney_u([2, 4, 6, 8, 10, 12], [1, 3, 5, 7, 9, 11], method="exact")
    z3 = (abs(r3.detail["u_x"] - r3.detail["mu_u"]) - 0.5) / math.sqrt(
        r3.detail["var_u"])
    lo, hi = ci95_mean([1, 2, 3, 4, 5])
    checks: List[Tuple[str, bool, str]] = [
        # nilai eksak stdlib & tabel kritikal buku teks
        ("stats_testing.special_functions",
         _near(t_sf_two(2.0, 8), 0.0805162, 1e-4)  # turunan eksak I_{2/3}(4,1/2)
         and all(0.0499 < t_sf_two(tc, df) < 0.0501  # tabel t dua sisi 0.05
                 for tc, df in [(2.7764451052, 4), (12.7062047364, 1),
                                (2.042272, 30)])
         and _near(t_sf_two(1.9599639845, 1_000_000), 0.05, 1e-3)  # -> normal
         and all(_near(chi2_sf(x, 1), math.erfc(math.sqrt(x / 2)), 1e-10)
                 for x in (1.0, 3.2, 6.635))  # chi2 df=1 eksak via erfc
         and all(_near(chi2_sf(x, 2), math.exp(-x / 2), 1e-12)  # df=2 eksak
                 for x in (5.0, 10.0))
         and _near(chi2_sf(9.487729, 4), 0.05, 1e-4)  # tabel chi2_{0.05,4}
         and _near(t_ppf(0.975, 4), 2.776445, 5e-3)
         and _near(t_ppf(0.975, 1), 12.706205, 1e-2)
         and _near(norm_ppf(0.975), 1.959964, 1e-5),
         "beta/gamma/t/chi2/kuantil cocok nilai eksak & tabel"),
        # R: t.test(1:10, c(7:20)) -> t=-5.4347, df=21.982, p=1.855e-05
        ("stats_testing.t_tests",
         _near(w.statistic, -5.4347, 1e-3) and _near(w.df, 21.982, 5e-3)
         and 1.80e-5 <= w.p_value <= 1.91e-5
         and _near(pl.statistic, -5.147293, 1e-4) and pl.df == 22  # manual
         and _near(one_sample_t([1, 2, 3, 4, 5], 3.0).p_value, 1.0, 1e-9)
         and _near(lo, 1.036753, 1e-4) and _near(hi, 4.963247, 1e-4),
         "Welch (contoh R) + pooled + one-sample + CI95 ok"),
        ("stats_testing.mann_whitney",
         r1.detail["u_x"] == 0.0 and _near(r1.p_value, 0.1, 1e-9)  # 2/C(6,3)
         and _near(r2.p_value, 2.0 / 252, 1e-9)  # 2/C(10,5)
         and _near(r3.detail["u_x"], 3.0, 1e-9)
         and _near(r3.detail["var_u"], 10.857142857, 1e-6)  # hitung manual
         and _near(r3.p_value, math.erfc(z3 / math.sqrt(2)), 1e-12)
         and _near(r4.detail["u_x"], 21.0, 1e-9)
         and _near(r4.p_value, 0.6991342, 1e-5),
         "U=0 (p=0.1) + tie (var=10.857) + U=21 (p=0.69913) ok"),
        ("stats_testing.mw_enumeration", *_mw_enum_ok()),
        ("stats_testing.chi_square",
         _near(g.statistic, 1.0, 1e-12) and _near(g.p_value, 0.3173105, 1e-5)
         and _near(d.statistic, 13.4, 1e-9) and _near(d.p_value, 0.0199052, 1e-5)
         and _near(c.statistic, 16.0 / 3.0, 1e-9)  # N(ad-bc)^2/(40*40*50*30)
         and _near(c.p_value, math.erfc(math.sqrt(c.statistic / 2)), 1e-10)
         and 0.020 < c.p_value < 0.022
         and chi2_independence([[30, 10], [20, 20]], yates=True).statistic
         < c.statistic,  # Yates mengecilkan statistik
         "GOF koin/dadu + kontingensi 16/3 + Yates cocok contoh teks"),
        # manual: r=0.8, slope=0.8, intercept=0.6, R^2=0.64, SE=0.3464102
        ("stats_testing.corr_regression",
         _near(r.statistic, 0.8, 1e-12) and 0.09 < r.p_value < 0.12
         and _near(reg.detail["slope"], 0.8, 1e-12)
         and _near(reg.detail["intercept"], 0.6, 1e-12)
         and _near(reg.detail["r2"], 0.64, 1e-12)
         and _near(reg.detail["se_slope"], 0.3464102, 1e-6)
         and _near(reg.statistic, 2.3094011, 1e-5)
         and linear_regression([1, 2, 3, 4, 5],
                               [2, 4, 6, 8, 10]).detail["r2"] > 1 - 1e-12,
         "Pearson r=0.8 & OLS (slope/SE/t/p) cocok manual"),
        ("stats_testing.ab_power",
         _near(abs(ab.statistic), 2.1027406, 1e-5)  # -0.03/0.0142692
         and _near(ab.p_value, math.erfc(abs(ab.statistic) / math.sqrt(2)),
                   1e-12)
         and 0.034 < ab.p_value < 0.037  # p ~ 0.0355
         and _near(two_proportion_power(0.2, 0.2, 1000), 0.05, 1e-9)  # =alpha
         and 197 <= required_n_per_group(0.10, 0.20, 0.80) <= 201,  # Fleiss
         "z A/B + power(p1=p2)=alpha + Fleiss n~199 ok"),
        ("stats_testing.multiple_testing",
         bonferroni([0.01, 0.02, 0.5, 0.6], 0.05)
         == ([True, False, False, False], 0.0125)
         and benjamini_hochberg([0.01, 0.02, 0.5, 0.6], 0.05)[0]
         == [True, True, False, False]
         and benjamini_hochberg([0.005, 0.01, 0.03, 0.04], 0.05)[0] == [True] * 4
         and benjamini_hochberg([0.001, 0.008, 0.021, 0.029, 0.206],
                                0.05)[0] == [True, True, True, True, False],
         "Bonferroni + BH step-up ok"),
        ("stats_testing.scipy_crosscheck", *_scipy_ok()),
    ]
    return checks
