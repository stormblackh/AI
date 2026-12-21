"""
Sintesis uji klinis & meta-analysis (forest plot).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.12: Clinical Trial & Meta-Analysis Forest-Plot
Synthesizer.

Bagian murni (stdlib saja):
- Studi 2x2 (event count) -> Odds Ratio / Risk Ratio + CI 95% (Woolf).
- Studi selisih rata-rata -> SMD Cohen's d + koreksi Hedges g + CI.
- Heterogenitas: statistik Q, derajat bebas, I^2.
- Pooled estimate: fixed-effect inverse variance + random-effects
  DerSimonian-Laird (tau^2 moment estimator).
- Forest plot: data siap-render + renderer SVG.
- Bias publikasi: fail-safe N (Rosenthal) + trim-and-fill ringan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

Z95 = 1.959963984540054


@dataclass
class Studi2x2:
    """Studi biner: tabel kontingensi 2x2 (peristiwa / total per lengan)."""
    nama: str
    event_obat: int
    total_obat: int
    event_kontrol: int
    total_kontrol: int


@dataclass
class StudiMean:
    """Studi kontinu: mean, SD, n tiap lengan."""
    nama: str
    mean_obat: float
    sd_obat: float
    n_obat: int
    mean_kontrol: float
    sd_kontrol: float
    n_kontrol: int


def analisis_2x2(s: Studi2x2, koreksi: float = 0.5) -> Dict[str, Any]:
    """Odds ratio + RR + CI 95% (log-OR Woolf dengan koreksi Haldane 0.5)."""
    a = s.event_obat + koreksi
    b = s.total_obat - s.event_obat + koreksi
    c = s.event_kontrol + koreksi
    d = s.total_kontrol - s.event_kontrol + koreksi
    ln_or = math.log((a * d) / (b * c))
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    orr = math.exp(ln_or)
    # risk ratio (pakai nilai asli, bukan terkoreksi)
    p1 = s.event_obat / s.total_obat if s.total_obat else 0.0
    p2 = s.event_kontrol / s.total_kontrol if s.total_kontrol else 0.0
    rr = (p1 / p2) if p2 else float("inf")
    return {
        "nama": s.nama, "ukuran_efek": "OR",
        "estimasi": round(orr, 4),
        "ci_bawah": round(math.exp(ln_or - Z95 * se), 4),
        "ci_atas": round(math.exp(ln_or + Z95 * se), 4),
        "log_estimasi": ln_or, "se": se,
        "bobot_ie": 1.0 / (se * se),  # bobot inverse-variance
        "rr": round(rr, 4) if rr != float("inf") else None,
    }


def analisis_mean(s: StudiMean) -> Dict[str, Any]:
    """Standardized mean difference: Cohen's d + Hedges g + CI 95%."""
    n1, n2 = s.n_obat, s.n_kontrol
    # pooled SD
    sp2 = ((n1 - 1) * s.sd_obat ** 2 + (n2 - 1) * s.sd_kontrol ** 2) / (n1 + n2 - 2)
    sp = math.sqrt(sp2)
    d = (s.mean_obat - s.mean_kontrol) / sp
    # koreksi Hedges (bias kecil sampel)
    df = n1 + n2 - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    g = j * d
    se = math.sqrt((n1 + n2) / (n1 * n2) + g * g / (2.0 * (n1 + n2 - 2)))
    return {
        "nama": s.nama, "ukuran_efek": "SMD (Hedges g)",
        "estimasi": round(g, 4),
        "ci_bawah": round(g - Z95 * se, 4),
        "ci_atas": round(g + Z95 * se, 4),
        "log_estimasi": g, "se": se,
        "bobot_ie": 1.0 / (se * se),
        "cohen_d": round(d, 4),
    }


# ------------------------------------------------------ pooled & heterogen
def heterogenitas(studi: List[Dict[str, Any]]) -> Dict[str, float]:
    """Statistik Q (Cochran), df, I^2, dan tau^2 DerSimonian-Laird."""
    if len(studi) < 2:
        return {"q": 0.0, "df": 0, "i2": 0.0, "tau2": 0.0}
    jumlah_w = sum(s["bobot_ie"] for s in studi)
    theta_fe = sum(s["bobot_ie"] * s["log_estimasi"] for s in studi) / jumlah_w
    q = sum(s["bobot_ie"] * (s["log_estimasi"] - theta_fe) ** 2 for s in studi)
    df = len(studi) - 1
    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 else 0.0
    # DerSimonian-Laird: tau^2 = (Q - df) / C, C = sum w - sum w^2 / sum w
    c = jumlah_w - sum(s["bobot_ie"] ** 2 for s in studi) / jumlah_w
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    return {"q": round(q, 4), "df": df, "i2": round(i2, 2),
            "tau2": round(tau2, 6)}


def pool_inverse_variance(studi: List[Dict[str, Any]],
                          acak: bool = False) -> Dict[str, Any]:
    """Gabungkan efek: fixed-effect, atau random-effects (DerSimonian-Laird).

    Estimasi dihitung pada skala log (studi OR) / asli (SMD); bila seluruh
    studi bertipe OR, hasil dikonversi balik ke skala OR untuk pelaporan.
    """
    hetero = heterogenitas(studi)
    tau2 = hetero["tau2"] if acak else 0.0
    bobot = [1.0 / (s["se"] ** 2 + tau2) for s in studi]
    theta = sum(w * s["log_estimasi"] for w, s in zip(bobot, studi)) / sum(bobot)
    se_pool = 1.0 / math.sqrt(sum(bobot))
    skala_or = semua_or(studi)
    def laporkan(v: float) -> float:
        return round(math.exp(v), 4) if skala_or else round(v, 4)
    return {
        "model": "random-effects (DL)" if acak else "fixed-effect",
        "estimasi": laporkan(theta), "se": round(se_pool, 4),
        "ci_bawah": laporkan(theta - Z95 * se_pool),
        "ci_atas": laporkan(theta + Z95 * se_pool),
        "z": round(theta / se_pool, 4),
        "p_value_aprox": round(2.0 * (1.0 - _norm_cdf(abs(theta / se_pool))), 6),
        "heterogenitas": hetero,
    }


def semua_or(studi: List[Dict[str, Any]]) -> bool:
    """True bila seluruh studi memakai ukuran efek OR (skala log)."""
    return bool(studi) and all(s.get("ukuran_efek") == "OR" for s in studi)


def _norm_cdf(x: float) -> float:
    """CDF normal standar (aproksimasi erf)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ------------------------------------------------------------- bias publikasi
def fail_safe_n(studi: List[Dict[str, Any]], alpha: float = 0.05) -> int:
    """Fail-safe N Rosenthal: jumlah studi nol yg dibutuhkan agar p > alpha.

    Menggunakan jumlah Z berarah (nilai mutlak) — arah efek konsisten.
    """
    z_alpha = 1.959963984540054 if alpha == 0.05 else 1.6449
    jumlah_z = abs(sum(s["log_estimasi"] / s["se"] for s in studi))
    k = len(studi)
    if jumlah_z <= 0:
        return 0
    n_fs = (jumlah_z ** 2 / z_alpha ** 2) - k
    return max(0, int(round(n_fs)))


def trim_fill_lite(studi: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Trim-and-fill ringan: bandingkan mean-rank efek kanan vs kiri.

    Aproksimasi: jika median efek positif namun ada asimetri (studi kecil
    jauh di bawah), estimasi jumlah studi 'hilang' = selisih jumlah sisi.
    """
    efek = sorted(s["log_estimasi"] for s in studi)
    n = len(efek)
    if n < 3:
        return {"asimetri": False, "perkiraan_hilang": 0}
    tengah = efek[n // 2]
    bawah = sum(1 for e in efek if e < tengah)
    atas = sum(1 for e in efek if e > tengah)
    # asimetri kasar: median jauh dari 0 namun banyak efek kecil bertumpuk
    hilang = max(0, atas - bawah) if tengah > 0 else max(0, bawah - atas)
    return {"asimetri": abs(atas - bawah) >= 2, "perkiraan_hilang": hilang,
            "median": round(tengah, 4)}


# ------------------------------------------------------------- forest plot
def data_forest(studi: List[Dict[str, Any]], pooled: Optional[Dict[str, Any]] = None
                ) -> List[Dict[str, Any]]:
    """Baris data forest plot (siap render tabel)."""
    baris = []
    for s in studi:
        baris.append({
            "nama": s["nama"], "estimasi": s["estimasi"],
            "bawah": s["ci_bawah"], "atas": s["ci_atas"],
            "bobot": round(100.0 * s["bobot_ie"] / sum(x["bobot_ie"] for x in studi), 1),
        })
    if pooled:
        baris.append({"nama": f"Total ({pooled['model']})",
                      "estimasi": pooled["estimasi"],
                      "bawah": pooled["ci_bawah"], "atas": pooled["ci_atas"],
                      "bobot": 100.0})
    return baris


def svg_forest(baris: List[Dict[str, Any]], label_ukuran: str = "OR",
               lebar: int = 640) -> str:
    """Renderer forest plot SVG (garis CI + kotak estimasi tiap studi)."""
    tinggi = 60 + 34 * len(baris)
    nilai = [b["estimasi"] for b in baris] + [b["bawah"] for b in baris] + \
            [b["atas"] for b in baris]
    lo = min(v for v in nilai if v is not None)
    hi = max(v for v in nilai if v is not None)
    if lo <= 0:
        # skala linear diperluas sedikit; pastikan mencakup 1.0 (OR) / 0 (SMD)
        lo = min(lo, 0.0 if label_ukuran == "SMD" else 1.0) * 1.05
        hi = max(hi, 1.0) * 1.05
    x0, w = 200.0, float(lebar - 260)
    y = 30.0

    def px(v: float) -> float:
        return x0 + w * (v - lo) / (hi - lo)

    bag: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{lebar}" '
        f'height="{tinggi}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{px(1.0 if label_ukuran != "SMD" else 0.0)}" y1="20" '
        f'x2="{px(1.0 if label_ukuran != "SMD" else 0.0)}" y2="{tinggi - 24}" '
        'stroke="#999" stroke-dasharray="4 3"/>',
        f'<text x="8" y="18" font-size="12" font-family="sans-serif">'
        f'Forest plot ({label_ukuran})</text>',
    ]
    for i, b in enumerate(baris):
        cy = y + i * 34 + 8
        kotak = b["nama"].startswith("Total")
        warna = "#111" if kotak else "#2a7de1"
        bag.append(f'<text x="8" y="{cy + 4}" font-size="11" '
                   f'font-family="sans-serif">{b["nama"][:24]}</text>')
        bag.append(f'<line x1="{px(b["bawah"])}" y1="{cy}" '
                   f'x2="{px(b["atas"])}" y2="{cy}" stroke="{warna}"/>')
        bag.append(f'<rect x="{px(b["estimasi"]) - 4}" y="{cy - 4}" width="8" '
                   f'height="8" fill="{warna}"/>')
        bag.append(f'<text x="{lebar - 150}" y="{cy + 4}" font-size="11" '
                   f'font-family="sans-serif">{b["estimasi"]:.2f} '
                   f'[{b["bawah"]:.2f}, {b["atas"]:.2f}]</text>')
    bag.append("</svg>")
    return "\n".join(bag)


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul meta_analysis (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    STUDI = [
        Studi2x2("Alpha", 15, 100, 30, 100),
        Studi2x2("Beta", 10, 80, 22, 80),
        Studi2x2("Gamma", 25, 150, 45, 150),
    ]

    def _t1():
        a = analisis_2x2(Studi2x2("uji", 15, 100, 30, 100))
        # OR = (15*70)/(85*30) = 1050/2550 = 0.4118
        ok = abs(a["estimasi"] - 0.4118) < 0.01 and a["ci_bawah"] < a["estimasi"] < a["ci_atas"]
        return ok, f"OR={a['estimasi']}, CI=[{a['ci_bawah']}, {a['ci_atas']}]"
    tambah("meta.or_2x2", _t1)

    def _t2():
        m = analisis_mean(StudiMean("m", 10.0, 3.0, 40, 8.0, 3.0, 40))
        # d = 2/3 = 0.667; g sedikit lebih kecil
        ok = abs(m["cohen_d"] - 2.0 / 3.0) < 0.01 and 0 < m["estimasi"] < m["cohen_d"]
        return ok, f"d={m['cohen_d']}, g={m['estimasi']}, CI=[{m['ci_bawah']}, {m['ci_atas']}]"
    tambah("meta.smd_hedges", _t2)

    def _t3():
        st = [analisis_2x2(s) for s in STUDI]
        h = heterogenitas(st)
        return h["df"] == 2 and 0.0 <= h["i2"] <= 100.0 and h["q"] > 0, h
    tambah("meta.heterogenitas", _t3)

    def _t4():
        st = [analisis_2x2(s) for s in STUDI]
        fe = pool_inverse_variance(st, acak=False)
        re = pool_inverse_variance(st, acak=True)
        ok = (fe["model"].startswith("fixed") and re["model"].startswith("random")
              and fe["ci_bawah"] < fe["estimasi"] < fe["ci_atas"])
        # efek protektif: OR pooled < 1 (dikonversi balik dari skala log)
        ok = ok and 0 < fe["estimasi"] < 1.0
        return ok, f"FE OR={fe['estimasi']}, RE OR={re['estimasi']}, I2={fe['heterogenitas']['i2']}%"
    tambah("meta.pooling", _t4)

    def _t5():
        st = [analisis_2x2(s) for s in STUDI]
        n = fail_safe_n(st)
        # tiga studi protektif konsisten -> fail-safe N positif (efek kokoh)
        return n > 0, f"fail-safe N={n}"
    tambah("meta.fail_safe_n", _t5)

    def _t6():
        st = [analisis_2x2(s) for s in STUDI]
        pooled = pool_inverse_variance(st, acak=True)
        baris = data_forest(st, pooled)
        svg = svg_forest(baris)
        ok = (len(baris) == 4 and baris[-1]["nama"].startswith("Total")
              and svg.startswith("<svg") and "forest" not in svg[:5])
        return ok, f"{len(baris)} baris, svg={len(svg)} byte"
    tambah("meta.forest_plot", _t6)
    return hasil
