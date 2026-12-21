"""
Model epidemiologi kompartemen & ekologi (SIR/SEIR/SEIRS, Lotka-Volterra).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.8: Epidemiological & Compartment Differential Modeling
(SIR/SEIR).

- Integrator Runge-Kutta orde 4 (RK4) murni Python; konservasi total populasi
  terjaga eksak (turunan kompartemen saling menghapus).
- R0 = beta/gamma (SIR) atau beta*sigma/((sigma+gamma)*gamma) skala SEIRS.
- Vaksinasi (S->R dengan laju nu) dan paksaan musiman beta(t).
- Grid skenario, statistik puncak (nilai & waktu), ekspor data plot SVG.
- Ekologi: Lotka-Volterra predator-prey via RK4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

Arr = List[float]


def rk4(f: Callable[[float, Arr], Arr], y0: Arr, t0: float, t1: float,
        h: float, catat_setiap: int = 1
        ) -> Tuple[List[float], List[Arr]]:
    """Integrator Runge-Kutta orde 4 klasik.

    f(t, y) -> dy/dt. Return (daftar_waktu, daftar_keadaan) — keadaan awal
    dicatat sebagai elemen pertama.
    """
    if h <= 0:
        raise ValueError("Langkah h harus > 0")
    t = t0
    y = list(y0)
    waktu: List[float] = [t]
    keadaan: List[Arr] = [list(y)]
    langkah = 0
    while t < t1 - 1e-12:
        h_eff = min(h, t1 - t)
        k1 = f(t, y)
        y2 = [y[i] + 0.5 * h_eff * k1[i] for i in range(len(y))]
        k2 = f(t + 0.5 * h_eff, y2)
        y3 = [y[i] + 0.5 * h_eff * k2[i] for i in range(len(y))]
        k3 = f(t + 0.5 * h_eff, y3)
        y4 = [y[i] + h_eff * k3[i] for i in range(len(y))]
        k4 = f(t + h_eff, y4)
        y = [y[i] + (h_eff / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
             for i in range(len(y))]
        t += h_eff
        langkah += 1
        if langkah % catat_setiap == 0:
            waktu.append(t)
            keadaan.append(list(y))
    return waktu, keadaan


# ------------------------------------------------------------------- SIR
@dataclass
class ParameterSIR:
    """Parameter model SIR (+ vaksinasi & paksaan musiman opsional)."""
    beta: float = 0.4          # laju transmisi (/hari)
    gamma: float = 0.1         # laju pemulihan (/hari)
    nu: float = 0.0            # laju vaksinasi S->R (/hari)
    amplitudo_musim: float = 0.0  # amplitudo paksaan musiman
    periode_musim: float = 365.0  # hari


def r0_sir(p: ParameterSIR, proporsi_rentan: float = 1.0) -> float:
    """Angka reproduksi dasar SIR: R0 = beta*proporsi_rentan/gamma."""
    return p.beta * proporsi_rentan / p.gamma


def _beta_musiman(t: float, p: ParameterSIR) -> float:
    """beta(t) = beta * (1 + a*cos(2*pi*t/T)) — paksaan musiman."""
    if p.amplitudo_musim == 0.0:
        return p.beta
    return p.beta * (1.0 + p.amplitudo_musim * math.cos(2 * math.pi * t / p.periode_musim))


def jalankan_sir(s0: float, i0: float, r0v: float, p: ParameterSIR,
                 hari: int = 160, h: float = 0.25
                 ) -> Dict[str, List[float]]:
    """Simulasi SIR dengan RK4. Return kurva S/I/R plus total (konservasi)."""

    def f(t: float, y: Arr) -> Arr:
        s, i, r = y
        n = s + i + r
        b = _beta_musiman(t, p)
        ds = -b * s * i / n - p.nu * s
        di = b * s * i / n - p.gamma * i
        dr = p.gamma * i + p.nu * s
        return [ds, di, dr]

    waktu, keadaan = rk4(f, [s0, i0, r0v], 0.0, float(hari), h, catat_setiap=max(1, int(1 / h)))
    return {
        "t": waktu,
        "S": [y[0] for y in keadaan],
        "I": [y[1] for y in keadaan],
        "R": [y[2] for y in keadaan],
        "total": [sum(y) for y in keadaan],
    }


# ------------------------------------------------------------------ SEIR/SEIRS
@dataclass
class ParameterSEIR:
    """Parameter SEIR/SEIRS (waning immunity omega: R->S)."""
    beta: float = 0.5
    sigma: float = 0.2     # laju E -> I (1/masa inkubasi)
    gamma: float = 0.1     # laju I -> R
    omega: float = 0.0     # laju waning R -> S (SEIRS bila > 0)
    nu: float = 0.0        # vaksinasi S -> R
    amplitudo_musim: float = 0.0
    periode_musim: float = 365.0


def r0_seir(p: ParameterSEIR) -> float:
    """R0 SEIR/SEIRS lewat matriks generasi berikutnya (next-generation).

    Untuk SEIR tanpa demografi (transmisi hanya dari I), R0 = beta/gamma;
    masa inkubasi sigma hanya menggeser waktu puncak, bukan R0.
    """
    return p.beta / p.gamma


def jalankan_seir(s0: float, e0: float, i0: float, r0v: float,
                  p: ParameterSEIR, hari: int = 200, h: float = 0.25
                  ) -> Dict[str, List[float]]:
    """Simulasi SEIR/SEIRS dengan RK4 (konservasi N terjaga eksak)."""

    def f(t: float, y: Arr) -> Arr:
        s, e, i, r = y
        n = s + e + i + r
        b = p.beta
        if p.amplitudo_musim:
            b = p.beta * (1 + p.amplitudo_musim * math.cos(2 * math.pi * t / p.periode_musim))
        ds = -b * s * i / n - p.nu * s + p.omega * r
        de = b * s * i / n - p.sigma * e
        di = p.sigma * e - p.gamma * i
        dr = p.gamma * i + p.nu * s - p.omega * r
        return [ds, de, di, dr]

    waktu, keadaan = rk4(f, [s0, e0, i0, r0v], 0.0, float(hari), h,
                         catat_setiap=max(1, int(1 / h)))
    return {
        "t": waktu,
        "S": [y[0] for y in keadaan],
        "E": [y[1] for y in keadaan],
        "I": [y[2] for y in keadaan],
        "R": [y[3] for y in keadaan],
        "total": [sum(y) for y in keadaan],
    }


# ------------------------------------------------------- statistik & skenario
def statistik_puncak(kurva: Dict[str, List[float]], kolom: str = "I"
                     ) -> Dict[str, float]:
    """Nilai puncak & waktu ke puncak (hari) dari suatu kolom kurva."""
    data = kurva[kolom]
    t = kurva["t"]
    idx = max(range(len(data)), key=lambda k: data[k])
    return {"puncak": round(data[idx], 6), "waktu_puncak": round(t[idx], 3),
            "akhir": round(data[-1], 6), "maks_indeks": idx}


def grid_skenario(s0: float, i0: float, r0v: float,
                  beta_daftar: List[float], gamma_daftar: List[float],
                  hari: int = 120, h: float = 0.5
                  ) -> List[Dict[str, Any]]:
    """Jalankan grid skenario beta x gamma; setiap baris berisi statistik."""
    baris: List[Dict[str, Any]] = []
    for b in beta_daftar:
        for g in gamma_daftar:
            p = ParameterSIR(beta=b, gamma=g)
            kurva = jalankan_sir(s0, i0, r0v, p, hari=hari, h=h)
            st = statistik_puncak(kurva, "I")
            baris.append({
                "beta": b, "gamma": g, "r0": round(r0_sir(p), 3),
                "puncak_I": st["puncak"], "waktu_puncak": st["waktu_puncak"],
                "R_akhir": round(kurva["R"][-1], 3),
            })
    baris.sort(key=lambda r: -r["puncak_I"])
    return baris


# ------------------------------------------------------------- SVG ekspor
def svg_kurva(kurva: Dict[str, List[float]], kolom: List[str],
              lebar: int = 480, tinggi: int = 320) -> str:
    """Render polyline kurva ke SVG (sumbu + grid ringan)."""
    warna = {"S": "#2a7de1", "I": "#d43a3a", "R": "#2aa146", "E": "#e08b1e"}
    t = kurva["t"]
    t_max = max(t) or 1.0
    y_maks = max(max(kurva[k]) for k in kolom) or 1.0
    x0, y0, w, hh = 48.0, 24.0, lebar - 64.0, tinggi - 56.0

    def px(tv: float) -> float:
        return x0 + w * tv / t_max

    def py(v: float) -> float:
        return y0 + hh * (1.0 - v / y_maks)

    bag: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{lebar}" height="{tinggi}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + hh}" stroke="#333"/>',
        f'<line x1="{x0}" y1="{y0 + hh}" x2="{x0 + w}" y2="{y0 + hh}" stroke="#333"/>',
        f'<text x="6" y="{y0 + 12}" font-size="11" font-family="sans-serif">'
        f'{y_maks:.0f}</text>',
    ]
    for k in kolom:
        titik = " ".join(f"{px(tv):.1f},{py(v):.1f}" for tv, v in zip(t, kurva[k]))
        bag.append(f'<polyline points="{titik}" fill="none" stroke="{warna.get(k, "#666")}" '
                   'stroke-width="2"/>')
    bag.append(f'<text x="{x0}" y="{y0 + hh + 18}" font-size="11" '
               f'font-family="sans-serif">hari 0..{t_max:.0f}</text>')
    bag.append("</svg>")
    return "\n".join(bag)


# ------------------------------------------------------------ Lotka-Volterra
def lotka_volterra(x0: float, y0_prey: float, alpha: float, beta: float,
                   delta: float, gamma: float, hari: int = 50, h: float = 0.05
                   ) -> Dict[str, List[float]]:
    """Predator-prey Lotka-Volterra: dx/dt = a*x - b*x*y; dy/dt = d*x*y - g*y."""

    def f(_t: float, y: Arr) -> Arr:
        x, ypred = y
        return [alpha * x - beta * x * ypred, delta * x * ypred - gamma * ypred]

    waktu, keadaan = rk4(f, [x0, y0_prey], 0.0, float(hari), h, catat_setiap=20)
    return {"t": waktu, "prey": [y[0] for y in keadaan],
            "predator": [y[1] for y in keadaan]}


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul models (murni, tanpa pihak ketiga)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        # SIR: konservasi total populasi eksak (RK4, turunan saling menghapus)
        p = ParameterSIR(beta=0.4, gamma=0.1)
        kurva = jalankan_sir(990.0, 10.0, 0.0, p, hari=120)
        total = kurva["total"]
        deviasi = max(abs(v - total[0]) for v in total)
        return deviasi < 1e-6, f"deviasi maks N={deviasi:.2e}"
    tambah("models.sir_konservasi", _t1)

    def _t2():
        p = ParameterSIR(beta=0.4, gamma=0.1)
        return abs(r0_sir(p) - 4.0) < 1e-9, f"R0={r0_sir(p)}"
    tambah("models.r0", _t2)

    def _t3():
        # tanpa epidemik (R0<1) infeksi menurun monoton
        p = ParameterSIR(beta=0.05, gamma=0.2)
        kurva = jalankan_sir(990.0, 10.0, 0.0, p, hari=60)
        return kurva["I"][-1] < kurva["I"][0] and max(kurva["I"]) == kurva["I"][0], \
            f"I0={kurva['I'][0]:.1f} -> Iakhir={kurva['I'][-1]:.3f}"
    tambah("models.sir_subkritis", _t3)

    def _t4():
        p = ParameterSEIR(beta=0.5, sigma=0.2, gamma=0.1)
        kurva = jalankan_seir(980.0, 20.0, 0.0, 0.0, p, hari=150)
        st = statistik_puncak(kurva, "I")
        total = kurva["total"]
        deviasi = max(abs(v - total[0]) for v in total)
        return deviasi < 1e-6 and st["puncak"] > 50, \
            f"deviasi N={deviasi:.2e}, puncak I={st['puncak']:.1f} @ t={st['waktu_puncak']}"
    tambah("models.seir_rk4", _t4)

    def _t5():
        # SEIRS: waning immunity membuat R akhir < total
        p = ParameterSEIR(beta=0.5, sigma=0.2, gamma=0.1, omega=0.02)
        kurva = jalankan_seir(980.0, 20.0, 0.0, 0.0, p, hari=600)
        deviasi = max(abs(v - kurva["total"][0]) for v in kurva["total"])
        return deviasi < 1e-6 and kurva["S"][-1] > 1.0, \
            f"S_akhir={kurva['S'][-1]:.1f} (imunitas memudar)"
    tambah("models.seirs", _t5)

    def _t6():
        grid = grid_skenario(990.0, 10.0, 0.0, [0.2, 0.4], [0.05, 0.1], hari=90)
        ok = len(grid) == 4 and grid[0]["puncak_I"] >= grid[-1]["puncak_I"]
        return ok, f"top: beta={grid[0]['beta']}, gamma={grid[0]['gamma']}, "
    tambah("models.grid_skenario", _t6)

    def _t7():
        kurva = jalankan_sir(990.0, 10.0, 0.0, ParameterSIR(), hari=60)
        svg = svg_kurva(kurva, ["S", "I", "R"])
        return svg.startswith("<svg") and 'stroke="#d43a3a"' in svg, f"svg={len(svg)} byte"
    tambah("models.svg", _t7)

    def _t8():
        lv = lotka_volterra(10.0, 5.0, alpha=1.1, beta=0.4, delta=0.1, gamma=0.4,
                            hari=40)
        # osilasi terkonservasi: semua nilai positif & melintasi nilai awal
        ok = (min(lv["prey"]) > 0 and min(lv["predator"]) > 0
              and min(lv["prey"]) < 10.0 < max(lv["prey"])
              and min(lv["predator"]) < 5.0 < max(lv["predator"]))
        return ok, f"prey [{min(lv['prey']):.2f}..{max(lv['prey']):.2f}] positif"
    tambah("models.lotka_volterra", _t8)
    return hasil
