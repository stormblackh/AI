"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.14: Differential Equation Phase-Portrait Visualizer.

Visualisasi potret fase sistem ODE, murni Python:
- Integrator RK4 untuk sistem 1D/2D (langkah adaptif tidak diperlukan; h tetap).
- Klasifikasi stabilitas titik ekuilibrium via nilai eigen Jacobian 2x2 (rumus kuadratik
  kompleks murni): saddle / node stabil-tidak stabil / spiral / pusat (center).
- Jacobian numerik (selisih pusat), nullcline (kisi titik mendekati nol komponen medan),
  keluarga trajektori dari kondisi awal.
- Ekspor SVG (panah medan vektor + nullcline + trajektori) dan data streamplot (JSON-ready).
"""

from __future__ import annotations

import cmath
import math
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["rk4_step", "integrate", "eigenvalues_2x2", "jacobian_2x2", "classify_fixed_point",
           "classify_system", "nullclines", "vector_field", "trajectories", "phase_svg",
           "streamplot_data", "svg_write_file"]

Field = Callable[[float, List[float]], List[float]]


def rk4_step(f: Field, t: float, y: List[float], h: float) -> List[float]:
    """Satu langkah Runge-Kutta orde 4 untuk sistem dy/dt = f(t, y)."""
    n = len(y)
    k1 = f(t, y)
    k2 = f(t + h / 2, [y[i] + h / 2 * k1[i] for i in range(n)])
    k3 = f(t + h / 2, [y[i] + h / 2 * k2[i] for i in range(n)])
    k4 = f(t + h, [y[i] + h * k3[i] for i in range(n)])
    return [y[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(n)]


def integrate(f: Field, y0: Sequence[float], t0: float, t1: float,
              h: float = 0.01) -> List[Tuple[float, List[float]]]:
    """Integrasi dari t0 ke t1 (kumpulan (t, y) tiap langkah)."""
    y = list(map(float, y0))
    t, out = t0, [(t0, list(y))]
    n = max(1, int(round((t1 - t0) / h)))
    hh = (t1 - t0) / n
    for _ in range(n):
        y = rk4_step(f, t, y, hh)
        t += hh
        out.append((t, list(y)))
    return out


def eigenvalues_2x2(a: float, b: float, c: float, d: float) -> Tuple[complex, complex]:
    """Nilai eigen matriks 2x2 via rumus kuadratik (cmath; mungkin kompleks)."""
    tr, det = a + d, a * d - b * c
    disc = cmath.sqrt(tr * tr - 4 * det)
    return (tr + disc) / 2, (tr - disc) / 2


def jacobian_2x2(f: Field, x: float, y: float, eps: float = 1e-6) -> List[List[float]]:
    """Jacobians numerik selisih pusat dari medan 2D pada titik (x, y)."""
    fx0 = f(0.0, [x, y])
    fx1 = f(0.0, [x + eps, y])
    fy1 = f(0.0, [x, y + eps])
    return [[(fx1[0] - fx0[0]) / eps, (fy1[0] - fx0[0]) / eps],
            [(fx1[1] - fx0[1]) / eps, (fy1[1] - fx0[1]) / eps]]


def classify_fixed_point(a: float, b: float, c: float, d: float) -> Dict[str, Any]:
    """Klasifikasi titik tetah dari Jacobian [[a,b],[c,d]] (trace-determinant + eigen)."""
    tr, det = a + d, a * d - b * c
    eig = eigenvalues_2x2(a, b, c, d)
    if det < 0:
        kind = "saddle (tak stabil)"
    elif det == 0:
        kind = "degenerat (garis ekuilibrium)"
    elif tr == 0:
        kind = "pusat / center (kritis, non-hiperbolik)"
    else:
        disc = tr * tr - 4 * det
        stable = "stabil" if tr < 0 else "tak stabil"
        kind = ("node " if disc > 0 else "spiral ") + stable
    return {"trace": tr, "det": det, "eig": eig, "type": kind,
            "stable": det > 0 and tr < 0}


def classify_system(f: Field, point: Tuple[float, float] = (0.0, 0.0)) -> Dict[str, Any]:
    """Klasifikasi ekuilibrium sistem otonom 2D pada `point` (Jacobian numerik)."""
    J = jacobian_2x2(f, point[0], point[1])
    out = classify_fixed_point(J[0][0], J[0][1], J[1][0], J[1][1])
    out["jacobian"] = J
    return out


def vector_field(f: Field, xlim: Tuple[float, float], ylim: Tuple[float, float],
                 n: int = 9) -> List[Tuple[float, float, float, float]]:
    """Sampel medan vektor pada kisi n x n: (x, y, dx, dy)."""
    out = []
    for i in range(n):
        x = xlim[0] + (xlim[1] - xlim[0]) * i / (n - 1)
        for j in range(n):
            y = ylim[0] + (ylim[1] - ylim[0]) * j / (n - 1)
            d = f(0.0, [x, y])
            out.append((x, y, d[0], d[1]))
    return out


def nullclines(f: Field, xlim: Tuple[float, float], ylim: Tuple[float, float],
               n: int = 41, tol: float = 0.05) -> Dict[str, List[Tuple[float, float]]]:
    """Titik nullcline: kisi dengan |dx| < tol (x-nullcline) atau |dy| < tol (y-nullcline)."""
    nx: List[Tuple[float, float]] = []
    ny: List[Tuple[float, float]] = []
    for i in range(n):
        x = xlim[0] + (xlim[1] - xlim[0]) * i / (n - 1)
        for j in range(n):
            y = ylim[0] + (ylim[1] - ylim[0]) * j / (n - 1)
            d = f(0.0, [x, y])
            if abs(d[0]) < tol:
                nx.append((x, y))
            if abs(d[1]) < tol:
                ny.append((x, y))
    return {"x_nullcline": nx, "y_nullcline": ny}


def trajectories(f: Field, starts: Sequence[Sequence[float]], t_end: float,
                 h: float = 0.02) -> List[List[Tuple[float, List[float]]]]:
    """Keluarga trajektori dari daftar kondisi awal."""
    return [integrate(f, s, 0.0, t_end, h) for s in starts]


def phase_svg(f: Field, xlim: Tuple[float, float] = (-3, 3), ylim: Tuple[float, float] = (-3, 3),
              grid: int = 9, starts: Optional[Sequence[Sequence[float]]] = None,
              t_end: float = 6.0, width: int = 560, height: int = 560,
              pad: int = 20) -> str:
    """Diagram potret fase SVG: panah medan + nullcline + trajektori."""
    starts = list(starts or [(0.5, 0.5), (-1.5, 1.0), (2.0, -2.0)])
    vf = vector_field(f, xlim, ylim, grid)
    nc = nullclines(f, xlim, ylim, n=25, tol=0.08)
    trs = trajectories(f, starts, t_end)

    def M(x: float, y: float) -> Tuple[float, float]:
        sx = (width - 2 * pad) / (xlim[1] - xlim[0])
        sy = (height - 2 * pad) / (ylim[1] - ylim[0])
        return (pad + (x - xlim[0]) * sx, height - pad - (y - ylim[0]) * sy)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">', "<title>Potret Fase</title>",
           f'<rect width="{width}" height="{height}" fill="white"/>']
    # sumbu
    (x0p, y0p) = M(0, 0)
    out.append(f'<line x1="{pad}" y1="{y0p:.1f}" x2="{width - pad}" y2="{y0p:.1f}" stroke="#999"/>')
    out.append(f'<line x1="{x0p:.1f}" y1="{pad}" x2="{x0p:.1f}" y2="{height - pad}" stroke="#999"/>')
    # nullcline (titik kecil)
    for pts, col in ((nc["x_nullcline"], "#f39c12"), (nc["y_nullcline"], "#8e44ad")):
        for x, y in pts:
            px, py = M(x, y)
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.4" fill="{col}"/>')
    # trajektori
    for k, tr in enumerate(trs):
        d = " ".join(f"{M(x, y)[0]:.1f},{M(x, y)[1]:.1f}" for x, y in
                     ((p[1][0], p[1][1]) for p in tr))
        out.append(f'<polyline points="{d}" fill="none" stroke="#2980b9" stroke-width="1.4" '
                   f'opacity="0.85"/>')
    # panah medan vektor
    for x, y, dx, dy in vf:
        px, py = M(x, y)
        norm = math.hypot(dx, dy) or 1.0
        ux, uy = dx / norm, dy / norm
        ln = 9.0
        ex, ey = px + ux * ln, py - uy * ln  # sumbu y SVG terbalik
        out.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                   f'stroke="#c0392b" stroke-width="1.2"/>')
        ang = math.atan2(-(uy), ux)
        for da in (2.6, -2.6):
            hx = ex + 4 * math.cos(ang + da)
            hy = ey + 4 * math.sin(ang + da)
            out.append(f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" '
                       f'stroke="#c0392b" stroke-width="1.2"/>')
    out.append("</svg>")
    return "\n".join(out)


def streamplot_data(f: Field, xlim: Tuple[float, float], ylim: Tuple[float, float],
                    n: int = 15) -> Dict[str, List[List[float]]]:
    """Data kisi siap matplotlib.pyplot.streamplot: X, Y, U, V (list 2D)."""
    xs = [xlim[0] + (xlim[1] - xlim[0]) * i / (n - 1) for i in range(n)]
    ys = [ylim[0] + (ylim[1] - ylim[0]) * j / (n - 1) for j in range(n)]
    U = [[0.0] * n for _ in range(n)]
    V = [[0.0] * n for _ in range(n)]
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            d = f(0.0, [x, y])
            U[j][i], V[j][i] = d[0], d[1]
    return {"X": [xs] * n, "Y": [list(ys)] * n, "U": U, "V": V}


def svg_write_file(svg: str, path: Optional[str] = None) -> str:
    """Tulis SVG ke berkas (default tempfile)."""
    if path is None:
        fd, path = tempfile.mkstemp(suffix=".svg", prefix="fase_")
        with open(fd, "w", encoding="utf-8") as fh:
            fh.write(svg)
    else:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(svg)
    return path


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, tanpa dependensi)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    # RK4 presisi: y' = -y, y(0)=1 -> y(1) = e^-1
    f1: Field = lambda t, y: [-y[0]]
    sol = integrate(f1, [1.0], 0.0, 1.0, 1e-3)
    err = abs(sol[-1][1][0] - math.exp(-1.0))
    chk("ode.rk4_decay", err < 1e-9, f"y(1)={sol[-1][1][0]:.10f} vs e^-1 err={err:.2e}")
    # Osilator harmonik: kembali ke titik awal setelah 2*pi
    f2: Field = lambda t, y: [-y[1], y[0]]
    sol2 = integrate(f2, [1.0, 0.0], 0.0, 2 * math.pi, 1e-3)
    d = math.hypot(sol2[-1][1][0] - 1.0, sol2[-1][1][1] - 0.0)
    chk("ode.rk4_oscillator", d < 1e-6, f"simpangan setelah 2*pi: {d:.2e}")
    # Klasifikasi stabilitas (matriks diketahui)
    c1 = classify_fixed_point(0, 1, -1, 0)      # pusat
    c2 = classify_fixed_point(-2, 0, 0, -3)     # node stabil
    c3 = classify_fixed_point(1, 2, 2, 1)       # saddle (det=-3)
    c4 = classify_fixed_point(-1, 1, -4, -1)    # spiral stabil (disc<0)
    ok3 = ("pusat" in c1["type"] and "node stabil" in c2["type"]
           and "saddle" in c3["type"] and "spiral stabil" in c4["type"]
           and c2["stable"] and not c3["stable"])
    chk("ode.classify", ok3, f"{c1['type']} | {c2['type']} | {c3['type']} | {c4['type']}")
    # Klasifikasi via Jacobian numerik pada sistem
    cl = classify_system(f2, (0.0, 0.0))
    ok4 = abs(cl["det"] - 1.0) < 1e-4 and abs(cl["trace"]) < 1e-4 and "pusat" in cl["type"]
    chk("ode.jacobian", ok4, f"tr={cl['trace']:.4f} det={cl['det']:.4f} -> {cl['type']}")
    # Nullcline osilator: x-nullcline y=0, y-nullcline x=0
    nc = nullclines(f2, (-2, 2), (-2, 2), n=41, tol=0.05)
    ok5 = nc["x_nullcline"] and all(abs(y) < 0.12 for x, y in nc["x_nullcline"]) \
        and nc["y_nullcline"] and all(abs(x) < 0.12 for x, y in nc["y_nullcline"])
    chk("ode.nullclines", ok5, f"|dx|-nullcline {len(nc['x_nullcline'])} titik di y~0; "
                               f"|dy|-nullcline {len(nc['y_nullcline'])} titik di x~0")
    vf = vector_field(f2, (-1, 1), (-1, 1), 5)
    chk("ode.vector_field", len(vf) == 25 and vf[0][2] == 1.0 and vf[0][3] == -1.0,
        f"{len(vf)} panah; di (-1,-1) arah (1,-1) sesuai f=(-y,x)")
    # SVG + data streamplot untuk osilator teredam
    fd_: Field = lambda t, y: [y[1], -y[0] - 0.2 * y[1]]
    svg = phase_svg(fd_, grid=7, starts=[(2.0, 0.0), (0.0, 2.0), (-2.0, 0.0)], t_end=8.0)
    path = svg_write_file(svg)
    ok7 = svg.startswith("<svg") and svg.count("<line") >= 49 * 3 and svg.count("<polyline") == 3
    chk("ode.svg", ok7 and len(open(path).read()) > 1000,
        f"svg={len(svg)} byte (49+ panah, 3 trajektori, nullcline); berkas={path}")
    sd = streamplot_data(fd_, (-2, 2), (-2, 2), 7)
    chk("ode.streamplot_data", len(sd["U"]) == 7 and len(sd["U"][0]) == 7
        and abs(sd["U"][3][3] - 0.0) < 1e-9, "data kisi 7x7 siap streamplot")
    return res


if __name__ == "__main__":  # python3 formal_math/phase_portrait.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
