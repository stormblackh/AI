"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.6: Geometric Construction & Synthetic Diagram Solver.

Geometri 2D presisi (koordinat Fraction bila masukan eksak; float bila diperlukan akar):
- Primitif: titik, garis (a*x+b*y+c=0), lingkaran (pusat, r^2); perpotongan garis-garis,
  garis-lingkaran, lingkaran-lingkaran.
- Konstruksi: garis bagi tegak lurus, garis bagi sudut, melalui titik tegak lurus.
- Pusat segitiga: centroid, circumcenter (eksak via pembagi tegak lurus), incenter (bobot panjang sisi).
- Poligon: luas rumus sepatu (shoelace, eksak), uji siklik 4 titik.
- Daftar langkah konstruksi + penulis diagram SVG (murni string, tanpa dependensi).
"""

from __future__ import annotations

import tempfile
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__all__ = ["Pt", "Line", "Circle", "line_from_points", "intersect_lines", "perp_bisector",
           "perpendicular_through", "angle_bisector", "circle_from_3pts", "line_circle_int",
           "circle_circle_int", "centroid", "circumcenter", "incenter", "shoelace", "cyclic_check",
           "Construction", "construction_to_svg", "svg_write_file"]

Number = Union[Fraction, float, int]


def _fr(v: Any) -> Any:
    """Koersi eksak: int/str/Fraction -> Fraction; float tetap float."""
    if isinstance(v, (Fraction, float)):
        return v
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, str):
        return Fraction(v)
    return v


class Pt:
    """Titik 2D; koordinat Fraction (eksak) atau float."""

    __slots__ = ("x", "y")

    def __init__(self, x: Any, y: Any) -> None:
        self.x, self.y = _fr(x), _fr(y)

    def __add__(self, o: "Pt") -> "Pt":
        return Pt(self.x + o.x, self.y + o.y)

    def __sub__(self, o: "Pt") -> "Pt":
        return Pt(self.x - o.x, self.y - o.y)

    def __mul__(self, k: Any) -> "Pt":
        return Pt(self.x * k, self.y * k)

    def __eq__(self, o: object) -> bool:
        return isinstance(o, Pt) and self.x == o.x and self.y == o.y

    def __repr__(self) -> str:
        return f"Pt({self.x}, {self.y})"

    def as_float(self) -> Tuple[float, float]:
        return float(self.x), float(self.y)


def dot(p: Pt, q: Pt) -> Any:
    return p.x * q.x + p.y * q.y


def cross(p: Pt, q: Pt) -> Any:
    return p.x * q.y - p.y * q.x


def dist2(p: Pt, q: Pt) -> Any:
    return (p.x - q.x) ** 2 + (p.y - q.y) ** 2


def dist(p: Pt, q: Pt) -> float:
    d2 = dist2(p, q)
    return float(d2) ** 0.5 if not isinstance(d2, Fraction) else _fsqrt_frac(d2)


def _fsqrt_frac(fr: Fraction) -> float:
    """Akar kuadrat float dari Fraction (presisi cukup untuk geometri)."""
    return float(fr.numerator) ** 0.5 / float(fr.denominator) ** 0.5


class Line:
    """Garis ax + by + c = 0 (a,b,c Fraction/float)."""

    def __init__(self, a: Any, b: Any, c: Any) -> None:
        self.a, self.b, self.c = _fr(a), _fr(b), _fr(c)

    def at(self, p: Pt) -> Any:
        return self.a * p.x + self.b * p.y + self.c

    def __repr__(self) -> str:
        return f"Line({self.a}x + {self.b}y + {self.c} = 0)"


class Circle:
    """Lingkaran dengan pusat p dan kuadrat jari-jari r2 (eksak bila bisa)."""

    def __init__(self, center: Pt, r2: Any) -> None:
        self.center, self.r2 = center, _fr(r2)

    def contains(self, p: Pt, tol: float = 1e-9) -> bool:
        return abs(float(dist2(self.center, p)) - float(self.r2)) <= tol

    def __repr__(self) -> str:
        return f"Circle({self.center}, r^2={self.r2})"


def line_from_points(p: Pt, q: Pt) -> Line:
    """Garis melalui dua titik (via cross product)."""
    return Line(p.y - q.y, q.x - p.x, p.x * q.y - q.x * p.y)


def intersect_lines(l1: Line, l2: Line) -> Optional[Pt]:
    """Perpotongan dua garis; None bila paralel."""
    det = l1.a * l2.b - l2.a * l1.b
    if det == 0:
        return None
    x = (-l1.c * l2.b + l2.c * l1.b) / det
    y = (-l1.a * l2.c + l2.a * l1.c) / det
    return Pt(x, y)


def perp_bisector(p: Pt, q: Pt) -> Line:
    """Garis bagi tegak lurus ruas pq (normal = q - p)."""
    m = (p + q) * Fraction(1, 2)
    dx, dy = q.x - p.x, q.y - p.y
    return Line(dx, dy, -(dx * m.x + dy * m.y))


def perpendicular_through(line: Line, p: Pt) -> Line:
    """Garis melalui p dan tegak lurus `line`."""
    return Line(-line.b, line.a, line.b * p.x - line.a * p.y)


def angle_bisector(p0: Pt, p1: Pt, p2: Pt) -> Line:
    """Garis bagi sudut dalam di p0 (arah jumlah vektor satuan p0->p1, p0->p2)."""
    def unit(a: Pt, b: Pt) -> Pt:
        d = dist(a, b) or 1.0
        return Pt((b.x - a.x) / d, (b.y - a.y) / d)

    u = unit(p0, p1) + unit(p0, p2)
    return Line(-u.y, u.x, u.y * p0.x - u.x * p0.y)


def circle_from_3pts(p1: Pt, p2: Pt, p3: Pt) -> Optional[Circle]:
    """Lingkaran lingkaran-suntikan (circumcircle) tiga titik; None bila kolinear."""
    c = intersect_lines(perp_bisector(p1, p2), perp_bisector(p2, p3))
    if c is None:
        return None
    return Circle(c, dist2(c, p1))


def line_circle_int(line: Line, circ: Circle) -> List[Pt]:
    """Perpotongan garis-lingkaran (0/1/2 titik)."""
    cx, cy = circ.center.x, circ.center.y
    den = line.a * line.a + line.b * line.b
    t = (line.a * cx + line.b * cy + line.c) / den
    foot = Pt(cx - line.a * t, cy - line.b * t)
    h2 = circ.r2 - t * t * den
    if h2 < 0:
        return []
    if h2 == 0:
        return [foot]
    h = float(h2) ** 0.5
    scale = h / float(den) ** 0.5  # offset sepanjang arah (b,-a) yang dinormalisasi
    return [Pt(foot.x + line.b * scale, foot.y - line.a * scale),
            Pt(foot.x - line.b * scale, foot.y + line.a * scale)]


def circle_circle_int(c1: Circle, c2: Circle, tol: float = 1e-9) -> List[Pt]:
    """Perpotongan dua lingkaran (0/1/2 titik), aritmetika float."""
    d = dist(c1.center, c2.center)
    r1, r2 = float(c1.r2) ** 0.5, float(c2.r2) ** 0.5
    if d > r1 + r2 + tol or d < abs(r1 - r2) - tol or d < tol:
        return []
    a = (d * d + r1 * r1 - r2 * r2) / (2 * d)
    h2 = r1 * r1 - a * a
    if h2 < 0:
        return []
    h = h2 ** 0.5
    ux = (c2.center.x - c1.center.x) / d
    uy = (c2.center.y - c1.center.y) / d
    m = Pt(c1.center.x + a * ux, c1.center.y + a * uy)
    return [Pt(m.x + h * -uy, m.y + h * ux), Pt(m.x - h * -uy, m.y - h * ux)]


def centroid(pts: Sequence[Pt]) -> Pt:
    n = Fraction(len(pts))
    return Pt(sum(p.x for p in pts) / n, sum(p.y for p in pts) / n)


def circumcenter(p1: Pt, p2: Pt, p3: Pt) -> Optional[Pt]:
    c = circle_from_3pts(p1, p2, p3)
    return c.center if c else None


def incenter(p1: Pt, p2: Pt, p3: Pt) -> Pt:
    """Incenter: bobot panjang sisi di hadapan tiap titik (float)."""
    a, b, c = dist(p2, p3), dist(p3, p1), dist(p1, p2)
    s = a + b + c
    return Pt((a * float(p1.x) + b * float(p2.x) + c * float(p3.x)) / s,
              (a * float(p1.y) + b * float(p2.y) + c * float(p3.y)) / s)


def shoelace(pts: Sequence[Pt]) -> Fraction:
    """Luas poligon (rumus sepatu), eksak; poligon ditutup otomatis."""
    s = sum(pts[i].x * pts[(i + 1) % len(pts)].y - pts[(i + 1) % len(pts)].x * pts[i].y
            for i in range(len(pts)))
    return abs(Fraction(s)) / 2


def cyclic_check(p1: Pt, p2: Pt, p3: Pt, p4: Pt, tol: float = 1e-9) -> Optional[bool]:
    """Uji apakah 4 titik talibusur (siklik); None bila 3 titik pertama kolinear."""
    circ = circle_from_3pts(p1, p2, p3)
    if circ is None:
        return None
    scale = max(1.0, float(circ.r2))
    return abs(float(dist2(circ.center, p4)) - float(circ.r2)) <= tol * scale


# ==================== Konstruksi + penulis SVG ====================

class Construction:
    """Rekam langkah-langkah konstruksi sintetik (primitif + deskripsi)."""

    def __init__(self, title: str = "Konstruksi") -> None:
        self.title = title
        self.steps: List[Dict[str, Any]] = []

    def add_point(self, p: Pt, label: str = "") -> None:
        self.steps.append({"op": "point", "p": p, "label": label,
                           "desc": f"titik {label or p}"})

    def add_line(self, p: Pt, q: Pt, label: str = "") -> None:
        self.steps.append({"op": "line", "p": p, "q": q, "label": label,
                           "desc": f"garis {label or ''} melalui {p} dan {q}"})

    def add_circle(self, center: Pt, r: Any, label: str = "") -> None:
        self.steps.append({"op": "circle", "c": center, "r": r, "label": label,
                           "desc": f"lingkaran {label or ''} pusat {center} r={r}"})

    def add_polygon(self, pts: Sequence[Pt], label: str = "") -> None:
        self.steps.append({"op": "polygon", "pts": list(pts), "label": label,
                           "desc": f"poligon {label or ''} {len(pts)} titik"})

    def describe(self) -> List[str]:
        return [f"{i + 1}. {s['desc']}" for i, s in enumerate(self.steps)]


def construction_to_svg(cons: Construction, width: int = 640, height: int = 480,
                        pad: int = 24) -> str:
    """Render langkah konstruksi menjadi diagram SVG (murni string)."""
    pts: List[Pt] = []
    for s in cons.steps:
        if s["op"] == "point":
            pts.append(s["p"])
        elif s["op"] == "line":
            pts += [s["p"], s["q"]]
        elif s["op"] == "circle":
            pts.append(s["c"])
            r = float(s["r"])
            pts += [Pt(s["c"].x + r, s["c"].y), Pt(s["c"].x - r, s["c"].y),
                    Pt(s["c"].x, s["c"].y + r), Pt(s["c"].x, s["c"].y - r)]
        elif s["op"] == "polygon":
            pts += s["pts"]
    if not pts:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"></svg>'
    xs = [float(p.x) for p in pts]
    ys = [float(p.y) for p in pts]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    sx = (width - 2 * pad) / (maxx - minx or 1.0)
    sy = (height - 2 * pad) / (maxy - miny or 1.0)
    sc = min(sx, sy)

    def M(p: Pt) -> Tuple[float, float]:
        return (pad + (float(p.x) - minx) * sc, height - pad - (float(p.y) - miny) * sc)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">', f'<title>{cons.title}</title>']
    for s in cons.steps:
        if s["op"] == "line":
            (x1, y1), (x2, y2) = M(s["p"]), M(s["q"])
            out.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                       f'stroke="#1f77b4" stroke-width="1.6"/>')
        elif s["op"] == "circle":
            (cx, cy), r = M(s["c"]), float(s["r"]) * sc
            out.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="none" '
                       f'stroke="#2ca02c" stroke-width="1.4"/>')
        elif s["op"] == "polygon":
            d = " ".join(f"{x:.2f},{y:.2f}" for x, y in (M(p) for p in s["pts"]))
            out.append(f'<polygon points="{d}" fill="#aec7e855" stroke="#1f77b4"/>')
        elif s["op"] == "point":
            (cx, cy) = M(s["p"])
            out.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3" fill="#d62728"/>')
            if s["label"]:
                out.append(f'<text x="{cx + 6:.2f}" y="{cy - 6:.2f}" font-size="12">{s["label"]}</text>')
    out.append("</svg>")
    return "\n".join(out)


def svg_write_file(svg: str, path: Optional[str] = None) -> str:
    """Tulis SVG ke berkas (default: tempfile)."""
    if path is None:
        fd, path = tempfile.mkstemp(suffix=".svg", prefix="geometri_")
        with open(fd, "w", encoding="utf-8") as f:
            f.write(svg)
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
    return path


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, tanpa dependensi)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    def close(a: float, b: float, tol: float = 1e-9) -> bool:
        return abs(a - b) <= tol

    a, b, c = Pt(0, 0), Pt(4, 0), Pt(0, 3)  # segitiga siku-siku 3-4-5
    chk("geo.shoelace", shoelace([a, b, c]) == Fraction(6), f"luas={shoelace([a, b, c])}")
    g = centroid([a, b, c])
    chk("geo.centroid", g == Pt(Fraction(4, 3), Fraction(1)), f"centroid={g}")
    cc = circumcenter(a, b, c)
    ok = cc is not None and cc == Pt(Fraction(2), Fraction(3, 2))  # titik tengah hipotenusa
    chk("geo.circumcenter", ok, f"circumcenter={cc}")
    ic = incenter(a, b, c)
    chk("geo.incenter", close(float(ic.x), 1.0) and close(float(ic.y), 1.0), f"incenter={ic}")
    chk("geo.cyclic", cyclic_check(a, b, c, Pt(4, 3)) is True
        and cyclic_check(a, b, c, Pt(1, 1)) is False, "persegi (0,0)(4,0)(0,3)(4,3) siklik")
    chk("geo.collinear", circle_from_3pts(Pt(0, 0), Pt(1, 1), Pt(2, 2)) is None,
        "3 titik kolinear -> tanpa lingkaran")
    circ = circle_from_3pts(a, b, c)
    ints = line_circle_int(line_from_points(Pt(0, Fraction(3, 2)), Pt(1, Fraction(3, 2))), circ)
    ok2 = len(ints) == 2 and {round(float(p.x), 9) for p in ints} == {-0.5, 4.5} \
        and all(close(float(p.y), 1.5) for p in ints)
    chk("geo.line_circle", ok2, f"titik potong={[p.as_float() for p in ints]}")
    bis = perp_bisector(Pt(0, 0), Pt(2, 0))
    chk("geo.perp_bisector", bis.at(Pt(1, 5)) == 0 and bis.at(Pt(0, 0)) == -2,
        f"{bis} (x=1, uji titik (1,5) terpenuhi)")
    ab = angle_bisector(a, b, c)  # pembagi sudut siku di (0,0): garis y = x
    chk("geo.angle_bisector", ab.at(Pt(2, 2)) == 0 and ab.at(Pt(1, 2)) == 1, f"{ab} (y=x)")
    cc2 = circle_circle_int(Circle(Pt(0, 0), 4), Circle(Pt(2, 0), 1))
    ok3 = len(cc2) == 2 and close(float(cc2[0].x), 1.75) and close(float(cc2[1].x), 1.75) \
        and close(float(cc2[0].y), -float(cc2[1].y)) and close(abs(float(cc2[0].y)), 0.9682458366)
    chk("geo.circle_circle", ok3, f"potongan={sorted(p.as_float() for p in cc2)}")
    cons = Construction("Segitiga 3-4-5 dan pusatnya")
    cons.add_polygon([a, b, c], "ABC")
    cons.add_point(g, "G"), cons.add_point(cc, "O"), cons.add_point(ic, "I")
    cons.add_circle(cc, (float(circ.r2)) ** 0.5, "circum")
    cons.add_line(a, cc, "garis-ke-O")
    svg = construction_to_svg(cons)
    path = svg_write_file(svg)
    ok4 = svg.startswith("<svg") and svg.count("<circle") == 4 and len(cons.describe()) == 6
    chk("geo.svg", ok4 and len(open(path).read()) > 200,
        f"{len(cons.steps)} langkah; svg={len(svg)} byte; berkas={path}")
    return res


if __name__ == "__main__":  # python3 formal_math/geometry.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
