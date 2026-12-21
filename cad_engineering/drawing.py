"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.3: Headless 3D-to-2D Technical Drawing Projection.

Proyeksi gambar teknik headless dari Mesh:
- tampilan ortografik (front/top/right) dengan painter + backface culling
- garis dimensi otomatis (ukuran dari bounding box, garis ekstensi + spacer)
- bingkai ISO A4/A3 + title block
- keluaran SVG dan DXF minimal (ENTITIES: LINE/CIRCLE/TEXT dengan group code benar).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad
from .mesh_core import Mesh
from .views import VIEW_DEFS, visible_faces

Pt = Tuple[float, float]
Tri = Tuple[Pt, Pt, Pt]

ISO_SIZES: Dict[str, Tuple[float, float]] = {"A4": (210.0, 297.0), "A3": (297.0, 420.0)}
DRAW_VIEWS: Tuple[str, ...] = ("front", "top", "right")


@require_cad
def ortho_views_2d(mesh: Mesh, scale: float = 1.0) -> Dict[str, List[Tri]]:
    """Tampilan ortografik 2D (front/top/right) dalam koordinat gambar y-atas."""
    if scale <= 0:
        raise ValueError("skala harus > 0")
    hasil: Dict[str, List[Tri]] = {}
    for nm in DRAW_VIEWS:
        d = VIEW_DEFS[nm]
        u_ax, v_ax = d["u"], d["v"]  # type: ignore[index]

        def prj(p):  # proyeksi + skala
            return (float(sum(a * b for a, b in zip(p, u_ax))) * scale,
                    float(sum(a * b for a, b in zip(p, v_ax))) * scale)

        wajah = visible_faces(mesh, nm)
        tris: List[Tri] = []
        for f in wajah:
            t = f["tri2d"]  # type: ignore[index]
            tris.append((prj(t[0]), prj(t[1]), prj(t[2])))  # type: ignore[index]
        hasil[nm] = tris
    return hasil


@require_cad
def dimension_plan(mesh: Mesh, scale: float = 1.0,
                    front_origin: Pt = (45.0, 60.0), gap: float = 18.0) -> List[Dict[str, object]]:
    """Rencana garis dimensi: ukuran otomatis dari bbox (lebar/tinggi/dalam)."""
    bb = mesh.bounding_box()
    sx, sy, sz = (s * scale for s in bb["size"])  # type: ignore[index]
    fx, fy = front_origin
    fw, fh = fx + sx, fy + sy
    ty0 = fy + sy + gap          # dasar tampilan atas
    rgap = 25.0                  # jarak tampilan kanan
    dx = fx + sx + rgap
    off, over = 12.0, 15.0       # jarak garis dim & ujung garis ekstensi

    def arw(a: Pt, b: Pt) -> List[Pt]:
        return [a, b]

    dim_lebar = {
        "kind": "width", "view": "front", "value": sx,
        "line": ((fx, fy - off), (fw, fy - off)),
        "ext": [((fx, fy), (fx, fy - over)), ((fw, fy), (fw, fy - over))],
        "text": (fx + sx / 2.0, fy - off - 2.0), "arrows": arw((fx, fy - off), (fw, fy - off)),
    }
    dim_tinggi = {
        "kind": "height", "view": "front", "value": sy,
        "line": ((fw + off, fy), (fw + off, fy + sy)),
        "ext": [((fw, fy), (fw + over, fy)), ((fw, fy + sy), (fw + over, fy + sy))],
        "text": (fw + off - 2.0, fy + sy / 2.0),
        "arrows": arw((fw + off, fy), (fw + off, fy + sy)), "rotated": True,
    }
    dim_dalam = {
        "kind": "depth", "view": "top", "value": sz,
        "line": ((fx + sx + off, ty0), (fx + sx + off, ty0 + sz)),
        "ext": [((fx + sx, ty0), (fx + sx + over, ty0)),
                ((fx + sx, ty0 + sz), (fx + sx + over, ty0 + sz))],
        "text": (fx + sx + off - 2.0, ty0 + sz / 2.0),
        "arrows": arw((fx + sx + off, ty0), (fx + sx + off, ty0 + sz)), "rotated": True,
    }
    return [dim_lebar, dim_tinggi, dim_dalam]


class _Svg:
    """Kanvas SVG kecil dengan flip sumbu-y (koordinat gambar y-atas)."""

    def __init__(self, pw: float, ph: float) -> None:
        self.pw, self.ph = pw, ph
        self.parts: List[str] = []

    def y(self, v: float) -> float:
        return self.ph - v

    def line(self, a: Pt, b: Pt, w: float = 0.30) -> None:
        self.parts.append(
            f'<line x1="{a[0]:.3f}" y1="{self.y(a[1]):.3f}" '
            f'x2="{b[0]:.3f}" y2="{self.y(b[1]):.3f}" stroke-width="{w:.2f}"/>')

    def poly(self, pts: List[Pt], fill: str = "#ffffff") -> None:
        titik = " ".join(f"{p[0]:.3f},{self.y(p[1]):.3f}" for p in pts)
        self.parts.append(f'<polygon points="{titik}" fill="{fill}" stroke="#000000" stroke-width="0.30"/>')

    def arrow(self, a: Pt, b: Pt) -> None:
        # kepala panjang kecil sebagai poligon (dua sayap 1.8mm)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        for u, v in ((math.radians(150), 0.0), (math.radians(-150), 0.0)):
            p1 = (b[0] + 1.8 * math.cos(ang + u), b[1] + 1.8 * math.sin(ang + u))
            p2 = (b[0] + 1.8 * math.cos(ang + v), b[1] + 1.8 * math.sin(ang + v))
            self.poly([(b[0], b[1]), p1, p2], fill="#000000")

    def text(self, p: Pt, s: str, size: float = 3.0, anchor: str = "middle",
             rotate: bool = False) -> None:
        tr = f' transform="rotate(-90 {p[0]:.3f} {self.y(p[1]):.3f})"' if rotate else ""
        self.parts.append(
            f'<text x="{p[0]:.3f}" y="{self.y(p[1]):.3f}" font-family="monospace" '
            f'font-size="{size:.1f}" text-anchor="{anchor}"{tr}>{s}</text>')

    def rect(self, a: Pt, b: Pt, w: float = 0.30) -> None:
        self.parts.append(
            f'<rect x="{a[0]:.3f}" y="{self.y(b[1]):.3f}" width="{b[0]-a[0]:.3f}" '
            f'height="{b[1]-a[1]:.3f}" fill="none" stroke="#000000" stroke-width="{w:.2f}"/>')

    def render(self, judul: str) -> str:
        return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.pw:.0f} {self.ph:.0f}" '
                f'width="{self.pw:.0f}mm" height="{self.ph:.0f}mm">\n'
                f'<title>{judul}</title>\n<g stroke="#000000" fill="none">\n'
                + "\n".join(self.parts)
                + "\n</g>\n</svg>\n")


def _title_block(k: _Svg, x0: float, y0: float, w: float, h: float, judul: str,
                 skala: str, tanggal: str, lembar: str) -> None:
    """Title block standar (baris judul + kolom SCALE/DATE/SHEET/DRAWN)."""
    k.rect((x0, y0), (x0 + w, y0 + h), w=0.50)
    k.line((x0, y0 + h - 10), (x0 + w, y0 + h - 10), w=0.50)
    k.text((x0 + 6, y0 + h - 5), judul, size=4.0, anchor="start")
    k.text((x0 + w / 2, y0 + h - 5), lembar, size=3.2)
    for i in range(1, 4):
        k.line((x0 + i * w / 4, y0), (x0 + i * w / 4, y0 + h - 10), w=0.30)
    label = [("SCALE", skala), ("DATE", tanggal), ("SHEET", lembar), ("DRAWN", "kilo-swarm")]
    for i, (kunci, nilai) in enumerate(label):
        cx = x0 + i * w / 4 + 3
        k.text((cx, y0 + 3), kunci, size=2.0, anchor="start")
        k.text((cx, y0 + 7), nilai, size=2.6, anchor="start")


@require_cad
def to_svg(mesh: Mesh, size: str = "A4", scale: float = 1.0, judul: str = "PART KILO-SWARM",
           tanggal: str = "2026-12-19") -> str:
    """Gambar teknik lengkap SVG: bingkai ISO + 3 tampilan + dimensi + title block."""
    if size not in ISO_SIZES:
        raise ValueError(f"ukuran {size!r} tidak dikenal (pakai A4/A3)")
    pw, ph = ISO_SIZES[size]
    k = _Svg(pw, ph)

    # bingkai: tepi luar + bingkai dalam (margin 10)
    k.rect((0, 0), (pw, ph), w=0.60)
    k.rect((10, 10), (pw - 10, ph - 10), w=0.50)

    # tampilan (painter: jauh dulu — elemen belakangan menutupi)
    for nm, tris in ortho_views_2d(mesh, scale).items():
        d = VIEW_DEFS[nm]
        u_ax, v_ax = d["u"], d["v"]  # type: ignore[index]
        ofs = _letak_tampilan(mesh, nm, scale)
        for t in tris:
            k.poly([_geser(p, ofs) for p in t])

    # dimensi otomatis
    for dm in dimension_plan(mesh, scale):
        a, b = dm["line"]  # type: ignore[index]
        k.line(a, b, w=0.22)
        k.arrow(a, b)
        k.arrow(b, a)
        for e in dm["ext"]:  # type: ignore[index]
            k.line(e[0], e[1], w=0.18)
        k.text(dm["text"], f"{float(dm['value']):.2f}", size=3.0,
               rotate=bool(dm.get("rotated", False)))  # type: ignore[arg-type]

    _title_block(k, pw - 10 - 130, ph - 10 - 32, 130, 32, judul, f"{scale:g}:1",
                 tanggal, size)
    return k.render(judul)


def _geser(p: Pt, ofs: Pt) -> Pt:
    return (p[0] + ofs[0], p[1] + ofs[1])


def _letak_tampilan(mesh: Mesh, nm: str, scale: float) -> Pt:
    """Asal tampilan di lembar (front (45,60), top di atasnya, right di kanan)."""
    bb = mesh.bounding_box()
    sx, sy, sz = (s * scale for s in bb["size"])  # type: ignore[index]
    fx, fy = 45.0, 60.0
    if nm == "front":
        return (fx, fy)
    if nm == "top":
        return (fx, fy + sy + 18.0)
    if nm == "right":
        return (fx + sx + 25.0, fy)
    raise ValueError(nm)


# ---------------------------------------------------------------------------
# DXF minimal — ENTITIES: LINE / CIRCLE / TEXT (group code standar)
# ---------------------------------------------------------------------------
_DXF_HDR = "0\nSECTION\n2\nENTITIES\n"
_DXF_FTR = "0\nENDSEC\n0\nEOF\n"


def _dxf_ent(baris: List[str], jenis: str, pasangan: Sequence[Tuple[int, object]]) -> None:
    baris.append("0")
    baris.append(jenis)
    for kode, nilai in pasangan:
        baris.append(str(kode))
        baris.append(f"{nilai}")


@require_cad
def to_dxf(mesh: Mesh, scale: float = 1.0) -> str:
    """DXF minimal: outline 3 tampilan + tanda tengah (CIRCLE) + dimensi (TEXT)."""
    baris: List[str] = []
    for nm, tris in ortho_views_2d(mesh, scale).items():
        ofs = _letak_tampilan(mesh, nm, scale)
        segmen = set()
        for t in tris:
            pts = [_geser(p, ofs) for p in t]
            for i in range(3):
                a, b = pts[i], pts[(i + 1) % 3]
                key = tuple(sorted((round(a[0], 4), round(a[1], 4),
                                    round(b[0], 4), round(b[1], 4))))
                if key in segmen:
                    continue
                segmen.add(key)
                _dxf_ent(baris, "LINE", [(8, "0"), (10, f"{a[0]:.4f}"), (20, f"{a[1]:.4f}"),
                                         (30, "0.0"), (11, f"{b[0]:.4f}"), (21, f"{b[1]:.4f}"),
                                         (31, "0.0")])
        # tanda tengah: lingkaran kecil di pusat proyeksi tampilan
        xs = [p[0] for t in tris for p in (_geser(t[0], ofs), _geser(t[1], ofs), _geser(t[2], ofs))]
        ys = [p[1] for t in tris for p in (_geser(t[0], ofs), _geser(t[1], ofs), _geser(t[2], ofs))]
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        _dxf_ent(baris, "CIRCLE", [(8, "CENTERMARK"), (10, f"{cx:.4f}"),
                                   (20, f"{cy:.4f}"), (30, "0.0"), (40, "2.0")])
    for dm in dimension_plan(mesh, scale):
        a, b = dm["line"]  # type: ignore[index]
        _dxf_ent(baris, "LINE", [(8, "DIM"), (10, f"{a[0]:.4f}"), (20, f"{a[1]:.4f}"),
                                 (30, "0.0"), (11, f"{b[0]:.4f}"), (21, f"{b[1]:.4f}"), (31, "0.0")])
        for e in dm["ext"]:  # type: ignore[index]
            _dxf_ent(baris, "LINE", [(8, "DIMEXT"), (10, f"{e[0][0]:.4f}"), (20, f"{e[0][1]:.4f}"),
                                     (30, "0.0"), (11, f"{e[1][0]:.4f}"), (21, f"{e[1][1]:.4f}"),
                                     (31, "0.0")])
        tp = dm["text"]  # type: ignore[index]
        _dxf_ent(baris, "TEXT", [(8, "DIMTEXT"), (10, f"{tp[0]:.4f}"), (20, f"{tp[1]:.4f}"),
                                 (30, "0.0"), (40, "3.0"), (1, f"{float(dm['value']):.2f}")])
    _dxf_ent(baris, "TEXT", [(8, "TB"), (10, "70.0"), (20, "250.0"), (30, "0.0"),
                             (40, "5.0"), (1, "KILO-SWARM TITLE")])
    return _DXF_HDR + "\n".join(baris) + "\n" + _DXF_FTR


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        from .mesh_core import unit_cube
        kubus = unit_cube()

        v2 = ortho_views_2d(kubus)
        ok = all(len(v) >= 2 for v in v2.values()) and set(v2) == set(DRAW_VIEWS)
        hasil.append(("drawing.ortho_views", ok,
                      f"front={len(v2['front'])} top={len(v2['top'])} right={len(v2['right'])} tri"))

        svg = to_svg(kubus, "A4")
        baris_svg = svg.splitlines()
        ok = (svg.startswith("<?xml") and 'viewBox="0 0 210 297"' in svg
              and "<title>" in svg and any("polygon" in b for b in baris_svg)
              and "1.00" in svg)
        cek_tb = ("SCALE" in svg and "DATE" in svg and "SHEET" in svg and "DRAWN" in svg)
        ok = ok and cek_tb and svg.count("<polygon") >= 6 and "</svg>" in svg
        hasil.append(("drawing.svg_a4", ok,
                      f"polygon={svg.count('<polygon')} dim=1.00 tb={cek_tb}"))

        svg3 = to_svg(kubus, "A3")
        ok = 'viewBox="0 0 297 420"' in svg3
        hasil.append(("drawing.svg_a3", ok, "bingkai A3 297x420"))

        dxf = to_dxf(kubus)
        toks = dxf.split("\n")
        n_line = sum(1 for i, t in enumerate(toks) if t == "LINE" and i > 0 and toks[i - 1] == "0")
        n_circ = sum(1 for i, t in enumerate(toks) if t == "CIRCLE" and i > 0 and toks[i - 1] == "0")
        n_text = sum(1 for i, t in enumerate(toks) if t == "TEXT" and i > 0 and toks[i - 1] == "0")
        # group code LINE pertama: 8,10,20,30,11,21,31
        i = toks.index("LINE")
        kode = toks[i + 1:i + 15]
        urut = ["8", "10", "20", "30", "11", "21", "31"]
        ada = all(c in kode for c in urut)
        ok = (dxf.startswith("0\nSECTION\n2\nENTITIES") and dxf.rstrip().endswith("0\nEOF")
              and n_line >= 12 and n_circ >= 3 and n_text >= 4 and ada)
        hasil.append(("drawing.dxf_entities", ok,
                      f"LINE={n_line} CIRCLE={n_circ} TEXT={n_text} group-code={ada}"))
    return hasil
