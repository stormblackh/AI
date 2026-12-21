"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.7: Point-Cloud & Mesh Topology Inspection.
Teknik 6.13: Cross-Sectional Slicing Render.

Inspeksi topologi & geometri mesh (semua murni, di atas mesh_core):
- metrik: volume/luas/manifold/genus (karakteristik Euler), wajah degenerasi
- thin-wall: tebal dinding lewat sampling sinar ganda (ray dari centroid wajah
  searah -normal sampai wajah lain) — Möller-Trumbore
- irisan penampang (Teknik 6.13): segitiga-bidang → poliline, perantaian
  endpoint → ring tertutup, tumpukan irisan bertingkat, tebal dinding dari
  ring (dalam-terluar), render SVG per irisan.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad
from .mesh_core import Mesh

Vec3 = Tuple[float, float, float]
Pt = Tuple[float, float]


# ---------------------------------------------------------------------------
# Metrik & topologi
# ---------------------------------------------------------------------------
@require_cad
def mesh_metrics(mesh: Mesh) -> Dict[str, object]:
    """Ringkasan metrik mesh: volume, luas, manifold, genus, degenerasi."""
    tp = mesh.topology()
    deg = mesh.degenerate_faces()
    return {
        "volume": mesh.volume(),
        "area": mesh.surface_area(),
        "watertight": tp["watertight"],
        "genus": tp["genus"],
        "euler": tp["euler"],
        "V": tp["V"], "E": tp["E"], "F": tp["F"],
        "degenerate": len(deg),
        "degenerate_idx": deg[:8],
    }


# ---------------------------------------------------------------------------
# Ray-triangle (Möller–Trumbore) untuk tebal dinding
# ---------------------------------------------------------------------------
def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _ray_tri(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3,
             eps: float = 1e-9) -> Optional[float]:
    """Parameter t (o + t·d di dalam segitiga), None bila tidak kena."""
    e1 = _sub(b, a)
    e2 = _sub(c, a)
    p = _cross(d, e2)
    det = _dot(e1, p)
    if abs(det) < eps:
        return None
    inv = 1.0 / det
    tv = _sub(o, a)
    u = _dot(tv, p) * inv
    if u < -1e-9 or u > 1.0 + 1e-9:
        return None
    q = _cross(tv, e1)
    v = _dot(d, q) * inv
    if v < -1e-9 or u + v > 1.0 + 1e-9:
        return None
    t = _dot(e2, q) * inv
    if t < eps:
        return None
    return t


@require_cad
def sample_face_thickness(mesh: Mesh, tol_rel: float = 1e-6) -> List[float]:
    """Tebal dinding: sinar dari centroid tiap wajah searah -normal.

    Tebal = jarak t terkecil ke wajah LAIN (bukan wajah sumber).
    """
    V = mesh.vertices
    normals = mesh.face_normals()
    hasil: List[float] = []
    for i, (a, b, c) in enumerate(mesh.faces):
        n = normals[i]
        if _dot(n, n) < 0.5:  # normal degenerate → lewati
            continue
        o = ((V[a][0] + V[b][0] + V[c][0]) / 3.0,
             (V[a][1] + V[b][1] + V[c][1]) / 3.0,
             (V[a][2] + V[b][2] + V[c][2]) / 3.0)
        d = (-n[0], -n[1], -n[2])
        terbaik: Optional[float] = None
        for j, (pa, pb, pc) in enumerate(mesh.faces):
            if j == i:
                continue
            t = _ray_tri(o, d, V[pa], V[pb], V[pc])
            if t is not None and (terbaik is None or t < terbaik):
                terbaik = t
        if terbaik is not None:
            hasil.append(terbaik)
    return hasil


@require_cad
def thin_wall_report(mesh: Mesh, min_wall: float = 0.3) -> Dict[str, object]:
    """Laporan tipis-dinding dari sampel tebal (min/median + wilayah tipis)."""
    sampel = sample_face_thickness(mesh)
    if not sampel:
        return {"samples": 0, "min": None, "median": None, "thin_regions": 0,
                "min_wall": min_wall}
    srt = sorted(sampel)
    n = len(srt)
    median = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2.0
    return {"samples": n, "min": min(sampel), "median": median,
            "thin_regions": sum(1 for t in sampel if t < min_wall),
            "min_wall": min_wall}


# ---------------------------------------------------------------------------
# Irisan penampang (Teknik 6.13)
# ---------------------------------------------------------------------------
def _key(p: Pt, nd: int = 6) -> Pt:
    return (round(p[0], nd), round(p[1], nd))


@require_cad
def slice_mesh_plane(mesh: Mesh, z0: float, eps: float = 1e-9) -> List[List[Pt]]:
    """Iris mesh dengan bidang z=z0 → daftar poliline (ring tertutup bila
    endpoint kembali ke titik awal)."""
    V = mesh.vertices
    segs: List[Tuple[Pt, Pt]] = []
    for (a, b, c) in mesh.faces:
        za, zb, zc = V[a][2], V[b][2], V[c][2]
        lo = min(za, zb, zc)
        hi = max(za, zb, zc)
        if not (lo - eps < z0 < hi + eps):
            continue
        if not (lo + eps < z0 < hi - eps):  # menyinggung tepi/vertex → skip
            continue
        pts: List[Pt] = []
        for (i, j) in ((a, b), (b, c), (c, a)):
            zi, zj = V[i][2], V[j][2]
            di, dj = zi - z0, zj - z0
            if abs(di) < eps or abs(dj) < eps:
                continue  # endpoint tepat di bidang → tetap konservatif
            if di * dj < 0:
                t = di / (di - dj)
                xi = V[i][0] + t * (V[j][0] - V[i][0])
                yi = V[i][1] + t * (V[j][1] - V[i][1])
                pts.append((xi, yi))
        if len(pts) >= 2 and _key(pts[0]) != _key(pts[1]):
            segs.append((pts[0], pts[1]))
    return _rantai(segs)


def _rantai(segs: List[Tuple[Pt, Pt]]) -> List[List[Pt]]:
    """Perantaian segmen menjadi poliline (ring tertutup bila ujung bertemu)."""
    dipakai = [False] * len(segs)
    ujung: Dict[Pt, List[int]] = {}
    for i, (p, q) in enumerate(segs):
        ujung.setdefault(_key(p), []).append(i)
        ujung.setdefault(_key(q), []).append(i)
    polylines: List[List[Pt]] = []
    for mulai in range(len(segs)):
        if dipakai[mulai]:
            continue
        dipakai[mulai] = True
        p, q = segs[mulai]
        jalur = [p, q]
        while True:
            kandidat = [i for i in ujung.get(_key(jalur[-1]), []) if not dipakai[i]]
            if not kandidat:
                break
            i = kandidat[0]
            dipakai[i] = True
            s, t = segs[i]
            nxt = t if _key(s) == _key(jalur[-1]) else s
            jalur.append(nxt)
            if _key(nxt) == _key(jalur[0]):
                break  # ring tertutup
        polylines.append(_rapikan_kolinear(jalur))
    return polylines


def _rapikan_kolinear(jalur: List[Pt], eps: float = 1e-9) -> List[Pt]:
    """Buang titik tengah yang kolinear (ring kubus 8 segmen → 4 sudut)."""
    if len(jalur) < 3:
        return jalur
    berubah = True
    while berubah and len(jalur) >= 3:
        berubah = False
        for i in range(len(jalur) - 2):
            ax, ay = jalur[i]
            bx, by = jalur[i + 1]
            cx, cy = jalur[i + 2]
            cr = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
            if abs(cr) < eps and math.hypot(bx - ax, by - ay) > 0:
                jalur.pop(i + 1)
                berubah = True
                break
    return jalur


@require_cad
def slice_stack(mesh: Mesh, dz: float, z_lo: Optional[float] = None,
                 z_hi: Optional[float] = None) -> List[Dict[str, object]]:
    """Tumpukan irisan bertingkat (level = lo + dz/2, lo + 3dz/2, ...)."""
    if dz <= 0:
        raise ValueError("dz harus > 0")
    bb = mesh.bounding_box()
    lo = z_lo if z_lo is not None else float(bb["min"][2])
    hi = z_hi if z_hi is not None else float(bb["max"][2])
    hasil: List[Dict[str, object]] = []
    z = lo + dz / 2.0
    while z < hi - 1e-12:
        hasil.append({"z": z, "polylines": slice_mesh_plane(mesh, z)})
        z += dz
    return hasil


def _shoelace(ring: List[Pt]) -> float:
    s = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def _point_in_ring(p: Pt, ring: List[Pt]) -> bool:
    """Even-odd ray casting (ring tanpa duplikat titik awal)."""
    dalam = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > p[1]) != (y2 > p[1]):
            xin = x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1)
            if p[0] < xin:
                dalam = not dalam
    return dalam


def _d_pt_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 < 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


@require_cad
def wall_thickness_from_rings(rings: Sequence[List[Pt]]) -> Dict[str, object]:
    """Tebal dinding dari ring irisan: pasangkan ring dalam dengan penampung
    terluarnya, tebal = jarak minimum vertex-dalam → segmen-luar."""
    if len(rings) < 2:
        return {"pairs": [], "min": None}
    urut = sorted(rings, key=_shoelace, reverse=True)
    pasangan: List[Dict[str, object]] = []
    for i in range(1, len(urut)):
        dalam = urut[i]
        wadah = None
        for j in range(i - 1, -1, -1):
            luar = urut[j]
            if _point_in_ring(dalam[0], luar):
                wadah = luar
                break
        if wadah is None:
            continue
        tmin = min(_d_pt_seg(px, py, wadah[k][0], wadah[k][1],
                             wadah[(k + 1) % len(wadah)][0],
                             wadah[(k + 1) % len(wadah)][1])
                   for (px, py) in dalam for k in range(len(wadah)))
        pasangan.append({"inner_area": _shoelace(dalam), "outer_area": _shoelace(wadah),
                         "thickness": tmin})
    nilai = [p["thickness"] for p in pasangan]  # type: ignore[index]
    return {"pairs": pasangan, "min": min(nilai) if nilai else None}


@require_cad
def slice_svg(z: float, polylines: Sequence[List[Pt]], size: int = 240) -> str:
    """Render SVG satu irisan (stroke hitam, latar putih, label z)."""
    pts = [p for ring in polylines for p in ring]
    if not pts:
        return (f'<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" '
                f'viewBox="0 0 {size} {size}">\n<text x="8" y="20" font-size="12">z={z:.3f} (kosong)</text>\n</svg>\n')
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    s = (size - 40) / span
    ox = (size - (max(xs) - min(xs)) * s) / 2 - min(xs) * s
    oy = (size - (max(ys) - min(ys)) * s) / 2 - min(ys) * s

    def px(p: Pt) -> Pt:
        return (p[0] * s + ox, size - (p[1] * s + oy))

    bag = [f'<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" '
           f'viewBox="0 0 {size} {size}">',
           f'<rect width="{size}" height="{size}" fill="#ffffff"/>',
           f'<text x="8" y="20" font-family="monospace" font-size="12">z = {z:.3f} mm</text>',
           '<g fill="none" stroke="#000000" stroke-width="1.5">']
    for ring in polylines:
        d = "M " + " L ".join(f"{px(p)[0]:.2f} {px(p)[1]:.2f}" for p in ring) + " Z"
        bag.append(f'<path d="{d}"/>')
    bag += ["</g>", "</svg>"]
    return "\n".join(bag) + "\n"


@require_cad
def slices_report(mesh: Mesh, dz: float = 0.2,
                  svg_dir: Optional[str] = None) -> Dict[str, object]:
    """Laporan tumpukan irisan + tebal dinding per level + SVG per irisan."""
    stack = slice_stack(mesh, dz)
    level: List[Dict[str, object]] = []
    for item in stack:
        rings = item["polylines"]  # type: ignore[index]
        wall: Dict[str, object] = {}
        if len(rings) >= 2:
            wall = wall_thickness_from_rings(rings)
        svg = slice_svg(float(item["z"]), rings)  # type: ignore[arg-type]
        if svg_dir:
            import os
            os.makedirs(svg_dir, exist_ok=True)
            with open(os.path.join(svg_dir, f"slice_{item['z']:07.3f}.svg"), "w") as f:  # type: ignore[index]
                f.write(svg)
        level.append({"z": item["z"], "rings": len(rings),
                      "wall_min": wall.get("min"), "svg": svg[:60] + "…"})
    return {"dz": dz, "levels": level, "count": len(level)}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        from .mesh_core import hollow_cube, unit_cube
        kubus = unit_cube()

        m = mesh_metrics(kubus)
        ok = (abs(float(m["volume"]) - 1.0) < 1e-9 and abs(float(m["area"]) - 6.0) < 1e-9
              and m["watertight"] and m["genus"] == 0 and m["degenerate"] == 0)  # type: ignore[operator]
        hasil.append(("mesh_analysis.metrics", ok,
                      f"vol={m['volume']:.6f} genus={m['genus']} watertight={m['watertight']}"))

        rusak = Mesh(list(kubus.vertices),
                     list(kubus.faces) + [(0, 0, 1)], name="rusak")
        m2 = mesh_metrics(rusak)
        ok = int(m2["degenerate"]) >= 1  # type: ignore[operator]
        hasil.append(("mesh_analysis.degenerate", ok,
                      f"terdeteksi {m2['degenerate']} wajah degenerasi"))

        hc = hollow_cube(1.0, 1.0, 1.0, 0.2)
        tw = thin_wall_report(hc, min_wall=0.3)
        ok = (tw["samples"] >= 12 and tw["min"] is not None
              and abs(float(tw["min"]) - 0.2) < 1e-9 and int(tw["thin_regions"]) >= 12)  # type: ignore[operator]
        hasil.append(("mesh_analysis.thin_wall", ok,
                      f"min={tw['min']:.6f} (eks 0.2) tipis={tw['thin_regions']} dari {tw['samples']}"))

        ring = slice_mesh_plane(kubus, 0.5)
        ok = len(ring) == 1 and len(ring[0]) == 5
        if ok:
            r0 = ring[0]
            sudut = {(round(p[0], 6), round(p[1], 6)) for p in r0}
            ok = (sudut == {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}
                  and _key(r0[0]) == _key(r0[-1]))
        hasil.append(("mesh_analysis.slice_cube", ok,
                      f"ring={len(ring)} titik={len(ring[0]) if ring else 0} tertutup"))

        ring2 = slice_mesh_plane(hc, 0.5)
        wt = wall_thickness_from_rings(ring2)
        ok = (len(ring2) == 2 and wt["min"] is not None
              and abs(float(wt["min"]) - 0.2) < 1e-9)
        hasil.append(("mesh_analysis.slice_hollow", ok,
                      f"ring={len(ring2)} tebal={wt['min']:.6f} (eks 0.2)"))

        st = slice_stack(kubus, 0.2)
        ok = len(st) == 5 and all(len(s["polylines"]) == 1 for s in st)  # type: ignore[index]
        hasil.append(("mesh_analysis.stack", ok, f"{len(st)} level (eks 5)"))

        rep = slices_report(hc, 0.2)
        svg0 = str(rep["levels"][0]["svg"])  # type: ignore[index]
        svg = slice_svg(0.5, ring2)
        ok = ("<?xml" in svg0 and "<svg" in svg0 and rep["count"] == 5
              and 'stroke="#000000"' in svg and "z =" in svg
              and svg.count("<path") == 2)
        hasil.append(("mesh_analysis.slice_svg", ok,
                      f"level={rep['count']} path={svg.count('<path')}"))
    return hasil
