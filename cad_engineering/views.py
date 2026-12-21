"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.1: Automated Multi-View Orthographic Rendering.

Render ortografik 6 bidang (front/back/left/right/top/bottom) dari sebuah Mesh:
- hidden-line-lite: culling normal-wajah (backface) + urut painter (z-sort)
- raster murni ke grid ASCII atau citra PPM (P6) grayscale
- contact sheet komposit kanvas 2x3 dengan pemisah.

Konvensi sudut ketiga (third angle): viewer front dari +z, top dari +y
(dengan -z naik di layar), dst — lihat VIEW_DEFS.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad
from .mesh_core import Mesh

Vec3 = Tuple[float, float, float]
Pt2 = Tuple[float, float]

# Definisi 6 pandangan: u = sumbu-kanan layar, v = sumbu-atas layar,
# view = arah dari objek ke penonton (normal wajah menghadap sini → terlihat).
VIEW_DEFS: Dict[str, Dict[str, object]] = {
    "front":   {"u": (1, 0, 0),  "v": (0, 1, 0),  "view": (0, 0, 1),  "label": "FRONT"},
    "back":    {"u": (-1, 0, 0), "v": (0, 1, 0),  "view": (0, 0, -1), "label": "BACK"},
    "right":   {"u": (0, 0, -1), "v": (0, 1, 0),  "view": (1, 0, 0),  "label": "RIGHT"},
    "left":    {"u": (0, 0, 1),  "v": (0, 1, 0),  "view": (-1, 0, 0), "label": "LEFT"},
    "top":     {"u": (1, 0, 0),  "v": (0, 0, -1), "view": (0, 1, 0),  "label": "TOP"},
    "bottom":  {"u": (1, 0, 0),  "v": (0, 0, 1),  "view": (0, -1, 0), "label": "BOTTOM"},
}
VIEW_ORDER: Tuple[str, ...] = ("front", "back", "right", "left", "top", "bottom")

_ASCII_LEVEL = ".:-=+*#%@"  # indeks 1..9 dipakai untuk isi; 0/latar = spasi


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


# cahaya dunia tetap (deterministik) untuk shading lambert
_LIGHT: Vec3 = (0.35, 0.5, 0.8)
_LIGHT_N: Vec3 = (0.35 / math.sqrt(1.0125), 0.5 / math.sqrt(1.0125),
                  0.8 / math.sqrt(1.0125))


def _shade(n_unit: Vec3) -> float:
    """Shade lambert 0..1: 0.25 ambien + 0.75 difus."""
    return 0.25 + 0.75 * max(0.0, _dot(n_unit, _LIGHT_N))


@require_cad
def visible_faces(mesh: Mesh, view: str) -> List[Dict[str, object]]:
    """Wajah terlihat untuk satu pandangan: culling + urut painter (jauh → dekat).

    Hasil: list of {'depth', 'tri2d': (p0,p1,p2), 'shade', 'normal'}.
    """
    if view not in VIEW_DEFS:
        raise ValueError(f"pandangan tidak dikenal: {view!r}")
    d = VIEW_DEFS[view]
    u_ax, v_ax, vdir = d["u"], d["v"], d["view"]  # type: ignore[index]
    normals = mesh.face_normals()
    V = mesh.vertices
    out: List[Dict[str, object]] = []
    for i, (a, b, c) in enumerate(mesh.faces):
        n = normals[i]
        if _dot(n, vdir) <= 1e-9:      # backface / edge-on → buang
            continue
        centroid = ((V[a][0] + V[b][0] + V[c][0]) / 3.0,
                    (V[a][1] + V[b][1] + V[c][1]) / 3.0,
                    (V[a][2] + V[b][2] + V[c][2]) / 3.0)
        depth = _dot(centroid, vdir)
        tri = ((_dot(V[a], u_ax), _dot(V[a], v_ax)),
               (_dot(V[b], u_ax), _dot(V[b], v_ax)),
               (_dot(V[c], u_ax), _dot(V[c], v_ax)))
        out.append({"depth": depth, "tri2d": tri, "shade": _shade(n),
                    "normal": n, "face": i})
    out.sort(key=lambda x: float(x["depth"]))  # painter: jauh digambar dulu
    return out


def _map_tampilan(mesh: Mesh, w: int, h: int, view: str):
    """Kembalikan (fungsi px, daftar wajah terlihat, bbox proyeksi)."""
    d = VIEW_DEFS[view]
    u_ax, v_ax = d["u"], d["v"]  # type: ignore[index]
    V = mesh.vertices
    us = [_dot(v, u_ax) for v in V]
    vs = [_dot(v, v_ax) for v in V]
    umin, umax = min(us), max(us)
    vmin, vmax = min(vs), max(vs)
    du = max(umax - umin, 1e-9)
    dv = max(vmax - vmin, 1e-9)
    s = min((w - 2) / du, (h - 2) / dv)
    ox = (w - du * s) / 2.0
    oy = (h - dv * s) / 2.0

    def px(p: Pt2) -> Pt2:
        return ((p[0] - umin) * s + ox, (vmax - p[1]) * s + oy)

    return px, visible_faces(mesh, view), (umin, umax, vmin, vmax)


def _raster(mesh: Mesh, view: str, w: int, h: int) -> List[List[Optional[float]]]:
    """Grid shade (None = latar) hasil painter + isi barycentrik."""
    px, faces, _ = _map_tampilan(mesh, w, h, view)
    grid: List[List[Optional[float]]] = [[None] * w for _ in range(h)]
    for f in faces:
        tri = f["tri2d"]  # type: ignore[index]
        shade = float(f["shade"])  # type: ignore[index]
        p0, p1, p2 = px(tri[0]), px(tri[1]), px(tri[2])  # type: ignore[index]
        area = ((p1[0] - p0[0]) * (p2[1] - p0[1])
                - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if abs(area) < 1e-12:
            continue
        xlo = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        xhi = min(w - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        ylo = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        yhi = min(h - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        for y in range(ylo, yhi + 1):
            for x in range(xlo, xhi + 1):
                b1 = ((x - p0[0]) * (p2[1] - p0[1]) - (y - p0[1]) * (p2[0] - p0[0])) / area
                b2 = ((p1[0] - p0[0]) * (y - p0[1]) - (p1[1] - p0[1]) * (x - p0[0])) / area
                b0 = 1.0 - b1 - b2
                if b0 >= -1e-7 and b1 >= -1e-7 and b2 >= -1e-7:
                    grid[y][x] = shade
    return grid


@require_cad
def render_ascii(mesh: Mesh, width: int = 48, height: int = 24,
                  views: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
    """Render ASCII per pandangan → dict nama → baris teks."""
    if width < 8 or height < 4:
        raise ValueError("kanvas terlalu kecil (min 8x4)")
    daftar = list(views) if views else list(VIEW_ORDER)
    hasil: Dict[str, List[str]] = {}
    for nm in daftar:
        grid = _raster(mesh, nm, width, height)
        baris: List[str] = []
        for y in range(height):
            baris.append("".join(
                " " if cell is None else _ASCII_LEVEL[max(1, min(9, 1 + int(round(cell * 8))))]
                for cell in grid[y]))
        hasil[nm] = baris
    return hasil


def _ppm_bytes(gray: List[List[int]], w: int, h: int) -> bytes:
    """P6 RGB: tiap piksel abu → 3 byte (r=g=b)."""
    tubuh = bytearray()
    for y in range(h):
        tubuh += b"\x00"  # filter 0
        for g in gray[y]:
            gg = g & 255
            tubuh += bytes((gg, gg, gg))
    kepala = f"P6\n{w} {h}\n255\n".encode("ascii")
    return kepala + bytes(tubuh)


@require_cad
def render_ppm(mesh: Mesh, out_dir: Optional[str] = None, width: int = 96,
                height: int = 48) -> Dict[str, object]:
    """Render PPM (P6, latar putih, wajah abu tua) + contact sheet 2x3.

    Bila out_dir diberikan, tiap pandangan + contact sheet ditulis ke file.
    """
    daftar = list(VIEW_ORDER)
    views: Dict[str, Dict[str, object]] = {}
    for nm in daftar:
        grid = _raster(mesh, nm, width, height)
        gray = [[255 if c is None else 255 - int(round(c * 200)) for c in row]
                for row in grid]
        views[nm] = {"w": width, "h": height, "bytes": _ppm_bytes(gray, width, height)}

    # --- contact sheet 2 baris x 3 kolom dengan pemisah abu ---
    sep, mrg = 2, 160
    W = 3 * width + 2 * sep
    H = 2 * height + sep
    kanvas = [[mrg] * W for _ in range(H)]

    def tempel(gray: List[List[int]], kol: int, row: int) -> None:
        for y in range(height):
            for x in range(width):
                kanvas[row * (height + sep) + y][kol * (width + sep) + x] = gray[y][x]

    susunan = ("front", "right", "top", "back", "left", "bottom")
    for i, nm in enumerate(susunan):
        grid = _raster(mesh, nm, width, height)
        gray = [[255 if c is None else 255 - int(round(c * 200)) for c in row]
                for row in grid]
        tempel(gray, i % 3, i // 3)
    sheet = _ppm_bytes(kanvas, W, H)

    if out_dir:
        import os as _os
        _os.makedirs(out_dir, exist_ok=True)
        for nm, info in views.items():
            with open(_os.path.join(out_dir, f"{nm}.ppm"), "wb") as f:
                f.write(info["bytes"])  # type: ignore[arg-type]
        with open(_os.path.join(out_dir, "contact_sheet.ppm"), "wb") as f:
            f.write(sheet)
    return {"magic": "P6", "views": views, "sheet": sheet,
            "sheet_size": (W, H)}


@require_cad
def contact_sheet_ascii(mesh: Mesh, width: int = 48, height: int = 24) -> str:
    """Lembar kontak ASCII 2x3 dengan label pandangan + garis pemisah."""
    susunan = (("front", "right", "top"), ("back", "left", "bottom"))
    sel: List[List[List[str]]] = []
    for baris_views in susunan:
        rendered = render_ascii(mesh, width, height, list(baris_views))
        sel.append([rendered[nm] for nm in baris_views])
    lebar_sel = width + 2
    lbl_w = lebar_sel - 2
    garis = "+" + "+".join(["-" * lebar_sel] * 3) + "+"
    out = [garis]
    for nama_baris, row in zip(susunan, sel):
        label = "|" + "|".join(" " + str(VIEW_DEFS[nm]["label"]).center(lbl_w) + " "
                               for nm in nama_baris) + "|"
        out.append(label)
        for y in range(height):
            out.append("|" + "|".join(
                " " + cell[y].center(lbl_w) + " " for cell in row) + "|")
        out.append(garis)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        from .mesh_core import unit_cube
        kubus = unit_cube()

        ascii_v = render_ascii(kubus, 24, 12)
        ok = set(ascii_v) == set(VIEW_ORDER)
        detail = ""
        if ok:
            grid = ascii_v["front"]
            terisi = [(y, x) for y, row in enumerate(grid)
                      for x, ch in enumerate(row) if ch != " "]
            ys = [y for y, _ in terisi]
            xs = [x for _, x in terisi]
            y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
            # wajah tunggal hasilkan wilayah padat tanpa lubang di baris tengah
            padat = all(grid[y][x] != " "
                        for y in range(y0, y1 + 1)
                        for x in range(x0, x1 + 1))
            ok = padat and len(terisi) >= 60 and (y1 - y0) >= 8 and (x1 - x0) >= 8
            detail = f"front terisi={len(terisi)} px bbox=[{x0},{y0}]-[{x1},{y1}] padat={padat}"
        hasil.append(("views.ascii_front", ok, detail))

        # tumpukan 2 kubus: dari atas hanya wajah paling atas (painter)
        import math as _m
        kolom = unit_cube().translated(0, 0, 0.0)
        kolom2 = unit_cube().translated(0, 0, 1.0)
        gab = Mesh(list(kolom.vertices) + list(kolom2.vertices),
                   list(kolom.faces) + [(a + 8, b + 8, c + 8) for (a, b, c) in kolom2.faces],
                   name="stack")
        atas = visible_faces(gab, "top")
        ok = len(atas) >= 2 and float(atas[-1]["shade"]) > 0.0  # terdekat terakhir digambar  # noqa: E501
        detail = f"wajah terlihat dari atas={len(atas)} (ekspektasi >=2, painter terakhir=terdekat)"
        hasil.append(("views.painter_stack", ok, detail))

        ppm = render_ppm(kubus, None, 48, 24)
        sheet: bytes = ppm["sheet"]  # type: ignore[assignment]
        ok = (ppm["magic"] == "P6" and sheet.startswith(b"P6\n")
              and ppm["sheet_size"] == (3 * 48 + 4, 2 * 24 + 2))  # type: ignore[comparison-overlap]
        detail = f"magic=P6 sheet={ppm['sheet_size']}"
        hasil.append(("views.ppm_sheet", ok, detail))

        lembar = contact_sheet_ascii(kubus, 24, 12)
        ok = ("FRONT" in lembar and "TOP" in lembar and lembar.count("+") >= 4
              and all(len(b) == len(lembar.splitlines()[0]) for b in lembar.splitlines()))
        hasil.append(("views.contact_ascii", ok,
                      f"baris={len(lembar.splitlines())} label=FRONT/TOP ada"))

        # uji PPM benar-benar valid: baca ulang header + panjang body
        depan: bytes = ppm["views"]["front"]["bytes"]  # type: ignore[index]
        kepala, _, sisa = depan.partition(b"\n255\n")
        w_str, h_str = kepala.split(b"\n")[-1].split()
        ok = (kepala.startswith(b"P6\n") and int(w_str) == 48 and int(h_str) == 24
              and len(sisa) == 24 * (1 + 48 * 3))  # 24 baris × (filter + RGB)
        hasil.append(("views.ppm_parseback", ok,
                      f"header P6 48x24, body={len(sisa)} B (RGB)"))
    return hasil
