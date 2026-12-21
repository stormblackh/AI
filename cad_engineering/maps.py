"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.8: Depth-Map & Normal-Map Conditioning.

Pengondisian peta kedalaman & normal dari heightfield (murni python):
- depth map grayscale → PNG (writer PNG murni: zlib + struct, filter 0)
- normal map RGB dari beda hingga (finite differences), z ke atas
- garis kontur level iso → SVG (marching squares 16 kasus)
- render hillshade lambert.

Writer PNG murni (IHDR/IDAT/IEND + CRC) dan reader PNG internal untuk
verifikasi — tanpa dependensi pihak-ketiga.
"""
from __future__ import annotations

import math
import struct
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad

Hf = List[List[float]]          # baris y → kolom x, nilai 0..1
Gray = List[List[int]]
RGB = List[List[Tuple[int, int, int]]]

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
Seg2 = Tuple[Tuple[float, float], Tuple[float, float]]  # satu segmen kontur


# ---------------------------------------------------------------------------
# Writer/reader PNG murni
# ---------------------------------------------------------------------------
def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def _png_bytes(rows_raw: bytes, w: int, h: int, color: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)
    return (_PNG_SIG + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(rows_raw, 9)) + _chunk(b"IEND", b""))


@require_cad
def gray_png(hf: Hf) -> bytes:
    """Depth map: heightfield 0..1 → grayscale PNG (bit 8, warna 0)."""
    h = len(hf)
    w = len(hf[0])
    raw = bytearray()
    for y in range(h):
        raw += b"\x00"  # filter 0
        raw += bytes(_g8(hf[y][x]) for x in range(w))
    return _png_bytes(bytes(raw), w, h, 0)


@require_cad
def rgb_png(peta: RGB) -> bytes:
    """Normal map dsb.: baris (r,g,b) → PNG warna 24-bit (filter 0)."""
    h = len(peta)
    w = len(peta[0])
    raw = bytearray()
    for y in range(h):
        raw += b"\x00"
        for x in range(w):
            r, g, b = peta[y][x]
            raw += bytes((r & 255, g & 255, b & 255))
    return _png_bytes(bytes(raw), w, h, 2)


@require_cad
def read_png(data: bytes) -> Tuple[int, int, int, List[List[int]]]:
    """Reader PNG internal (untuk verifikasi): kembalikan (w, h, warna, baris).

    Mendukung bit-8, warna 0/2, filter 0 (output writer kita).
    """
    if data[:8] != _PNG_SIG:
        raise ValueError("bukan berkas PNG (magic salah)")
    pos = 8
    w = h = warna = 0
    idat = b""
    while pos + 8 <= len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, _d, warna, _c, _i, _a = struct.unpack(">IIBBBBB", payload)
        elif tag == b"IDAT":
            idat += payload
        elif tag == b"IEND":
            break
    raw = zlib.decompress(idat)
    stride = w * (3 if warna == 2 else 1) + 1
    if len(raw) < h * stride:
        raise ValueError("data PNG terpotong")
    rows: List[List[int]] = []
    for y in range(h):
        baris = raw[y * stride:(y + 1) * stride]
        if baris[0] != 0:
            raise ValueError("filter PNG tidak didukung reader internal")
        rows.append(list(baris[1:]))
    return w, h, warna, rows


def _g8(v: float) -> int:
    return max(0, min(255, int(round(v * 255.0))))


# ---------------------------------------------------------------------------
# Normal map (finite differences) & hillshade
# ---------------------------------------------------------------------------
@require_cad
def normals_from_heightfield(hf: Hf) -> List[List[Tuple[float, float, float]]]:
    """Normal permukaan per sel: n ~ (-dh/dx, -dh/dy, 1), dinormalisasi."""
    h = len(hf)
    w = len(hf[0])

    def val(x: int, y: int) -> float:
        return hf[y][x]

    out: List[List[Tuple[float, float, float]]] = []
    for y in range(h):
        baris: List[Tuple[float, float, float]] = []
        for x in range(w):
            if w == 1:
                dx = 0.0
            elif x == 0:
                dx = val(1, y) - val(0, y)
            elif x == w - 1:
                dx = val(w - 1, y) - val(w - 2, y)
            else:
                dx = (val(x + 1, y) - val(x - 1, y)) / 2.0
            if h == 1:
                dy = 0.0
            elif y == 0:
                dy = val(x, 1) - val(x, 0)
            elif y == h - 1:
                dy = val(x, h - 1) - val(x, h - 2)
            else:
                dy = (val(x, y + 1) - val(x, y - 1)) / 2.0
            n = (-dx, -dy, 1.0)
            L = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
            baris.append((n[0] / L, n[1] / L, n[2] / L))
        out.append(baris)
    return out


def normal_to_rgb(n: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Normal [-1,1] → RGB [0,255] (konvensi normal map standar)."""
    return (_g8((n[0] + 1.0) / 2.0), _g8((n[1] + 1.0) / 2.0), _g8((n[2] + 1.0) / 2.0))


@require_cad
def normal_map(hf: Hf) -> RGB:
    """Normal map RGB dari heightfield."""
    return [[normal_to_rgb(n) for n in baris] for baris in normals_from_heightfield(hf)]


@require_cad
def hillshade(hf: Hf, cahaya: Tuple[float, float, float] = (-0.5, 0.5, 1.0),
               ambien: float = 0.25) -> Gray:
    """Hillshade lambert: 255·(ambien + (1-ambien)·max(0, n·L̂))."""
    L = math.sqrt(cahaya[0] ** 2 + cahaya[1] ** 2 + cahaya[2] ** 2) or 1.0
    Ln = (cahaya[0] / L, cahaya[1] / L, cahaya[2] / L)
    out: Gray = []
    for baris in normals_from_heightfield(hf):
        baris_g: List[int] = []
        for n in baris:
            d = max(0.0, n[0] * Ln[0] + n[1] * Ln[1] + n[2] * Ln[2])
            baris_g.append(_g8(ambien + (1.0 - ambien) * d))
        out.append(baris_g)
    return out


# ---------------------------------------------------------------------------
# Kontur (marching squares) → SVG
# ---------------------------------------------------------------------------
# indeks kasus: bit tl=8, tr=4, br=2, bl=1 (nilai > level);
# tepi sel: 0=atas, 1=kanan, 2=bawah, 3=kiri.
_SEG: Dict[int, List[Tuple[int, int]]] = {
    0: [], 1: [(3, 2)], 2: [(2, 1)], 3: [(3, 1)], 4: [(0, 1)],
    5: [(0, 3), (2, 1)], 6: [(0, 2)], 7: [(0, 3)], 8: [(0, 3)], 9: [(0, 2)],
    10: [(0, 1), (3, 2)], 11: [(0, 1)], 12: [(3, 1)], 13: [(2, 1)], 14: [(3, 2)],
    15: [],
}


@require_cad
def contours(hf: Hf, levels: Sequence[float]) -> Dict[float, List[Seg2]]:
    """Segmen kontur per level (koordinat grid: x kolom, y baris ke bawah)."""
    h = len(hf)
    w = len(hf[0])
    hasil: Dict[float, List[Seg2]] = {}
    for lvl in levels:
        segs: List[Seg2] = []
        for y in range(h - 1):
            for x in range(w - 1):
                tl, tr = hf[y][x], hf[y][x + 1]
                br, bl = hf[y + 1][x + 1], hf[y + 1][x]
                idx = ((tl > lvl) << 3) | ((tr > lvl) << 2) | ((br > lvl) << 1) | int(bl > lvl)
                for (e1, e2) in _SEG[idx]:
                    p1 = _pt_tepi(x, y, e1, lvl, tl, tr, br, bl)
                    p2 = _pt_tepi(x, y, e2, lvl, tl, tr, br, bl)
                    segs.append((p1, p2))
        hasil[lvl] = segs
    return hasil


def _pt_tepi(x: int, y: int, tepi: int, lvl: float,
             tl: float, tr: float, br: float, bl: float) -> Tuple[float, float]:
    """Titik potong tepi sel (interp linear) — tepi: 0 atas, 1 kanan, 2 bawah, 3 kiri."""
    if tepi == 0:
        t = (lvl - tl) / ((tr - tl) or 1e-12)
        return (x + t, float(y))
    if tepi == 1:
        t = (lvl - tr) / ((br - tr) or 1e-12)
        return (float(x + 1), y + t)
    if tepi == 2:
        t = (lvl - bl) / ((br - bl) or 1e-12)
        return (x + t, float(y + 1))
    t = (lvl - tl) / ((bl - tl) or 1e-12)
    return (float(x), y + t)


@require_cad
def contours_svg(hf: Hf, levels: Sequence[float], size: int = 240,
                 pad: int = 20) -> str:
    """SVG garis kontur multi-level (satu warna per level)."""
    w = len(hf[0])
    h = len(hf)
    s = (size - 2 * pad) / max(w - 1, h - 1, 1)
    palet = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    bag = ['<?xml version="1.0"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">',
           f'<rect width="{size}" height="{size}" fill="#ffffff"/>',
           '<g stroke-width="1.5" fill="none">']
    for i, lvl in enumerate(levels):
        warna = palet[i % len(palet)]
        bag.append(f'<g stroke="{warna}">')
        for (a, b) in contours(hf, [lvl])[lvl]:
            x1 = pad + a[0] * s
            y1 = pad + a[1] * s
            x2 = pad + b[0] * s
            y2 = pad + b[1] * s
            bag.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}"/>')
        bag.append("</g>")
    bag += ["</g>", "</svg>"]
    return "\n".join(bag) + "\n"


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        import tempfile
        ramp: Hf = [[x / 7.0 for x in range(8)] for _ in range(8)]

        byt = gray_png(ramp)
        ok = byt[:8] == _PNG_SIG
        w, h, warna, rows = read_png(byt)
        ok = ok and (w, h, warna) == (8, 8, 0) and rows[3][7] == 255 and rows[3][0] == 0
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(byt)
            nama = f.name
        with open(nama, "rb") as f:
            ok = ok and f.read()[:8] == _PNG_SIG  # tulis-baca ulang
        import os
        os.unlink(nama)
        hasil.append(("maps.depth_png", ok,
                      f"magic OK, IHDR 8x8 gray, px(7,3)={rows[3][7]} px(0,3)={rows[3][0]}"))

        peta = normal_map(ramp)
        byt2 = rgb_png(peta)
        w2, h2, warna2, rows2 = read_png(byt2)
        nx = -1.0 / math.sqrt(50.0)   # dh/dx = 1/7 → n ~ (-1/7, 0, 1)
        r_eks = round((nx + 1.0) / 2.0 * 255.0)
        px = rows2[3][12:15]          # piksel x=4 baris y=3 → byte 12..14 (r,g,b)
        ok = ((w2, h2, warna2) == (8, 8, 2) and px[0] == r_eks
              and px == [peta[3][4][0], peta[3][4][1], peta[3][4][2]])
        hasil.append(("maps.normal_png", ok,
                      f"px(4,3) r={px[0]} (eks {r_eks}), bytes={len(byt2)}"))

        puncak: Hf = [[max(0.0, 1.0 - math.hypot(x - 3.5, y - 3.5) / 4.0)
                       for x in range(8)] for y in range(8)]
        seg = contours(puncak, [0.5, 0.9])
        ok = len(seg[0.5]) >= 8 and len(seg[0.9]) == 0
        hasil.append(("maps.contours", ok,
                      f"lvl 0.5 → {len(seg[0.5])} segmen, lvl 0.9 → {len(seg[0.9])} (kosong)"))

        svg = contours_svg(puncak, [0.5, 0.9])
        ok = svg.startswith("<?xml") and "<svg" in svg and svg.count("<line") == len(seg[0.5])
        hasil.append(("maps.contours_svg", ok, f"garis={svg.count('<line')}"))

        hs = hillshade(puncak)
        nilai = [v for baris in hs for v in baris]
        ok = all(0 <= v <= 255 for v in nilai) and len(set(nilai)) > 4
        hasil.append(("maps.hillshade", ok,
                      f"min={min(nilai)} maks={maks(nilai)} variasi={len(set(nilai))}"))
    return hasil


def maks(xs: Sequence[int]) -> int:
    return max(xs)  # pembantu kecil untuk SMOKE di atas
