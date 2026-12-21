"""
Slicer Sprite-Sheet, Packer Atlas & Auto-Fit Hitbox Fisika.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.2D/16.7: 2D Sprite-Sheet & Tileset Grid Slicer /
Generator — metadata grid (cols/rows/margin/spacing), slicing ke daftar
frame, penulis PNG murni-python (zlib+struct) & PPM, packer rect shelf +
atlas JSON.
Rencana Upgrade — Aspek 16, Teknik 16.8: Physics Ragdoll & Collision Hitbox
Auto-Fitting — masker alpha grid -> dekomposisi rect greedy (aproksimasi
convex decomposition gaya Box2D), fitter capsule/circle untuk karakter,
rantai joint ragdoll dari daftar bone, output JSON body fisika.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .procgen import png_chunk  # penulis chunk PNG murni-python bersama


# ---------------------------------------------------------------------------
# Teknik 16.7 — Grid sprite-sheet: metadata + slicing.
# ---------------------------------------------------------------------------
@dataclass
class Frame:
    """Satu frame hasil slicing (koordinat dalam piksel sheet sumber)."""
    name: str
    index: int
    x: int
    y: int
    w: int
    h: int


@dataclass
class SpriteSheetGrid:
    """Metadata grid sprite-sheet: tile, kolom/baris, margin, spacing antar sel."""
    tile_w: int
    tile_h: int
    cols: int
    rows: int
    margin: int = 0
    spacing: int = 0

    def frame(self, index: int, prefix: str = "frame") -> Frame:
        """Hitung rect frame ke-`index` (urut kiri-ke-kanan, atas-ke-bawah)."""
        if not 0 <= index < self.cols * self.rows:
            raise IndexError(f"index frame {index} di luar grid {self.cols}x{self.rows}")
        col, row = index % self.cols, index // self.cols
        x = self.margin + col * (self.tile_w + self.spacing)
        y = self.margin + row * (self.tile_h + self.spacing)
        return Frame(f"{prefix}_{index}", index, x, y, self.tile_w, self.tile_h)

    def slice(self, prefix: str = "frame") -> List[Frame]:
        """Slice seluruh grid menjadi daftar frame."""
        return [self.frame(i, prefix) for i in range(self.cols * self.rows)]

    def sheet_size(self) -> Tuple[int, int]:
        """Ukuran total sheet (piksel) yang disiratkan metadata ini."""
        w = 2 * self.margin + self.cols * self.tile_w + (self.cols - 1) * self.spacing
        h = 2 * self.margin + self.rows * self.tile_h + (self.rows - 1) * self.spacing
        return w, h


# ---------------------------------------------------------------------------
# Teknik 16.7 — Penulis gambar murni-python (PNG RGBA 8-bit & PPM).
# ---------------------------------------------------------------------------
def write_png_rgba(path: str, rows: List[List[Tuple[int, int, int, int]]]) -> str:
    """Tulis PNG RGBA 8-bit dari matriks piksel (r, g, b, a) 0-255."""
    h, w = len(rows), len(rows[0])
    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter byte 0 per scanline
        for px in row:
            raw += struct.pack("4B", px[0] & 255, px[1] & 255, px[2] & 255, px[3] & 255)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)  # bitdepth 8, color 6 (RGBA)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(png_chunk(b"IHDR", ihdr))
        f.write(png_chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        f.write(png_chunk(b"IEND", b""))
    return path


def write_ppm(path: str, rows: List[List[Tuple[int, int, int]]], binary: bool = True) -> str:
    """Tulis PPM (P6 biner / P3 ASCII) dari matriks piksel RGB."""
    h, w = len(rows), len(rows[0])
    with open(path, "wb" if binary else "w") as f:
        if binary:
            f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
            for row in rows:
                for px in row:
                    f.write(bytes((px[0] & 255, px[1] & 255, px[2] & 255)))
        else:
            f.write(f"P3\n{w} {h}\n255\n")
            for row in rows:
                f.write(" ".join(f"{p[0]} {p[1]} {p[2]}" for p in row) + "\n")
    return path


# ---------------------------------------------------------------------------
# Teknik 16.7 — Packer atlas (algoritma shelf / rak).
# ---------------------------------------------------------------------------
@dataclass
class PackedAtlas:
    """Hasil packing: dimensi atlas + posisi frame."""
    width: int
    height: int
    frames: Dict[str, Dict[str, int]]

    def to_json(self) -> str:
        """Serialisasi atlas JSON (format mirip atlas TexturePacker)."""
        return json.dumps({"frames": self.frames, "meta": {
            "size": {"w": self.width, "h": self.height},
            "format": "RGBA8888", "packer": "game_design.shelf"}}, indent=1)


class ShelfPacker:
    """Packer rect 'shelf': urut tinggi-menurun, isi rak kiri-ke-kanan."""

    def __init__(self, max_width: int = 256, padding: int = 1) -> None:
        self.max_width = max(8, max_width)
        self.padding = max(0, padding)

    def pack(self, frames: List[Frame]) -> PackedAtlas:
        """Pack daftar frame -> atlas; frame ditempatkan tanpa rotasi."""
        items = sorted(frames, key=lambda f: (-f.h, f.w, f.index))
        placed: Dict[str, Dict[str, int]] = {}
        x = y = shelf_h = 0
        max_w = 0
        for f in items:
            need_w = f.w + self.padding
            if x + need_w > self.max_width and x > 0:  # rak penuh -> rak baru
                y += shelf_h
                x, shelf_h = 0, 0
            placed[f.name] = {"x": x, "y": y, "w": f.w, "h": f.h}
            x += need_w
            shelf_h = max(shelf_h, f.h + self.padding)
            max_w = max(max_w, x)
        width = min(self.max_width, max(max_w, 1))
        height = max(1, y + shelf_h)
        return PackedAtlas(width, height, placed)


def make_checker_frame_rows(frame: Frame, cell: int = 4
                            ) -> List[List[Tuple[int, int, int, int]]]:
    """Generator frame kotak-kotak sederhana (untuk uji tulis PNG)."""
    rows: List[List[Tuple[int, int, int, int]]] = []
    for yy in range(frame.h):
        row = []
        for xx in range(frame.w):
            on = ((xx // cell) + (yy // cell)) % 2 == 0
            row.append((200, 40, 40, 255) if on else (40, 40, 200, 255))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Teknik 16.8 — Hitbox auto-fit dari masker alpha.
# ---------------------------------------------------------------------------
def rects_from_mask(mask: List[List[bool]]) -> List[Tuple[int, int, int, int]]:
    """Dekomposisi rect greedy (aproksimasi convex decomposition Box2D-style).

    Menjamin: setiap rect hanya menutup sel True, dan union rect == seluruh
    sel True (tanpa tumpang tindih antar rect).
    """
    h = len(mask)
    w = len(mask[0]) if h else 0
    covered = [[False] * w for _ in range(h)]
    rects: List[Tuple[int, int, int, int]] = []
    for y in range(h):
        for x in range(w):
            if not mask[y][x] or covered[y][x]:
                continue
            ww = 1
            while x + ww < w and mask[y][x + ww] and not covered[y][x + ww]:
                ww += 1
            hh = 1
            while y + hh < h and all(mask[y + hh][x + k] and not covered[y + hh][x + k]
                                     for k in range(ww)):
                hh += 1
            for yy in range(y, y + hh):
                for xx in range(x, x + ww):
                    covered[yy][xx] = True
            rects.append((x, y, ww, hh))
    return rects


def mask_bounds(mask: List[List[bool]]) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box masker (x, y, w, h); None bila kosong."""
    h, w = len(mask), len(mask[0]) if mask else 0
    xs = [x for y in range(h) for x in range(w) if mask[y][x]]
    ys = [y for y in range(h) for x in range(w) if mask[y][x]]
    if not xs:
        return None
    return min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1


def fit_circle(mask: List[List[bool]]) -> Optional[Dict[str, object]]:
    """Fitter lingkaran pembulatan dari bounding box masker."""
    b = mask_bounds(mask)
    if b is None:
        return None
    x, y, w, h = b
    return {"type": "circle", "cx": x + w / 2.0, "cy": y + h / 2.0,
            "r": max(w, h) / 2.0}


def fit_capsule(mask: List[List[bool]]) -> Optional[Dict[str, object]]:
    """Fitter capsule (kapsul vertikal) untuk karakter humanoid dari masker."""
    b = mask_bounds(mask)
    if b is None:
        return None
    x, y, w, h = b
    r = w / 2.0
    y1 = y + r
    y2 = max(y1, y + h - r)  # jaga segmen valid bila tinggi < 2r
    return {"type": "capsule", "x": x + w / 2.0, "y1": y1, "y2": y2,
            "radius": r, "height": h}


# ---------------------------------------------------------------------------
# Teknik 16.8 — Ragdoll: rantai joint dari daftar bone.
# ---------------------------------------------------------------------------
@dataclass
class Bone:
    """Bone rangka: orang tua, panjang, sudut relatif (derajat, 0 = kanan)."""
    name: str
    parent: Optional[str]
    length: float
    angle_deg: float = 0.0


def build_ragdoll(bones: List[Bone],
                  joint_limit_deg: Tuple[float, float] = (-45.0, 45.0)
                  ) -> Dict[str, object]:
    """Bangun spesifikasi ragdoll: body capsule per bone + joint revolute berlimit.

    Posisi dunia dihitung menumpuk: tip bone = origin anak; joint tiap bone
    (kecuali root) berada di origin-nya sendiri.
    """
    by_name = {b.name: b for b in bones}
    bodies: List[Dict[str, object]] = []
    joints: List[Dict[str, object]] = []
    origin: Dict[str, Tuple[float, float]] = {}
    tip: Dict[str, Tuple[float, float]] = {}
    abs_angle: Dict[str, float] = {}
    for b in bones:
        if b.parent is None:
            o = (0.0, 0.0)
            ang = b.angle_deg
        else:
            if b.parent not in by_name:
                raise ValueError(f"bone {b.name}: parent {b.parent} tidak ada")
            o = tip[b.parent]
            ang = abs_angle[b.parent] + b.angle_deg
        t = (o[0] + b.length * math.cos(math.radians(ang)),
             o[1] + b.length * math.sin(math.radians(ang)))
        origin[b.name], tip[b.name], abs_angle[b.name] = o, t, ang
        bodies.append({"name": b.name, "shape": "capsule", "origin": [o[0], o[1]],
                       "tip": [t[0], t[1]], "length": b.length,
                       "angle_deg": round(ang, 3)})
        if b.parent is not None:
            joints.append({"name": f"joint_{b.parent}_{b.name}", "type": "revolute",
                           "bodies": [b.parent, b.name],
                           "anchor": [o[0], o[1]],
                           "limits_deg": list(joint_limit_deg)})
    return {"bodies": bodies, "joints": joints}


def build_physics_body_json(mask: List[List[bool]], name: str = "character",
                            bones: Optional[List[Bone]] = None) -> Dict[str, object]:
    """Gabungan hitbox + ragdoll menjadi satu dokumen JSON body fisika."""
    doc: Dict[str, object] = {
        "name": name,
        "hitboxes": [{"x": x, "y": y, "w": w, "h": h}
                     for (x, y, w, h) in rects_from_mask(mask)],
        "capsule": fit_capsule(mask),
        "circle": fit_circle(mask),
    }
    if bones:
        doc["ragdoll"] = build_ragdoll(bones)
    return doc
