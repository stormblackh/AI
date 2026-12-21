"""
Prosedural Dunia: WFC, L-System, BSP, Noise Perlin/Value & Terrain Voxel.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.2: Procedural Level & Dungeon Grammar Generation —
Wave Function Collapse pada grid tile dengan aturan adjacensi (propagasi
kendala + backtracking), mesin aturan L-System, partisi ruang BSP, ekspor
peta ASCII/JSON. Teknik 16.14: Voxel & Heightmap Terrain Sculpting — Perlin
2D & value-noise 3D murni python ber-seed, fBm oktaf, pass erosi termal,
heightmap -> kolom voxel, carving gua via threshold noise 3D, ekspor
heightmap PNG-16-bit / JSON.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

# PRNG & noise murni-python (dipakai lintas modul paket) — implementasi di _noise.py.
from ._noise import PerlinNoise2D, SeededRandom, ValueNoise3D  # noqa: F401 (re-export)

# 4 arah tetangga (dx, dy) — dasar aturan WFC & erosi.
DIRS: Tuple[Tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))

# --- Teknik 16.2 — Wave Function Collapse (propagasi AC-3 + backtracking) ---
@dataclass
class TileSet:
    """Himpunan tile + aturan adjacensi per arah (dx, dy)."""
    tiles: List[str]
    neighbors: Dict[Tuple[str, Tuple[int, int]], Set[str]] = field(default_factory=dict)

    def add_rule(self, a: str, b: str, dirs: Optional[List[Tuple[int, int]]] = None) -> None:
        """Izinkan `a` bertetangga `b` pada arah `dirs` (default 4 arah), simetris."""
        for d in (dirs or list(DIRS)):
            self.neighbors.setdefault((a, d), set()).add(b)
            self.neighbors.setdefault((b, (-d[0], -d[1])), set()).add(a)

    def allowed(self, a: str, b: str, d: Tuple[int, int]) -> bool:
        return b in self.neighbors.get((a, d), set())


def coastline_tileset() -> TileSet:
    """Tileset demo: laut (S) / pantai (C) / daratan (L); S tak boleh menempel L."""
    ts = TileSet(tiles=["S", "C", "L"])
    for a, b in (("S", "S"), ("L", "L"), ("C", "C"), ("S", "C"), ("C", "L")):
        ts.add_rule(a, b)  # pantai menjadi perantara laut <-> daratan
    return ts


class WaveFunctionCollapse:
    """WFC grid tile: pilih sel entropi minimum, collapse, propogasi, backtrack."""

    def __init__(self, tileset: TileSet, width: int, height: int,
                 seed: int = 0, weights: Optional[Dict[str, float]] = None) -> None:
        self.ts, self.w, self.h, self.seed = tileset, width, height, seed
        self.weights = weights or {}

    def generate(self) -> Optional[List[List[str]]]:
        """Collapse seluruh grid; None bila kontradiksi total (tileset tak konsisten)."""
        rng = SeededRandom(self.seed)
        grid: List[Set[str]] = [set(self.ts.tiles) for _ in range(self.w * self.h)]
        # Stack keputusan backtracking: (snapshot_grid, idx_sel, sisa_pilihan).
        back: List[Tuple[List[Set[str]], int, List[str]]] = []
        steps = 0
        while True:
            steps += 1
            if steps > 4 * self.w * self.h + 64:
                return None  # pengaman: pencarian terlalu dalam
            idx = self._min_entropy(grid, rng)
            if idx is None:
                return self._decode(grid)
            snapshot = [set(d) for d in grid]
            choices = self._weighted_order(grid[idx], rng)
            placed = False
            while choices and not placed:
                tile = choices.pop(0)
                grid[idx] = {tile}
                if self._propagate(grid, idx):
                    back.append((snapshot, idx, choices))
                    placed = True
                else:
                    grid = [set(d) for d in snapshot]  # restore, coba tile lain
            if placed:
                continue
            # Semua pilihan sel ini gagal -> backtrack ke keputusan sebelumnya.
            recovered = False
            while back and not recovered:
                snapshot, bidx, rem = back.pop()
                grid = [set(d) for d in snapshot]
                while rem:
                    tile = rem.pop(0)
                    grid[bidx] = {tile}
                    if self._propagate(grid, bidx):
                        back.append((snapshot, bidx, rem))
                        recovered = True
                        break
                    grid = [set(d) for d in snapshot]
            if not recovered:
                return None

    def _min_entropy(self, grid: List[Set[str]], rng: SeededRandom) -> Optional[int]:
        """Sel domain >1 terkecil; tie-break acak ber-seed (deterministik)."""
        order = list(range(len(grid)))
        rng.shuffle(order)
        best, best_size = None, None
        for i in order:
            n = len(grid[i])
            if n > 1 and (best_size is None or n < best_size):
                best, best_size = i, n
                if n == 2:
                    break  # entropi minimum matematis
        return best

    def _weighted_order(self, domain: Set[str], rng: SeededRandom) -> List[str]:
        """Urutan pilihan acak berbobot (bobot default seragam)."""
        remaining, order = sorted(domain), []
        while remaining:
            if self.weights:
                wts = [self.weights.get(t, 1.0) for t in remaining]
                r, acc, pick = rng.random() * sum(wts), 0.0, len(remaining) - 1
                for i, wt in enumerate(wts):
                    acc += wt
                    if r <= acc:
                        pick = i
                        break
                order.append(remaining.pop(pick))
            else:
                order.append(remaining.pop(rng.randrange(len(remaining))))
        return order

    def _propagate(self, grid: List[Set[str]], start: int) -> bool:
        """Propagasi kendala (gaya AC-3). False bila ada domain kosong."""
        queue: Deque[int] = deque([start])
        while queue:
            idx = queue.popleft()
            x, y, dom = idx % self.w, idx // self.w, grid[idx]
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.w and 0 <= ny < self.h):
                    continue
                nidx = ny * self.w + nx
                allowed: Set[str] = set()
                for t in dom:
                    allowed |= self.ts.neighbors.get((t, (dx, dy)), set())
                new_dom = grid[nidx] & allowed
                if not new_dom:
                    return False
                if len(new_dom) != len(grid[nidx]):
                    grid[nidx] = new_dom
                    queue.append(nidx)
        return True

    def _decode(self, grid: List[Set[str]]) -> Optional[List[List[str]]]:
        out: List[List[str]] = []
        for y in range(self.h):
            row = []
            for x in range(self.w):
                dom = grid[y * self.w + x]
                if len(dom) != 1:
                    return None
                row.append(next(iter(dom)))
            out.append(row)
        return out

    @staticmethod
    def validate(grid: List[List[str]], tileset: TileSet) -> bool:
        """Verifikasi semua pasangan tetangga memenuhi aturan adjacensi."""
        h, w = len(grid), len(grid[0])
        for y in range(h):
            for x in range(w):
                for dx, dy in DIRS:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        if not tileset.allowed(grid[y][x], grid[ny][nx], (dx, dy)):
                            return False
        return True


# --- Teknik 16.2 — L-System (aturan stokastik) + turtle polyline ---
class LSystem:
    """Mesin aturan L-System: derivasi string + interpretasi turtle 2D."""

    def __init__(self, axiom: str, rules: Dict[str, object],
                 angle_deg: float = 25.0, seed: int = 0) -> None:
        self.axiom, self.angle, self.seed = axiom, angle_deg, seed
        # Normalisasi: "F" -> [("FF", 1.0)] atau "F" -> [("F[+F]", 0.7), ...]
        self.rules: Dict[str, List[Tuple[str, float]]] = {
            sym: [(prod, 1.0)] if isinstance(prod, str) else list(prod)
            for sym, prod in rules.items()}

    def _pick(self, prods: List[Tuple[str, float]], rng: SeededRandom) -> str:
        if len(prods) == 1:
            return prods[0][0]
        r, acc = rng.random() * sum(w for _, w in prods), 0.0
        for p, w in prods:
            acc += w
            if r <= acc:
                return p
        return prods[-1][0]

    def iterate(self, n: int = 1) -> str:
        """Derivasi string sebanyak n generasi (stokastik, ber-seed)."""
        rng, s = SeededRandom(self.seed), self.axiom
        for _ in range(max(0, n)):
            parts = []
            for ch in s:
                prods = self.rules.get(ch)
                parts.append(self._pick(prods, rng) if prods else ch)
            s = "".join(parts)
        return s

    def to_polylines(self, s: str, step: float = 1.0) -> List[List[Tuple[float, float]]]:
        """Interpretasi turtle: F maju, +/- belok, [/] push-pop pose."""
        lines: List[List[Tuple[float, float]]] = []
        x, y, ang, stack = 0.0, 0.0, 90.0, []
        for ch in s:
            if ch == "F":
                nx = x + step * math.cos(math.radians(ang))
                ny = y + step * math.sin(math.radians(ang))
                if not lines or lines[-1][-1] != (x, y):
                    lines.append([(x, y), (nx, ny)])
                else:
                    lines[-1].append((nx, ny))
                x, y = nx, ny
            elif ch == "+":
                ang += self.angle
            elif ch == "-":
                ang -= self.angle
            elif ch == "[":
                stack.append((x, y, ang))
            elif ch == "]" and stack:
                x, y, ang = stack.pop()
        return lines


# --- Teknik 16.2 — BSP dungeon (partisi ruang + ruangan + koridor) ---
def bsp_partition(width: int, height: int, min_size: int = 6,
                  max_depth: int = 4, seed: int = 0) -> List[Tuple[int, int, int, int]]:
    """Partisi BSP rekursif -> daftar leaf (x, y, w, h). Deterministik ber-seed."""
    rng = SeededRandom(seed)
    leaves: List[Tuple[int, int, int, int]] = []

    def split(x: int, y: int, w: int, h: int, depth: int) -> None:
        can_h, can_v = h >= 2 * min_size, w >= 2 * min_size
        if depth >= max_depth or not (can_h or can_v):
            leaves.append((x, y, w, h))
            return
        horizontal = (rng.random() < 0.5) if (can_h and can_v) else can_h
        if horizontal:
            cut = min_size + rng.randrange(h - 2 * min_size + 1)
            split(x, y, w, cut, depth + 1)
            split(x, y + cut, w, h - cut, depth + 1)
        else:
            cut = min_size + rng.randrange(w - 2 * min_size + 1)
            split(x, y, cut, h, depth + 1)
            split(x + cut, y, w - cut, h, depth + 1)

    split(0, 0, width, height, 0)
    return leaves


def generate_dungeon(width: int = 33, height: int = 21, seed: int = 0,
                     min_size: int = 6, max_depth: int = 4,
                     padding: int = 1) -> Dict[str, object]:
    """Dungeon lengkap: BSP -> ruangan (inset) -> koridor L antar pusat ruangan."""
    grid = [[0] * width for _ in range(height)]  # 0 = dinding, 1 = lantai
    rooms: List[Dict[str, int]] = []
    for (x, y, w, h) in bsp_partition(width, height, min_size, max_depth, seed):
        rx, ry, rw, rh = x + padding, y + padding, w - 2 * padding, h - 2 * padding
        if rw < 1 or rh < 1:
            continue
        for yy in range(ry, ry + rh):
            for xx in range(rx, rx + rw):
                grid[yy][xx] = 1
        rooms.append({"x": rx, "y": ry, "w": rw, "h": rh,
                      "cx": rx + rw // 2, "cy": ry + rh // 2})
    rooms.sort(key=lambda r: (r["cy"], r["cx"]))
    corridors: List[Dict[str, int]] = []
    for a, b in zip(rooms, rooms[1:]):
        x0, y0, x1, y1 = a["cx"], a["cy"], b["cx"], b["cy"]
        for xx in range(min(x0, x1), max(x0, x1) + 1):
            grid[y0][xx] = 1
        for yy in range(min(y0, y1), max(y0, y1) + 1):
            grid[yy][x1] = 1
        corridors.append({"from": [x0, y0], "to": [x1, y1]})
    return {"grid": grid, "rooms": rooms, "corridors": corridors, "seed": seed}


def grid_to_ascii(grid: List[List[int]], wall: str = "#", floor: str = ".") -> str:
    """Ekspor grid 0/1 menjadi peta ASCII (baris dipisah newline)."""
    return "\n".join("".join(floor if c else wall for c in row) for row in grid)


def export_map_json(path: str, dungeon: Dict[str, object]) -> Dict[str, object]:
    """Tulis peta dungeon ke file JSON; mengembalikan payload yang sama."""
    payload = {"grid": dungeon["grid"], "rooms": dungeon["rooms"],
               "corridors": dungeon.get("corridors", []),
               "ascii": grid_to_ascii(dungeon["grid"])}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


# --- Teknik 16.14 — Heightmap, erosi, voxel, gua 3D, ekspor PNG-16 ---
def generate_heightmap(width: int, height: int, seed: int = 0, scale: float = 0.08,
                       octaves: int = 4, gain: float = 0.5,
                       lacunarity: float = 2.0) -> List[List[float]]:
    """Heightmap fBm Perlin di [0, 1] (deterministik terhadap seed)."""
    noise = PerlinNoise2D(seed)
    return [[(noise.fbm(x * scale, y * scale, octaves, lacunarity, gain) + 1.0) / 2.0
             for x in range(width)] for y in range(height)]


def erode(heightmap: List[List[float]], iterations: int = 3,
          talus: float = 0.05, rate: float = 0.5) -> List[List[float]]:
    """Erosi termal 'erosion-ish': material pindah bila beda tetangga melebihi talus."""
    h, w = len(heightmap), len(heightmap[0])
    hm = [row[:] for row in heightmap]
    for _ in range(max(0, iterations)):
        for y in range(h):
            for x in range(w):
                lowest, low_d = None, 0.0
                for dx, dy in DIRS:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and hm[y][x] - hm[ny][nx] > low_d:
                        low_d, lowest = hm[y][x] - hm[ny][nx], (nx, ny)
                if lowest is not None and low_d > talus:
                    move = (low_d - talus) * rate * 0.5
                    hm[y][x] -= move
                    hm[lowest[1]][lowest[0]] += move
    return hm


def _block_type(v: float) -> str:
    """Klasifikasi blok puncak kolom voxel dari ketinggian ternormalisasi."""
    if v < 0.35:
        return "air"  # permukaan air
    if v < 0.45:
        return "sand"
    if v < 0.65:
        return "grass"
    if v < 0.85:
        return "rock"
    return "snow"


def heightmap_to_voxels(heightmap: List[List[float]],
                        max_height: int = 16) -> List[Dict[str, object]]:
    """Ekspor kolom voxel: satu entri per sel (x, z, tinggi int, blok puncak)."""
    cols: List[Dict[str, object]] = []
    for y, row in enumerate(heightmap):
        for x, v in enumerate(row):
            level = 0 if v < 0.35 else max(1, int(round(v * max_height)))
            cols.append({"x": x, "z": y, "height": level, "top": _block_type(v)})
    return cols


def carve_caves(size_x: int, size_y: int, size_z: int, seed: int = 0,
                frequency: float = 0.13, threshold: float = 0.62) -> List[List[List[bool]]]:
    """Grid 3D soliditas: True = udara (gua) bila noise3D > threshold. grid[z][y][x]."""
    noise = ValueNoise3D(seed)
    return [[[noise.noise(x * frequency, y * frequency, z * frequency) > threshold
              for x in range(size_x)] for y in range(size_y)] for z in range(size_z)]


def png_chunk(tag: bytes, data: bytes) -> bytes:
    """Satu chunk PNG: length + tag + data + CRC32 (dipakai juga assets.py)."""
    return struct.pack(">I", len(data)) + tag + data + struct.pack(
        ">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png16_heightmap(path: str, heightmap: List[List[float]]) -> str:
    """Tulis heightmap [0,1] sebagai PNG grayscale 16-bit murni-python."""
    h, w = len(heightmap), len(heightmap[0])
    raw = bytearray()
    for row in heightmap:
        raw.append(0)  # filter byte 0 (None) per scanline
        for v in row:
            raw += struct.pack(">H", max(0, min(65535, int(round(v * 65535)))))
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)  # bitdepth 16, color 0
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(png_chunk(b"IHDR", ihdr))
        f.write(png_chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        f.write(png_chunk(b"IEND", b""))
    return path


def export_terrain_json(path: str, heightmap: List[List[float]],
                        voxels: Optional[List[Dict[str, object]]] = None) -> Dict[str, object]:
    """Ekspor terrain (heightmap + voxel opsional) ke JSON."""
    payload: Dict[str, object] = {"width": len(heightmap[0]), "height": len(heightmap),
                                  "heightmap": heightmap, "voxels": voxels or []}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload
