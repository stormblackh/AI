"""
Rencana Upgrade — Aspek 4 (OS-Level Control & Laptop Integration),
Teknik 4.5: Perceptual Hash Frame Deduplication

Dedup frame berbasis perceptual hash (dHash):
- dhash 64-bit murni: downsample grayscale 9x8 via integer box-filter
  (tanpa PIL) dari grid piksel numerik / buffer PPM (P5/P6) mentah,
- hamming distance + ambang,
- frame cache LRU,
- API keputusan skip 'unchanged',
- jalur opsional PIL untuk screenshot nyata (lazy, pip install Pillow).
"""

from __future__ import annotations

import struct
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

__all__ = ["dhash_grid", "dhash_ppm", "hamming_distance", "FrameCache",
           "ppm_parse", "grid_from_pil"]


Grid = Sequence[Sequence[int]]  # grid grayscale 0..255


def ppm_parse(data: bytes) -> Tuple[int, int, List[int]]:
    """
    Parser PPM minimalis (P5 grayscale / P6 RGB) → (w, h, piksel grayscale).
    Header: magic, width, height, maxval, lalu data biner.
    """
    # token header dipisah whitespace; komentar '#' diabaikan
    pos = 0
    tokens: List[bytes] = []
    while len(tokens) < 4:
        # lewati whitespace & komentar
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos] != 0x0A:
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    magic = tokens[0].decode("ascii")
    width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    pos += 1  # tepat satu whitespace setelah maxval
    if magic == "P5":
        raw = data[pos:pos + width * height]
        pixels = list(raw)
    elif magic == "P6":
        raw = data[pos:pos + width * height * 3]
        # luma approx: (2R + 5G + B) // 8 (integer, cepat)
        pixels = [(3 * raw[i] + 5 * raw[i + 1] + raw[i + 2]) // 8  # type: ignore[index]
                  for i in range(0, len(raw), 3)]
    else:
        raise ValueError(f"format PPM tidak didukung: {magic}")
    if len(pixels) < width * height:
        raise ValueError("data PPM terpotong")
    return width, height, pixels


def _downsample(pixels: List[int], width: int, height: int,
                cols: int = 9, rows: int = 8) -> List[List[int]]:
    """
    Box-filter downsample integer: grid rows x cols dari citra w x h.
    Setiap sel = rata-rata integer blok piksel yang bersesuaian.
    """
    out: List[List[int]] = []
    for r in range(rows):
        y0 = r * height // rows
        y1 = max(y0 + 1, (r + 1) * height // rows)
        row: List[int] = []
        for c in range(cols):
            x0 = c * width // cols
            x1 = max(x0 + 1, (c + 1) * width // cols)
            total = count = 0
            for y in range(y0, y1):
                base = y * width
                for x in range(x0, x1):
                    total += pixels[base + x]
                    count += 1
            row.append(total // count if count else 0)
        out.append(row)
    return out


def dhash_grid(grid: Grid) -> int:
    """
    dHash 64-bit dari grid grayscale: bandingkan piksel kiri vs kanan
    pada grid 8 baris x 9 kolom (hasil downsample standar).
    """
    rows = [list(r) for r in grid]
    if len(rows) != 8 or any(len(r) < 9 for r in rows):
        raise ValueError("grid harus 8 baris x minimal 9 kolom "
                         "(panggil _downsample dulu)")
    bits = 0
    for r in range(8):
        for c in range(8):
            # piksel kiri lebih terang dari kanan → bit 1
            if rows[r][c] > rows[r][c + 1]:
                bits |= 1 << (r * 8 + c)
    return bits


def dhash_ppm(data: bytes) -> int:
    """dHash 64-bit dari buffer PPM (P5/P6) mentah."""
    w, h, pixels = ppm_parse(data)
    return dhash_grid(_downsample(pixels, w, h))


def hamming_distance(a: int, b: int) -> int:
    """Jarak hamming dua hash 64-bit."""
    return bin(a ^ b).count("1")


class FrameCache:
    """
    Cache LRU frame: bandingkan hash baru vs hash terakhir (dan riwayat);
    putuskan skip ('unchanged') bila jarak hamming ≤ threshold.
    """

    def __init__(self, threshold: int = 6, capacity: int = 64) -> None:
        self.threshold = threshold
        self.capacity = capacity
        self._lru: "OrderedDict[int, int]" = OrderedDict()  # hash → count

    def last_hash(self) -> Optional[int]:
        """Hash frame terakhir (None bila cache kosong)."""
        return next(reversed(self._lru)) if self._lru else None

    def observe(self, frame_hash: int) -> Tuple[bool, int]:
        """
        Catat hash frame; return (skip, distance_ke_terdekat).
        skip=True berarti frame 'unchanged' → aman dilewati.
        """
        # bandingkan ke frame terakhir
        last = self.last_hash()
        dist = hamming_distance(frame_hash, last) if last is not None else 999
        skip = dist <= self.threshold
        # catat ke LRU
        self._lru[frame_hash] = self._lru.get(frame_hash, 0) + 1
        self._lru.move_to_end(frame_hash)
        while len(self._lru) > self.capacity:
            self._lru.popitem(last=False)
        return skip, dist

    def observe_ppm(self, data: bytes) -> Tuple[bool, int]:
        """Kenyamanan: observasi buffer PPM."""
        return self.observe(dhash_ppm(data))

    def stats(self) -> dict:
        """Statistik cache."""
        return {"frames": len(self._lru), "threshold": self.threshold,
                "capacity": self.capacity}


def grid_from_pil(image) -> Grid:  # pragma: no cover - jalur opsional
    """
    Grid grayscale 9x8 dari objek PIL Image (lazy: pip install Pillow).
    Dipakai untuk screenshot nyata.
    """
    small = image.convert("L").resize((9, 8))
    return [[small.getpixel((c, r)) for c in range(9)] for r in range(8)]
