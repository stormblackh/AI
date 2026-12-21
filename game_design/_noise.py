"""
Primitif Procgen: PRNG Ber-seed & Noise Perlin/Value Murni-Python.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.2: Procedural Level & Dungeon Grammar Generation dan
Teknik 16.14: Voxel & Heightmap Terrain Sculpting — modul pembantu bersama:
PRNG deterministik (splitmix64), Perlin gradient noise 2D + fBm, dan
value-noise 3D; seluruhnya murni python (stdlib) dan deterministik terhadap
seed (dipakai procgen, systems, playtest).
"""
from __future__ import annotations

import math
from typing import List, Tuple

__all__ = ["SeededRandom", "PerlinNoise2D", "ValueNoise3D"]


class SeededRandom:
    """PRNG murni-python (splitmix64): seed sama -> urutan angka sama persis."""

    def __init__(self, seed: int) -> None:
        self._state = (seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF

    def next_uint64(self) -> int:
        s = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._state = s
        z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def random(self) -> float:
        """Float uniform di [0, 1)."""
        return self.next_uint64() / 2.0 ** 64

    def randrange(self, n: int) -> int:
        """Int uniform di [0, n)."""
        if n <= 0:
            raise ValueError("randrange memerlukan n > 0")
        return self.next_uint64() % n

    def choice(self, seq):
        """Pilih elemen acak dari seq."""
        return seq[self.randrange(len(seq))]

    def shuffle(self, seq: list) -> None:
        """Fisher-Yates in-place deterministik."""
        for i in range(len(seq) - 1, 0, -1):
            j = self.randrange(i + 1)
            seq[i], seq[j] = seq[j], seq[i]


class PerlinNoise2D:
    """Perlin gradient noise 2D klasik dengan tabel permutasi ber-seed."""

    _GRADS: Tuple[Tuple[float, float], ...] = (
        (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
        (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
    )

    def __init__(self, seed: int = 1337) -> None:
        rng = SeededRandom(seed)
        perm = list(range(256))
        rng.shuffle(perm)
        self._perm = perm + perm  # diduplikasi agar indexing aman

    def _dot(self, ix: int, iy: int, dx: float, dy: float) -> float:
        g = self._GRADS[self._perm[(self._perm[ix & 255] + (iy & 255)) & 255] & 7]
        return g[0] * dx + g[1] * dy

    def noise(self, x: float, y: float) -> float:
        """Noise mentah ~[-1, 1]; deterministik terhadap seed."""
        x0, y0 = math.floor(x), math.floor(y)
        dx, dy = x - x0, y - y0
        u = dx * dx * dx * (dx * (dx * 6.0 - 15.0) + 10.0)  # fade quintic
        v = dy * dy * dy * (dy * (dy * 6.0 - 15.0) + 10.0)
        n00 = self._dot(x0, y0, dx, dy)
        n10 = self._dot(x0 + 1, y0, dx - 1.0, dy)
        n01 = self._dot(x0, y0 + 1, dx, dy - 1.0)
        n11 = self._dot(x0 + 1, y0 + 1, dx - 1.0, dy - 1.0)
        a, b = n00 + u * (n10 - n00), n01 + u * (n11 - n01)
        return a + v * (b - a)

    def fbm(self, x: float, y: float, octaves: int = 4,
            lacunarity: float = 2.0, gain: float = 0.5) -> float:
        """Fractal Brownian Motion: penjumlahan oktaf, ternormalisasi ~[-1, 1]."""
        total, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
        for _ in range(max(1, octaves)):
            total += amp * self.noise(x * freq, y * freq)
            norm += amp
            amp *= gain
            freq *= lacunarity
        return total / norm


class ValueNoise3D:
    """Value-noise 3D dengan hash integer ber-seed — untuk carving gua."""

    def __init__(self, seed: int = 7) -> None:
        self._seed = (seed ^ 0x5DEECE66D) & 0xFFFFFFFF

    def _hash(self, xi: int, yi: int, zi: int) -> float:
        h = (self._seed ^ (xi * 374761393) ^ (yi * 668265263) ^ (zi * 1440662683)) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        h ^= h >> 16
        return (h & 0x7FFFFFFF) / 2147483647.0

    def noise(self, x: float, y: float, z: float) -> float:
        """Interpolasi trilinear hash sudut grid dengan smoothstep, hasil [0, 1]."""
        xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
        fx, fy, fz = x - xi, y - yi, z - zi
        sx, sy, sz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
        c000, c100 = self._hash(xi, yi, zi), self._hash(xi + 1, yi, zi)
        c010, c110 = self._hash(xi, yi + 1, zi), self._hash(xi + 1, yi + 1, zi)
        c001, c101 = self._hash(xi, yi, zi + 1), self._hash(xi + 1, yi, zi + 1)
        c011, c111 = self._hash(xi, yi + 1, zi + 1), self._hash(xi + 1, yi + 1, zi + 1)

        def lerp(a: float, b: float, t: float) -> float:
            return a + (b - a) * t

        return lerp(lerp(lerp(c000, c100, sx), lerp(c010, c110, sx), sy),
                    lerp(lerp(c001, c101, sx), lerp(c011, c111, sx), sy), sz)
