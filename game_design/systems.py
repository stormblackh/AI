"""
Sistem Game: Kesulitan Adaptif, Musik Adaptif, NavMesh & Ekonomi Monte Carlo.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation). Teknik 16.9: Adaptive Difficulty & Telemetry Pacing Engine —
model performa pemain EWMA (kematian/akurasi/waktu), array level kesulitan
dengan interpolasi parameter, estimator stres, kurva pacing attack/rest.
Teknik 16.10: Procedural Soundscape & Adaptive Music Stem Mixer — layer stem
intensitas 0-1 + crossfade, pemetaan state -> intensitas, ekspor mix plan,
perintah ffmpeg amix. Teknik 16.11: NavMesh & Pathfinding Bottleneck
Analyzer — A* grid diagonal, flow field, chokepoint via betweenness jalur
terpendek, deteksi region tak terjangkau. Teknik 16.13: Economy & Loot-Drop
Monte Carlo Balancer — drop table, EV + varians per jam, indeks inflasi,
saran sink/source, 10 ribu run murni python.
"""
from __future__ import annotations

import bisect
import heapq
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .procgen import SeededRandom

# --- Teknik 16.9 — Kesulitan adaptif & pacing ---
def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))

class AdaptiveDifficulty:
    """Mesin kesulitan adaptif: EWMA performa -> level kontinu -> parameter."""

    def __init__(self, levels: List[Dict[str, object]], alpha: float = 0.35,
                 target_performance: float = 0.55, learning_rate: float = 0.6) -> None:
        if len(levels) < 2:
            raise ValueError("butuh minimal 2 level kesulitan")
        self.levels, self.alpha, self.target, self.lr = levels, _clamp01(alpha), target_performance, learning_rate
        self.level = (len(levels) - 1) / 2.0  # mulai dari tengah
        self.ewma_death, self.ewma_accuracy, self.ewma_time = 0.0, 1.0, 0.5  # time: rasio aktual/ideal

    def observe(self, death: bool = False, accuracy: float = 1.0,
                time_ratio: float = 1.0) -> Dict[str, float]:
        """Catat satu observasi telemetri; perbarui EWMA + geser level."""
        a = self.alpha
        self.ewma_death = (1 - a) * self.ewma_death + a * float(death)
        self.ewma_accuracy = (1 - a) * self.ewma_accuracy + a * _clamp01(accuracy)
        self.ewma_time = (1 - a) * self.ewma_time + a * max(0.0, time_ratio)
        old = self.level
        self.level = max(0.0, min(len(self.levels) - 1.0,
                                  self.level + self.lr * (self.performance() - self.target)))
        return {"performance": self.performance(), "stress": self.stress(),
                "level": self.level, "delta": self.level - old}

    def performance(self) -> float:
        """Skor performa pemain 0-1 dari tiga EWMA."""
        return _clamp01(0.50 * (1.0 - self.ewma_death) + 0.35 * self.ewma_accuracy
                        + 0.15 * (1.0 - _clamp01(self.ewma_time)))

    def stress(self) -> float:
        """Estimator stres: kematian baru + tekanan waktu mendominasi."""
        return _clamp01(0.6 * self.ewma_death + 0.4 * max(0.0, self.ewma_time - 0.5) / 0.5)

    def parameters(self) -> Dict[str, object]:
        """Parameter level saat ini: interpolasi linier antar level bertetangga."""
        i = min(int(math.floor(self.level)), len(self.levels) - 2)
        frac = self.level - i
        lo, hi = self.levels[i], self.levels[i + 1]
        out: Dict[str, object] = {}
        for k in lo:
            if isinstance(lo[k], (int, float)) and isinstance(hi.get(k), (int, float)):
                out[k] = lo[k] + (hi[k] - lo[k]) * frac  # lerp numerik
            else:
                out[k] = hi[k] if frac >= 0.5 else lo[k]  # non-numerik: nearest
        return out

    @staticmethod
    def pacing(t: float, period: float = 90.0, attack_frac: float = 0.6
               ) -> Tuple[str, float]:
        """Kurva pacing attack/rest: fase + intensitas target 0-1 pada waktu t."""
        cycle = (t % period) / period
        if cycle < attack_frac:
            return "attack", round(cycle / attack_frac, 3)
        return "rest", round(1.0 - (cycle - attack_frac) / (1.0 - attack_frac), 3)

# --- Teknik 16.10 — Mixer stem musik adaptif ---
@dataclass
class StemLayer:
    """Satu stem musik: aktif bila intensitas berada di jendela [lo, hi]."""
    name: str
    file: str
    lo: float  # batas bawah jendela intensitas
    hi: float  # batas atas jendela intensitas
    gain: float = 0.0  # gain aktual saat ini (menuju 0/1)

class AdaptiveMusicMixer:
    """Mixer stem adaptif: state gameplay -> intensitas -> crossfade gain."""

    STATE_INTENSITY: Dict[str, float] = {"menu": 0.05, "explore": 0.4, "combat": 0.9,
                                        "boss": 1.0, "victory": 0.25, "defeat": 0.1}

    def __init__(self, stems: List[StemLayer], fade_speed: float = 1.5,
                 intensity_speed: float = 0.8) -> None:
        self.stems, self.fade_speed, self.intensity_speed = stems, fade_speed, intensity_speed
        self.intensity = self.target_intensity = 0.1

    def set_state(self, state: str) -> float:
        """Set state gameplay; kembalikan intensitas targetnya."""
        if state not in self.STATE_INTENSITY:
            raise ValueError(f"state tak dikenal: {state} (pilihan: {sorted(self.STATE_INTENSITY)})")
        self.target_intensity = self.STATE_INTENSITY[state]
        return self.target_intensity

    def update(self, dt: float) -> None:
        """Maju dt detik: intensitas menuju target; gain tiap stem crossfade."""
        step = self.intensity_speed * dt
        self.intensity += max(-step, min(step, self.target_intensity - self.intensity))
        for s in self.stems:
            target = 1.0 if s.lo <= self.intensity <= s.hi else 0.0
            g = max(-self.fade_speed * dt, min(self.fade_speed * dt, target - s.gain))
            s.gain = _clamp01(s.gain + g)

    def mix_plan(self) -> List[Dict[str, object]]:
        """Rencana mix saat ini (untuk audio engine / logging)."""
        return [{"stem": s.name, "file": s.file, "gain": round(s.gain, 3),
                 "active": s.gain > 0.01, "window": [s.lo, s.hi]}
                for s in self.stems]

    def export_mix_plan(self, path: str) -> Dict[str, object]:
        """Tulis rencana mix ke JSON."""
        payload = {"intensity": round(self.intensity, 3), "stems": self.mix_plan()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        return payload

    def ffmpeg_amix_command(self, output: str = "mixdown.wav") -> List[str]:
        """Bangun argv ffmpeg: volume per stem + amix input aktif."""
        aktif = [s for s in self.stems if s.gain > 0.01]
        if not aktif:  # tak ada stem aktif -> 1 detik hening
            return ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-t", "1", output]
        cmd = ["ffmpeg", "-y"] + [a for s in aktif for a in ("-i", s.file)]
        parts = [f"[{i}:a]volume={s.gain:.3f}[g{i}]" for i, s in enumerate(aktif)]
        parts.append("".join(f"[g{i}]" for i in range(len(aktif)))
                     + f"amix=inputs={len(aktif)}:duration=longest:normalize=0[out]")
        return cmd + ["-filter_complex", ";".join(parts), "-map", "[out]", output]

# --- Teknik 16.11 — A* grid, flow field, chokepoint, region tak terjangkau ---
_DIRS8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))

class GridNav:
    """Analisis navigasi grid: nilai truthy = lantai (dapat dilalui)."""

    def __init__(self, grid: List[List[int]], diag_cost: float = math.sqrt(2)) -> None:
        self.grid = grid
        self.h, self.w = len(grid), len(grid[0]) if grid else 0
        self.diag_cost = diag_cost

    def passable(self, x: int, y: int) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h and bool(self.grid[y][x])

    def _h(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Heuristik oktil (admissible untuk 8 arah)."""
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return max(dx, dy) + (self.diag_cost - 1.0) * min(dx, dy)

    def astar(self, start: Tuple[int, int], goal: Tuple[int, int]
              ) -> Tuple[List[Tuple[int, int]], float]:
        """A* 8 arah dengan larang potong sudut; return (path, biaya)."""
        if not self.passable(*start) or not self.passable(*goal):
            return [], math.inf
        open_heap: List[Tuple[float, int, Tuple[int, int]]] = []
        counter = 0
        g: Dict[Tuple[int, int], float] = {start: 0.0}
        came: Dict[Tuple[int, int], Tuple[int, int]] = {}
        heapq.heappush(open_heap, (self._h(start, goal), counter, start))
        closed = set()
        while open_heap:
            _, _, cur = heapq.heappop(open_heap)
            if cur == goal:
                path = [cur]
                while path[-1] != start:
                    path.append(came[path[-1]])
                return path[::-1], g[cur]
            if cur in closed:
                continue
            closed.add(cur)
            cx, cy = cur
            for dx, dy in _DIRS8:
                nx, ny = cx + dx, cy + dy
                if not self.passable(nx, ny):
                    continue
                if dx and dy and not (self.passable(cx + dx, cy) and self.passable(cx, cy + dy)):
                    continue  # larang memotong sudut dinding
                step = self.diag_cost if (dx and dy) else 1.0
                ng = g[cur] + step
                if ng < g.get((nx, ny), math.inf):
                    g[(nx, ny)] = ng
                    came[(nx, ny)] = cur
                    counter += 1
                    heapq.heappush(open_heap, (ng + self._h((nx, ny), goal), counter, (nx, ny)))
        return [], math.inf

    def flow_field(self, goal: Tuple[int, int]
                   ) -> Tuple[List[List[float]], List[List[Tuple[int, int]]]]:
        """Dijkstra dari goal: medan integrasi (biaya) + arah langkah per sel."""
        cost: List[List[float]] = [[math.inf] * self.w for _ in range(self.h)]
        dirg: List[List[Tuple[int, int]]] = [[(0, 0)] * self.w for _ in range(self.h)]
        if not self.passable(*goal):
            return cost, dirg
        cost[goal[1]][goal[0]] = 0.0
        heap: List[Tuple[float, int, int]] = [(0.0, goal[0], goal[1])]
        while heap:
            c, x, y = heapq.heappop(heap)
            if c > cost[y][x]:
                continue
            for dx, dy in _DIRS8:
                nx, ny = x + dx, y + dy
                if not self.passable(nx, ny):
                    continue
                if dx and dy and not (self.passable(x + dx, y) and self.passable(x, y + dy)):
                    continue
                step = self.diag_cost if (dx and dy) else 1.0
                if c + step < cost[ny][nx]:
                    cost[ny][nx] = c + step
                    heapq.heappush(heap, (c + step, nx, ny))
        for y in range(self.h):
            for x in range(self.w):
                if cost[y][x] == math.inf or (x, y) == goal:
                    continue
                best, best_c = (0, 0), cost[y][x]
                for dx, dy in _DIRS8:
                    if (dx or dy) and self.passable(x + dx, y + dy) and cost[y + dy][x + dx] < best_c:
                        best, best_c = (dx, dy), cost[y + dy][x + dx]
                dirg[y][x] = best
        return cost, dirg

    def betweenness(self, goal: Tuple[int, int], max_samples: int = 128
                    ) -> Tuple[Dict[Tuple[int, int], int], int]:
        """Hitung berapa jalur terpendek melewati tiap sel (betweenness aproksimasi)."""
        floors = [(x, y) for y in range(self.h) for x in range(self.w)
                  if self.grid[y][x] and (x, y) != goal]
        if not floors:
            return {}, 0
        step = max(1, len(floors) // max_samples)
        samples = floors[::step][:max_samples]
        counts: Dict[Tuple[int, int], int] = {}
        for s in samples:
            for cell in self.astar(s, goal)[0]:  # sumber tak terjangkau -> path kosong
                counts[cell] = counts.get(cell, 0) + 1
        return counts, len(samples)

    def chokepoints(self, goal: Tuple[int, int], ratio: float = 0.8,
                    max_samples: int = 128) -> List[Dict[str, object]]:
        """Chokepoint = sel koridor yang dilalui jalur terpendek terbanyak.

        Sel goal + 8-tetangganya dikecualikan (gerbang trivial); ambang =
        ratio * hitungan maksimum di antara kandidat tersisa.
        """
        counts, n = self.betweenness(goal, max_samples)
        if n == 0:
            return []
        near_goal = {(goal[0] + dx, goal[1] + dy)
                     for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        kandidat = {c: v for c, v in counts.items()
                    if c != goal and c not in near_goal}
        if not kandidat:
            return []
        maks = max(kandidat.values())
        threshold = max(2.0, ratio * maks)
        out = [{"cell": list(c), "count": v, "fraction": round(v / maks, 3)}
               for c, v in kandidat.items() if v >= threshold]
        return sorted(out, key=lambda d: -d["count"])

    def unreachable_regions(self, start: Tuple[int, int]) -> List[Dict[str, object]]:
        """Unstuck analysis: region lantai yang tak terjangkau dari `start`."""
        visited: set = set()

        def flood(seed_cell: Tuple[int, int]) -> List[Tuple[int, int]]:
            comp, stack = [], [seed_cell]
            visited.add(seed_cell)
            while stack:
                cx, cy = stack.pop()
                comp.append((cx, cy))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nxt = (cx + dx, cy + dy)
                    if self.passable(*nxt) and nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            return comp

        if self.passable(*start):
            flood(start)  # tandai seluruh region yang terjangkau
        regions = []
        for y in range(self.h):
            for x in range(self.w):
                if self.grid[y][x] and (x, y) not in visited:
                    comp = flood((x, y))
                    regions.append({"size": len(comp), "sample_cell": list(comp[0])})
        return regions

# --- Teknik 16.13 — Ekonomi & loot-drop Monte Carlo ---
@dataclass
class DropEntry:
    """Satu entri drop table: bobot peluang, nilai emas, rentang kuantitas."""
    name: str
    weight: float
    value: float
    qty_lo: int = 1
    qty_hi: int = 1

@dataclass
class EconomyStats:
    """Statistik hasil simulasi ekonomi."""
    ev_per_hour: float
    analytic_ev_per_hour: float
    variance: float
    std: float
    runs: int

class EconomyBalancer:
    """Simulator Monte Carlo ekonomi drop + analisis inflasi + saran balancing."""

    def __init__(self, drops: List[DropEntry], kills_per_hour: int = 30,
                 sink_gold_per_hour: float = 400.0, seed: int = 0) -> None:
        if not drops:
            raise ValueError("drop table kosong")
        self.drops, self.kills_per_hour = drops, kills_per_hour
        self.sink, self.seed = sink_gold_per_hour, seed
        self._cum, acc = [], 0.0
        for d in drops:
            acc += max(0.0, d.weight)
            self._cum.append(acc)
        self._total = acc

    def analytic_ev_per_kill(self) -> float:
        """EV analitik per kill: sum(P(entry) * value * E[qty])."""
        ev = 0.0
        for d in self.drops:
            p = max(0.0, d.weight) / self._total
            qty = (d.qty_lo + d.qty_hi) / 2.0
            ev += p * d.value * qty
        return ev

    def _roll_kill(self, rng: SeededRandom) -> float:
        idx = bisect.bisect_right(self._cum, rng.random() * self._total)
        idx = min(idx, len(self.drops) - 1)
        d = self.drops[idx]
        qty = d.qty_lo if d.qty_hi <= d.qty_lo else d.qty_lo + rng.randrange(d.qty_hi - d.qty_lo + 1)
        return d.value * qty

    def simulate(self, runs: int = 10000, hours: float = 1.0,
                 seed: Optional[int] = None) -> List[float]:
        """Simulasi `runs` sesi bermain; return emas bersih per sesi (source-sink)."""
        rng = SeededRandom(self.seed if seed is None else seed)
        kills = max(1, int(round(self.kills_per_hour * hours)))
        return [sum(self._roll_kill(rng) for _ in range(kills)) - self.sink * hours
                for _ in range(runs)]

    def stats(self, runs: int = 10000, hours: float = 1.0,
              seed: Optional[int] = None) -> EconomyStats:
        """EV + varians emas per jam hasil Monte Carlo vs analitik."""
        vals = self.simulate(runs=runs, hours=hours, seed=seed)
        n = max(1, len(vals))
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / n
        return EconomyStats(ev_per_hour=mean, variance=var, std=math.sqrt(var), runs=len(vals),
                            analytic_ev_per_hour=self.analytic_ev_per_kill()
                            * self.kills_per_hour - self.sink)

    def inflation_index(self, hours: int = 24, runs: int = 300,
                        base_gold: float = 1000.0) -> List[float]:
        """Indeks pasokan uang kumulatif per jam (net>0 -> inflasi, <0 -> deflasi)."""
        ev = self.stats(runs=runs, hours=1.0).ev_per_hour
        return [round((base_gold + t * ev) / base_gold, 4) for t in range(hours + 1)]

    def suggest(self, target_band: Tuple[float, float] = (900.0, 1400.0),
                runs: int = 10000) -> List[str]:
        """Saran penyeimbangan sink/source bila EV/jam keluar pita target."""
        st = self.stats(runs=runs)
        saran: List[str] = []
        lo, hi = target_band
        if st.ev_per_hour > hi:
            scale = hi / st.ev_per_hour
            saran.append(f"EV/jam {st.ev_per_hour:.0f} > {hi:.0f}: kalikan nilai/weight "
                         f"drop dengan ~{scale:.2f} (kurangi source).")
        elif st.ev_per_hour < lo:
            saran.append(f"EV/jam {st.ev_per_hour:.0f} < {lo:.0f}: tambah drop bernilai "
                         f"atau turunkan sink {self.sink:.0f}/jam (tambah source).")
        else:
            saran.append(f"EV/jam {st.ev_per_hour:.0f} dalam pita {lo:.0f}-{hi:.0f}: seimbang.")
        if st.std > abs(st.ev_per_hour):
            saran.append(f"Varians tinggi (std {st.std:.0f}): pecah drop jarang-mahal "
                         f"menjadi lebih sering-murah agar distribusi stabil.")
        if st.ev_per_hour > 0:
            saran.append(f"Net source positif {st.ev_per_hour:.0f}/jam: pertimbangkan sink "
                         f"baru (perbaikan pajak toko) senilai ~{st.ev_per_hour:.0f} emas/jam.")
        return saran
