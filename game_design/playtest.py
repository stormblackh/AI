"""
Playtesting Otomatis, Bot Keseimbangan & Perekam Highlight Gameplay.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.4: Automated Playtesting & Balance Simulation Bot —
harness simulasi game headless, kebijakan bot (random/greedy/scripted),
N episode pengumpulan telemetri, agregasi win-rate/durasi/penyebab
kematian, flag keseimbangan saat metrik keluar pita normal.
Rencana Upgrade — Aspek 16, Teknik 16.15: Automated Trailer & Gameplay
Highlight Recorder — skor densitas aksi dari event stream -> segmen
highlight, pembangun perintah ffmpeg (potong klip + concat), manifest klip.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .procgen import SeededRandom

# Bobot aksi per jenis event — dipakai skor highlight (Teknik 16.15).
EVENT_WEIGHTS: Dict[str, float] = {
    "kill": 3.0, "damage": 2.0, "death": 2.5, "win": 3.0,
    "attack": 1.5, "pickup": 1.0, "bump": 0.2, "move": 0.1, "wait": 0.0,
}


# ---------------------------------------------------------------------------
# Teknik 16.4 — Harness simulasi headless.
# ---------------------------------------------------------------------------
class GameSim(ABC):
    """Antarmuka simulasi game headless: reset -> step(aksi) -> telemetri."""

    @abstractmethod
    def reset(self, seed: int) -> None: ...

    @abstractmethod
    def actions(self) -> List[str]: ...

    @abstractmethod
    def step(self, action: str) -> List[Dict[str, object]]: ...

    @abstractmethod
    def done(self) -> bool: ...

    @abstractmethod
    def result(self) -> Dict[str, object]: ...


class DungeonSim(GameSim):
    """Sim dungeon grid deterministik: bahaya racun, pintu keluar, batas tick."""

    MOVES: Dict[str, Tuple[int, int]] = {
        "up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0),
    }

    def __init__(self, width: int = 9, height: int = 9, hazard_count: int = 8,
                 max_ticks: int = 60, hp: int = 10, hazard_damage: int = 3,
                 wall_row: Optional[int] = None) -> None:
        self.w, self.h = width, height
        self.hazard_count = hazard_count
        self.max_ticks = max_ticks
        self.hp_max = hp
        self.hazard_damage = hazard_damage
        self.wall_row = wall_row  # baris interior penuh dinding (untuk tes mustahil)
        self._seed = 0
        self.reset(0)

    def reset(self, seed: int) -> None:
        rng = SeededRandom(seed)
        self._seed = seed
        # Grid: border dinding, interior lantai; wall_row opsional memblokir map.
        self.grid = [[1 if 0 < x < self.w - 1 and 0 < y < self.h - 1 else 0
                      for x in range(self.w)] for y in range(self.h)]
        if self.wall_row is not None and 0 < self.wall_row < self.h - 1:
            for x in range(self.w):
                self.grid[self.wall_row][x] = 0
        self.pos = (1, 1)
        self.exit = (self.w - 2, self.h - 2)
        self.hp = self.hp_max
        self.tick = 0
        self.win = False
        self.dead = False
        self.death_cause: Optional[str] = None
        # Taburkan bahaya (racun) pada sel lantai, hindari start & exit.
        floors = [(x, y) for y in range(self.h) for x in range(self.w)
                  if self.grid[y][x] == 1 and (x, y) not in (self.pos, self.exit)]
        rng.shuffle(floors)
        self.hazards = set(floors[: self.hazard_count])

    def actions(self) -> List[str]:
        return ["up", "down", "left", "right", "wait"]

    def _ev(self, etype: str, **kw) -> Dict[str, object]:
        return {"t": self.tick, "type": etype, **kw}

    def step(self, action: str) -> List[Dict[str, object]]:
        events: List[Dict[str, object]] = []
        if self.done():
            return events
        self.tick += 1
        dx, dy = self.MOVES.get(action, (0, 0))
        nx, ny = self.pos[0] + dx, self.pos[1] + dy
        if 0 <= nx < self.w and 0 <= ny < self.h and self.grid[ny][nx] == 1:
            self.pos = (nx, ny)
            events.append(self._ev("move", pos=list(self.pos)))
        elif action != "wait":
            events.append(self._ev("bump", pos=list(self.pos)))
        else:
            events.append(self._ev("wait"))
        if self.pos in self.hazards:
            self.hp -= self.hazard_damage
            events.append(self._ev("damage", hp=self.hp, cause="racun"))
            if self.hp <= 0:
                self.dead = True
                self.death_cause = "racun"
                events.append(self._ev("death", cause="racun"))
                return events
        if self.pos == self.exit:
            self.win = True
            events.append(self._ev("win", tick=self.tick))
            return events
        if self.tick >= self.max_ticks:
            self.dead = True
            self.death_cause = "waktu_habis"
            events.append(self._ev("timeout"))
        return events

    def done(self) -> bool:
        return self.win or self.dead

    def result(self) -> Dict[str, object]:
        return {"win": self.win, "duration": self.tick,
                "death_cause": None if self.win else self.death_cause,
                "hp": self.hp, "seed": self._seed}


# ---------------------------------------------------------------------------
# Teknik 16.4 — Kebijakan bot (random / greedy / scripted).
# ---------------------------------------------------------------------------
class RandomPolicy:
    """Bot acak ber-seed (deterministik per episode)."""
    def __init__(self, seed: int = 0) -> None:
        self.rng = SeededRandom(seed)

    def choose(self, sim: GameSim) -> str:
        return self.rng.choice(sim.actions())


class GreedyPolicy:
    """Bot serakah: langkah ke tetangga yang paling dekat ke exit (BFS)."""
    def choose(self, sim: GameSim) -> str:
        target = getattr(sim, "exit", None)
        if target is None:
            return "wait"
        dist = self._bfs(sim.grid, target)
        best, best_d = "wait", dist.get(sim.pos, 10 ** 9)
        for action, (dx, dy) in DungeonSim.MOVES.items():
            nxt = (sim.pos[0] + dx, sim.pos[1] + dy)
            d = dist.get(nxt, 10 ** 9)
            if d < best_d:
                best, best_d = action, d
        return best

    @staticmethod
    def _bfs(grid: List[List[int]], target: Tuple[int, int]) -> Dict[Tuple[int, int], int]:
        dist = {target: 0}
        q = deque([target])
        while q:
            cx, cy = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if (0 <= ny < len(grid) and 0 <= nx < len(grid[0])
                        and grid[ny][nx] == 1 and (nx, ny) not in dist):
                    dist[(nx, ny)] = dist[(cx, cy)] + 1
                    q.append((nx, ny))
        return dist


class ScriptedPolicy:
    """Bot skrip: memutar urutan aksi tetap (untuk regresi deterministik)."""
    def __init__(self, script: List[str]) -> None:
        self.script = script or ["wait"]
        self.i = 0

    def choose(self, sim: GameSim) -> str:
        a = self.script[self.i % len(self.script)]
        self.i += 1
        return a


@dataclass
class EpisodeResult:
    """Hasil satu episode: menang/kalah, durasi, sebab, event telemetri."""
    episode: int
    win: bool
    duration: int
    death_cause: Optional[str]
    result: Dict[str, object]
    events: List[Dict[str, object]] = field(default_factory=list)


def run_episodes(make_sim: Callable[[], GameSim],
                 make_policy: Callable[[int], object], n: int = 20,
                 base_seed: int = 0) -> List[EpisodeResult]:
    """Mainkan n episode; policy dibuat per-episode dengan seed unik."""
    results: List[EpisodeResult] = []
    for i in range(n):
        sim = make_sim()
        sim.reset(base_seed + i)
        policy = make_policy(base_seed + i)
        events: List[Dict[str, object]] = []
        while not sim.done():
            events += sim.step(policy.choose(sim))
        r = sim.result()
        results.append(EpisodeResult(i, bool(r["win"]), int(r["duration"]),
                                     r.get("death_cause"), r, events))
    return results


def aggregate(results: List[EpisodeResult]) -> Dict[str, object]:
    """Agregat telemetri: win-rate, durasi, histogram sebab kematian."""
    n = max(1, len(results))
    durations = [r.duration for r in results]
    causes = Counter(r.death_cause for r in results if not r.win and r.death_cause)
    return {
        "episodes": len(results),
        "win_rate": sum(1 for r in results if r.win) / n,
        "avg_duration": sum(durations) / n,
        "min_duration": min(durations) if results else 0,
        "max_duration": max(durations) if results else 0,
        "death_causes": dict(causes),
        "total_events": sum(len(r.events) for r in results),
    }


def balance_flags(agg: Dict[str, object], win_band: Tuple[float, float] = (0.2, 0.95),
                  duration_band: Tuple[float, float] = (5.0, 55.0)
                  ) -> List[Tuple[str, str]]:
    """Flag keseimbangan bila metrik keluar dari pita normal."""
    flags: List[Tuple[str, str]] = []
    wr = float(agg["win_rate"])
    if wr < win_band[0]:
        flags.append(("WIN_RATE_RENDAH", "game terlalu sulit — turunkan damage/naikkan HP"))
    if wr > win_band[1]:
        flags.append(("WIN_RATE_TINGGI", "game terlalu mudah — naikkan tantangan"))
    dur = float(agg["avg_duration"])
    if dur > duration_band[1]:
        flags.append(("EPISODE_LAMBAT", "episode terlalu panjang — perpendek rute/naikkan speed"))
    if dur < duration_band[0]:
        flags.append(("EPISODE_CEPAT", "episode terlalu pendek — perluas dungeon"))
    return flags


# ---------------------------------------------------------------------------
# Teknik 16.15 — Highlight scoring + ffmpeg builder + manifest klip.
# ---------------------------------------------------------------------------
class HighlightExtractor:
    """Skor densitas aksi per jendela waktu -> segmen highlight terbaik."""

    def __init__(self, window: float = 5.0, top_k: int = 3,
                 min_score: float = 2.0) -> None:
        self.window = window
        self.top_k = top_k
        self.min_score = min_score

    def _scored_windows(self, events: List[Dict[str, object]]
                        ) -> List[Tuple[float, float, float]]:
        """Jendela geser: (mulai, akhir, skor) — skor = jumlah bobot event."""
        pts = sorted((float(e.get("t", 0)), EVENT_WEIGHTS.get(str(e.get("type", "move")), 1.0))
                     for e in events)
        out: List[Tuple[float, float, float]] = []
        for i, (t0, _) in enumerate(pts):
            score, t_end = 0.0, t0
            for t, w in pts[i:]:
                if t <= t0 + self.window:
                    score += w
                    t_end = t
                else:
                    break
            out.append((t0, t_end, score))
        return out

    def segments(self, events: List[Dict[str, object]]) -> List[Dict[str, object]]:
        """Top-K segmen non-tumpang-tindih dengan skor >= min_score."""
        chosen: List[Dict[str, object]] = []
        for t0, t1, score in sorted(self._scored_windows(events), key=lambda w: -w[2]):
            if score < self.min_score or len(chosen) >= self.top_k:
                break
            if any(not (t1 < c["start"] or t0 > c["end"]) for c in chosen):
                continue  # tumpang tindih dengan segmen terpilih
            chosen.append({"start": t0, "end": t1 + 1.0,
                           "score": round(score, 2)})
        return sorted(chosen, key=lambda c: c["start"])


class FFmpegClipBuilder:
    """Pembangun perintah ffmpeg untuk potong klip + concat trailer + manifest."""

    def cut_command(self, src: str, start: float, duration: float, out: str) -> List[str]:
        """Potong klip dari rekaman (copy codec, cepat)."""
        return ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", src,
                "-t", f"{duration:.2f}", "-c", "copy", out]

    def concat_list_file(self, path: str, clips: List[str]) -> str:
        """Tulis file daftar concat demuxer ffmpeg."""
        with open(path, "w", encoding="utf-8") as f:
            for c in clips:
                f.write(f"file '{os.path.basename(c)}'\n")
        return path

    def concat_command(self, list_file: str, output: str) -> List[str]:
        """Gabungkan klip menjadi trailer (concat demuxer)."""
        return ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", list_file, "-c", "copy", output]

    def record_command(self, output: str, fps: int = 60, display: str = ":0") -> List[str]:
        """Rekam layar gameplay (x11grab) — hanya membangun argv, tak dieksekusi."""
        return ["ffmpeg", "-y", "-f", "x11grab", "-r", str(fps), "-i", display,
                "-framerate", str(fps), "-pix_fmt", "yuv420p", output]

    def build_clip_manifest(self, src: str, segments: List[Dict[str, object]],
                            workdir: str, name_prefix: str = "clip") -> Dict[str, object]:
        """Bangun manifest klip + perintah ffmpeg + file concat (tanpa eksekusi)."""
        clips: List[Dict[str, object]] = []
        files: List[str] = []
        for i, seg in enumerate(segments):
            fname = f"{name_prefix}_{i:02d}.mp4"
            clips.append({"file": fname, "start": seg["start"],
                          "duration": round(seg["end"] - seg["start"], 2),
                          "score": seg.get("score", 0.0),
                          "cmd": self.cut_command(src, seg["start"],
                                                  seg["end"] - seg["start"],
                                                  os.path.join(workdir, fname))})
            files.append(os.path.join(workdir, fname))
        list_file = os.path.join(workdir, "concat.txt")
        self.concat_list_file(list_file, files)
        trailer = os.path.join(workdir, "trailer.mp4")
        manifest = {"source": src, "clips": clips, "concat_list": list_file,
                    "concat_cmd": self.concat_command(list_file, trailer),
                    "trailer": trailer}
        with open(os.path.join(workdir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
        return manifest
