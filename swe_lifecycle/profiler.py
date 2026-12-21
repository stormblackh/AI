"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.13: Performance Profiling & Flamegraph Analysis

Wrapper cProfile + flamegraph murni:
- profile callable dengan cProfile, agregasi cumulative/internal, tabel top-N,
- flamegraph: folded-stack strings + counts → file .folded,
- renderer SVG flamechart murni (rect + warna temperatur, tanpa library),
- tracer opsi line-level via sys.settrace (settrace-lite),
- perbandingan before/after + verdict.
"""

from __future__ import annotations

import cProfile
import pstats
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

__all__ = ["profile_callable", "top_hotspots", "FoldedStacks", "collect_folded",
           "write_folded", "render_flame_svg", "compare_profiles", "LineTracer"]


# ------------------------- cProfile wrapper -------------------------

@dataclass
class ProfileSummary:
    """Ringkasan hasil profil satu callable."""
    total_time: float
    ncalls: int
    hotspots: List[Tuple[str, float, float]]  # (fungsi, cumtime, tottime)


def profile_callable(fn: Callable[[], object], *args: object, **kwargs: object) -> ProfileSummary:
    """Profil callable dengan cProfile; kembalikan ringkasan waktu."""
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    try:
        fn(*args, **kwargs)  # type: ignore[arg-type]
    finally:
        prof.disable()
    wall = time.perf_counter() - t0
    stats = pstats.Stats(prof)
    total_calls = int(stats.total_calls) if hasattr(stats, "total_calls") else 0
    return ProfileSummary(total_time=wall, ncalls=total_calls,
                          hotspots=_aggregate(stats))


def _aggregate(stats: pstats.Stats) -> List[Tuple[str, float, float]]:
    """Agregasi per fungsi: (nama, cumulative, internal/tottime)."""
    rows: List[Tuple[str, float, float]] = []
    for (filename, lineno, name), (cc, nc, tottime, cumtime, callers) in stats.stats.items():
        short = f"{Path(filename).name}:{lineno}({name})"
        rows.append((short, cumtime, tottime))
    # urut berdasarkan cumulative menurun
    rows.sort(key=lambda r: (r[1], r[2]), reverse=True)
    return rows


def top_hotspots(summary: ProfileSummary, n: int = 10) -> str:
    """Tabel top-N hotspot (cumulative & internal)."""
    lines = [f"{'fungsi':<44} {'cumtime':>9} {'tottime':>9}"]
    lines.append("-" * 64)
    for name, cum, tot in summary.hotspots[:n]:
        lines.append(f"{name[:43]:<44} {cum:>9.4f} {tot:>9.4f}")
    return "\n".join(lines)


# ------------------------- flamegraph folded -------------------------

@dataclass
class FoldedStacks:
    """Kumpulan stack terlipat: 'main;foo;bar <count>'."""
    counts: Dict[str, int] = field(default_factory=dict)

    def add(self, stack: List[str], count: int = 1) -> None:
        key = ";".join(stack)
        self.counts[key] = self.counts.get(key, 0) + count

    def lines(self) -> List[str]:
        """Baris folded siap ditulis ke file .folded."""
        return [f"{k} {v}" for k, v in sorted(self.counts.items())]


def collect_folded(fn: Callable[[], object], *args: object, **kwargs: object) -> FoldedStacks:
    """Kumpulkan folded stacks lewat sys.settrace (call/return events)."""
    stacks = FoldedStacks()
    call_stack: List[str] = []

    def tracer(frame, event: str, arg):
        if event == "call":
            call_stack.append(frame.f_code.co_name)
            stacks.add(list(call_stack))
            return tracer
        if event in ("return", "exception"):
            if call_stack:
                call_stack.pop()
        return tracer

    sys.settrace(tracer)
    try:
        fn(*args, **kwargs)  # type: ignore[arg-type]
    finally:
        sys.settrace(None)
    return stacks


def write_folded(stacks: FoldedStacks, path: Path) -> Path:
    """Tulis file .folded untuk konsumsi flamegraph tools eksternal."""
    path.write_text("\n".join(stacks.lines()) + "\n", encoding="utf-8")
    return path


# ------------------------- SVG flamechart -------------------------

def _temp_color(depth: int, max_depth: int) -> str:
    """Warna temperatur: merah (panas/dangkal) → biru (dingin/dalam)."""
    if max_depth <= 0:
        return "#cc3333"
    t = min(1.0, depth / max_depth)
    r = int(204 + (51 - 204) * t)
    g = int(51 + (102 - 51) * t)
    b = int(51 + (204 - 51) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def render_flame_svg(stacks: FoldedStacks, width: int = 1000, row_h: int = 22) -> str:
    """Render flamechart SVG murni dari folded stacks (rect per frame)."""
    total = sum(stacks.counts.values()) or 1
    # bangun pohon frame dari folded keys
    root: Dict[str, object] = {"name": "root", "value": 0, "children": {}}
    for key, count in stacks.counts.items():
        parts = key.split(";")
        node = root
        for part in parts:
            children = node["children"]  # type: ignore[index]
            if part not in children:
                children[part] = {"name": part, "value": 0, "children": {}}  # type: ignore[index]
            node = children[part]  # type: ignore[index]
        node["value"] = node["value"] + count  # type: ignore[index]

    def max_depth(node) -> int:  # type: ignore[no-untyped-def]
        children = node["children"]
        if not children:
            return 1
        return 1 + max(max_depth(c) for c in children.values())

    depth_max = max_depth(root)
    height = (depth_max + 1) * row_h + 10
    rects: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="monospace" font-size="11">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f8f8f8"/>',
    ]

    def layout(node, x0: float, depth: int) -> None:  # type: ignore[no-untyped-def]
        children = node["children"]
        if not children:
            return
        # susun children berdasarkan nilai menurun agar stabil
        items = sorted(children.values(), key=lambda c: -c["value"])
        x = x0
        y = depth * row_h + 2
        color = _temp_color(depth, depth_max)
        for child in items:
            w = (child["value"] / total) * width
            if w < 0.5:
                continue
            label = str(child["name"])[: int(w / 7)]
            rects.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h - 2}" '
                f'fill="{color}" stroke="#ffffff"/>')
            if label:
                rects.append(
                    f'<text x="{x + 2:.1f}" y="{y + row_h * 0.7:.1f}" fill="#111">{label}</text>')
            layout(child, x, depth + 1)
            x += w

    layout(root, 0.0, 0)
    rects.append("</svg>")
    return "\n".join(rects)


# ------------------------- line tracer -------------------------

class LineTracer:
    """Tracer line-level ringan (settrace-lite): hitung eksekusi per (file, baris)."""

    def __init__(self) -> None:
        self.line_hits: Dict[str, int] = {}

    def start(self) -> None:
        """Pasang tracer global (gunakan dengan hati-hati; single-thread)."""
        sys.settrace(self._tracer)

    def stop(self) -> None:
        """Lepas tracer."""
        sys.settrace(None)

    def _tracer(self, frame, event: str, arg):
        if event == "line":
            key = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}"
            self.line_hits[key] = self.line_hits.get(key, 0) + 1
        return self._tracer

    def top_lines(self, n: int = 10) -> List[Tuple[str, int]]:
        """Baris paling sering dieksekusi."""
        return sorted(self.line_hits.items(), key=lambda kv: -kv[1])[:n]


# ------------------------- before/after -------------------------

def compare_profiles(before: ProfileSummary, after: ProfileSummary,
                     fn_name: str = "callable") -> Dict[str, object]:
    """Bandingkan dua profil dan berikan verdict perbaikan."""
    delta = before.total_time - after.total_time
    speedup = (before.total_time / after.total_time
               if after.total_time > 0 else float("inf"))
    if delta > 0.02 * before.total_time:
        verdict = "MEMBAIK"
    elif delta < -0.02 * before.total_time:
        verdict = "MEMBURUK"
    else:
        verdict = "SETARA"
    return {
        "fn": fn_name,
        "before_s": round(before.total_time, 6),
        "after_s": round(after.total_time, 6),
        "delta_s": round(delta, 6),
        "speedup": round(speedup, 2) if speedup != float("inf") else None,
        "verdict": verdict,
    }
