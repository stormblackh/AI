"""
Rencana Upgrade — Aspek 4 (OS-Level Control & Laptop Integration),
Teknik 4.6: Post-Action Visual Diff Verification
Teknik 4.15: Multi-Monitor & Virtual Workspace Awareness

Verifikasi visual pasca-aksi + kesadaran multi-monitor:
- diff pixel-grid murni: persentase berubah + bbox region berubah,
- verdict verifikasi setelah aksi (cukup berubah? berubah terlalu banyak →
  anomali),
- normalisasi koordinat ke skala 0-1000 dua arah,
- multi-monitor: parse `xrandr --query` → daftar monitor + geometri,
- mapping workspace via `wmctrl -d`, perencana penempatan jendela lintas
  monitor; semua parsing memakai fixture offline (smoke tanpa X server).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["PixelDiff", "diff_grids", "verify_action", "normalize_coord",
           "denormalize_coord", "Monitor", "parse_xrandr", "Workspace",
           "parse_wmctrl_desktops", "WindowPlacementPlanner"]


Grid = Sequence[Sequence[int]]


# ---------------- Teknik 4.6: visual diff ----------------

@dataclass
class PixelDiff:
    """Hasil diff dua grid piksel."""
    changed_pct: float                     # persen piksel berubah
    bbox: Optional[Tuple[int, int, int, int]]  # x, y, w, h region berubah
    total_pixels: int
    changed_pixels: int


def diff_grids(a: Grid, b: Grid, tolerance: int = 0) -> PixelDiff:
    """
    Diff dua grid grayscale: sel dianggap berubah bila |a-b| > tolerance.
    Grid berbeda ukuran → semua piksel dianggap berubah (bbox penuh).
    """
    rows_a, rows_b = len(a), len(b)
    cols_a = len(a[0]) if rows_a else 0
    cols_b = len(b[0]) if rows_b else 0
    if rows_a != rows_b or cols_a != cols_b:
        total = max(rows_a * cols_a, rows_b * cols_b, 1)
        return PixelDiff(100.0, (0, 0, max(cols_a, cols_b), max(rows_a, rows_b)),
                         total, total)

    changed = 0
    min_x, min_y, max_x, max_y = None, None, None, None
    for y in range(rows_a):
        for x in range(cols_a):
            if abs(a[y][x] - b[y][x]) > tolerance:
                changed += 1
                min_x = x if min_x is None else min(min_x, x)
                min_y = y if min_y is None else min(min_y, y)
                max_x = x if max_x is None else max(max_x, x)
                max_y = y if max_y is None else max(max_y, y)
    total = rows_a * cols_a
    bbox = None
    if changed:
        bbox = (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)  # type: ignore[operator]
    pct = round(100.0 * changed / total, 3) if total else 0.0
    return PixelDiff(changed_pct=pct, bbox=bbox, total_pixels=total,
                     changed_pixels=changed)


@dataclass
class VerifyVerdict:
    """Verdict verifikasi pasca-aksi."""
    verdict: str        # "ok" | "no_change" | "anomaly"
    detail: str
    diff: PixelDiff


def verify_action(before: Grid, after: Grid, min_change_pct: float = 0.5,
                  max_change_pct: float = 60.0, tolerance: int = 0) -> VerifyVerdict:
    """
    Bandingkan frame sebelum vs sesudah aksi:
    - < min_change → NO_CHANGE (aksi mungkin tidak berefek),
    - > max_change → ANOMALY (terlalu banyak berubah, kemungkinan crash/popup),
    - else → OK.
    """
    d = diff_grids(before, after, tolerance)
    if d.changed_pct < min_change_pct:
        return VerifyVerdict("no_change",
                             f"perubahan {d.changed_pct}% < {min_change_pct}%", d)
    if d.changed_pct > max_change_pct:
        return VerifyVerdict("anomaly",
                             f"perubahan {d.changed_pct}% > {max_change_pct}% "
                             f"(bbox={d.bbox})", d)
    return VerifyVerdict("ok", f"perubahan wajar {d.changed_pct}% bbox={d.bbox}", d)


def normalize_coord(x: int, y: int, width: int, height: int) -> Tuple[int, int]:
    """Normalisasi koordinat absolut → skala 0-1000 (kedua arah)."""
    nx = round(1000 * x / width) if width else 0
    ny = round(1000 * y / height) if height else 0
    return min(1000, max(0, nx)), min(1000, max(0, ny))


def denormalize_coord(nx: int, ny: int, width: int, height: int) -> Tuple[int, int]:
    """Kembalikan koordinat skala 0-1000 → absolut."""
    x = round(nx * width / 1000)
    y = round(ny * height / 1000)
    return min(max(0, x), width), min(max(0, y), height)


# ---------------- Teknik 4.15: multi-monitor & workspace ----------------

@dataclass
class Monitor:
    """Satu monitor hasil parse xrandr."""
    name: str
    is_primary: bool
    x: int
    y: int
    width: int
    height: int
    rotation: str = "normal"

    @property
    def center(self) -> Tuple[int, int]:
        """Pusat monitor (absolut)."""
        return self.x + self.width // 2, self.y + self.height // 2


_XRANDR_LINE = re.compile(
    r"^(\S+) connected (primary )?(\d+)x(\d+)\+(\d+)\+(\d+)(?:\s+\((\w+)\))?")


def parse_xrandr(text: str) -> List[Monitor]:
    """Parse keluaran `xrandr --query` → daftar monitor aktif."""
    monitors: List[Monitor] = []
    for line in text.splitlines():
        m = _XRANDR_LINE.match(line.strip())
        if not m:
            continue
        name, primary, w, h, x, y, rot = m.groups()
        # lewati monitor disconnected/nonaktif (tanpa geometry)
        monitors.append(Monitor(name=name, is_primary=bool(primary),
                                x=int(x), y=int(y), width=int(w), height=int(h),
                                rotation=rot or "normal"))
    return monitors


@dataclass
class Workspace:
    """Satu workspace/desktop virtual hasil parse wmctrl -d."""
    desktop_id: int
    title: str
    is_current: bool
    geometry: Optional[Tuple[int, int, int, int]] = None


def parse_wmctrl_desktops(text: str) -> List[Workspace]:
    """Parse keluaran `wmctrl -d`."""
    out: List[Workspace] = []
    for line in text.splitlines():
        parts = line.split(None, 9)
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        geom = None
        m = re.search(r"(\d+)x(\d+)\+(\d+)\+(\d+)", line)
        if m:
            geom = (int(m.group(3)), int(m.group(4)),
                    int(m.group(1)), int(m.group(2)))
        out.append(Workspace(desktop_id=int(parts[0]),
                             title=parts[2] if len(parts) > 2 else "",
                             is_current="*" in parts[1],
                             geometry=geom))
    return out


class WindowPlacementPlanner:
    """Perencana penempatan jendela lintas monitor."""

    def __init__(self, monitors: Sequence[Monitor]) -> None:
        if not monitors:
            raise ValueError("butuh minimal satu monitor")
        self.monitors = list(monitors)

    def primary(self) -> Monitor:
        """Monitor utama (atau yang pertama)."""
        for m in self.monitors:
            if m.is_primary:
                return m
        return self.monitors[0]

    def place(self, win_w: int, win_h: int, target: str = "primary",
              margin: int = 40) -> Optional[Tuple[int, int]]:
        """
        Hitung posisi (x, y) absolut agar jendela terpusat di monitor target.
        target: "primary" | nama monitor | "next" (monitor berikutnya).
        """
        mon = None
        if target == "primary":
            mon = self.primary()
        elif target == "next":
            idx = (self.monitors.index(self.primary()) + 1) % len(self.monitors)
            mon = self.monitors[idx]
        else:
            mon = next((m for m in self.monitors if m.name == target), None)
        if mon is None:
            return None
        w = min(win_w, mon.width - 2 * margin)
        h = min(win_h, mon.height - 2 * margin)
        x = mon.x + (mon.width - w) // 2
        y = mon.y + (mon.height - h) // 2
        return x, y

    def layout_grid(self, cols: Optional[int] = None) -> Dict[str, Tuple[int, int, int, int]]:
        """Bagi seluruh area monitor jadi grid (per monitor) → slot geometri."""
        layout: Dict[str, Tuple[int, int, int, int]] = {}
        for mon in self.monitors:
            n = cols or len(self.monitors)
            cell_w = mon.width // n
            for c in range(n):
                layout[f"{mon.name}:{c}"] = (mon.x + c * cell_w, mon.y,
                                              cell_w, mon.height)
        return layout
