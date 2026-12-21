"""
Buffer Konteks Screen-Diff & Mode Fokus Do-Not-Disturb.

Rencana Upgrade — Aspek 12 (Live Real-Time Voice & Proactive Ambient
Assistant), Teknik 12.4: Continuous Screen-Diff Context Buffer;
Teknik 12.15: Context-Aware Do-Not-Disturb & Focus Mode.

Isi modul:
- ``dhash``/``hamming``: difference-hash murni-python pada grid piksel
  grayscale (List[List[int]]) — tanpa Pillow, cukup grid kecil.
- ``ScreenDiffBuffer``: buffer cincin (ring memory) snapshot layar yang
  hanya menyimpan frame saat konten berubah (dhash berbeda di atas
  ambang) atau saat label jendela/aplikasi aktif berganti.
- ``FocusMonitor``: monitor laju ketikan (keystroke/detik → wpm EWMA),
  status sesi fokus, mode presentasi layar penuh, dan kebijakan
  penahanan notifikasi proaktif lengkap dengan alasan (reasons).

Murni-python (stdlib saja); grid piksel disuplai pemanggil sehingga
tidak ada tangkapan layar nyata saat import/SMOKE.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

__all__ = ["dhash", "hamming", "ScreenSnapshot", "ScreenDiffBuffer",
           "FocusMonitor"]


# ---------------------------------------------------------------------------
# Teknik 12.4 — Continuous Screen-Diff Context Buffer
# ---------------------------------------------------------------------------
def dhash(grid: List[List[int]]) -> int:
    """Hitung difference-hash (dHash) grid grayscale piksel.

    Bit hash = perbandingan piksel bersebelahan horizontal per baris:
    bit 1 bila ``grid[r][c] > grid[r][c+1]``. Grid ``R x C`` menghasilkan
    hash ``R*(C-1)`` bit.

    Args:
        grid: grid piksel 0-255 (list baris, tiap baris list kolom).

    Returns:
        Integer hash; 0 untuk grid kosong/titik tunggal.
    """
    if not grid or len(grid[0]) < 2:
        return 0
    bits: List[str] = []
    for baris in grid:
        for c in range(len(baris) - 1):
            bits.append("1" if baris[c] > baris[c + 1] else "0")
    return int("".join(bits) or "0", 2)


def hamming(a: int, b: int) -> int:
    """Jarak Hamming antar dua hash integer (jumlah bit berbeda)."""
    return bin(a ^ b).count("1")


@dataclass
class ScreenSnapshot:
    """Satu snapshot layar yang tersimpan di ring memory."""
    ts: float
    app: str
    title: str
    frame_hash: int
    changed: bool = True

    def label(self) -> str:
        """Label gabungan aplikasi + judul jendela."""
        return f"{self.app}::{self.title}"


class ScreenDiffBuffer:
    """Ring memory snapshot layar dengan pembaruan-saat-berubah.

    Frame baru hanya disimpan bila (a) hash berbeda melebihi
    ``diff_threshold_bits`` dari frame terakhir, atau (b) label aplikasi/
    jendela aktif berganti — sehingga memori konteks tidak penuh oleh
    frame statis.
    """

    def __init__(self, capacity: int = 8, diff_threshold_bits: int = 6) -> None:
        """Konfigurasi buffer.

        Args:
            capacity: kapasitas ring memory (jumlah snapshot).
            diff_threshold_bits: ambang jarak Hamming untuk "berubah".
        """
        self.capacity = capacity
        self.diff_threshold_bits = diff_threshold_bits
        self.snapshots: Deque[ScreenSnapshot] = deque(maxlen=capacity)
        self.skipped_frames = 0
        self.app_transitions = 0

    def update(self, grid: List[List[int]], app: str = "", title: str = "",
               now: Optional[float] = None) -> Optional[ScreenSnapshot]:
        """Masukkan satu frame; simpan hanya bila ada perubahan berarti.

        Args:
            grid: grid piksel grayscale frame saat ini.
            app: label aplikasi aktif (mis. "firefox").
            title: judul jendela aktif.
            now: stempel waktu (default ``time.monotonic()``).

        Returns:
            Snapshot bila frame disimpan (berubah), None bila dilewati.
        """
        now = time.monotonic() if now is None else now
        h = dhash(grid)
        if self.snapshots:
            terakhir = self.snapshots[-1]
            label_baru = (app, title) != (terakhir.app, terakhir.title)
            beda_piksel = hamming(h, terakhir.frame_hash) >= self.diff_threshold_bits
            if not label_baru and not beda_piksel:
                self.skipped_frames += 1
                return None
            if label_baru:
                self.app_transitions += 1
        snap = ScreenSnapshot(ts=now, app=app, title=title, frame_hash=h,
                              changed=True)
        self.snapshots.append(snap)
        return snap

    @property
    def last_label(self) -> str:
        """Label aplikasi/jendela frame terakhir ('' bila kosong)."""
        return self.snapshots[-1].label() if self.snapshots else ""

    def distinct_labels(self) -> List[str]:
        """Daftar label unik (urut kemunculan) dari ring memory."""
        seen: List[str] = []
        for s in self.snapshots:
            if s.label() not in seen:
                seen.append(s.label())
        return seen

    def summary(self) -> Dict[str, object]:
        """Ringkasan status buffer untuk konteks asisten."""
        return {"stored": len(self.snapshots), "skipped": self.skipped_frames,
                "app_transitions": self.app_transitions,
                "last_label": self.last_label,
                "labels": self.distinct_labels()}


# ---------------------------------------------------------------------------
# Teknik 12.15 — Context-Aware DND & Focus Mode
# ---------------------------------------------------------------------------
@dataclass
class FocusState:
    """Status sesi fokus pengguna."""
    in_focus: bool = False
    started_at: float = 0.0
    fast_typing_since: float = 0.0
    fullscreen: bool = False
    suppressed: int = 0
    allowed: int = 0


class FocusMonitor:
    """Monitor laju ketikan + kebijakan Do-Not-Disturb sadar konteks.

    Keystroke dicatat via ``feed_keystrokes``; laju ketikan (wpm, kata per
    menit dengan asumsi 5 keystroke/kata) dihitung EWMA atas jendela
    ``window_s``. Sesi fokus aktif bila ketikan cepat bertahan
    ``sustained_s``. ``should_notify`` menahan notifikasi proaktif dengan
    alasan eksplisit ("focus_session", "typing_fast",
    "presentasi_fullscreen") kecuali prioritas "urgent".
    """

    def __init__(self, wpm_threshold: float = 45.0, window_s: float = 10.0,
                 sustained_s: float = 15.0, exit_wpm: float = 15.0,
                 ema_alpha: float = 0.4) -> None:
        """Konfigurasi monitor.

        Args:
            wpm_threshold: ambang wpm untuk "sedang mengetik cepat".
            window_s: jendela hitung keystroke (detik).
            sustained_s: durasi ketikan cepat sebelum sesi fokus aktif.
            exit_wpm: laju di bawah nilai ini mengakhiri sesi fokus.
            ema_alpha: laju EWMA laju ketikan.
        """
        self.wpm_threshold = wpm_threshold
        self.window_s = window_s
        self.sustained_s = sustained_s
        self.exit_wpm = exit_wpm
        self.ema_alpha = ema_alpha
        self.keystrokes: Deque[Tuple[float, int]] = deque()
        self.state = FocusState()
        self._wps_ema: Optional[float] = None

    def feed_keystrokes(self, count: int = 1, now: Optional[float] = None) -> float:
        """Catat keystroke; kembalikan laju ketikan saat ini (wpm).

        Args:
            count: jumlah keystroke sejak feed terakhir.
            now: stempel waktu (default ``time.monotonic()``).
        """
        now = time.monotonic() if now is None else now
        if count > 0:
            self.keystrokes.append((now, count))
        batas = now - self.window_s
        while self.keystrokes and self.keystrokes[0][0] < batas:
            self.keystrokes.popleft()
        total = sum(c for _, c in self.keystrokes)
        wps = total / self.window_s
        if self._wps_ema is None:
            self._wps_ema = wps
        else:
            a = self.ema_alpha
            self._wps_ema = a * wps + (1 - a) * self._wps_ema
        self._update_focus(now)
        return self.typing_wpm()

    def typing_wpm(self) -> float:
        """Laju ketikan EWMA dalam kata per menit (5 keystroke/kata)."""
        return (self._wps_ema or 0.0) * 60.0 / 5.0

    def _update_focus(self, now: float) -> None:
        """Perbarui mesin status sesi fokus dari laju ketikan."""
        cepat = self.typing_wpm() >= self.wpm_threshold
        if cepat:
            if self.state.fast_typing_since == 0.0:
                self.state.fast_typing_since = now
            elif not self.state.in_focus and \
                    now - self.state.fast_typing_since >= self.sustained_s:
                self.state.in_focus = True
                self.state.started_at = now
        else:
            self.state.fast_typing_since = 0.0
            if self.state.in_focus and self.typing_wpm() < self.exit_wpm:
                self.state.in_focus = False
                self.state.started_at = 0.0

    def set_fullscreen(self, aktif: bool) -> None:
        """Tandai mode presentasi layar penuh (mis. fullscreen)."""
        self.state.fullscreen = aktif

    def should_notify(self, notification: Dict[str, str],
                      now: Optional[float] = None) -> Tuple[bool, str]:
        """Putuskan apakah notifikasi proaktif boleh ditampilkan.

        Args:
            notification: dict minimal ``{"priority": "low|normal|urgent"}``
                (boleh plus "text").
            now: stempel waktu (tidak wajib).

        Returns:
            Tuple ``(diizinkan, alasan)``.
        """
        prioritas = notification.get("priority", "normal")
        if prioritas == "urgent":
            self.state.allowed += 1
            return True, "urgent_pass"
        if self.state.fullscreen:
            self.state.suppressed += 1
            return False, "presentasi_fullscreen"
        if self.state.in_focus:
            self.state.suppressed += 1
            return False, "focus_session"
        if self.typing_wpm() >= self.wpm_threshold:
            self.state.suppressed += 1
            return False, "typing_fast"
        self.state.allowed += 1
        return True, "ok"

    def status(self) -> Dict[str, object]:
        """Ringkasan status fokus untuk briefing asisten."""
        return {"in_focus": self.state.in_focus, "wpm": round(self.typing_wpm(), 1),
                "fullscreen": self.state.fullscreen,
                "suppressed": self.state.suppressed,
                "allowed": self.state.allowed}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    # --- Teknik 12.4: dhash + screen-diff buffer ---
    g1 = [[10, 200, 10, 200], [200, 10, 200, 10], [5, 5, 250, 250], [1, 2, 3, 4]]
    g2 = [[10, 200, 10, 200], [200, 10, 200, 10], [5, 5, 250, 250], [1, 2, 3, 4]]
    g3 = [[200, 10, 200, 10], [10, 200, 10, 200], [250, 250, 5, 5], [4, 3, 2, 1]]
    h1, h2, h3 = dhash(g1), dhash(g2), dhash(g3)
    ok = h1 == h2 and hamming(h1, h3) > 0 and h1 != 0
    hasil.append(("ctxbuf.dhash", ok,
                  f"h1==h2={h1 == h2}, hamming(1,3)={hamming(h1, h3)}"))

    buf = ScreenDiffBuffer(capacity=4, diff_threshold_bits=4)
    s1 = buf.update(g1, app="vscode", title="main.py", now=1.0)
    s2 = buf.update(g2, app="vscode", title="main.py", now=2.0)  # identik → skip
    s3 = buf.update(g3, app="vscode", title="main.py", now=3.0)  # konten berubah
    s4 = buf.update(g1, app="firefox", title="Dokumentasi", now=4.0)  # ganti app
    ok = (s1 is not None and s2 is None and s3 is not None and s4 is not None
          and buf.skipped_frames == 1 and buf.app_transitions == 1)
    hasil.append(("ctxbuf.update_on_change", ok,
                  f"skip={buf.skipped_frames} transisi={buf.app_transitions}"))

    # ring memory kapasitas 4: 4 snapshot tersimpan
    for i, grid in enumerate([g3, g1, g3, g1]):
        buf.update(grid, app=f"app{i}", title="x", now=5.0 + i)
    ok = len(buf.snapshots) == 4 and len(buf.distinct_labels()) >= 3
    ringkas = buf.summary()
    ok = ok and ringkas["stored"] == 4 and "last_label" in ringkas
    hasil.append(("ctxbuf.ring_memory", ok, f"summary={ringkas['stored']}-snap, "
                                             f"labels={len(ringkas['labels'])}"))

    # --- Teknik 12.15: focus mode & DND ---
    fm = FocusMonitor(wpm_threshold=45.0, window_s=10.0, sustained_s=15.0)
    # 12 keystroke/detik → ~144 wpm (ketikan cepat) selama 25 detik
    for t in range(25):
        fm.feed_keystrokes(12, now=float(t))
    ok = fm.typing_wpm() > 100.0 and fm.state.in_focus
    hasil.append(("ctxbuf.fokus_aktif", ok,
                  f"wpm={fm.typing_wpm():.0f} in_focus={fm.state.in_focus}"))

    izin, alasan = fm.should_notify({"priority": "low", "text": "tips baru"})
    ok = (not izin) and alasan == "focus_session"
    izin_u, alasan_u = fm.should_notify({"priority": "urgent"})
    ok = ok and (not izin) and izin_u and alasan_u == "urgent_pass"
    hasil.append(("ctxbuf.dnd_tahan", ok, f"low={alasan!r} urgent={alasan_u!r}"))

    fm.set_fullscreen(True)
    izin_f, alasan_f = fm.should_notify({"priority": "normal"})
    fm.set_fullscreen(False)
    ok = (not izin_f) and alasan_f == "presentasi_fullscreen"
    hasil.append(("ctxbuf.dnd_fullscreen", ok, f"alasan={alasan_f!r}"))

    # ketikan berhenti → laju meluruh per detik → sesi fokus pulih
    fm2 = FocusMonitor(wpm_threshold=45.0, window_s=10.0, sustained_s=15.0)
    for t in range(20):
        fm2.feed_keystrokes(12, now=float(t))
    for t in range(60, 68):  # jeda panjang; EMA meluruh tiap detik
        fm2.feed_keystrokes(0, now=float(t))
    izin2, alasan2 = fm2.should_notify({"priority": "normal"})
    ok = izin2 and alasan2 == "ok" and not fm2.state.in_focus
    hasil.append(("ctxbuf.dnd_pulih", ok,
                  f"wpm={fm2.typing_wpm():.0f} izin={izin2} alasan={alasan2!r}"))
    return hasil
