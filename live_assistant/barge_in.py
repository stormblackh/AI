"""
VAD Sub-Detik & Penangan Barge-In.

Rencana Upgrade — Aspek 12 (Live Real-Time Voice & Proactive Ambient
Assistant), Teknik 12.2: Sub-Second VAD & Barge-In Interruption Handler.

Isi modul:
- ``VADState``: enum status percakapan IDLE/USER_SPEAKING/AI_SPEAKING/
  INTERRUPTED.
- ``EnergyVAD``: detektor aktivitas suara berbasis energi RMS murni-Python
  (threshold tetap atau adaptif dengan lantai derau EMA).
- ``BargeInHandler``: mesin status barge-in — ketika AI sedang berbicara,
  energi pengguna di atas ambang selama > ``min_speech_ms`` memicu
  INTERRUPTED + callback; ``echo_guard_ms`` menahan pintasan yang berasal
  dari gema suara AI sendiri.
"""
from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional

__all__ = ["VADState", "EnergyVAD", "BargeInHandler"]


class VADState(Enum):
    """Status mesin percakapan real-time."""
    IDLE = "idle"
    USER_SPEAKING = "user_speaking"
    AI_SPEAKING = "ai_speaking"
    INTERRUPTED = "interrupted"


class EnergyVAD:
    """VAD berbasis energi RMS (murni-Python, tanpa dependensi).

    Threshold absolut (dBFS) atau adaptif: lantai derau diperbarui EMA
    selama frame dianggap hening, dan ambang bicara = lantai + margin.
    """

    def __init__(self, threshold_db: float = -42.0, adaptive: bool = True,
                 noise_floor_db: float = -60.0, adapt_rate: float = 0.05,
                 margin_db: float = 12.0, sample_width: int = 2) -> None:
        """Konfigurasi detektor.

        Args:
            threshold_db: ambang tetap dBFS (dipakai bila non-adaptif).
            adaptive: True untuk ambang adaptif dari lantai derau.
            noise_floor_db: inisialisasi lantai derau dBFS.
            adapt_rate: laju EMA pembaruan lantai derau (0-1).
            margin_db: jarak ambang bicara di atas lantai derau.
            sample_width: lebar sampel PCM byte (default 2 = 16-bit).
        """
        self.threshold_db = threshold_db
        self.adaptive = adaptive
        self.noise_floor_db = noise_floor_db
        self.adapt_rate = adapt_rate
        self.margin_db = margin_db
        self.sample_width = sample_width

    def rms_dbfs(self, pcm: bytes) -> float:
        """Hitung level RMS frame PCM dalam dBFS (-inf bila hening).

        Args:
            pcm: bytes PCM 16-bit little-endian.

        Returns:
            Level RMS dBFS.
        """
        if not pcm:
            return float("-inf")
        n = len(pcm) // self.sample_width
        if self.sample_width == 2:
            samples = struct.unpack(f"<{n}h", pcm[:n * self.sample_width])
            acc = 0.0
            for s in samples:
                acc += (s / 32768.0) ** 2
        else:  # fallback 8-bit unsigned
            acc = sum(((b - 128) / 128.0) ** 2 for b in pcm[:n * self.sample_width])
        rms = math.sqrt(acc / max(1, n))
        return 20 * math.log10(rms) if rms > 0 else float("-inf")

    def speech_threshold(self) -> float:
        """Ambang bicara aktif saat ini (dBFS)."""
        if self.adaptive:
            return self.noise_floor_db + self.margin_db
        return self.threshold_db

    def process(self, pcm: bytes) -> Dict[str, float]:
        """Proses satu frame; kembalikan status bicara + level.

        Args:
            pcm: bytes PCM satu frame (mis. 20 ms).

        Returns:
            Dict ``{"speech": 0/1, "rms_db": float, "threshold": float}``.
        """
        level = self.rms_dbfs(pcm)
        thr = self.speech_threshold()
        speech = 1 if level > thr else 0
        if self.adaptive:
            # Perbarui lantai derau hanya saat frame hening agar tidak bocor.
            if not speech and math.isfinite(level):
                self.noise_floor_db += self.adapt_rate * (level - self.noise_floor_db)
        return {"speech": speech, "rms_db": level if math.isfinite(level) else -120.0,
                "threshold": thr}


@dataclass
class _BargeEvent:
    """Catatan internal satu transisi barge-in (untuk audit/telemetri)."""
    at: float
    from_state: VADState
    to_state: VADState
    reason: str


class BargeInHandler:
    """Mesin status barge-in: interupsi AI saat pengguna mulai bicara.

    Alur: ``start_ai_speaking()`` saat TTS mulai diputar; setiap frame
    mikrofon dimasukkan lewat ``feed_user()``. Bila energi melewati ambang
    melebihi ``min_speech_ms`` (dan di luar jendela echo guard), status
    berpindah ke INTERRUPTED, callback dipanggil, dan AI harus berhenti.
    """

    def __init__(self, vad: Optional[EnergyVAD] = None, min_speech_ms: float = 140.0,
                 echo_guard_ms: float = 250.0, hangover_ms: float = 400.0,
                 interrupt_cb: Optional[Callable[[Dict], None]] = None,
                 frame_ms: float = 20.0) -> None:
        """Konfigurasi handler.

        Args:
            vad: detektor energi (default ``EnergyVAD`` adaptif).
            min_speech_ms: durasi minimum bicara sebelum interupsi sah.
            echo_guard_ms: jeda setelah AI mulai bicara yang diabaikan
                (gema speaker->mikrofon).
            hangover_ms: jeda hening sebelum status kembali IDLE.
            interrupt_cb: callback dict saat interupsi terjadi.
            frame_ms: durasi frame input.
        """
        self.vad = vad or EnergyVAD()
        self.min_speech_ms = min_speech_ms
        self.echo_guard_ms = echo_guard_ms
        self.hangover_ms = hangover_ms
        self.interrupt_cb = interrupt_cb
        self.frame_ms = frame_ms
        self.state = VADState.IDLE
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._ai_started_at: Optional[float] = None
        self.history: List[_BargeEvent] = []

    # ------------------------------------------------------------------
    # Kontrol sisi AI
    # ------------------------------------------------------------------

    def start_ai_speaking(self, now: Optional[float] = None) -> None:
        """Tandai AI mulai berbicara (mulai hitung jendela echo guard)."""
        now = time.monotonic() if now is None else now
        self._ai_started_at = now
        self._transition(VADState.AI_SPEAKING, "ai_mulai", now)

    def stop_ai_speaking(self, now: Optional[float] = None) -> None:
        """Tandai AI berhenti bicara; kembali ke IDLE bila tak ada bicara."""
        now = time.monotonic() if now is None else now
        self._ai_started_at = None
        if self.state == VADState.AI_SPEAKING:
            self._transition(VADState.IDLE, "ai_selesai", now)

    def reset(self) -> None:
        """Kembalikan status ke IDLE dan bersihkan penghitung."""
        self.state = VADState.IDLE
        self._speech_ms = self._silence_ms = 0.0
        self._ai_started_at = None

    # ------------------------------------------------------------------
    # Input sisi pengguna
    # ------------------------------------------------------------------

    def _transition(self, new_state: VADState, reason: str, now: float) -> None:
        """Catat transisi status ke riwayat."""
        if new_state is not self.state:
            self.history.append(_BargeEvent(now, self.state, new_state, reason))
            self.state = new_state

    def feed_user(self, pcm: bytes, now: Optional[float] = None) -> Dict:
        """Masukkan satu frame mikrofon pengguna; evaluasi transisi status.

        Args:
            pcm: bytes PCM satu frame (durasi ``frame_ms``).
            now: stempel waktu (default ``time.monotonic()``).

        Returns:
            Dict ``{"state", "speech", "interrupted", "reason"}``.
        """
        now = time.monotonic() if now is None else now
        det = self.vad.process(pcm)
        interrupted = False
        reason = ""
        in_guard = (self._ai_started_at is not None
                    and (now - self._ai_started_at) * 1000.0 < self.echo_guard_ms)
        if det["speech"]:
            self._speech_ms += self.frame_ms
            self._silence_ms = 0.0
        else:
            self._silence_ms += self.frame_ms
            self._speech_ms = max(0.0, self._speech_ms - self.frame_ms)

        if self.state == VADState.IDLE and det["speech"] and self._speech_ms >= self.min_speech_ms:
            self._transition(VADState.USER_SPEAKING, "pengguna_mulai", now)
        elif self.state == VADState.AI_SPEAKING and det["speech"]:
            if in_guard:
                reason = "echo_guard"
            elif self._speech_ms >= self.min_speech_ms:
                self._transition(VADState.INTERRUPTED, "barge_in", now)
                interrupted = True
                reason = "barge_in"
        elif self.state in (VADState.USER_SPEAKING, VADState.INTERRUPTED):
            if self._silence_ms >= self.hangover_ms:
                self._transition(VADState.IDLE, "hangover", now)

        if interrupted and self.interrupt_cb:
            try:
                self.interrupt_cb({"state": self.state.value, "reason": reason,
                                   "speech_ms": self._speech_ms, "rms_db": det["rms_db"]})
            except Exception:  # noqa: BLE001 - callback tidak boleh mematikan loop
                pass
        return {"state": self.state, "speech": det["speech"],
                "interrupted": interrupted, "reason": reason or det.get("reason", "")}

    def feed_ai_audio(self, pcm: bytes) -> Dict:
        """Catat frame audio AI yang sedang diputar (untuk echo guard/telemetri).

        Args:
            pcm: bytes PCM frame yang diputar ke speaker.

        Returns:
            Dict level RMS audio AI (dBFS).
        """
        return {"ai_rms_db": self.vad.rms_dbfs(pcm)}

    def summary(self) -> Dict:
        """Ringkasan riwayat transisi (jumlah per status tujuan)."""
        counts: Dict[str, int] = {}
        for ev in self.history:
            counts[ev.to_state.value] = counts.get(ev.to_state.value, 0) + 1
        return {"state": self.state.value, "transitions": counts,
                "events": len(self.history)}
