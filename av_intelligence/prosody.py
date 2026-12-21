"""
Rencana Upgrade — Aspek 7 (Audio & Video Multimodal Intelligence), Teknik 7.2: Acoustic Event & Prosody Feature Extraction

Modul fitur prosodi & event akustik. Teknik yang diimplementasikan:
- Teknik 7.2 : Acoustic Event & Prosody Feature Extraction — ekstraksi murni
  Python: energi RMS/dBFS, pitch F0 via autokorelasi, estimasi laju bicara
  dari onset envelope energi, statistik jeda (pause), fraksi voicing, dan
  deviasi energi; pembungkus librosa opsional (lazy import + petunjuk pip).

Algoritma inti murni Python (stdlib saja). librosa/numpy diimpor LAZY di
dalam metode; ketika absen, RuntimeError berisi hint 'pip install librosa'
atau dict {'error', 'hint'} dikembalikan agar SMOKE tetap lulus.
"""

from __future__ import annotations

import io
import math
import wave
from array import array
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .transcription import EnergyVAD, dbfs, rms

__all__ = [
    "synthesize_wav_bytes", "pcm16_from_wav_bytes", "pitch_autocorrelation",
    "energy_envelope", "estimate_speech_rate", "pause_stats",
    "ProsodyAnalyzer", "LibrosaBackend",
]


# ============ utilitas data uji audio (dipakai lintas modul paket) ============

def synthesize_wav_bytes(bursts, sr: int = 8000, freq: float = 440.0,
                         amp: float = 12000.0, tail_silence: float = 0.25) -> bytes:
    """Sintesis WAV PCM16 mono untuk pengujian; bursts = (mulai, akhir[, freq]) detik."""
    dur = (max(b[1] for b in bursts) if bursts else 0.0) + tail_silence
    n = max(int(dur * sr), 1)
    samples = [0] * n
    for b in bursts or []:
        s, e, f = b[0], b[1], (b[2] if len(b) > 2 else freq)
        for i in range(int(s * sr), min(int(e * sr), n)):
            samples[i] = int(amp * math.sin(2.0 * math.pi * f * (i / sr)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(array("h", samples).tobytes())
    return buf.getvalue()


def pcm16_from_wav_bytes(data: bytes) -> Tuple[List[int], int]:
    """Baca WAV PCM16 -> (daftar sampel mono, sample_rate)."""
    with wave.open(io.BytesIO(data), "rb") as w:
        sr, nch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if sw != 2:
            raise ValueError(f"sampwidth {sw} tidak didukung (harus PCM16)")
        raw = w.readframes(w.getnframes())
    samples = list(array("h", raw))
    return (samples[::nch] if nch > 1 else samples), sr  # kanal pertama


def pitch_autocorrelation(samples: Sequence[int], sr: int, fmin: float = 50.0,
                          fmax: float = 500.0,
                          min_confidence: float = 0.3) -> Tuple[float, float]:
    """Estimasi F0 (Hz) via autokorelasi murni Python; return (hz, confidence).

    Dicari lag yang memaksimalkan autokorelasi ternormalisasi dalam rentang
    lag [sr/fmax, sr/fmin]. Konfidansi = puncak ternormalisasi (0..1);
    bila < min_confidence dianggap tidak bersuara (hz = 0).
    """
    n = len(samples)
    if n < int(sr / fmin) + 2:
        return 0.0, 0.0
    mean = sum(samples) / n
    x = [s - mean for s in samples]  # hapus komponen DC
    r0 = sum(v * v for v in x)
    if r0 <= 0:
        return 0.0, 0.0
    lag_min = max(1, int(sr / fmax))
    lag_max = min(n - 1, int(sr / fmin))
    best_lag, best_val = 0, 0.0
    for lag in range(lag_min, lag_max + 1):
        acc = 0.0
        for i in range(n - lag):
            acc += x[i] * x[i + lag]
        val = acc / r0
        if val > best_val:
            best_val, best_lag = val, lag
    if best_lag == 0 or best_val < min_confidence:
        return 0.0, round(best_val, 3)
    return round(sr / best_lag, 2), round(best_val, 3)


def energy_envelope(samples: Sequence[int], sr: int, hop_ms: int = 20) -> List[float]:
    """Envelope energi RMS per hop (proxy volume sepanjang waktu)."""
    hop = max(1, int(sr * hop_ms / 1000.0))
    return [rms(samples[i:i + hop]) for i in range(0, len(samples), hop)]


def estimate_speech_rate(samples: Sequence[int], sr: int,
                         vad: Optional[EnergyVAD] = None) -> Tuple[float, int]:
    """Estimasi laju bicara (suku-kata/detik) dari onset envelope energi.

    Setiap transisi naik melewati ambang adaptif (40% dari puncak envelope)
    di dalam wilayah ucapan dihitung sebagai satu nucleus suku-kata; jarak
    antar onset minimal 120 ms agar tidak double-count.
    """
    vad = vad or EnergyVAD(sample_rate=sr)
    segs = vad.process(samples)
    if not segs:
        return 0.0, 0
    hop_ms = 20
    env = energy_envelope(samples, sr, hop_ms)
    positif = [e for e in env if e > 0]
    thr = 0.4 * (max(positif) if positif else 0.0)
    onsets = 0
    terakhir = -10.0
    for i in range(1, len(env)):
        t = i * hop_ms / 1000.0
        dalam_ucapan = any(s - 0.02 <= t <= e + 0.02 for s, e in segs)
        if dalam_ucapan and env[i] >= thr > env[i - 1] and (t - terakhir) >= 0.12:
            onsets += 1
            terakhir = t
    durasi_ucapan = sum(e - s for s, e in segs)
    laju = onsets / durasi_ucapan if durasi_ucapan > 0 else 0.0
    return round(laju, 3), onsets


def pause_stats(segments: Sequence[Tuple[float, float]],
                total_duration: float) -> Dict[str, Any]:
    """Statistik jeda (hening) antar segmen ucapan (Teknik 7.2)."""
    jeda = [s2 - e1 for (s1, e1), (s2, e2) in zip(segments, segments[1:]) if s2 > e1]
    return {
        "count": len(jeda),
        "total": round(sum(jeda), 3),
        "mean": round(sum(jeda) / len(jeda), 3) if jeda else 0.0,
        "max": round(max(jeda), 3) if jeda else 0.0,
        "ratio": round(sum(jeda) / total_duration, 3) if total_duration > 0 else 0.0,
    }


class ProsodyAnalyzer:
    """Analisis prosodi agregat: energi, pitch, laju bicara, jeda (Teknik 7.2)."""

    def __init__(self, sample_rate: int = 16000, fmin: float = 60.0, fmax: float = 500.0):
        self.sample_rate = sample_rate
        self.fmin = fmin
        self.fmax = fmax

    def analyze(self, samples: Sequence[int]) -> Dict[str, Any]:
        """Hitung seluruh fitur prosodi dari sampel PCM16; return dict metrik."""
        if not samples:
            return {"duration": 0.0, "n_segments": 0, "mean_dbfs": -96.0,
                    "energy_std": 0.0, "mean_pitch_hz": 0.0, "voiced_fraction": 0.0,
                    "speech_rate_syl_per_s": 0.0, "syllable_onsets": 0,
                    "pauses": pause_stats([], 0.0), "speech_ratio": 0.0}
        sr = self.sample_rate
        vad = EnergyVAD(sample_rate=sr)
        segs = vad.process(samples)
        dur = len(samples) / sr
        pitches: List[float] = []
        for s, e in segs:
            chunk = samples[int(s * sr):int(e * sr)]
            hz, _conf = pitch_autocorrelation(chunk, sr, self.fmin, self.fmax)
            if hz > 0:
                pitches.append(hz)
        mean_pitch = sum(pitches) / len(pitches) if pitches else 0.0
        laju, onsets = estimate_speech_rate(samples, sr, vad=vad)
        env = energy_envelope(samples, sr)
        mean_env = sum(env) / len(env) if env else 0.0
        energy_std = math.sqrt(sum((e - mean_env) ** 2 for e in env) / len(env)) if env else 0.0
        return {
            "duration": round(dur, 3),
            "n_segments": len(segs),
            "mean_dbfs": round(dbfs(samples), 2),
            "energy_std": round(energy_std, 2),
            "mean_pitch_hz": round(mean_pitch, 1),
            "voiced_fraction": round(len(pitches) / len(segs), 2) if segs else 0.0,
            "speech_rate_syl_per_s": laju,
            "syllable_onsets": onsets,
            "pauses": pause_stats(segs, dur),
            "speech_ratio": round(vad.speech_ratio(samples), 3),
        }


class LibrosaBackend:
    """Backend fitur spektral librosa opsional (lazy import, Teknik 7.2)."""

    def _lib(self):
        """Muat librosa secara lazy; angkat RuntimeError berisi hint bila absen."""
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError(
                f"librosa tidak terpasang ({exc}). Jalankan: pip install librosa"
            ) from exc
        return librosa

    def spectral_features(self, wav_path, n_mfcc: int = 13) -> Dict[str, Any]:
        """MFCC + centroid spektral + tempo via librosa; dict error+hint bila gagal."""
        try:
            lib = self._lib()
        except RuntimeError as exc:
            return {"error": str(exc), "hint": "pip install librosa"}
        try:
            y, sr = lib.load(str(wav_path), sr=None)
            mfcc = lib.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            centroid = lib.feature.spectral_centroid(y=y, sr=sr)
            tempo = lib.beat.beat_track(y=y, sr=sr)[0]
        except Exception as exc:  # degradasi anggun: path salah / audio korup
            return {"error": f"librosa gagal memproses audio: {exc}",
                    "hint": "periksa path dan format berkas audio"}
        return {
            "sample_rate": int(sr),
            "mfcc_mean": [round(float(v), 3) for v in mfcc.mean(axis=1)],
            "centroid_mean": round(float(centroid.mean()), 2),
            "tempo": round(float(tempo), 2),
            "source": "librosa",
        }


# ============================ SMOKE ============================

def _smoke() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul ini (murni Python, tanpa dependensi eksternal)."""
    hasil: List[Tuple[str, bool, str]] = []

    def catat(nama: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # pragma: no cover
            ok, detail = False, f"exception: {exc!r}"
        hasil.append((nama, bool(ok), str(detail)))

    def t_pitch() -> Tuple[bool, str]:
        # uji autokorelasi pada sinus murni 220 Hz
        data = synthesize_wav_bytes([(0.0, 0.5)], sr=8000, freq=220.0)
        samples, sr = pcm16_from_wav_bytes(data)
        hz, conf = pitch_autocorrelation(samples, sr, fmin=50.0, fmax=500.0)
        ok = abs(hz - 220.0) <= 8.0 and conf > 0.85
        return ok, f"F0={hz:.1f} Hz konfidansi={conf:.2f} (target 220 Hz)"

    def t_analyzer() -> Tuple[bool, str]:
        # 3 ledakan 300 Hz terpisah jeda 0.5 s -> 2 jeda, laju bicara wajar
        data = synthesize_wav_bytes([(0.0, 0.3), (0.8, 1.1), (1.6, 1.9)],
                                    sr=8000, freq=300.0)
        samples, sr = pcm16_from_wav_bytes(data)
        an = ProsodyAnalyzer(sample_rate=sr).analyze(samples)
        p = an["pauses"]
        ok = (an["n_segments"] == 3 and p["count"] == 2
              and abs(p["mean"] - 0.5) < 0.08
              and 0.5 < an["speech_rate_syl_per_s"] < 8.0
              and 270.0 < an["mean_pitch_hz"] < 330.0)
        return ok, (f"seg={an['n_segments']} jeda={p['count']} mean_jeda={p['mean']} "
                    f"laju={an['speech_rate_syl_per_s']} pitch={an['mean_pitch_hz']}")

    def t_librosa() -> Tuple[bool, str]:
        # librosa boleh absen: pastikan degradasi anggun dengan hint pip;
        # bila terpasang, uji jalur nyata pada WAV sintetis + jalur error path salah
        be = LibrosaBackend()
        try:
            import librosa  # noqa: F401 — cek keberadaan saja
            ada = True
        except ImportError:
            ada = False
        if not ada:
            r = be.spectral_features("/tidak/ada.wav")
            ok = "error" in r and "pip install librosa" in r.get("hint", "")
            return ok, f"degradasi anggun: hint='{r.get('hint')}'"
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.wav")
            with open(p, "wb") as f:
                f.write(synthesize_wav_bytes([(0.0, 0.5)], sr=8000, freq=440.0))
            r = be.spectral_features(p)
        r_err = be.spectral_features("/tidak/ada.wav")
        ok = "mfcc_mean" in r and "error" in r_err
        return ok, f"jalur nyata={'mfcc_mean' in r} path_salah={'error' in r_err}"

    catat("prosody.pitch_autocorrelation", t_pitch)
    catat("prosody.ProsodyAnalyzer", t_analyzer)
    catat("prosody.LibrosaBackend.fallback", t_librosa)
    return hasil
