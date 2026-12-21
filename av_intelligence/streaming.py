"""
Rencana Upgrade — Aspek 7 (Audio & Video Multimodal Intelligence), Teknik 7.10: Real-Time Ring-Buffer Audio Streaming

Modul streaming audio real-time & atribusi pembicara. Teknik yang diimplementasikan:
- Teknik 7.10: Real-Time Ring-Buffer Audio Streaming — penyangga memori melingkar
  thread-safe (threading.Lock) dengan dukungan overlap antar frame dan dispatch
  callback di luar kunci; plus kelas aliran VAD real-time yang mengemit segmen
  ucapan yang sudah "final" (diikuti hening cukup panjang).
- Teknik 7.15: Lip-Sync & Active-Speaker Visual Attribution — antarmuka skor
  sinkronisasi murni Python berbasis korelasi Pearson antara envelope audio dan
  energi perubahan frame visual (frame-diff) dengan pencarian lag; atribusi
  pembicara aktif multi-jalur; deteksi wajah/bibir via cv2 lazy (opsional).

Seluruh algoritma inti murni Python (stdlib saja).
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .transcription import EnergyVAD

__all__ = [
    "AudioRingBuffer", "RealtimeVADStream", "LipSyncScorer", "MouthDetector",
]


# ============ Teknik 7.10: ring buffer audio real-time ============

class AudioRingBuffer:
    """Ring buffer PCM thread-safe dengan overlap + dispatch callback (Teknik 7.10).

    Sampel baru ditambahkan lewat write(); begalu cukup sampel terkumpul,
    frame berukuran frame_size di-dispatch ke callback. Dengan overlap > 0,
    overlap sampel terakhir frame sebelumnya diulang di awal frame berikutnya
    (berguna untuk analisis jendela bergeser, mis. VAD/STFT).
    """

    def __init__(self, capacity_samples: int = 48000, frame_size: int = 1600,
                 overlap: int = 0, callback: Optional[Callable[[List[int], int], None]] = None):
        self.capacity = max(1, capacity_samples)
        self.frame_size = max(1, frame_size)
        self.overlap = max(0, min(overlap, self.frame_size - 1))
        self.callback = callback
        self._buf: List[int] = []
        self._lock = threading.Lock()
        self.frames_emitted = 0
        self.total_written = 0
        self.overflows = 0

    def write(self, samples: Sequence[int]) -> int:
        """Tambah sampel; return jumlah frame yang ter-dispatch dari penulisan ini."""
        with self._lock:
            self._buf.extend(samples)
            self.total_written += len(samples)
            if len(self._buf) > self.capacity:  # ring: buang sampel tertua
                drop = len(self._buf) - self.capacity
                del self._buf[:drop]
                self.overflows += drop
            frames: List[List[int]] = []
            while len(self._buf) >= self.frame_size:
                frames.append(list(self._buf[: self.frame_size]))
                del self._buf[: self.frame_size - self.overlap]
            self.frames_emitted += len(frames)
            idx_awal = self.frames_emitted - len(frames)
        # dispatch callback DI LUAR kunci agar bebas deadlock
        for i, fr in enumerate(frames):
            if self.callback is not None:
                try:
                    self.callback(fr, idx_awal + i)
                except Exception:
                    pass  # callback bermasalah tidak boleh menghentikan streaming
        return len(frames)

    def read(self, n: Optional[int] = None) -> List[int]:
        """Ambil (dan hapus) hingga n sampel dari buffer."""
        with self._lock:
            n = self.frame_size if n is None else n
            out = self._buf[:n]
            del self._buf[:n]
            return out

    def snapshot(self) -> List[int]:
        """Salinan isi buffer saat ini (tanpa menghapus)."""
        with self._lock:
            return list(self._buf)

    def __len__(self) -> int:
        """Jumlah sampel yang sedang tertahan di buffer."""
        with self._lock:
            return len(self._buf)

    def stats(self) -> Dict[str, Any]:
        """Statistik operasional buffer."""
        with self._lock:
            return {"buffered": len(self._buf), "capacity": self.capacity,
                    "frames_emitted": self.frames_emitted,
                    "total_written": self.total_written, "overflows": self.overflows}


class RealtimeVADStream:
    """Aliran audio real-time: emit segmen ucapan yang sudah final (Teknik 7.10).

    Segmen dianggap final bila telah diikuti hening >= max_silence_ms, sehingga
    aman dipotong dan diteruskan ke transkripsi tanpa menunggu akhir rekaman.
    Buffer dipangkas hingga akhir segmen terakhir yang teremit untuk menjaga
    memori tetap kecil; stempel waktu tetap absolut terhadap awal aliran.
    """

    def __init__(self, sample_rate: int = 16000, frame_ms: int = 30,
                 max_silence_ms: int = 400,
                 callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.vad = EnergyVAD(sample_rate=sample_rate, frame_ms=frame_ms,
                             max_silence_ms=max_silence_ms, min_speech_ms=150)
        self.callback = callback
        self._buf: List[int] = []
        self._offset = 0  # jumlah sampel yang sudah dibuang dari awal aliran
        self.emitted: List[Dict[str, Any]] = []

    def push(self, chunk: Sequence[int]) -> List[Dict[str, Any]]:
        """Umpan potongan audio; return segmen ucapan yang barusan final."""
        self._buf.extend(chunk)
        sr = self.vad.sample_rate
        max_sil = self.vad.max_silence_ms / 1000.0
        total_dur = (self._offset + len(self._buf)) / sr
        if total_dur < max_sil + 0.1:
            return []
        base = self._offset / sr
        sudah = {(round(e["start"], 3), round(e["end"], 3)) for e in self.emitted}
        baru: List[Dict[str, Any]] = []
        for s, e in self.vad.process(self._buf):
            s_abs, e_abs = base + s, base + e
            if e_abs < total_dur - max_sil + 1e-9:  # sudah diikuti hening cukup
                key = (round(s_abs, 3), round(e_abs, 3))
                if key not in sudah:
                    rec = {"start": round(s_abs, 3), "end": round(e_abs, 3),
                           "duration": round(e_abs - s_abs, 3)}
                    self.emitted.append(rec)
                    baru.append(rec)
        if self.emitted:  # pangkas buffer hingga akhir segmen terakhir
            trim_idx = int((self.emitted[-1]["end"] - base) * sr)
            if 0 < trim_idx <= len(self._buf):
                del self._buf[:trim_idx]
                self._offset += trim_idx
        if baru and self.callback is not None:
            for rec in baru:
                try:
                    self.callback(rec)
                except Exception:
                    pass
        return baru


# ====== Teknik 7.15: lip-sync & atribusi pembicara aktif ======

class LipSyncScorer:
    """Skor sinkron bibir-suara murni Python: korelasi + pencarian lag (Teknik 7.15)."""

    def __init__(self, max_lag: int = 5):
        self.max_lag = max_lag

    @staticmethod
    def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
        """Korelasi Pearson dua deret (murni Python; 0 bila degenerate)."""
        n = len(a)
        if n == 0 or n != len(b):
            return 0.0
        ma, mb = sum(a) / n, sum(b) / n
        da = [x - ma for x in a]
        db = [y - mb for y in b]
        num = sum(x * y for x, y in zip(da, db))
        den = math.sqrt(sum(x * x for x in da) * sum(y * y for y in db))
        return num / den if den > 0 else 0.0

    def score(self, audio_envelope: Sequence[float],
              visual_energy: Sequence[float]) -> Dict[str, Any]:
        """Korelasi terbaik envelope audio vs energi visual pada lag ±max_lag.

        lag_frames > 0 berarti audio mendahului visual sebanyak lag frame.
        """
        best_corr, best_lag = 0.0, 0
        for lag in range(-self.max_lag, self.max_lag + 1):
            idx = [i for i in range(len(audio_envelope))
                   if 0 <= i + lag < len(visual_energy)]
            if len(idx) < 4:
                continue
            aa = [audio_envelope[i] for i in idx]
            vv = [visual_energy[i + lag] for i in idx]
            c = self._pearson(aa, vv)
            if abs(c) > abs(best_corr):
                best_corr, best_lag = c, lag
        kualitas = "baik" if best_corr > 0.6 else ("cukup" if best_corr > 0.3 else "buruk")
        return {"correlation": round(best_corr, 3), "lag_frames": best_lag,
                "abs_offset_frames": abs(best_lag), "sync_quality": kualitas}

    def attribute(self, audio_tracks: Sequence[Sequence[float]],
                  visual_energy: Sequence[float]) -> Dict[str, Any]:
        """Tentukan jalur audio (pembicara) yang paling sinkron dengan gerak bibir."""
        skor = [self.score(tr, visual_energy) for tr in audio_tracks]
        if not skor:
            return {"active_speaker": None, "scores": [], "confidence": 0.0}
        best = max(range(len(skor)), key=lambda k: skor[k]["correlation"])
        return {"active_speaker": best, "scores": skor,
                "confidence": round(skor[best]["correlation"], 3)}


class MouthDetector:
    """Deteksi wilayah bibir untuk fitur visual lip-sync (Teknik 7.15).

    Jalur cv2 (lazy) memakai Haar cascade; bila cv2/file cascade absen,
    dikembalikan dict {'error', 'hint'} — aplikasi cukup fallback ke
    frame_diff_energy murni Python.
    """

    def __init__(self, cascade: Optional[str] = None):
        self.cascade = cascade

    def available(self) -> bool:
        """True bila cv2 terpasang."""
        try:
            import cv2  # noqa: F401 — lazy
        except ImportError:
            return False
        return True

    @staticmethod
    def frame_diff_energy(prev_frame: Sequence[Sequence[int]],
                          cur_frame: Sequence[Sequence[int]]) -> float:
        """Energi perubahan antar frame grayscale (proxy gerakan bibir/wajah)."""
        if not prev_frame or not cur_frame:
            return 0.0
        h = min(len(prev_frame), len(cur_frame))
        w = min(len(prev_frame[0]), len(cur_frame[0]))
        tot = n = 0
        for y in range(h):
            for x in range(w):
                tot += abs((cur_frame[y][x] & 255) - (prev_frame[y][x] & 255))
                n += 1
        return tot / n if n else 0.0

    def detect(self, frame_rgb: Sequence[Sequence[Sequence[int]]]) -> Dict[str, Any]:
        """Deteksi wajah lalu perkirakan ROI bibir; dict error+hint bila cv2 absen."""
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            return {"error": f"cv2/numpy tidak terpasang ({exc})",
                    "hint": "pip install opencv-python-headless numpy",
                    "mouths": []}
        arr = np.array(frame_rgb, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        cascade_path = self.cascade or os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if not os.path.exists(cascade_path):
            return {"error": "file cascade tidak ditemukan",
                    "hint": f"sediakan {cascade_path}", "mouths": []}
        faces = cv2.CascadeClassifier(cascade_path).detectMultiScale(gray, 1.1, 4)
        mouths = [{"face_box": [int(v) for v in f],
                   "mouth_roi": [int(f[0] + f[2] * 0.25), int(f[1] + f[3] * 0.65),
                                 int(f[2] * 0.5), int(f[3] * 0.3)]} for f in faces]
        return {"mouths": mouths, "n_faces": len(mouths)}


# ============================ SMOKE ============================

def _smoke() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul ini (murni Python, tanpa dependensi eksternal)."""
    from .prosody import pcm16_from_wav_bytes, synthesize_wav_bytes

    hasil: List[Tuple[str, bool, str]] = []

    def catat(nama: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # pragma: no cover
            ok, detail = False, f"exception: {exc!r}"
        hasil.append((nama, bool(ok), str(detail)))

    def t_ring() -> Tuple[bool, str]:
        got: List[List[int]] = []
        rb = AudioRingBuffer(capacity_samples=100000, frame_size=300, overlap=100,
                             callback=lambda fr, i: got.append(fr))
        n = rb.write(list(range(1000)))
        st = rb.stats()
        overlap_ok = got[0][200:300] == got[1][:100] if len(got) >= 2 else False
        ok = n == 4 and got[1][0] == 200 and overlap_ok and st["total_written"] == 1000
        return ok, f"frame={n} awal_frame2={got[1][0] if len(got) > 1 else None} overlap={overlap_ok}"

    def t_ring_thread() -> Tuple[bool, str]:
        got: List[List[int]] = []
        rb = AudioRingBuffer(capacity_samples=200000, frame_size=256, overlap=64,
                             callback=lambda fr, i: got.append(fr))

        def penulis():
            for k in range(10):
                rb.write(list(range(k * 1000, (k + 1) * 1000)))

        th = threading.Thread(target=penulis)
        th.start()
        th.join(timeout=15)
        st = rb.stats()
        ok = (not th.is_alive() and st["total_written"] == 10000
              and 49 <= st["frames_emitted"] <= 53
              and len(got) == st["frames_emitted"])
        return ok, f"tertulis={st['total_written']} frame={st['frames_emitted']}"

    def t_stream() -> Tuple[bool, str]:
        data = synthesize_wav_bytes([(0.0, 0.5)], sr=8000, freq=440.0, tail_silence=0.05)
        ucap, sr = pcm16_from_wav_bytes(data)
        ucap = ucap[:4000]  # 0.5 s murni ucapan
        hening = [0] * 4000
        stream = RealtimeVADStream(sample_rate=sr, max_silence_ms=400)
        a = stream.push(ucap)
        b = stream.push(hening)
        c = stream.push(ucap[:3200])  # 0.4 s ucapan
        d = stream.push(hening + [0] * 800)
        dur = [round(e["duration"], 2) for e in stream.emitted]
        ok = (a == [] and len(b) == 1 and c == [] and len(d) == 1
              and len(stream.emitted) == 2 and all(0.3 < x < 0.55 for x in dur)
              and abs(stream.emitted[1]["start"] - 1.0) < 0.08)
        return ok, f"segmen={[(e['start'], e['end']) for e in stream.emitted]}"

    def t_lipsync() -> Tuple[bool, str]:
        n = 60
        visual = [1.0 if (i % 20) < 6 else 0.0 for i in range(n)]
        sinkron = [1.0 if ((i - 2) % 20) < 6 else 0.0 for i in range(n)]
        lain = [1.0 if ((i - 12) % 20) < 6 else 0.0 for i in range(n)]
        sk = LipSyncScorer(max_lag=5)
        r = sk.score(sinkron, visual)
        at = sk.attribute([sinkron, lain], visual)
        ok = (r["correlation"] > 0.7 and abs(r["lag_frames"]) == 2
              and r["sync_quality"] == "baik" and at["active_speaker"] == 0)
        return ok, (f"korelasi={r['correlation']} lag={r['lag_frames']} "
                    f"pembicara_aktif={at['active_speaker']}")

    def t_mouth() -> Tuple[bool, str]:
        md = MouthDetector()
        prev = [[0] * 16 for _ in range(12)]
        cur = [[255 if (4 <= x < 8 and 4 <= y < 8) else 0 for x in range(16)]
               for y in range(12)]
        e = md.frame_diff_energy(prev, cur)
        e_ok = abs(e - (16 * 255) / 192) < 1e-6
        if md.available():
            return e_ok, f"frame_diff={e:.2f} (cv2 terpasang, jalur cascade aktif)"
        d = md.detect([[[0, 0, 0]]])
        return e_ok and "error" in d and "hint" in d, f"frame_diff={e:.2f} fallback ok"

    catat("streaming.AudioRingBuffer", t_ring)
    catat("streaming.AudioRingBuffer.thread", t_ring_thread)
    catat("streaming.RealtimeVADStream", t_stream)
    catat("streaming.LipSyncScorer", t_lipsync)
    catat("streaming.MouthDetector", t_mouth)
    return hasil
