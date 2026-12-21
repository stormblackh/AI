"""
Rencana Upgrade — Aspek 7 (Audio & Video Multimodal Intelligence), Teknik 7.1: Local Whisper Diarized Transcription

Teknik yang diimplementasikan:
- Teknik 7.1  : Local Whisper Diarized Transcription — pembungkus faster-whisper
  (lazy) + diarisasi pembicara via jarak embedding akustik antar segmen VAD.
- Teknik 7.7  : VAD Segmentation — EnergyVAD murni Python (dBFS + histeresis
  dua ambang + gabung jeda hening) pada PCM16; Silero VAD ONNX opsional.
- Teknik 7.13 : Multi-Track Language & Accent Routing — deteksi bahasa per
  segmen (stopword + karakter khas) lalu routing ke peta model.

Algoritma inti murni Python (stdlib saja); dependensi pihak ketiga diimpor
LAZY di dalam metode dengan petunjuk 'pip install ...' bila absen, plus
jalur simulasi murni agar SMOKE lulus tanpa dependensi.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["EnergyVAD", "SpeakerDiarizer", "LanguageRouter", "WhisperTranscriber",
           "SileroVADWrapper", "rms", "dbfs", "zero_crossing_rate"]

# ============================ utilitas PCM16 ============================

def rms(samples: Sequence[int]) -> float:
    """Root-mean-square sampel PCM16 (murni Python)."""
    return math.sqrt(sum(float(s) * s for s in samples) / len(samples)) if samples else 0.0


def dbfs(samples: Sequence[int]) -> float:
    """Konversi RMS ke dBFS (skala penuh 32768); hening mutlak -> -96 dB."""
    r = rms(samples)
    return 20.0 * math.log10(r / 32768.0) if r > 0 else -96.0


def zero_crossing_rate(samples: Sequence[int]) -> float:
    """Laju zero-crossing (proxy kasar frekuensi) — murni Python."""
    if len(samples) < 2:
        return 0.0
    cross = sum(1 for i in range(1, len(samples))
                if (samples[i - 1] < 0) != (samples[i] < 0))
    return cross / (len(samples) - 1)


# ==================== Teknik 7.7: VAD Segmentation ====================

class EnergyVAD:
    """VAD energi murni Python dengan histeresis dua ambang (Teknik 7.7).

    Ucapan "terbuka" saat dB > open_db dan "tertutup" saat dB < close_db
    (anti-flapping); ledakan dipisah jeda < max_silence_ms digabung,
    ledakan < min_speech_ms dibuang.
    """

    def __init__(self, sample_rate: int = 16000, frame_ms: int = 30,
                 open_db: float = -35.0, close_db: float = -45.0,
                 max_silence_ms: int = 400, min_speech_ms: int = 120):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.open_db = open_db
        self.close_db = close_db
        self.max_silence_ms = max_silence_ms
        self.min_speech_ms = min_speech_ms

    def frame_dbs(self, samples: Sequence[int]) -> List[float]:
        """Deret dBFS per frame (untuk visualisasi/debug)."""
        n = max(1, int(self.sample_rate * self.frame_ms / 1000.0))
        return [dbfs(samples[i:i + n]) for i in range(0, len(samples), n)]

    def process(self, samples: Sequence[int]) -> List[Tuple[float, float]]:
        """Segmentasi ucapan: return daftar (mulai_detik, akhir_detik)."""
        dbs, step = self.frame_dbs(samples), self.frame_ms / 1000.0
        bursts: List[List[float]] = []
        in_speech, start = False, 0.0
        for i, d in enumerate(dbs):
            t = i * step
            if not in_speech and d > self.open_db:
                in_speech, start = True, t
            elif in_speech and d < self.close_db:
                bursts.append([start, t])
                in_speech = False
        if in_speech:
            bursts.append([start, len(dbs) * step])
        merged: List[List[float]] = []  # gabung jeda hening pendek antar ledakan
        for s, e in bursts:
            if merged and (s - merged[-1][1]) * 1000.0 < self.max_silence_ms:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        return [(s, e) for s, e in merged  # buang ledakan terlalu pendek
                if (e - s) * 1000.0 >= self.min_speech_ms]

    def speech_ratio(self, samples: Sequence[int]) -> float:
        """Rasio durasi ucapan terhadap total durasi."""
        dur = len(samples) / self.sample_rate
        return sum(e - s for s, e in self.process(samples)) / dur if dur > 0 else 0.0


class SileroVADWrapper:
    """Pembungkus Silero VAD ONNX opsional — lazy, tanpa unduhan otomatis (Teknik 7.7)."""

    def __init__(self, model_path: Optional[str] = None, threshold: float = 0.5):
        self.model_path = model_path
        self.threshold = threshold

    def is_available(self) -> bool:
        """True bila onnxruntime terpasang dan file model lokal ada."""
        try:
            import onnxruntime  # noqa: F401 — lazy
        except ImportError:
            return False
        return bool(self.model_path) and os.path.exists(str(self.model_path))

    def frame_scores(self, samples: Sequence[int], sr: int) -> Dict[str, Any]:
        """Skor probabilitas ucapan per jendela 512 sampel (16 kHz)."""
        if not self.is_available():
            return {"error": "onnxruntime/model Silero tidak tersedia",
                    "hint": "pip install onnxruntime lalu sediakan silero_vad.onnx lokal",
                    "fallback": "EnergyVAD (murni Python)"}
        import onnxruntime as ort
        import numpy as np  # lazy; lazim dipakai bersama onnxruntime
        x = list(samples)
        if sr != 16000:  # resample linear naif ke 16 kHz
            x = [x[min(len(x) - 1, int(i * sr / 16000))]
                 for i in range(int(len(x) * 16000 / sr))]
        sess = ort.InferenceSession(self.model_path)
        scores = [float(sess.run(None, {"input": np.array([x[i:i + 512]],
                                                     dtype=np.float32)})[0])
                  for i in range(0, len(x) - 511, 512)]
        return {"scores": scores, "threshold": self.threshold,
                "speech_windows": [i for i, s in enumerate(scores) if s >= self.threshold]}


# ============ Teknik 7.1: diarisasi via jarak embedding ============

class SpeakerDiarizer:
    """Diarisasi pembicara via jarak embedding akustik antar segmen (Teknik 7.1).

    Embedding 4 fitur [2*ZCR, dBFS, deviasi amplitudo, rasio low-pass];
    identitas = klaster greedy centroid berjalan; perubahan pembicara =
    jarak antar segmen berurutan melewati ambang.
    """

    def __init__(self, change_threshold: float = 0.30, assign_threshold: float = 0.45,
                 cutoff_hz: float = 500.0):
        self.change_threshold = change_threshold
        self.assign_threshold = assign_threshold
        self.cutoff_hz = cutoff_hz

    def _lowband_ratio(self, samples: Sequence[int], sr: int) -> float:
        """Rasio energi keluaran filter low-pass satu kutub terhadap total."""
        if not samples:
            return 0.0
        a = math.exp(-2.0 * math.pi * self.cutoff_hz / sr)
        y = e_lp = e_all = 0.0
        for s in samples:
            y = a * y + (1.0 - a) * s
            e_lp += y * y
            e_all += float(s) * float(s)
        return e_lp / e_all if e_all > 0 else 0.0

    def embedding(self, samples: Sequence[int], sr: int) -> List[float]:
        """Hitung vektor fitur akustik satu segmen ucapan."""
        if not samples:
            return [0.0, 0.0, 0.0, 0.0]
        d = dbfs(samples)
        mean = sum(samples) / len(samples)
        var = sum((s - mean) ** 2 for s in samples) / len(samples)
        return [min(1.0, 2.0 * zero_crossing_rate(samples)),
                min(1.0, max(0.0, (d + 96.0) / 60.0)),
                min(1.0, math.sqrt(max(var, 0.0)) / 6000.0),
                self._lowband_ratio(samples, sr)]

    @staticmethod
    def _dist(a: Sequence[float], b: Sequence[float]) -> float:
        """Jarak Euclidean dua vektor."""
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def diarize(self, samples: Sequence[int], sr: int,
                segments: Sequence[Tuple[float, float]]) -> List[Dict[str, Any]]:
        """Labeli pembicara per segmen VAD; return daftar dict per segmen."""
        embs = [self.embedding(samples[int(s * sr):int(e * sr)], sr) for s, e in segments]
        centroids: List[List[float]] = []
        counts: List[int] = []
        hasil: List[Dict[str, Any]] = []
        prev: Optional[List[float]] = None
        for (s, e), emb in zip(segments, embs):
            jarak = self._dist(emb, prev) if prev is not None else 0.0
            if not centroids:
                centroids, counts, sid = [list(emb)], [1], 0
            else:
                dists = [self._dist(emb, c) for c in centroids]
                j = min(range(len(dists)), key=lambda k: dists[k])
                if dists[j] <= self.assign_threshold:
                    sid = j
                    counts[j] += 1
                    centroids[j] = [(centroids[j][k] * (counts[j] - 1) + emb[k]) / counts[j]
                                    for k in range(len(emb))]
                else:
                    sid = len(centroids)
                    centroids.append(list(emb))
                    counts.append(1)
            hasil.append({"start": round(s, 3), "end": round(e, 3), "speaker": sid,
                          "change_score": round(jarak, 3),
                          "speaker_changed": prev is not None and jarak > self.change_threshold})
            prev = emb
        return hasil


# ====== Teknik 7.13: Multi-Track Language & Accent Routing ======

_STOPWORDS: Dict[str, set] = {
    "id": {"yang", "dan", "di", "ini", "itu", "dengan", "untuk", "pada", "dari", "adalah", "akan", "atau", "ke", "kami", "saya", "tidak"},
    "en": {"the", "and", "is", "of", "to", "in", "that", "for", "it", "with", "as", "was", "are", "over", "on", "this"},
    "es": {"el", "la", "de", "que", "y", "en", "un", "una", "por", "con", "para", "del", "los", "las", "es"},
    "fr": {"le", "de", "et", "que", "pour", "dans", "un", "une", "sur", "avec", "pas", "est", "les"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "mit", "auf", "den", "von", "zu", "ein", "eine"},
}
_CHAR_HINTS: Dict[str, str] = {"es": "ñ", "fr": "ç", "de": "ß"}
DEFAULT_MODEL_MAP: Dict[str, str] = {
    "id": "whisper-large-v3", "en": "distil-whisper/distil-large-v3.en",
    "es": "whisper-medium", "fr": "whisper-medium", "de": "whisper-medium",
    "unknown": "whisper-large-v3"}
_INFORMAL: Dict[str, set] = {"en": {"gonna", "wanna", "gotta", "yeah", "ain't"},
                             "id": {"banget", "gak", "nggak", "udah", "gapapa"}}


def detect_language(text: str) -> Tuple[str, float]:
    """Deteksi bahasa via rasio stopword + bonus karakter khas (murni Python)."""
    toks = re.findall(r"[a-zà-ÿßñ']+", text.lower())
    if not toks:
        return "unknown", 0.0
    low = text.lower()
    scores: Dict[str, float] = {}
    for lang, sw in _STOPWORDS.items():
        score = sum(1.0 for t in toks if t in sw) / len(toks)
        hint = _CHAR_HINTS.get(lang)
        if hint:
            score += min(0.1, 0.02 * low.count(hint))
        scores[lang] = score
    best = max(scores, key=lambda k: scores[k])
    return (best, round(scores[best], 3)) if scores[best] > 0.0 else ("unknown", 0.0)


class LanguageRouter:
    """Router bahasa/aksen per segmen ke model transkripsi (Teknik 7.13)."""

    def __init__(self, model_map: Optional[Dict[str, str]] = None):
        self.model_map = dict(model_map or DEFAULT_MODEL_MAP)

    def route(self, text: str) -> Dict[str, Any]:
        """Deteksi bahasa + aksen satu segmen teks, pilih model terbaik."""
        lang, conf = detect_language(text)
        toks = set(re.findall(r"[a-z']+", text.lower()))
        aksen = "informal" if toks & _INFORMAL.get(lang, set()) else "formal"
        return {"language": lang, "confidence": conf, "accent": aksen,
                "model": self.model_map.get(lang, self.model_map["unknown"])}

    def route_segments(self, segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Routing banyak segmen + bahasa mayoritas untuk pemilihan model utama."""
        per = [self.route(s.get("text", "")) for s in segments]
        bahasa: Dict[str, int] = {}
        for r in per:
            bahasa[r["language"]] = bahasa.get(r["language"], 0) + 1
        mayoritas = max(bahasa, key=lambda k: bahasa[k]) if bahasa else "unknown"
        return {"segments": per, "majority_language": mayoritas,
                "models_used": sorted({r["model"] for r in per})}


# ============ Teknik 7.1: pembungkus Whisper lokal ============

class WhisperTranscriber:
    """Transkripsi lokal via faster-whisper (lazy) + jalur simulasi murni (Teknik 7.1)."""

    def __init__(self, model_size: str = "small", device: str = "auto",
                 compute_type: str = "int8", language: Optional[str] = None):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language

    def is_available(self) -> bool:
        """True bila pustaka faster-whisper terpasang."""
        try:
            import faster_whisper  # noqa: F401 — lazy
        except ImportError:
            return False
        return True

    def transcribe_file(self, path) -> Dict[str, Any]:
        """Transkripsi file audio nyata; dict error+hint bila dependensi absen."""
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            return {"error": f"faster-whisper tidak terpasang ({exc})",
                    "hint": "pip install faster-whisper",
                    "fallback": "WhisperTranscriber.simulate() (jalur simulasi murni)"}
        if self.device == "auto":
            try:
                import torch  # lazy
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        else:
            device = self.device
        model = WhisperModel(self.model_size, device=device, compute_type=self.compute_type)
        seg_iter, info = model.transcribe(str(path), language=self.language, vad_filter=True)
        segs = [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
                for s in seg_iter]
        return {"segments": segs, "language": getattr(info, "language", None),
                "duration": getattr(info, "duration", None), "source": "faster-whisper"}

    def simulate(self, samples: Sequence[int], sr: int,
                 texts: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Jalur simulasi murni: VAD + diarisasi (+ routing bahasa bila texts ada)."""
        segs = EnergyVAD(sample_rate=sr).process(samples)
        turns = SpeakerDiarizer().diarize(samples, sr, segs)
        router = LanguageRouter()
        out: List[Dict[str, Any]] = []
        for i, t in enumerate(turns):
            if texts is not None and i < len(texts):
                teks, rute = texts[i], router.route(texts[i])
            else:
                teks = f"[simulasi ucapan {t['start']:.2f}-{t['end']:.2f}s pembicara {t['speaker']}]"
                rute = {}
            rec = {"start": t["start"], "end": t["end"], "speaker": t["speaker"], "text": teks}
            if rute:
                rec["language"], rec["model"] = rute["language"], rute["model"]
            out.append(rec)
        return {"segments": out, "source": "simulasi",
                "hint": "pasang faster-whisper untuk transkripsi nyata"}


# ============================ SMOKE ============================

def _smoke() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul ini (murni Python, tanpa dependensi eksternal)."""
    # data uji disintesis utilitas di prosody (stdlib wave/math) — lazy agar
    # tidak ada dependensi antar-modul pada waktu import
    from .prosody import pcm16_from_wav_bytes, synthesize_wav_bytes

    hasil: List[Tuple[str, bool, str]] = []

    def catat(nama: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # pragma: no cover
            ok, detail = False, f"exception: {exc!r}"
        hasil.append((nama, bool(ok), str(detail)))

    def t_vad() -> Tuple[bool, str]:
        # 3 ledakan 0.4 s terpisah jeda 0.3 s (bursts = (mulai, akhir) detik)
        samples, sr = pcm16_from_wav_bytes(
            synthesize_wav_bytes([(0.0, 0.4), (0.7, 1.1), (1.4, 1.8)], sr=8000))
        segs = EnergyVAD(sample_rate=sr, max_silence_ms=250,
                         min_speech_ms=100).process(samples)
        ok = len(segs) == 3 and abs((segs[0][1] - segs[0][0]) - 0.4) < 0.08
        return ok, f"{len(segs)} segmen: {[(round(a, 2), round(b, 2)) for a, b in segs]}"

    def t_diarize() -> Tuple[bool, str]:
        # dua pembicara: nada rendah (200 Hz) vs tinggi (800 Hz)
        samples, sr = pcm16_from_wav_bytes(synthesize_wav_bytes(
            [(0.0, 0.3, 200.0), (0.6, 0.9, 200.0), (1.2, 1.5, 800.0)], sr=8000))
        segs = EnergyVAD(sample_rate=sr, max_silence_ms=250,
                         min_speech_ms=100).process(samples)
        spk = [t["speaker"] for t in SpeakerDiarizer().diarize(samples, sr, segs)]
        return spk == [0, 0, 1], f"pembicara per segmen: {spk}"

    def t_bahasa() -> Tuple[bool, str]:
        r1 = LanguageRouter().route("Ini adalah uji coba dari sistem yang baru")
        r2 = LanguageRouter().route("The quick brown fox jumps over the lazy dog")
        ok = r1["language"] == "id" and r2["language"] == "en"
        return ok, f"id={r1['language']}/{r1['model']} en={r2['language']}/{r2['model']}"

    def t_whisper_sim() -> Tuple[bool, str]:
        samples, sr = pcm16_from_wav_bytes(
            synthesize_wav_bytes([(0.0, 0.4), (0.9, 1.3)], sr=8000))
        out = WhisperTranscriber().simulate(
            samples, sr, texts=["ini adalah uji coba dari sistem",
                                "dan itu untuk kita semua"])
        segs = out["segments"]
        ok = (out["source"] == "simulasi" and len(segs) == 2
              and segs[0]["language"] == "id" and all("text" in s for s in segs))
        return ok, f"source={out['source']} n={len(segs)} bahasa[0]={segs[0].get('language')}"

    def t_silero() -> Tuple[bool, str]:
        r = SileroVADWrapper().frame_scores([], 16000)
        return ("error" in r and "fallback" in r), f"fallback graceful: {'error' in r}"

    catat("transcription.EnergyVAD", t_vad)
    catat("transcription.SpeakerDiarizer", t_diarize)
    catat("transcription.LanguageRouter", t_bahasa)
    catat("transcription.WhisperTranscriber.simulate", t_whisper_sim)
    catat("transcription.SileroVADWrapper.fallback", t_silero)
    return hasil
