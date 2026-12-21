"""
TTS Neural Lokal, Stem Separation, Mastering & Foley Sync.

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.5: Local Neural Text-to-Speech (Kokoro/Piper); Teknik 11.6: Audio
Stem Separation & Mastering (Demucs + ffmpeg loudnorm dua-pass); Teknik
11.12: Automated Foley & Sound-Effect Synchronization. Semua wrapper
eksternal punya jalur simulasi/fallback murni-Python (stdlib wave+math).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["TTSVoice", "BaseTTS", "PiperTTS", "KokoroTTS", "BatchSynthQueue",
           "DemucsSeparator", "LoudnormMasterer", "WavGainProcessor", "FoleySynchronizer",
           "synthesize_tone_wav"]

SAMPLE_RATE = 16000


@dataclass
class TTSVoice:
    """Konfigurasi suara TTS: name, language, rate, pitch (semitone), volume."""
    name: str = "id_ID-ar-medium"
    language: str = "id-ID"
    rate: float = 1.0
    pitch: float = 0.0
    volume: float = 1.0


def synthesize_tone_wav(path: str, freqs: Sequence[float] = (220.0, 330.0), duration: float = 1.0,
                        sample_rate: int = SAMPLE_RATE, gain: float = 0.4) -> str:
    """Tulis WAV 16-bit mono: campuran sinus + envelope; return path."""
    n = int(duration * sample_rate)
    frames = bytearray(n * 2)
    for i in range(n):
        t = i / sample_rate
        env = min(1.0, t / 0.02, max(0.0, (duration - t) / 0.05))
        val = sum(math.sin(2 * math.pi * f * t) for f in freqs) / max(1, len(freqs))
        struct.pack_into("<h", frames, i * 2, int(max(-1.0, min(1.0, val * env * gain)) * 32767))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path


class BaseTTS:
    """Basis wrapper TTS dengan simulasi murni-Python bila engine absen."""

    def __init__(self, voice: Optional[TTSVoice] = None) -> None:
        """Simpan konfigurasi ``TTSVoice`` (default voice Indonesia)."""
        self.voice = voice or TTSVoice()

    def available(self) -> bool:
        """Cek ketersediaan engine (dioverride subclass)."""
        return False

    def simulate(self, text: str, out_path: str) -> Dict[str, Any]:
        """Simulasi sintesis: WAV nada ~proporsional jumlah kata."""
        words = text.split()
        duration = max(0.35, 0.28 * len(words) / max(0.6, self.voice.rate))
        base = 200.0 + 12.0 * (self.voice.pitch + 3)
        synthesize_tone_wav(out_path, freqs=(base, base * 1.5, base * 2.02),
                            duration=duration, gain=0.35 * self.voice.volume)
        return {"ok": True, "method": "simulate", "path": out_path,
                "duration_s": round(duration, 3), "words": len(words),
                "hint": "jalur simulasi (engine TTS tidak tersedia)"}

    def synthesize(self, text: str, out_path: str) -> Dict[str, Any]:
        """Sintesis ucapan (dioverride subclass); default simulasi."""
        return self.simulate(text, out_path)


class PiperTTS(BaseTTS):
    """Wrapper CLI Piper TTS (``piper --model X --output_file Y``)."""

    def __init__(self, model_path: str = "id_ID-ar-medium.onnx", voice: Optional[TTSVoice] = None,
                 length_scale: Optional[float] = None) -> None:
        """Konfigurasi model Piper (``length_scale`` override kecepatan)."""
        super().__init__(voice)
        self.model_path = model_path
        self._length_scale = length_scale

    def available(self) -> bool:
        """True bila biner ``piper`` ditemukan di PATH."""
        return shutil.which("piper") is not None

    def build_cmd(self, out_path: str) -> List[str]:
        """Bangun argumen CLI Piper untuk path output tertentu."""
        scale = self._length_scale if self._length_scale is not None else 1.0 / max(0.4, self.voice.rate)
        cmd = ["piper", "--model", self.model_path, "--output_file", out_path]
        return cmd + (["--length_scale", f"{scale:.3f}"] if scale != 1.0 else [])

    def synthesize(self, text: str, out_path: str) -> Dict[str, Any]:
        """Jalankan Piper via subprocess; jatuh ke simulasi bila absen."""
        if not self.available():
            res = self.simulate(text, out_path)
            res["hint"] = "pip install piper-tts (atau unduh biner piper)"
            return res
        proc = subprocess.run(self.build_cmd(out_path), input=text.encode("utf-8"),
                              capture_output=True, timeout=300)
        if proc.returncode == 0 and os.path.exists(out_path):
            return {"ok": True, "method": "piper", "path": out_path}
        res = self.simulate(text, out_path)
        res["ok"] = False
        res["error"] = proc.stderr.decode("utf-8", "replace")[-400:]
        return res


class KokoroTTS(BaseTTS):
    """Wrapper HTTP Kokoro/F5-TTS server lokal (POST JSON -> audio bytes)."""

    def __init__(self, endpoint: str = "http://127.0.0.1:8880/v1/audio/speech",
                 voice: Optional[TTSVoice] = None, timeout: float = 30.0) -> None:
        """Konfigurasi endpoint server Kokoro dan timeout HTTP."""
        super().__init__(voice)
        self.endpoint = endpoint
        self.timeout = timeout

    def build_payload(self, text: str) -> Dict[str, Any]:
        """Bangun payload JSON request Kokoro dari teks + konfigurasi voice."""
        return {"text": text, "voice": self.voice.name, "speed": self.voice.rate,
                "pitch": self.voice.pitch, "format": "wav"}

    def synthesize(self, text: str, out_path: str) -> Dict[str, Any]:
        """POST teks ke server Kokoro via urllib; degradasi ke simulasi."""
        req = urllib.request.Request(
            self.endpoint, data=json.dumps(self.build_payload(text)).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = resp.read()
            with open(out_path, "wb") as fh:
                fh.write(data)
            return {"ok": True, "method": "kokoro", "path": out_path, "bytes": len(data)}
        except (urllib.error.URLError, OSError) as exc:
            res = self.simulate(text, out_path)
            res["hint"] = f"jalankan server Kokoro di {self.endpoint} ({exc})"
            return res


class BatchSynthQueue:
    """Antrian pekerjaan sintesis batch yang diproses berurutan."""

    def __init__(self, engine: BaseTTS, on_complete: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        """Buat antrian dengan engine TTS dan callback per-job opsional."""
        self.engine = engine
        self.on_complete = on_complete
        self.jobs: List[Dict[str, Any]] = []

    def submit(self, text: str, out_path: str) -> int:
        """Tambahkan satu pekerjaan sintesis; kembalikan indeks job."""
        self.jobs.append({"text": text, "out_path": out_path, "result": None})
        return len(self.jobs) - 1

    def run(self) -> List[Dict[str, Any]]:
        """Proses seluruh antrian berurutan; kembalikan hasil per job."""
        for job in self.jobs:
            job["result"] = self.engine.synthesize(job["text"], job["out_path"])
            if self.on_complete:
                self.on_complete(job["result"])
        return [job["result"] for job in self.jobs]

    def stats(self) -> Dict[str, int]:
        """Ringkasan antrian (total, selesai, gagal)."""
        done = [j for j in self.jobs if j["result"]]
        return {"total": len(self.jobs), "done": len(done),
                "failed": sum(1 for j in done if not j["result"].get("ok"))}


class DemucsSeparator:
    """Wrapper CLI Demucs untuk pemisahan stem vokal/musik (Teknik 11.6)."""

    def __init__(self, model: str = "htdemucs", two_stems: str = "vocals", timeout: float = 1800.0) -> None:
        """Konfigurasi model Demucs, mode dua-stem, dan timeout subprocess."""
        self.model = model
        self.two_stems = two_stems
        self.timeout = timeout

    def available(self) -> bool:
        """True bila biner ``demucs`` ditemukan di PATH."""
        return shutil.which("demucs") is not None

    def build_cmd(self, input_path: str, out_dir: str) -> List[str]:
        """Bangun argumen CLI Demucs untuk input dan folder output."""
        cmd = ["demucs", "-n", self.model, "-o", out_dir]
        return cmd + (["--two-stems", self.two_stems] if self.two_stems else []) + [input_path]

    def separate(self, input_path: str, out_dir: str) -> Dict[str, Any]:
        """Pisahkan stem; hasil ``{"ok","stems"}`` atau error+hint."""
        if not self.available():
            return {"ok": False, "error": "biner demucs tidak ditemukan", "hint": "pip install demucs"}
        os.makedirs(out_dir, exist_ok=True)
        proc = subprocess.run(self.build_cmd(input_path, out_dir), capture_output=True,
                              text=True, timeout=self.timeout)
        if proc.returncode != 0:
            return {"ok": False, "error": proc.stderr[-500:], "hint": "periksa instalasi demucs/torch"}
        stems: Dict[str, str] = {}
        root = os.path.join(out_dir, self.model, os.path.splitext(os.path.basename(input_path))[0])
        for name in os.listdir(root) if os.path.isdir(root) else []:
            stems[os.path.splitext(name)[0]] = os.path.join(root, name)
        return {"ok": True, "stems": stems, "stdout_tail": proc.stdout[-300:]}


class LoudnormMasterer:
    """Wrapper ffmpeg loudnorm dua-pass (EBU R128) untuk mastering (Teknik 11.6)."""

    _KEYMAP = {"input_i": "measured_I", "input_tp": "measured_TP",
               "input_lra": "measured_LRA", "input_thresh": "measured_thresh",
               "target_offset": "offset"}
    _KEYS = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")

    def __init__(self, target_lufs: float = -16.0, true_peak: float = -1.5, timeout: float = 1800.0) -> None:
        """Simpan target loudness (LUFS), true peak (dBTP), dan timeout."""
        self.target_lufs = target_lufs
        self.true_peak = true_peak
        self.timeout = timeout
        self.filter = f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11"

    def available(self) -> bool:
        """True bila biner ``ffmpeg`` ditemukan di PATH."""
        return shutil.which("ffmpeg") is not None

    def build_first_pass_cmd(self, input_path: str) -> List[str]:
        """Pass 1: ukur loudness (output null, print_format=json)."""
        return ["ffmpeg", "-hide_banner", "-nostats", "-i", input_path,
                "-af", f"{self.filter}:print_format=json", "-f", "null", "-"]

    def build_second_pass_cmd(self, input_path: str, output_path: str, measured: Dict[str, str]) -> List[str]:
        """Pass 2: loudnorm linear dengan nilai terukur pass 1 (_KEYMAP)."""
        m = ":".join(f"{self._KEYMAP.get(k, k)}={v}" for k, v in measured.items())
        return ["ffmpeg", "-hide_banner", "-y", "-i", input_path,
                "-af", f"{self.filter}:{m}:linear=true:print_format=summary",
                "-ar", "48000", output_path]

    @classmethod
    def parse_loudnorm_json(cls, stderr_text: str) -> Dict[str, str]:
        """Ekstrak dict terukur (input_i/dst.) dari blok JSON stderr."""
        start = stderr_text.find("{")
        while start != -1:
            end = stderr_text.find("}", start)
            if end == -1:
                break
            try:
                data = json.loads(stderr_text[start:end + 1])
            except json.JSONDecodeError:
                data = None  # coba blok "{" berikutnya
            if isinstance(data, dict) and "input_i" in data:
                return {k: str(data.get(k, "0.0")) for k in cls._KEYS}
            start = stderr_text.find("{", start + 1)
        return {k: "0.0" for k in cls._KEYS}

    def master(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """Mastering dua-pass; ``{"ok","measured"}`` atau error+hint."""
        if not self.available():
            return {"ok": False, "error": "biner ffmpeg tidak ditemukan", "hint": "apt install ffmpeg"}
        pass1 = subprocess.run(self.build_first_pass_cmd(input_path), capture_output=True,
                               text=True, timeout=self.timeout)
        measured = self.parse_loudnorm_json(pass1.stderr)
        pass2 = subprocess.run(self.build_second_pass_cmd(input_path, output_path, measured),
                               capture_output=True, text=True, timeout=self.timeout)
        return {"ok": pass2.returncode == 0, "measured": measured, "stderr_tail": pass2.stderr[-300:]}


class WavGainProcessor:
    """Gain/normalize WAV PCM 16-bit murni-Python (tanpa ffmpeg/audioop)."""

    @staticmethod
    def _read(path: str) -> Tuple[int, int, List[int]]:
        """Baca WAV 16-bit; kembalikan (channels, sample_rate, samples)."""
        with wave.open(path, "rb") as wf:
            channels, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            if width != 2:
                raise ValueError(f"hanya WAV 16-bit yang didukung (width={width})")
            raw = wf.readframes(wf.getnframes())
        return channels, rate, list(struct.unpack(f"<{len(raw) // 2}h", raw))

    @staticmethod
    def _write(path: str, samples: List[int], channels: int, rate: int) -> str:
        """Tulis sampel 16-bit ke file WAV mono/multi-channel."""
        with wave.open(path, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        return path

    @classmethod
    def _transform(cls, path: str, out_path: str, factor: float) -> str:
        """Terapkan faktor gain linear ke seluruh sampel (internal)."""
        channels, rate, samples = cls._read(path)
        boosted = [max(-32768, min(32767, int(s * factor))) for s in samples]
        return cls._write(out_path, boosted, channels, rate)

    @classmethod
    def peak_dbfs(cls, path: str) -> float:
        """Ukur puncak level dalam dBFS (0 = full scale; -inf bila hening)."""
        _, _, samples = cls._read(path)
        peak = max((abs(s) for s in samples), default=0)
        return 20 * math.log10(peak / 32768.0) if peak > 0 else float("-inf")

    @classmethod
    def gain(cls, path: str, out_path: str, gain_db: float) -> str:
        """Terapkan gain konstan (dB) pada seluruh sampel; kembalikan path."""
        return cls._transform(path, out_path, 10 ** (gain_db / 20.0))

    @classmethod
    def normalize(cls, path: str, out_path: str, target_dbfs: float = -1.0) -> str:
        """Normalisasi puncak ke target dBFS tanpa melewati full scale."""
        _, _, samples = cls._read(path)
        peak = max((abs(s) for s in samples), default=0)
        if peak == 0:
            return cls._transform(path, out_path, 1.0)
        return cls._transform(path, out_path, 32768.0 * (10 ** (target_dbfs / 20.0)) / peak)


class FoleySynchronizer:
    """Penyinkronisasi Foley/SFX dari linimasa event visual (Teknik 11.12).

    Bank SFX memetakan jenis event -> karakter suara sintetis; ducking
    menurunkan musik dasar otomatis di sekitar tiap penempatan.
    """

    SFX_LIBRARY: Dict[str, Dict[str, Any]] = {
        "whoosh": {"freqs": [900, 400], "duration": 0.35, "decay": 6.0, "gain": 0.5},
        "impact": {"freqs": [90, 55], "duration": 0.30, "decay": 9.0, "gain": 0.8},
        "click": {"freqs": [1800], "duration": 0.06, "decay": 40.0, "gain": 0.5},
        "ding": {"freqs": [1320, 1980], "duration": 0.45, "decay": 4.0, "gain": 0.4},
        "swoosh_in": {"freqs": [300, 900], "duration": 0.30, "decay": 6.0, "gain": 0.45},
    }

    def __init__(self, duck_db: float = -9.0, attack_s: float = 0.04, release_s: float = 0.30) -> None:
        """Konfigurasi ducking: level dB, ramp masuk dan keluar (detik)."""
        self.duck_db = duck_db
        self.attack_s = attack_s
        self.release_s = release_s

    def build_placements(self, events: Sequence[Tuple[float, str]]) -> List[Dict[str, Any]]:
        """Ubah event ``(detik, jenis)`` -> peta penempatan SFX + ducking."""
        placements: List[Dict[str, Any]] = []
        for t, kind in sorted(events):
            spec = self.SFX_LIBRARY.get(kind)
            if spec is None:
                continue
            placements.append({"t": round(t, 3), "kind": kind, "gain": spec["gain"],
                               "duck_start": round(max(0.0, t - self.attack_s), 3),
                               "duck_end": round(t + spec["duration"] + self.release_s, 3),
                               "duck_db": self.duck_db})
        return placements

    def render_mix(self, base_wav: str, placements: Sequence[Dict[str, Any]], out_wav: str) -> Dict[str, Any]:
        """Render mix: dasar + SFX + envelope ducking (murni-Python)."""
        channels, rate, samples = WavGainProcessor._read(base_wav)
        n = len(samples)
        duck_floor = 10 ** (self.duck_db / 20.0)

        def env_duck(i: int) -> float:
            """Faktor gain ducking pada sampel ke-i (ramp attack/release)."""
            t = i / rate
            factor = 1.0
            for p in placements:
                if p["duck_start"] <= t <= p["duck_end"]:
                    if t < p["duck_start"] + self.attack_s:
                        frac = (t - p["duck_start"]) / max(1e-6, self.attack_s)
                    elif t > p["duck_end"] - self.release_s:
                        frac = (p["duck_end"] - t) / max(1e-6, self.release_s)
                    else:
                        frac = 1.0
                    factor = min(factor, 1.0 - frac * (1.0 - duck_floor))
            return factor

        out = [int(s * env_duck(i)) for i, s in enumerate(samples)]
        for p in placements:
            spec = self.SFX_LIBRARY[p["kind"]]
            start = int(p["t"] * rate) * channels
            for k in range(int(spec["duration"] * rate)):
                if start + k * channels + channels - 1 >= n:
                    break
                t = k / rate
                env = math.exp(-spec["decay"] * t) * p["gain"]
                val = sum(math.sin(2 * math.pi * f * (t + p["t"])) for f in spec["freqs"]) / len(spec["freqs"])
                for ch in range(channels):  # campur ke semua channel
                    idx = start + k * channels + ch
                    out[idx] = max(-32768, min(32767, out[idx] + int(val * env * 32767)))
        WavGainProcessor._write(out_wav, out, channels, rate)
        return {"ok": True, "path": out_wav, "placed": len(placements),
                "duck_markers": [(p["duck_start"], p["duck_end"]) for p in placements]}
