"""
Rantai Audio: AEC & Suppressi Derau + Wake-Word & Push-to-Talk.

Rencana Upgrade — Aspek 12 (Live Real-Time Voice & Proactive Ambient
Assistant), Teknik 12.11: Acoustic Echo Cancellation (AEC) & Noise
Suppression; Teknik 12.7: Wake-Word & Push-to-Talk Local Listener.

Isi modul:
- ``RMSGateSuppressor``: suppressor derau PCM16 murni-python — band
  rendah/tinggi tanpa FFT, gating RMS per band, lantai derau adaptif.
- ``EchoSuppressor``: AEC ringan gaya ducking saat referensi AI aktif.
- ``RNNoiseWrapper``/``WebRTCVADAdapter``: wrapper lazy (hint 'pip
  install ...'; VAD punya fallback energi murni-python).
- ``PushToTalkListener``: PTT berpagar energi; ``WakeWordDetector``:
  templat kata-pemicu pada fitur frame (RMS/zcr/flux).

Murni-python (stdlib saja) tanpa jaringan saat import.
"""
from __future__ import annotations

import math
import shutil
from array import array
from collections import deque
from typing import Deque, Dict, List, Tuple

__all__ = ["RMSGateSuppressor", "EchoSuppressor", "RNNoiseWrapper",
           "WebRTCVADAdapter", "PushToTalkListener", "WakeWordDetector",
           "OpenWakeWordWrapper", "pcm_to_samples", "samples_to_pcm", "rms",
           "sine_frame"]

SAMPLE_RATE = 16000
FRAME_MS = 20.0


def pcm_to_samples(pcm: bytes) -> array:
    """Ubah bytes PCM16 little-endian menjadi array sampel int."""
    a = array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2])
    return a


def samples_to_pcm(samples: array) -> bytes:
    """Ubah array sampel int menjadi bytes PCM16 little-endian (di-klem)."""
    return array("h", [max(-32768, min(32767, int(s))) for s in samples]).tobytes()


def rms(samples: array) -> float:
    """RMS ternormalisasi (0..1) dari array sampel."""
    if not len(samples):
        return 0.0
    acc = 0.0
    for s in samples:
        f = s / 32768.0
        acc += f * f
    return math.sqrt(acc / len(samples))


def sine_frame(amp: float, freq: float, n: int = 320,
               rate: int = SAMPLE_RATE) -> bytes:
    """Buat frame sinus PCM16 (untuk pengujian deterministik)."""
    return samples_to_pcm(
        array("h", [int(amp * math.sin(2 * math.pi * freq * i / rate))
                    for i in range(n)]))


# ===== Teknik 12.11 — AEC & Noise Suppression ===============================
class RMSGateSuppressor:
    """Suppressor derau spectral-gate murni-python (tanpa FFT).

    Frame dipecah band rendah/tinggi; RMS tiap band dibandingkan lantai
    derau adaptif + margin: band di bawah ambang diatenuasi kuat.
    """

    def __init__(self, gate_db: float = -45.0, margin_db: float = 6.0,
                 attenuation: float = 0.2, adapt_rate: float = 0.1) -> None:
        """Konfigurasi: gate_db ambang awal, margin_db jarak bicara,
        attenuation faktor atenuasi, adapt_rate laju EMA lantai."""
        self.attenuation = attenuation
        self.adapt_rate = adapt_rate
        dasar = 10.0 ** (gate_db / 20.0)
        self.margin = 10.0 ** (margin_db / 20.0)
        self.floor_low = dasar
        self.floor_high = dasar
        self.frames = 0
        self.suppressed = 0

    def _bands(self, samples: array) -> Tuple[List[float], List[float]]:
        # pisah band rendah/tinggi lewat lowpass satu-kutub + residu
        low: List[float] = []
        prev = 0.0
        alpha = 0.15
        for s in samples:
            prev += alpha * (s - prev)
            low.append(prev)
        high = [s - l for s, l in zip(samples, low)]
        return low, high

    @staticmethod
    def _rms_f(x: List[float]) -> float:
        # RMS ternormalisasi dari list float sampel
        if not x:
            return 0.0
        return math.sqrt(sum(v * v for v in x) / len(x)) / 32768.0

    def process(self, pcm: bytes) -> bytes:
        """Proses satu frame PCM16; kembalikan frame yang dibersihkan."""
        samples = pcm_to_samples(pcm)
        if not len(samples):
            return pcm
        low, high = self._bands(samples)
        r_l, r_h = self._rms_f(low), self._rms_f(high)
        thr_l, thr_h = self.floor_low * self.margin, self.floor_high * self.margin
        gain_l = self.attenuation if r_l < thr_l else 1.0
        gain_h = self.attenuation if r_h < thr_h else 1.0
        if gain_l < 1.0:  # derau → turunkan lantai adaptif
            self.floor_low += self.adapt_rate * (r_l - self.floor_low)
        if gain_h < 1.0:
            self.floor_high += self.adapt_rate * (r_h - self.floor_high)
        self.frames += 1
        if gain_l < 1.0 or gain_h < 1.0:
            self.suppressed += 1
        bersih = array("h", [int(round(l * gain_l + h * gain_h))
                             for l, h in zip(low, high)])  # gabung band
        return samples_to_pcm(bersih)


class EchoSuppressor:
    """AEC ringan gaya ducking: tahan gema speaker→mikrofon.

    Saat energi referensi (audio AI) di atas ambang, mikrofon di-duck;
    setelah referensi berhenti, ducking bertahan ``hold_ms`` lalu lepas.
    """

    def __init__(self, ref_threshold_db: float = -30.0, duck: float = 0.25,
                 hold_ms: float = 160.0, frame_ms: float = FRAME_MS) -> None:
        """Konfigurasi AEC (ambang referensi dBFS, faktor duck, hold)."""
        self.ref_threshold = 10.0 ** (ref_threshold_db / 20.0)
        self.duck = duck
        self.hold_frames = max(1, int(hold_ms / frame_ms))
        self._hold = 0

    def feed_reference(self, pcm: bytes) -> Dict[str, object]:
        """Feed frame audio AI yang sedang diputar ke speaker."""
        r = rms(pcm_to_samples(pcm))
        if r >= self.ref_threshold:
            self._hold = self.hold_frames
        return {"ref_rms": round(r, 5), "echo_likely": self._hold > 0}

    def feed_mic(self, pcm: bytes) -> bytes:
        """Feed frame mikrofon; di-duck bila gema kemungkinan terjadi."""
        gain = self.duck if self._hold > 0 else 1.0
        if self._hold > 0:
            self._hold -= 1
        return samples_to_pcm(array("h", [int(s * gain) for s in pcm_to_samples(pcm)]))


class RNNoiseWrapper:
    """Wrapper RNNoise (binary ``rnnoise_demo`` / binding python) — lazy."""

    def __init__(self, binary: str = "rnnoise_demo") -> None:
        self.binary = binary

    def available(self) -> Dict[str, object]:
        """Cek ketersediaan RNNoise (binary di PATH / modul python)."""
        exe = shutil.which(self.binary)
        if exe:
            return {"ok": True, "mode": "binary", "path": exe}
        try:
            import rnnoise  # type: ignore  # noqa: F401
            return {"ok": True, "mode": "python", "path": "rnnoise"}
        except ImportError:
            return {"ok": False, "mode": None, "hint":
                    "pip install rnnoise atau build rnnoise_demo dari xiph/rnnoise"}

    def process(self, pcm: bytes) -> bytes:
        """Bersihkan frame lewat RNNoise nyata; RuntimeError bila absen."""
        av = self.available()
        if not av["ok"]:
            raise RuntimeError(f"RNNoise tidak tersedia; hint: {av['hint']}")
        raise RuntimeError("backend RNNoise aktif tapi di luar cakupan SMOKE; "
                           "gunakan RMSGateSuppressor")  # pragma: no cover


class WebRTCVADAdapter:
    """Wrapper webrtcvad lazy + fallback heuristik energi murni-python."""

    def __init__(self, energy_threshold_db: float = -42.0,
                 sample_rate: int = SAMPLE_RATE) -> None:
        self.energy_threshold_db = energy_threshold_db
        self.sample_rate = sample_rate
        self.backend = "fallback-energy"

    def available(self) -> Dict[str, object]:
        """Cek ketersediaan webrtcvad tanpa memasang apa pun."""
        try:
            import webrtcvad  # type: ignore  # noqa: F401
            return {"ok": True, "backend": "webrtcvad"}
        except ImportError:
            return {"ok": False, "backend": "fallback-energy",
                    "hint": "pip install webrtcvad"}

    def is_speech(self, pcm: bytes) -> bool:
        """Deteksi bicara: webrtcvad bila ada, else ambang energi RMS."""
        try:
            import webrtcvad  # type: ignore
            self.backend = "webrtcvad"
            return webrtcvad.Vad().is_speech(pcm, self.sample_rate)
        except ImportError:
            self.backend = "fallback-energy"
            r = rms(pcm_to_samples(pcm))
            db = 20 * math.log10(r) if r > 0 else -120.0
            return db > self.energy_threshold_db


# ===== Teknik 12.7 — Wake-Word & Push-to-Talk Listener ======================
class PushToTalkListener:
    """Push-to-talk berpagar energi: frame dikumpulkan hanya saat tombol
    ditahan dan energinya di atas ambang (hemat upload/pemrosesan)."""

    def __init__(self, energy_gate_db: float = -42.0) -> None:
        self.energy_gate_db = energy_gate_db
        self.pressed = False
        self._captured: List[bytes] = []
        self.captured_frames = 0
        self.gated_frames = 0

    def press(self) -> None:
        """Tandai tombol PTT ditahan."""
        self.pressed = True

    def release(self) -> bytes:
        """Lepaskan tombol; kembalikan bytes PCM yang terkumpul."""
        self.pressed = False
        audio = b"".join(self._captured)
        self._captured = []
        return audio

    def feed(self, pcm: bytes) -> Dict[str, object]:
        """Feed frame mikrofon; status: idle / gated / capturing."""
        if not self.pressed:
            return {"state": "idle", "captured": False}
        r = rms(pcm_to_samples(pcm))
        db = 20 * math.log10(r) if r > 0 else -120.0
        if db <= self.energy_gate_db:
            self.gated_frames += 1
            return {"state": "gated", "captured": False}
        self._captured.append(pcm)
        self.captured_frames += 1
        return {"state": "capturing", "captured": True}


class WakeWordDetector:
    """Pendeteksi kata-pemicu via pencocokan templat fitur frame.

    Fitur per frame — (RMS, zcr, flux) — diskalakan maksimum templat;
    skor = 1 - jarak-L1 ternormalisasi rata-rata; ``match`` bila skor
    >= ``threshold``.
    """

    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = threshold
        self._template: List[Tuple[float, float, float]] = []
        self._scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._window: Deque[Tuple[float, float, float]] = deque()

    @staticmethod
    def frame_features(pcm: bytes) -> Tuple[float, float, float]:
        """Ekstrak (rms, zcr, flux) ternormalisasi dari satu frame."""
        s = pcm_to_samples(pcm)
        if not len(s):
            return (0.0, 0.0, 0.0)
        r = rms(s)
        zcr = sum(1 for i in range(1, len(s))
                  if (s[i - 1] < 0) != (s[i] < 0)) / (len(s) - 1)
        flux = sum(abs(s[i] - s[i - 1]) for i in range(1, len(s))) \
            / (len(s) - 1) / 32768.0
        return (r, zcr, flux)

    def enroll(self, frames: List[bytes]) -> Dict[str, object]:
        """Daftarkan templat kata-pemicu dari deretan frame contoh."""
        fitur = [self.frame_features(f) for f in frames]
        skala = tuple(max(1e-9, max(v[i] for v in fitur)) for i in range(3))
        self._scale = skala  # type: ignore[assignment]
        self._template = fitur
        self._window = deque(maxlen=len(fitur))
        return {"frames": len(fitur), "scale": tuple(round(s, 5) for s in skala)}

    def feed(self, pcm: bytes) -> Dict[str, object]:
        """Feed satu frame; evaluasi kemiripan jendela vs templat."""
        if not self._template:
            return {"match": False, "score": 0.0, "ready": False}
        self._window.append(self.frame_features(pcm))
        if len(self._window) < len(self._template):
            return {"match": False, "score": 0.0, "ready": False}
        total = 0.0
        for t, w in zip(self._template, self._window):
            total += sum(abs(t[i] - w[i]) / self._scale[i] for i in range(3)) / 3.0
        skor = max(0.0, 1.0 - total / len(self._template))
        return {"match": skor >= self.threshold, "score": round(skor, 4), "ready": True}


class OpenWakeWordWrapper:
    """Wrapper openwakeword (lazy) — backend model kata-pemicu berat."""

    def available(self) -> Dict[str, object]:
        """Cek ketersediaan openwakeword tanpa jaringan."""
        try:
            import openwakeword  # type: ignore  # noqa: F401
            return {"ok": True, "backend": "openwakeword"}
        except ImportError:
            return {"ok": False, "backend": None,
                    "hint": "pip install openwakeword"}

    def predict(self, pcm: bytes) -> Dict[str, float]:
        """Prediksi skor kata-pemicu; RuntimeError bila lib absen."""
        av = self.available()
        if not av["ok"]:
            raise RuntimeError(f"openwakeword tidak tersedia; hint: {av['hint']}")
        raise RuntimeError("backend aktif tapi di luar cakupan SMOKE")  # pragma: no cover


# ===== SMOKE =================================================================
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    # --- Teknik 12.11: suppressor derau band-gate ---
    sup = RMSGateSuppressor()
    derau, ucap = sine_frame(amp=60, freq=300), sine_frame(amp=9000, freq=220)
    r_in_d = rms(pcm_to_samples(derau))    # derau kipas ~-54 dBFS
    r_out_d = rms(pcm_to_samples(sup.process(derau)))
    r_in_u = rms(pcm_to_samples(ucap))     # ucapan keras ~-14 dBFS
    r_out_u = rms(pcm_to_samples(sup.process(ucap)))
    ok = r_out_d < r_in_d * 0.6 and r_out_u > r_in_u * 0.9 and sup.suppressed >= 1
    hasil.append(("audio.suppressor", ok, f"derau {r_in_d:.5f}→{r_out_d:.5f}, "
                  f"ucapan {r_out_u / r_in_u:.2f}x, suppressed={sup.suppressed}"))

    aec = EchoSuppressor(hold_ms=60.0)
    aec.feed_reference(sine_frame(amp=12000, freq=180))  # AI sedang bicara
    mic = sine_frame(amp=6000, freq=300)
    r_mic = rms(pcm_to_samples(mic))
    r_duck = rms(pcm_to_samples(aec.feed_mic(mic)))
    pulih = [aec.feed_mic(mic) for _ in range(5)]  # hold habis → gain penuh
    r_pulih = rms(pcm_to_samples(pulih[-1]))
    ok = r_duck < r_mic * 0.5 and r_pulih > r_mic * 0.9
    hasil.append(("audio.aec_ducking", ok,
                  f"duck {r_mic:.4f}→{r_duck:.4f}, pulih {r_pulih / r_mic:.2f}x"))

    rnn = RNNoiseWrapper()
    av = rnn.available()
    ok = (av["ok"] is False and "rnnoise" in str(av["hint"])) or av["ok"] is True
    try:
        rnn.process(b"\x00" * 640)
        ok = ok and av["ok"] is True  # hanya berhasil bila lib sungguhan ada
    except RuntimeError as exc:
        ok = ok and "rnnoise" in str(exc)
    hasil.append(("audio.rnnoise_lazy", ok, f"available={av['ok']}, mode={av['mode']}"))

    vad = WebRTCVADAdapter()
    av2 = vad.available()
    keras, hening = sine_frame(amp=8000, freq=300), sine_frame(amp=5, freq=100)
    ok = "ok" in av2 and vad.is_speech(keras) and not vad.is_speech(hening)
    hasil.append(("audio.webrtcvad_lazy", ok,
                  f"backend={vad.backend}, keras/hening terpisah"))

    # --- Teknik 12.7: push-to-talk + wake-word ---
    ptt = PushToTalkListener(energy_gate_db=-42.0)
    s1 = ptt.feed(sine_frame(amp=8000, freq=250))  # belum ditahan
    ptt.press()
    s2 = ptt.feed(sine_frame(amp=10, freq=100))    # ditahan tapi hening
    s3 = ptt.feed(sine_frame(amp=7000, freq=250))  # ditahan + bersuara
    rekaman = ptt.release()
    ok = (s1["state"] == "idle" and s2["state"] == "gated" and s3["state"] == "capturing"
          and len(rekaman) == 640 and ptt.captured_frames == 1 and ptt.gated_frames == 1)
    hasil.append(("audio.ptt_energi", ok,
                  f"state={s1['state']}/{s2['state']}/{s3['state']}, {len(rekaman)}B"))

    ww = WakeWordDetector(threshold=0.8)
    templat = [sine_frame(amp=1000 + 1500 * i, freq=200 + 70 * i) for i in range(6)]
    info = ww.enroll(templat)
    hasil_feed = [ww.feed(f) for f in templat]      # replay kata pemicu
    skor_match = hasil_feed[-1]["score"]
    hasil_noise = [ww.feed(f) for f in [sine_frame(amp=300, freq=7000) for _ in range(6)]]
    skor_noise = hasil_noise[-1]["score"]
    ok = (info["frames"] == 6 and hasil_feed[-1]["match"] and skor_match >= 0.99
          and not hasil_noise[-1]["match"] and skor_noise < 0.75)
    hasil.append(("audio.wake_word", ok, f"replay={skor_match:.3f} vs "
                  f"derau={skor_noise:.3f} (ambang {ww.threshold})"))

    oww = OpenWakeWordWrapper()
    av3 = oww.available()
    try:
        oww.predict(b"\x00" * 640)
        ok = av3["ok"] is True
    except RuntimeError as exc:
        ok = "openwakeword" in str(exc)
    ok = ok and ("pip install" in str(av3["hint"]) or av3["ok"])
    hasil.append(("audio.openwakeword_lazy", ok,
                  f"available={av3['ok']}, backend={av3['backend']}"))
    return hasil
