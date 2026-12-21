"""
TTS Streaming per-Klausa, Pencerminan Tempo/Emosi, & Filler Spekulatif.

Rencana Upgrade — Aspek 12 (Live Real-Time Voice & Proactive Ambient
Assistant), Teknik 12.3: Sentence-Level Streaming TTS Chunking;
Teknik 12.6: Emotion & Speech-Rate Mirroring; Teknik 12.14:
Low-Latency Speculative Filler Phrases.

Isi modul:
- ``StreamingSentenceChunker``: pemecah aliran token LLM menjadi antrean
  ujaran (utterance) level kalimat/klausa — buffer token dipindai mencari
  akhir kalimat (``. ! ?``) dengan proteksi singkatan, fallback pemecahan
  per klausa (``, ; :``) saat buffer membengkak, dan ``flush()`` sisa.
- ``SpeechMirror``: statistik tempo bicara pengguna (kata/detik, EWMA) yang
  dipetakan ke parameter TTS (``rate``/``pitch``) + estimasi emosi ujaran
  agar suara AI "mencerminakan" gaya pengguna.
- ``SpeculativeFiller``: bank frasa jembatan berlatensi rendah — diputar
  saat ETA tugas berat > 2 detik dengan cooldown agar tidak berisik.

Semua murni-python (stdlib saja), tanpa jaringan saat import.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

__all__ = ["Utterance", "StreamingSentenceChunker", "SpeechMirror",
           "SpeculativeFiller", "DEFAULT_FILLERS"]


# ---------------------------------------------------------------------------
# Teknik 12.3 — Sentence-Level Streaming TTS Chunking
# ---------------------------------------------------------------------------
@dataclass
class Utterance:
    """Satu unit ujaran siap TTS (kalimat utuh atau klausa)."""
    text: str
    is_sentence_end: bool
    forced: bool = False

    @property
    def char_len(self) -> int:
        """Panjang ujaran dalam karakter."""
        return len(self.text)


class StreamingSentenceChunker:
    """Pemecah aliran token menjadi antrean ujaran kalimat/klausa.

    Token LLS masuk lewat ``feed()``; setiap token dipindai untuk batas
    kalimat. Kalimat utuh langsung di-emisi agar TTS dapat mulai bicara
    sebelum seluruh respons selesai. Bila buffer melewati
    ``max_buffer_chars`` tanpa akhir kalimat, klausa terakhir dipotong
    (``is_sentence_end=False``) supaya latensi tetap rendah.
    """

    SENTENCE_END = ".!?"
    CLAUSE_BREAK = ",;:"
    ABBREVIATIONS = ("dll.", "dsb.", "dkk.", "vs.", "vs.", "nr.", "jl.",
                     "dr.", "ir.", "h.", "a.", "no.", "pt.")

    def __init__(self, max_buffer_chars: int = 160) -> None:
        """Konfigurasi pemecah.

        Args:
            max_buffer_chars: batas buffer sebelum pemotongan klausa paksa.
        """
        self.max_buffer_chars = max_buffer_chars
        self.buffer = ""
        self.emitted: List[Utterance] = []
        self.total_emitted = 0

    # -- internal ---------------------------------------------------------
    def _is_abbreviation(self, text: str, dot_pos: int) -> bool:
        """True bila titik di ``dot_pos`` bagian singkatan (bukan akhir kalimat)."""
        start = text.rfind(" ", 0, dot_pos)
        fragmen = text[start + 1:dot_pos + 1].lower()
        return fragmen in self.ABBREVIATIONS

    def _emit(self, text: str, is_sentence_end: bool, forced: bool) -> None:
        """Tambah ujaran ke antrean keluaran."""
        ujaran = Utterance(text=text.strip(), is_sentence_end=is_sentence_end,
                           forced=forced)
        if ujaran.text:
            self.emitted.append(ujaran)
            self.total_emitted += 1

    # -- API --------------------------------------------------------------
    def feed(self, token: str) -> List[Utterance]:
        """Masukkan satu potongan teks dari stream LLM; kembalikan ujaran baru.

        Args:
            token: potongan teks (bisa sebagian kata / spasi / tanda baca).

        Returns:
            List ``Utterance`` yang selesai dibentuk oleh token ini.
        """
        if not token:
            return []
        self.buffer += token
        sebelum = len(self.emitted)
        self._scan()
        return self.emitted[sebelum:]

    def feed_all(self, tokens: List[str]) -> List[Utterance]:
        """Feed sekumpulan token sekaligus (helper)."""
        keluar: List[Utterance] = []
        for t in tokens:
            keluar.extend(self.feed(t))
        return keluar

    def _scan(self) -> None:
        """Pindai buffer: emisi kalimat lengkap atau klausa saat buffer penuh."""
        while True:
            # 1) cari akhir kalimat valid (bukan singkatan)
            potong = -1
            for i, ch in enumerate(self.buffer):
                if ch in self.SENTENCE_END and not self._is_abbreviation(self.buffer, i):
                    potong = i + 1
                    break
            if potong > 0:
                self._emit(self.buffer[:potong], True, False)
                self.buffer = self.buffer[potong:].lstrip()
                continue
            # 2) buffer membengkak → potong di klausa terakhir <= batas
            if len(self.buffer) > self.max_buffer_chars:
                batas = self.max_buffer_chars
                pos_klausa = -1
                for c in self.CLAUSE_BREAK:
                    p = self.buffer.rfind(c, 0, batas + 1)
                    pos_klausa = max(pos_klausa, p)
                if pos_klausa >= int(batas * 0.4):
                    self._emit(self.buffer[:pos_klausa + 1], False, False)
                    self.buffer = self.buffer[pos_klausa + 1:].lstrip()
                    continue
                # 3) tidak ada klausa pun → potongan paksa di batas buffer
                self._emit(self.buffer[:batas], False, True)
                self.buffer = self.buffer[batas:].lstrip()
                continue
            return

    def flush(self) -> List[Utterance]:
        """Keluarkan sisa buffer sebagai ujaran penutup."""
        keluar: List[Utterance] = []
        if self.buffer.strip():
            self._emit(self.buffer, False, True)
            self.buffer = ""
            keluar = self.emitted[-1:]
        return keluar

    @property
    def pending_chars(self) -> int:
        """Jumlah karakter yang masih menunggu di buffer."""
        return len(self.buffer)


# ---------------------------------------------------------------------------
# Teknik 12.6 — Emotion & Speech-Rate Mirroring
# ---------------------------------------------------------------------------
class SpeechMirror:
    """Pencermin tempo & emosi bicara pengguna ke parameter TTS.

    Tempo pengguna (kata/detik) dilacak dengan EWMA; parameter ``rate``
    TTS dihitung sebagai rasio tempo pengguna terhadap tempo referensi
    lalu diklem ke rentang aman. Emosi diestimasi dari penanda teks
    (tanda seru, huruf kapital, tanda tanya) dan menggeser ``pitch``.
    """

    def __init__(self, rate_min: float = 0.8, rate_max: float = 1.4,
                 pitch_min: float = -3.0, pitch_max: float = 3.0,
                 reference_wps: float = 2.6, ema_alpha: float = 0.35) -> None:
        """Konfigurasi pencermin.

        Args:
            rate_min, rate_max: klem parameter rate TTS.
            pitch_min, pitch_max: klem parameter pitch TTS (semi-ton).
            reference_wps: tempo bicara referensi (kata/detik).
            ema_alpha: laju pembaruan EWMA tempo.
        """
        self.rate_min, self.rate_max = rate_min, rate_max
        self.pitch_min, self.pitch_max = pitch_min, pitch_max
        self.reference_wps = reference_wps
        self.ema_alpha = ema_alpha
        self._wps: Optional[float] = None
        self.n_observations = 0

    @staticmethod
    def estimate_emotion(text: str) -> str:
        """Estimasi emosi kasar dari penanda teks ujaran.

        Returns:
            Salah satu dari ``"energik"``, ``"bertanya"``, ``"netral"``.
        """
        if text.count("!") >= 1 or text.count("!") > 0 and any(c.isupper() for c in text[1:]):
            return "energik"
        if "?" in text:
            return "bertanya"
        return "netral"

    def observe_utterance(self, text: str, duration_s: float) -> Dict[str, float]:
        """Catat satu ujaran pengguna (teks + durasi nyata) → perbarui tempo.

        Args:
            text: transkrip ujaran pengguna.
            duration_s: durasi ujaran detik (dari VAD/ASR).

        Returns:
            Dict ``{"wps": kata per detik teramati, "wps_ewma": tempo EWMA}``.
        """
        n_kata = len(text.split())
        wps = n_kata / duration_s if duration_s > 0 else 0.0
        if self._wps is None:
            self._wps = wps
        else:
            a = self.ema_alpha
            self._wps = a * wps + (1.0 - a) * self._wps
        self.n_observations += 1
        return {"wps": wps, "wps_ewma": self.user_wps}

    @property
    def user_wps(self) -> float:
        """Tempo EWMA pengguna saat ini (kata/detik); 0 bila belum ada data."""
        return self._wps or 0.0

    def tts_params(self, text: str = "") -> Dict[str, object]:
        """Hitung parameter TTS yang mencerminakan pengguna.

        Args:
            text: teks yang akan diucapkan AI (untuk estimasi emosi).

        Returns:
            Dict ``{"rate", "pitch", "emotion", "user_wps"}``.
        """
        wps = self.user_wps
        rate = wps / self.reference_wps if wps > 0 else 1.0
        rate = max(self.rate_min, min(self.rate_max, rate))
        emosi = self.estimate_emotion(text)
        pitch = {"energik": 2.5, "bertanya": 1.0, "netral": 0.0}[emosi]
        if wps and wps > self.reference_wps * 1.15:  # pengguna terburu-buru
            pitch += 0.5
        pitch = max(self.pitch_min, min(self.pitch_max, pitch))
        return {"rate": round(rate, 3), "pitch": round(pitch, 2),
                "emotion": emosi, "user_wps": round(wps, 3)}


# ---------------------------------------------------------------------------
# Teknik 12.14 — Low-Latency Speculative Filler Phrases
# ---------------------------------------------------------------------------
DEFAULT_FILLERS: Dict[str, Tuple[str, ...]] = {
    "cek": ("Sebentar, saya cek datanya...",
            "Hmm, saya periksa dulu ya...",
            "Tunggu, saya lihat sebentar..."),
    "pikir": ("Sebentar, saya pikirkan...",
              "Oke, saya hitung dulu...",
              "Saya pertimbangkan bentar ya..."),
    "transisi": ("Baik, satu momen...",
                 "Siap, proses sedang berjalan...",
                 "Noted, saya kerjakan..."),
}


class SpeculativeFiller:
    """Pemutar frasa jembatan spekulatif saat tugas berat berjalan.

    Dipicu saat estimasi sisa waktu tugas > ``eta_threshold_s`` (default
    2 detik) dengan ``cooldown_s`` antar-frasa agar asisten tidak terdengar
    berisik. Pemilihan frasa deterministik (round-robin per kategori).
    """

    def __init__(self, bank: Optional[Dict[str, Tuple[str, ...]]] = None,
                 eta_threshold_s: float = 2.0, cooldown_s: float = 8.0) -> None:
        """Konfigurasi bank filler.

        Args:
            bank: kategori → tuple frasa (default ``DEFAULT_FILLERS``).
            eta_threshold_s: ambang ETA tugas untuk memicu filler.
            cooldown_s: jeda minimum antar pemakaian frasa.
        """
        self.bank = bank or DEFAULT_FILLERS
        self.eta_threshold_s = eta_threshold_s
        self.cooldown_s = cooldown_s
        self._last_used = -1e9
        self._kursor: Dict[str, int] = {}
        self.used_count = 0
        self.suppressed_count = 0

    def _pick(self, kategori: str) -> str:
        """Ambil frasa berikutnya (round-robin) dari kategori."""
        frasa = self.bank.get(kategori) or next(iter(self.bank.values()))
        idx = self._kursor.get(kategori, 0) % len(frasa)
        self._kursor[kategori] = idx + 1
        return frasa[idx]

    def maybe_filler(self, task_eta_s: float, kategori: str = "cek",
                     now: Optional[float] = None) -> Optional[str]:
        """Kembalikan frasa jembatan bila layak, atau None.

        Args:
            task_eta_s: estimasi sisa waktu tugas (detik).
            kategori: kategori frasa ("cek"/"pikir"/"transisi").
            now: stempel waktu (default ``time.monotonic()``).

        Returns:
            Frasa jembatan, atau None bila ETA kecil / masih cooldown.
        """
        now = time.monotonic() if now is None else now
        if task_eta_s <= self.eta_threshold_s:
            self.suppressed_count += 1
            return None
        if now - self._last_used < self.cooldown_s:
            self.suppressed_count += 1
            return None
        self._last_used = now
        self.used_count += 1
        return self._pick(kategori)

    def stats(self) -> Dict[str, int]:
        """Ringkasan pemakaian: berapa kali dipakai vs ditahan."""
        return {"used": self.used_count, "suppressed": self.suppressed_count}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    # --- Teknik 12.3: pemecahan kalimat dari aliran token ---
    ch = StreamingSentenceChunker()
    keluar = ch.feed_all(["Halo, ", "saya kilo. ", "Siap ", "membantu!",
                          " Ada ", "yang ", "bisa "])
    teks = [u.text for u in keluar]
    ok = teks == ["Halo, saya kilo.", "Siap membantu!"]
    hasil.append(("speech.chunker_kalimat", ok, f"ujaran={teks}"))
    sisa = ch.flush()
    ok = sisa and sisa[0].text == "Ada yang bisa" and ch.pending_chars == 0
    hasil.append(("speech.chunker_flush", ok, f"sisa={[u.text for u in sisa]}"))

    # proteksi singkatan: "dll." tidak memecah kalimat
    ch2 = StreamingSentenceChunker()
    keluar2 = ch2.feed("Bawa kabel, obeng, dll. Lalu kembali ke lab!")
    ok = ([u.text for u in keluar2] == ["Bawa kabel, obeng, dll. Lalu kembali ke lab!"]
          and keluar2[0].is_sentence_end)
    hasil.append(("speech.chunker_singkatan", ok,
                  f"n={len(keluar2)} end={keluar2[0].is_sentence_end if keluar2 else None}"))

    # fallback klausa saat buffer panjang tanpa titik
    ch3 = StreamingSentenceChunker(max_buffer_chars=60)
    panjang = ("ini adalah klausa pertama yang cukup panjang, " * 4).strip()
    keluar3 = ch3.feed(panjang)
    ok = (len(keluar3) >= 2 and not keluar3[0].is_sentence_end
          and keluar3[0].text.endswith(","))
    hasil.append(("speech.chunker_klausa", ok,
                  f"n={len(keluar3)} awal={keluar3[0].text[-12:]!r}"))

    # --- Teknik 12.6: pencerminan tempo & emosi ---
    mirror = SpeechMirror()
    for _ in range(4):
        mirror.observe_utterance("satu dua tiga empat lima", 1.2)  # ~4.17 wps
    p = mirror.tts_params("Baik, saya bantu.")
    ok = (mirror.user_wps > 3.0 and p["rate"] == mirror.rate_max
          and p["emotion"] == "netral")
    hasil.append(("speech.mirror_tempo_cepat", ok,
                  f"wps={mirror.user_wps:.2f} rate={p['rate']}"))

    mirror2 = SpeechMirror()
    for _ in range(4):
        mirror2.observe_utterance("satu dua tiga", 4.0)  # 0.75 wps (lambat)
    p2 = mirror2.tts_params("Wah, hebat sekali!")
    ok = p2["rate"] <= 1.0 and p2["emotion"] == "energik" and p2["pitch"] > 0
    hasil.append(("speech.mirror_emosi", ok,
                  f"rate={p2['rate']} emosi={p2['emotion']} pitch={p2['pitch']}"))

    # --- Teknik 12.14: filler spekulatif + cooldown ---
    f = SpeculativeFiller(eta_threshold_s=2.0, cooldown_s=8.0)
    ok = f.maybe_filler(0.8, now=0.0) is None  # ETA kecil → tanpa filler
    f1 = f.maybe_filler(5.0, now=1.0)
    f2 = f.maybe_filler(5.0, now=2.0)  # masih dalam cooldown
    f3 = f.maybe_filler(3.0, now=10.0)  # cooldown habis → frasa berbeda
    ok = ok and f1 is not None and f2 is None and f3 is not None and f3 != f1
    hasil.append(("speech.filler_cooldown", ok,
                  f"f1={f1!r} f2={f2!r} f3={f3!r}"))
    st = f.stats()
    ok = st["used"] == 2 and st["suppressed"] == 2
    hasil.append(("speech.filler_stats", ok, f"stats={st}"))
    return hasil
