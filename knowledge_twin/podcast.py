"""
Sintesis Podcast Dua Pembawa Acara + Mode Briefing Multi-Persona.

Rencana Upgrade — Aspek 13 (Personal Knowledge Twin & Cross-App Ecosystem
Sync),
Teknik 13.4: Two-Host Conversational Podcast Synthesizer
Teknik 13.15: Multi-Persona Audio Briefing Modes

Fasilitas:
- ``MODES``: konfigurasi mode briefing — ``santai`` / ``debat`` /
  ``eksekutif`` — masing-masing dengan prompt sistem, kolam templat
  pertanyaan/jawapan, gaya skrip, dan pacing panjang baris.
- ``PodcastSynthesizer``: dokumen Markdown → skrip dialog dua host (A/B)
  per seksi: pertanyaan dari kolam templat (dengan aturan variasi: templat
  tidak boleh berulang dalam jendela N giliran, speaker berselang-seling),
  jawaban dirangkum dari kalimat kunci seksi.
- ``to_script_markdown`` / ``to_script_json``: keluaran skrip (JSON berisi
  per-baris ``voice_tag`` untuk TTS).
- ``TTSEngine`` / ``NullTTSEngine`` / ``TTSDipatcher``: antarmuka dispatch
  TTS per suara — engine nyata (mis. piper/coqui) didaftarkan dari luar;
  tanpa engine terpasang, dispatcher tetap berjalan dalam mode senyap.

Murni Python stdlib; tanpa jaringan saat import.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

__all__ = [
    "MODES", "list_modes", "mode_config", "PodcastSynthesizer",
    "to_script_markdown", "to_script_json", "TTSEngine", "NullTTSEngine",
    "TTSDipatcher",
]

# ----------------------------------------------------- Teknik 13.15: mode

MODES: Dict[str, Dict[str, Any]] = {
    "santai": {
        "label": "Diskusi santai dua host",
        "prompt": ("Kamu dua pembawa acara podcast santai. Bahas dokumen "
                   "ini dengan akrab, analogi sederhana, dan sedikit humor."),
        "voice_a": "wanita-ceria", "voice_b": "pria-hangat",
        "max_line_chars": 220, "turns_per_section": 3,
        "questions": [
            "Jadi, apa sebenarnya inti dari {topik}?",
            "Oke, menarik — bisa kamu jelaskan {topik} dengan bahasa awam?",
            "Kalau boleh rangkum, apa poin penting soal {topik}?",
            "Aku penasaran, gimana sih {topik} ini bekerja?",
        ],
        "answers": [
            "Tentu! Begini ceritanya: {inti}",
            "Intinya gampang kok — {inti}",
            "Menurut dokumen ini, {inti}",
        ],
        "closing": "Sekian dulu obrolan kita — sampai jumpa di episode lain!",
    },
    "debat": {
        "label": "Debat kritis dua host",
        "prompt": ("Kamu dua analis yang saling menguji argumen. Angkat "
                   "klaim dokumen, tantang asumsinya, dan tuntut bukti."),
        "voice_a": "wanita-tegas", "voice_b": "pria-kritis",
        "max_line_chars": 200, "turns_per_section": 4,
        "questions": [
            "Klaim soal {topik} ini — seberapa kuat buktinya?",
            "Aku menantangmu: apa kelemahan argumen tentang {topik}?",
            "Oke, tapi bagaimana jika asumsi pada {topik} itu keliru?",
            "Berikan posisimu tentang {topik} — dan pertahankan!",
        ],
        "answers": [
            "Posisiku jelas: {inti} — dan dokumen ini mendukungnya.",
            "Kuhitung ulang datanya: {inti} Ada celah, tapi kecil.",
            "Asumsinya boleh digugat, namun kesimpulannya tetap: {inti}",
        ],
        "closing": "Debat usai — biarkan data yang menjawab. Terima kasih.",
    },
    "eksekutif": {
        "label": "Ringkasan eksekutif cepat",
        "prompt": ("Kamu penyiar briefing eksekutif: padat, faktual, tanpa "
                   "basa-basi, maksimal satu kalimat per poin."),
        "voice_a": "pria-formal", "voice_b": "wanita-formal",
        "max_line_chars": 140, "turns_per_section": 2,
        "questions": [
            "Poin kunci {topik}?",
            "Implikasi dari {topik}?",
        ],
        "answers": [
            "{inti}",
            "Ringkasnya: {inti}",
        ],
        "closing": "Briefing selesai. Eksekusi adalah langkah berikutnya.",
    },
}
"""Konfigurasi mode briefing audio (Teknik 13.15)."""


def list_modes() -> List[str]:
    """Daftar nama mode briefing yang tersedia."""
    return sorted(MODES)


def mode_config(mode: str) -> Dict[str, Any]:
    """Ambil konfigurasi mode; ``ValueError`` bila mode tak dikenal."""
    if mode not in MODES:
        raise ValueError("mode %r tidak ada; pilih: %s" % (mode, list_modes()))
    return MODES[mode]


# ---------------------------------------------------- Teknik 13.4: sintesis

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_sections(doc_md: str) -> List[Dict[str, Any]]:
    """Pecah Markdown menjadi seksi: (judul, kalimat-kalimat)."""
    matches = list(_HEADING_RE.finditer(doc_md))
    seksi = []
    if not matches:
        kalimat = [s.strip() for s in _SENT_SPLIT.split(doc_md) if s.strip()]
        if kalimat:
            seksi.append({"topik": "dokumen", "kalimat": kalimat})
        return seksi
    if matches[0].start() > 0:  # preambul tanpa judul
        pre = doc_md[:matches[0].start()].strip()
        if pre:
            seksi.append({"topik": "pembuka",
                          "kalimat": _SENT_SPLIT.split(pre)})
    for i, m in enumerate(matches):
        akhir = matches[i + 1].start() if i + 1 < len(matches) else len(doc_md)
        isi = doc_md[m.end():akhir].strip()
        kalimat = [s.strip() for s in _SENT_SPLIT.split(isi) if s.strip()]
        seksi.append({"topik": m.group(2).strip(), "kalimat": kalimat})
    return seksi


def _ringkas(kalimat: List[str], max_kalimat: int = 2) -> str:
    """Rangkum seksi: ambil kalimat terpendek-bermakna + kalimat pertama."""
    layak = [k for k in kalimat if len(k.split()) >= 4]
    if not layak:
        return kalimat[0] if kalimat else "(seksi tanpa isi)"
    pertama = layak[0]
    tambahan = [k for k in layak[1:max_kalimat]]
    return " ".join([pertama] + tambahan)


class PodcastSynthesizer:
    """Sintesis dokumen → skrip dialog dua host dengan aturan variasi.

    Aturan variasi: (1) templat pertanyaan/jawaban dirotasi dan tidak
    dipakai ulang dalam jendela ``no_repeat_window`` giliran; (2) speaker
    selalu berselang A→B→A; (3) panjang baris dipangkas sesuai pacing mode.
    """

    def __init__(self, mode: str = "santai",
                 no_repeat_window: int = 3) -> None:
        self.cfg = mode_config(mode)
        self.mode = mode
        self.no_repeat_window = no_repeat_window

    def generate(self, doc_md: str, title: str = "Podcast Twin"
                 ) -> Dict[str, Any]:
        """Hasilkan skrip lengkap sebagai dict siap-serialisasi.

        Struktur: ``{"title", "mode", "prompt", "lines": [...], "meta"}``
        dengan tiap line berisi ``speaker``, ``name``, ``text``,
        ``voice_tag``, dan ``section``.
        """
        seksi = _split_sections(doc_md)
        lines: List[Dict[str, Any]] = []
        riwayat_q: List[str] = []
        riwayat_a: List[str] = []

        lines.append(self._line("A", "Selamat datang di %s — mode %s."
                                % (title, self.cfg["label"]),
                                seksi[0]["topik"] if seksi else "intro"))
        turns = int(self.cfg["turns_per_section"])
        for sec in seksi:
            topik = sec["topik"]
            if not sec["kalimat"]:
                continue  # seksi kosong dilewati
            for t in range(turns):
                tanya = self._pilih("questions", riwayat_q, topik)
                jawab_isi = _ringkas(sec["kalimat"], 1 + (t % 2))
                jawab = self._pilih("answers", riwayat_a, jawab_isi)
                if t == 0:
                    lines.append(self._line("B", tanya, topik))
                    lines.append(self._line("A", jawab, topik))
                else:  # giliran bergantian agar tidak monoton
                    lines.append(self._line("A", tanya, topik))
                    lines.append(self._line("B", jawab, topik))
        lines.append(self._line("A", self.cfg["closing"], "penutup"))
        return {
            "title": title, "mode": self.mode,
            "prompt": self.cfg["prompt"],
            "voices": {"A": self.cfg["voice_a"], "B": self.cfg["voice_b"]},
            "lines": lines,
            "meta": {"sections": len(seksi), "lines": len(lines),
                     "max_line_chars": self.cfg["max_line_chars"]},
        }

    # ----------------------------------------------------------- internal
    def _pilih(self, kolam: str, riwayat: List[str], isi: str) -> str:
        """Pilih templat dari kolam yang belum dipakai dalam jendela variasi."""
        kandidat = [t for t in self.cfg[kolam]
                    if t not in riwayat[-self.no_repeat_window:]]
        if not kandidat:  # jendela penuh → boleh pakai ulang terlama
            kandidat = list(self.cfg[kolam])
        # rotasi deterministik berdasar panjang riwayat (stabil utk uji)
        pilihan = kandidat[len(riwayat) % len(kandidat)]
        riwayat.append(pilihan)
        hasil = pilihan.format(topik=isi, inti=isi)
        return self._pangkas(hasil)

    def _pangkas(self, teks: str) -> str:
        """Pangkas baris sesuai pacing mode (max_line_chars)."""
        batas = int(self.cfg["max_line_chars"])
        if len(teks) <= batas:
            return teks
        potong = teks[:batas]
        spasi = potong.rfind(" ")
        if spasi > batas * 0.6:
            potong = potong[:spasi]
        return potong.rstrip(" ,;:") + "…"

    def _line(self, speaker: str, text: str, section: str) -> Dict[str, Any]:
        """Satu baris skrip lengkap dengan tag suara TTS."""
        nama = {"A": "Host A", "B": "Host B"}[speaker]
        return {"speaker": speaker, "name": nama, "text": text,
                "voice_tag": self.cfg["voice_a" if speaker == "A"
                                      else "voice_b"],
                "section": section}


def to_script_markdown(script: Dict[str, Any]) -> str:
    """Skrip dict → Markdown siap baca (per baris: **Nama**: teks)."""
    baris = ["# %s (mode: %s)\n" % (script["title"], script["mode"])]
    for ln in script["lines"]:
        baris.append("**%s**: %s\n" % (ln["name"], ln["text"]))
    return "\n".join(baris)


def to_script_json(script: Dict[str, Any], path: Optional[str] = None
                   ) -> str:
    """Serialisasi skrip ke JSON (opsional tulis ke ``path``)."""
    data = json.dumps(script, ensure_ascii=False, indent=1)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(data)
    return data


# ------------------------------------------------- dispatch TTS (antarmuka)

class TTSEngine:
    """Antarmuka engine TTS: sintesis teks → audio bytes."""

    def synthesize(self, text: str, voice: str) -> bytes:
        """Ubah teks jadi audio (implementasi engine konkret)."""
        raise NotImplementedError("daftarkan engine TTS konkret")


class NullTTSEngine(TTSEngine):
    """Engine noop untuk pengujian: mengembalikan bytes kosong."""

    def synthesize(self, text: str, voice: str) -> bytes:
        """Kembalikan marker bytes kosong (mode senyap)."""
        return b""


class TTSDipatcher:
    """Dispatch baris skrip ke engine TTS berdasarkan ``voice_tag``.

    Engine didaftarkan lewat ``register(voice_tag, engine)``; engine pihak
    ketiga (piper, coqui-tts, edge-tts) diimpor MALAS oleh pemanggil,
    sehingga modul ini tetap bebas dependensi.
    """

    def __init__(self, default_engine: Optional[TTSEngine] = None) -> None:
        self.engines: Dict[str, TTSEngine] = {}
        self.default = default_engine or NullTTSEngine()

    def register(self, voice_tag: str, engine: TTSEngine) -> None:
        """Pasang engine untuk satu tag suara (mis. ``wanita-ceria``)."""
        self.engines[voice_tag] = engine

    def render_script(self, script: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Sintesis seluruh baris skrip; → daftar hasil per baris."""
        hasil = []
        for ln in script["lines"]:
            engine = self.engines.get(ln["voice_tag"], self.default)
            audio = engine.synthesize(ln["text"], ln["voice_tag"])
            hasil.append({"speaker": ln["speaker"], "voice": ln["voice_tag"],
                          "chars": len(ln["text"]), "audio_bytes": len(audio)})
        return hasil
