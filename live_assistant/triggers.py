"""
Watcher OS Event-Driven, Prediktor Turn-Taking, & Inteligensi Clipboard.

Rencana Upgrade — Aspek 12 (Live Real-Time Voice & Proactive Ambient
Assistant), Teknik 12.5: Event-Driven OS Watcher & Proactive Triggers;
Teknik 12.12: Turn-Taking & Backchanneling Predictor;
Teknik 12.13: Ambient Clipboard Intelligence.

Isi modul:
- ``OSWatcher``: watcher polling atas sumber OS — mtime file, penyedia
  clipboard (callable), hook baris terminal — dengan tabel aturan
  trigger → saran, debounce per aturan, dan cooldown per (aturan, subjek).
- ``TurnTakingPredictor``: statistik durasi jeda bicara pengguna (EWMA)
  → keputusan ``USER_DONE``/``STILL_THINKING``/``BACKCHANNEL`` + confidence.
- ``classify_clipboard``/``ClipboardAdvisor``: klasifikasi teks salinan
  (code/error/link/number/normal) + aksi cepat yang disarankan.

Murni-python (stdlib saja); sumber OS disuntik sebagai callable sehingga
SMOKE hanya menyentuh file temporer, tanpa jaringan.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

__all__ = ["TriggerRule", "TriggerEvent", "OSWatcher", "DEFAULT_RULES",
           "TurnTakingPredictor", "ClipboardClassification",
           "classify_clipboard", "ClipboardAdvisor"]


# ---------------------------------------------------------------------------
# Teknik 12.5 — Event-Driven OS Watcher & Proactive Triggers
# ---------------------------------------------------------------------------
@dataclass
class TriggerRule:
    """Satu aturan trigger proaktif: pola → saran."""
    name: str
    source: str                 # "file" | "clipboard" | "terminal"
    pattern: str                # regex (clipboard dicocokkan case-insensitive)
    suggestion: str
    debounce_s: float = 30.0    # jeda minimum antar event aturan sama
    cooldown_s: float = 60.0    # jeda per (aturan, subjek) — lebih ketat


DEFAULT_RULES: Tuple[TriggerRule, ...] = (
    TriggerRule("py_traceback", "terminal", r"Traceback \(most recent call last\)",
                "Terdeteksi traceback Python — mau saya analisis akar masalahnya?"),
    TriggerRule("module_missing", "terminal", r"ModuleNotFoundError: No module named '(\w+)'",
                "Modul belum terpasang — mau saya siapkan perintah pip install-nya?"),
    TriggerRule("test_fail", "terminal", r"\b(FAILED|ERROR) \[",
                "Ada test gagal — mau saya bantu bedah kegagalannya?"),
    TriggerRule("clip_link", "clipboard", r"https?://\S+",
                "Tautan tersalin — mau saya ringkas isinya?"),
    TriggerRule("file_changed", "file", r".+", "File berubah — perlu saya baca ulang?",
                debounce_s=10.0, cooldown_s=45.0),
)


@dataclass
class TriggerEvent:
    """Satu event trigger yang lolos debounce + cooldown."""
    rule: str
    source: str
    subject: str
    suggestion: str
    matched_text: str
    at: float


class OSWatcher:
    """Watcher OS berbasis polling dengan aturan trigger → saran.

    ``poll()`` memeriksa: (1) perubahan ``st_mtime`` file terdaftar;
    (2) nilai terkini callable penyedia clipboard (dibandingkan nilai
    terakhir); (3) baris terminal dari ``feed_terminal_line``. Event baru
    hanya lolos bila melewati ``debounce_s`` (antar aturan) dan
    ``cooldown_s`` (per aturan + subjek).
    """

    def __init__(self, rules: Optional[Tuple[TriggerRule, ...]] = None,
                 now_fn: Callable[[], float] = time.monotonic) -> None:
        """Konfigurasi watcher (rules default ``DEFAULT_RULES``; now_fn
        bisa disuntik untuk pengujian deterministik)."""
        self.rules = tuple(rules) if rules is not None else DEFAULT_RULES
        self.now_fn = now_fn
        self._mtimes: Dict[str, float] = {}
        self._clipboard_provider: Optional[Callable[[], str]] = None
        self._last_clip = ""
        self._terminal_lines: List[str] = []
        self._terminal_consumed = 0
        self._last_rule_fire: Dict[str, float] = {}
        self._last_subject_fire: Dict[Tuple[str, str], float] = {}
        self.events: List[TriggerEvent] = []

    def register_file(self, path: str) -> None:
        """Pantau perubahan mtime sebuah file path."""
        try:
            self._mtimes[path] = os.stat(path).st_mtime
        except OSError:
            self._mtimes[path] = -1.0

    def register_clipboard_provider(self, provider: Callable[[], str]) -> None:
        """Daftarkan callable penyedia teks clipboard saat ini."""
        self._clipboard_provider = provider

    def feed_terminal_line(self, line: str) -> None:
        """Feed satu baris output terminal (diproses pada poll berikutnya)."""
        self._terminal_lines.append(line)

    def _rule_for(self, source: str) -> List[TriggerRule]:
        """Aturan yang berlaku untuk satu sumber event."""
        return [r for r in self.rules if r.source == source]

    def _fire(self, rule: TriggerRule, source: str, subject: str,
              matched: str, now: float) -> Optional[TriggerEvent]:
        """Emit event bila lolos debounce (aturan) & cooldown (aturan+subjek)."""
        if now - self._last_rule_fire.get(rule.name, -1e9) < rule.debounce_s:
            return None
        key = (rule.name, subject)
        if now - self._last_subject_fire.get(key, -1e9) < rule.cooldown_s:
            return None
        self._last_rule_fire[rule.name] = now
        self._last_subject_fire[key] = now
        ev = TriggerEvent(rule=rule.name, source=source, subject=subject,
                          suggestion=rule.suggestion, matched_text=matched, at=now)
        self.events.append(ev)
        return ev

    def poll(self, now: Optional[float] = None) -> List[TriggerEvent]:
        """Polling semua sumber; kembalikan event baru yang lolos filter."""
        now = self.now_fn() if now is None else now
        keluar: List[TriggerEvent] = []
        # --- sumber file: mtime berubah ---
        for path, mtime_lama in list(self._mtimes.items()):
            try:
                mtime_baru = os.stat(path).st_mtime
            except OSError:
                continue
            if mtime_baru != mtime_lama:
                self._mtimes[path] = mtime_baru
                for rule in self._rule_for("file"):
                    if re.search(rule.pattern, path):
                        ev = self._fire(rule, "file", path, path, now)
                        if ev:
                            keluar.append(ev)
        # --- sumber clipboard: nilai baru dari provider ---
        if self._clipboard_provider is not None:
            try:
                nilai = self._clipboard_provider() or ""
            except Exception:  # noqa: BLE001 - provider eksternal tak boleh crash
                nilai = ""
            if nilai != self._last_clip:
                self._last_clip = nilai
                for rule in self._rule_for("clipboard"):
                    m = re.search(rule.pattern, nilai, re.IGNORECASE)
                    if m:
                        ev = self._fire(rule, "clipboard", m.group(0)[:64],
                                        m.group(0), now)
                        if ev:
                            keluar.append(ev)
        # --- sumber terminal: baris belum terproses ---
        baru = self._terminal_lines[self._terminal_consumed:]
        self._terminal_consumed = len(self._terminal_lines)
        for line in baru:
            for rule in self._rule_for("terminal"):
                m = re.search(rule.pattern, line)
                if m:
                    subjek = (m.group(1) if m.groups() else m.group(0))[:64]
                    ev = self._fire(rule, "terminal", subjek, m.group(0), now)
                    if ev:
                        keluar.append(ev)
        return keluar


# ---------------------------------------------------------------------------
# Teknik 12.12 — Turn-Taking & Backchanneling Predictor
# ---------------------------------------------------------------------------
class TurnTakingPredictor:
    """Prediktor giliran bicara dari statistik durasi jeda pengguna.

    Jeda pendek (< ``backchannel_s``) → masih berpikir; jeda menengah →
    backchannel singkat; jeda panjang (>= ``done_s``) → pengguna selesai
    dan AI boleh menjawab. Jeda historis dilacak EWMA untuk telemetri.
    """

    BACKCHANNELS = ("mm", "iya", "oke", "hmm", "benar")

    def __init__(self, done_s: float = 1.1, backchannel_s: float = 0.45,
                 ema_alpha: float = 0.3) -> None:
        """Konfigurasi: ``done_s`` jeda minimum USER_DONE (detik),
        ``backchannel_s`` jeda minimum backchannel, ``ema_alpha`` laju
        EWMA statistik jeda."""
        self.done_s = done_s
        self.backchannel_s = backchannel_s
        self.ema_alpha = ema_alpha
        self._pause_ema: Optional[float] = None
        self.n_pauses = 0

    def observe_pause(self, pause_s: float) -> Dict[str, float]:
        """Catat satu durasi jeda nyata (ground truth dari percakapan)."""
        if self._pause_ema is None:
            self._pause_ema = pause_s
        else:
            a = self.ema_alpha
            self._pause_ema = a * pause_s + (1 - a) * self._pause_ema
        self.n_pauses += 1
        return {"pause": pause_s, "ema": self.mean_pause}

    @property
    def mean_pause(self) -> float:
        """Rata-rata EWMA durasi jeda (detik)."""
        return self._pause_ema or 0.0

    def _confidence(self, pause_s: float, batas: float) -> float:
        """Confidence 0.5..1: makin jauh dari ambang makin yakin."""
        rasio = pause_s / max(batas, 1e-6)
        return round(min(1.0, max(0.5, 1.0 - 1.0 / (1.0 + 2.0 * rasio))), 3)

    def predict(self, pause_s: float) -> Dict[str, object]:
        """Prediksi giliran dari jeda terakhir → dict ``{"decision",
        "confidence", "backchannel", "pause_s"}`` dengan decision
        ``USER_DONE``/``STILL_THINKING``/``BACKCHANNEL``."""
        if pause_s >= self.done_s:
            return {"decision": "USER_DONE",
                    "confidence": self._confidence(pause_s, self.done_s),
                    "backchannel": None, "pause_s": pause_s}
        if pause_s >= self.backchannel_s:
            idx = self.n_pauses % len(self.BACKCHANNELS)
            return {"decision": "BACKCHANNEL",
                    "confidence": self._confidence(pause_s, self.backchannel_s),
                    "backchannel": self.BACKCHANNELS[idx], "pause_s": pause_s}
        return {"decision": "STILL_THINKING",
                "confidence": self._confidence(self.backchannel_s - pause_s,
                                               self.backchannel_s),
                "backchannel": None, "pause_s": pause_s}


# ---------------------------------------------------------------------------
# Teknik 12.13 — Ambient Clipboard Intelligence
# ---------------------------------------------------------------------------
@dataclass
class ClipboardClassification:
    """Hasil klasifikasi teks clipboard + aksi cepat yang disarankan."""
    kind: str                     # code | error | link | number | normal
    confidence: float
    quick_actions: List[str] = field(default_factory=list)
    matched: str = ""             # potongan yang memicu klasifikasi


def classify_clipboard(text: str) -> ClipboardClassification:
    """Klasifikasikan teks yang baru disalin pengguna.

    Prioritas pemeriksaan: error → code → link → number → normal.
    """
    t = text.strip()
    m_err = re.search(r"Traceback \(most recent call last\)|^[\w.]*Error\b|Exception",
                      t, re.MULTILINE)
    if m_err:
        return ClipboardClassification("error", 0.95, [
            "Diagnosis error", "Cari solusi", "Buat reproduksi minimal"],
            m_err.group(0)[:40])
    if re.search(r"^\s*(def |class |import |from \w+ import|function |const )",
                 t, re.MULTILINE):
        return ClipboardClassification("code", 0.8, [
            "Jelaskan kode", "Cari bug", "Format ulang", "Tulis unit test"],
            t.splitlines()[0][:40])
    m_link = re.search(r"https?://\S+", t)
    if m_link and len(t.split()) <= 6:
        return ClipboardClassification("link", 0.9, [
            "Ringkas tautan", "Buka di browser", "Ekstrak poin utama"],
            m_link.group(0))
    if re.fullmatch(r"-?\d+(?:[.,]\d+)?", t):
        return ClipboardClassification("number", 0.9, [
            "Konversi satuan", "Hitung ulang", "Bandingkan"], t)
    return ClipboardClassification("normal", 0.6, [
        "Ringkas", "Terjemahkan", "Perbaiki tulisan"], t[:40])


class ClipboardAdvisor:
    """Advisor clipboard: klasifikasi + dedup antar perubahan nilai."""

    def __init__(self) -> None:
        self.last_text = ""
        self.history: List[ClipboardClassification] = []

    def watch(self, text: str) -> Optional[ClipboardClassification]:
        """Klasifikasikan nilai clipboard baru; None bila tidak berubah."""
        if text == self.last_text:
            return None
        self.last_text = text
        hasil = classify_clipboard(text)
        self.history.append(hasil)
        return hasil

    def stats(self) -> Dict[str, int]:
        """Hitung jenis clipboard yang pernah dilihat."""
        out: Dict[str, int] = {}
        for h in self.history:
            out[h.kind] = out.get(h.kind, 0) + 1
        return out


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    import tempfile
    from pathlib import Path

    hasil: List[Tuple[str, bool, str]] = []
    jam = {"t": 1000.0}
    now_fn = lambda: jam["t"]  # noqa: E731 - jam suntik untuk determinisme

    # --- Teknik 12.5: watcher file mtime / clipboard / terminal ---
    w = OSWatcher(now_fn=now_fn)
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "app.log"
        log.write_text("start\n", encoding="utf-8")
        w.register_file(str(log))
        kosong = w.poll()
        log.write_text("ERROR: koneksi db gagal\n", encoding="utf-8")
        os.utime(str(log), (jam["t"], jam["t"] + 5))
        evs = w.poll()
        ok = (not kosong and len(evs) == 1 and evs[0].rule == "file_changed"
              and evs[0].source == "file")
        hasil.append(("triggers.file_mtime", ok,
                      f"poll_kosong={not kosong} event={[e.rule for e in evs]}"))
        log.write_text("lagi\n", encoding="utf-8")  # debounce menahan ulangan
        os.utime(str(log), (jam["t"], jam["t"] + 6))
        evs2 = w.poll()
        ok = evs2 == []
        hasil.append(("triggers.debounce", ok, f"event_ulang={[e.rule for e in evs2]}"))

    w.feed_terminal_line("Traceback (most recent call last):")
    evs3 = w.poll()
    jam["t"] += 100.0  # lewati debounce untuk uji aturan kedua
    w.feed_terminal_line("ModuleNotFoundError: No module named 'pandas'")
    evs4 = w.poll()
    ok = (len(evs3) == 1 and evs3[0].rule == "py_traceback"
          and len(evs4) == 1 and evs4[0].rule == "module_missing"
          and evs4[0].subject == "pandas")
    hasil.append(("triggers.terminal_rules", ok,
                  f"tb={len(evs3)} modul={evs4[0].subject if evs4 else '-'}"))

    nilai = {"v": "https://contoh.id/dokumen"}
    w.register_clipboard_provider(lambda: nilai["v"])
    evs5 = w.poll()
    evs6 = w.poll()  # nilai sama → tidak ada event baru
    nilai["v"] = "teks biasa tanpa pola"
    evs7 = w.poll()
    ok = (len(evs5) == 1 and evs5[0].rule == "clip_link"
          and evs6 == [] and evs7 == [])
    hasil.append(("triggers.clipboard_dedup", ok,
                  f"pertama={len(evs5)} ulang={len(evs6)} polos={len(evs7)}"))

    # --- Teknik 12.12: turn-taking & backchanneling ---
    tt = TurnTakingPredictor(done_s=1.1, backchannel_s=0.45)
    d1, d2, d3, d4 = tt.predict(0.2), tt.predict(0.7), tt.predict(2.0), tt.predict(5.0)
    ok = (d1["decision"] == "STILL_THINKING" and d2["decision"] == "BACKCHANNEL"
          and d2["backchannel"] in tt.BACKCHANNELS and d3["decision"] == "USER_DONE"
          and d4["decision"] == "USER_DONE" and d4["confidence"] > d3["confidence"])
    hasil.append(("triggers.turn_taking", ok,
                  f"{d1['decision']}/{d2['decision']}({d2['backchannel']})/"
                  f"{d3['decision']} conf {d3['confidence']:.2f}→{d4['confidence']:.2f}"))
    for p in (0.9, 1.3, 1.0, 1.2):
        tt.observe_pause(p)
    ok = tt.n_pauses == 4 and 0.9 <= tt.mean_pause <= 1.3  # EWMA stabil
    hasil.append(("triggers.pause_stats", ok,
                  f"n={tt.n_pauses} ema={tt.mean_pause:.2f}s"))

    # --- Teknik 12.13: inteligensi clipboard ---
    sampel = ("Traceback (most recent call last):\n  ValueError: boom",
              "def proses(data):\n    return data + 1",
              "https://docs.python.org/3/whatsnew", "3.14159",
              "rapat besok jam 9 pagi di ruang server")
    kelas = [classify_clipboard(t) for t in sampel]
    jenis = [k.kind for k in kelas]
    ok = jenis == ["error", "code", "link", "number", "normal"]
    hasil.append(("triggers.clip_classify", ok, f"jenis={jenis}"))
    ok = all(k.quick_actions for k in kelas) and kelas[0].confidence > kelas[4].confidence
    hasil.append(("triggers.clip_actions", ok,
                  f"aksi[error]={kelas[0].quick_actions[:2]}"))

    adv = ClipboardAdvisor()
    a1 = adv.watch("https://contoh.id/berita")
    a2 = adv.watch("https://contoh.id/berita")  # sama → None
    a3 = adv.watch("pip install pandas")
    ok = (a1.kind == "link" and a2 is None and a3 is not None
          and adv.stats().get("link") == 1)
    hasil.append(("triggers.clip_advisor", ok, f"stats={adv.stats()}"))
    return hasil
