"""
Dual-Brain Fast-Talker/Slow-Thinker, Meeting Co-Pilot, & Overlay Gaze.

Rencana Upgrade — Aspek 12 (Live Real-Time Voice & Proactive Ambient
Assistant), Teknik 12.8: Dual-Brain Fast-Talker/Slow-Thinker Split;
Teknik 12.9: Real-Time Meeting Co-Pilot & Action Extractor;
Teknik 12.10: Multimodal Gaze & Pointer Highlighting.

Isi modul:
- ``FastChannel``: otak cepat — jawaban heuristik/kaleng < 500 ms
  (pola regex → jawaban instan) untuk basa-basi/pertanyaan ringan.
- ``SlowChannel``: otak berat — antrean tugas callable berat + callback
  penyelesaian; sinkron ``process_next()`` atau worker thread opsional.
- ``DualBrain``: protokol handoff — coba cepat dulu, bila gagal serahkan
  ke jalur lambat dengan frasa jembatan, lalu merge hasil saat selesai.
- ``MeetingCopilot``: buffer transkrip bergulir → ekstraksi poin,
  keberatan, keputusan, tugas berbasis aturan + pelacakan agenda live.
- ``OverlaySpec``/``render_svg_overlay``: spesifikasi overlay koordinat
  ternormalisasi + generator SVG (lingkaran/panah/nomor).

Murni-python (stdlib saja), tanpa jaringan saat import.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

__all__ = ["FastAnswer", "FastChannel", "SlowTask", "SlowChannel", "DualBrain",
           "MeetingCopilot", "OverlaySpec", "render_svg_overlay"]


# ---------------------------------------------------------------------------
# Teknik 12.8 — Dual-Brain Fast-Talker / Slow-Thinker
# ---------------------------------------------------------------------------
@dataclass
class FastAnswer:
    """Jawaban instan dari otak cepat."""
    text: str
    matched_rule: str
    elapsed_ms: float


class FastChannel:
    """Otak cepat: jawaban heuristik/kaleng di bawah ~500 ms.

    Aturan regex → jawaban instan untuk basa-basi; bila tak ada yang
    cocok → None → eskalasi ke otak berat.
    """

    DEFAULT_RULES: Tuple[Tuple[str, str, str], ...] = (
        ("sapaan", r"^(hai|halo|hi|hei|selamat (pagi|siang|sore|malam))\b",
         "Halo! Ada yang bisa saya bantu?"),
        ("terima_kasih", r"\b(terima kasih|makasih|thanks)\b",
         "Sama-sama! Senang bisa membantu."),
        ("identitas", r"\b(siapa (nama|kamu)|kamu siapa)\b",
         "Saya kilo, asisten swarm Anda."),
    )

    def __init__(self, rules: Optional[List[Tuple[str, str, str]]] = None) -> None:
        """Konfigurasi otak cepat (rules: list (nama, regex, jawaban))."""
        sumber = list(self.DEFAULT_RULES if rules is None else rules)
        self.rules = [(n, re.compile(p, re.IGNORECASE), j) for n, p, j in sumber]
        self.hits = 0
        self.misses = 0

    def try_answer(self, prompt: str) -> Optional[FastAnswer]:
        """Coba jawab instan; None bila prompt butuh pemikiran berat."""
        t0 = time.perf_counter()
        for nama, pat, jawab in self.rules:
            if pat.search(prompt.strip()):
                self.hits += 1
                return FastAnswer(text=jawab, matched_rule=nama,
                                  elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        self.misses += 1
        return None


@dataclass
class SlowTask:
    """Satu tugas otak berat di antrean."""
    id: int
    prompt: str
    fn: Callable[[str], str]
    on_complete: Optional[Callable[[Dict], None]] = None
    submitted_at: float = 0.0
    result: str = ""
    done: bool = False
    elapsed_ms: float = 0.0


class SlowChannel:
    """Otak berat: antrean tugas + callback penyelesaian.

    Default sinkron-deterministik lewat ``process_next()`` (dipakai
    SMOKE); ``start_worker()`` menjalankan thread latar untuk mode live.
    """

    def __init__(self) -> None:
        self.tasks: Deque[SlowTask] = deque()
        self.completed: List[SlowTask] = []
        self._next_id = 1
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._running = False

    def submit(self, prompt: str, fn: Callable[[str], str],
               on_complete: Optional[Callable[[Dict], None]] = None,
               now: Optional[float] = None) -> SlowTask:
        """Masukkan tugas berat ke antrean; kembalikan objek tugasnya."""
        now = time.monotonic() if now is None else now
        tugas = SlowTask(id=self._next_id, prompt=prompt, fn=fn,
                         on_complete=on_complete, submitted_at=now)
        self._next_id += 1
        with self._lock:
            self.tasks.append(tugas)
        return tugas

    def process_next(self) -> Optional[SlowTask]:
        """Proses satu tugas dari antrean (sinkron, deterministik)."""
        with self._lock:
            tugas = self.tasks.popleft() if self.tasks else None
        if tugas is None:
            return None
        t0 = time.perf_counter()
        tugas.result = tugas.fn(tugas.prompt)
        tugas.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tugas.done = True
        self.completed.append(tugas)
        if tugas.on_complete:
            try:
                tugas.on_complete({"id": tugas.id, "prompt": tugas.prompt,
                                   "result": tugas.result})
            except Exception:  # noqa: BLE001 - callback tak boleh crash worker
                pass
        return tugas

    def start_worker(self) -> None:
        """Jalankan worker thread yang memproses antrean terus-menerus."""
        if self._worker is not None:
            return
        self._running = True

        def _loop() -> None:
            while self._running and self.process_next() is None:
                time.sleep(0.01)

        self._worker = threading.Thread(target=_loop, daemon=True)
        self._worker.start()

    def stop_worker(self) -> None:
        """Hentikan worker thread latar."""
        self._running = False
        self._worker = None


class DualBrain:
    """Protokol handoff fast-talker/slow-thinker + merge hasil.

    ``ask()`` menjawab basa-basi < 500 ms lewat otak cepat; bila gagal,
    tugas dieskalasi ke otak berat dengan frasa jembatan, lalu
    ``merge_result()`` menggabungkan jembatan + hasil lambat.
    """

    HANDOFF = "Oke, saya proses lebih dalam — sebentar ya."

    def __init__(self, fast: Optional[FastChannel] = None,
                 slow: Optional[SlowChannel] = None) -> None:
        self.fast = fast or FastChannel()
        self.slow = slow or SlowChannel()
        self.pending_handoffs: Dict[int, str] = {}  # id tugas → jembatan

    def ask(self, prompt: str, heavy_fn: Callable[[str], str],
            on_complete: Optional[Callable[[Dict], None]] = None) -> Dict[str, object]:
        """Jawab dengan otak cepat bisa, selain itu handoff ke otak berat."""
        instan = self.fast.try_answer(prompt)
        if instan is not None:
            return {"channel": "fast", "text": instan.text,
                    "rule": instan.matched_rule, "task_id": None,
                    "elapsed_ms": round(instan.elapsed_ms, 3)}
        tugas = self.slow.submit(prompt, heavy_fn, on_complete=on_complete)
        self.pending_handoffs[tugas.id] = self.HANDOFF
        return {"channel": "slow", "text": self.HANDOFF, "rule": None,
                "task_id": tugas.id, "elapsed_ms": 0.0}

    def merge_result(self, tugas: SlowTask) -> Dict[str, object]:
        """Merge hasil tugas lambat dengan frasa jembatannya."""
        jembatan = self.pending_handoffs.pop(tugas.id, "")
        return {"channel": "slow+fast", "task_id": tugas.id,
                "fast_prefix": jembatan, "slow_body": tugas.result,
                "final": f"{jembatan} {tugas.result}".strip()}


# ---------------------------------------------------------------------------
# Teknik 12.9 — Real-Time Meeting Co-Pilot & Action Extractor
# ---------------------------------------------------------------------------
@dataclass
class MeetingItem:
    """Satu butir hasil ekstraksi rapat."""
    kind: str          # point | objection | decision | task
    speaker: str
    text: str


class MeetingCopilot:
    """Co-pilot rapat: transkrip bergulir → ekstraksi butiran live.

    Aturan kata kunci: tugas ("akan", "action item", "deadline"),
    keputusan ("disepakati", "memutuskan"), keberatan ("keberatan",
    "risiko"), poin (kalimat dengan angka). Butir agenda dianggap
    selesai bila kata kuncinya muncul >= ``agenda_hits`` kali.
    """

    TASK_PAT = re.compile(r"\b(akan|harus|mengerjakan|action item|menindaklanjuti|"
                          r"bertanggung jawab|deadline|tenggat)\b", re.IGNORECASE)
    DECISION_PAT = re.compile(r"\b(kita (memutuskan|sepakat)|disepakati|keputusannya|"
                              r"diputuskan|final)\b", re.IGNORECASE)
    OBJECTION_PAT = re.compile(r"\b(keberatan|tidak setuju|kurang setuju|risiko|"
                               r"masalahnya|kendalanya)\b", re.IGNORECASE)
    NUMBER_RE = re.compile(r"\d")

    def __init__(self, buffer_size: int = 200, agenda_hits: int = 2) -> None:
        self.transcript: Deque[Tuple[str, str]] = deque(maxlen=buffer_size)
        self.agenda: List[str] = []
        self.agenda_hits = agenda_hits

    def add_utterance(self, speaker: str, text: str) -> None:
        """Tambah satu giliran bicara ke buffer bergulir."""
        self.transcript.append((speaker, text))

    def set_agenda(self, items: List[str]) -> None:
        """Pasang agenda rapat (urut sesuai rencana pembahasan)."""
        self.agenda = list(items)

    def extract(self) -> List[MeetingItem]:
        """Ekstraksi poin/keberatan/keputusan/tugas dari seluruh buffer."""
        keluar: List[MeetingItem] = []
        for speaker, text in self.transcript:
            if self.DECISION_PAT.search(text):
                keluar.append(MeetingItem("decision", speaker, text))
            if self.OBJECTION_PAT.search(text):
                keluar.append(MeetingItem("objection", speaker, text))
            if self.TASK_PAT.search(text):
                keluar.append(MeetingItem("task", speaker, text))
            elif self.NUMBER_RE.search(text) and len(text.split()) >= 4:
                keluar.append(MeetingItem("point", speaker, text))
        return keluar

    def agenda_state(self) -> Dict[str, object]:
        """Status agenda live: indeks butir aktif + hitungan kata kunci."""
        if not self.agenda:
            return {"agenda": [], "current": None, "counts": {}}
        hitungan: Dict[str, int] = {}
        for judul in self.agenda:
            kata_kunci = [k.lower() for k in judul.split() if len(k) > 3]
            n = sum(1 for _, text in self.transcript
                    if any(k in text.lower() for k in kata_kunci))
            hitungan[judul] = n
        aktif = None
        for judul in self.agenda:
            if hitungan[judul] < self.agenda_hits:
                break
            aktif = judul
        return {"agenda": self.agenda, "current": aktif, "counts": hitungan}


# ---------------------------------------------------------------------------
# Teknik 12.10 — Multimodal Gaze & Pointer Highlighting
# ---------------------------------------------------------------------------
@dataclass
class OverlaySpec:
    """Spesifikasi satu penanda overlay pada koordinat ternormalisasi."""
    kind: str                    # "circle" | "arrow" | "number"
    x: float                     # 0..1 (kolom ternormalisasi)
    y: float                     # 0..1 (baris ternormalisasi)
    label: str = ""
    end_x: float = -1.0          # ujung panah (0..1) untuk kind="arrow"
    end_y: float = -1.0
    radius_px: float = 28.0

    def validate(self) -> None:
        """Pastikan semua koordinat terpakai berada di [0, 1]."""
        for nama, v in (("x", self.x), ("y", self.y), ("end_x", self.end_x),
                        ("end_y", self.end_y)):
            if (nama in ("x", "y") or v >= 0) and not 0.0 <= v <= 1.0:
                raise ValueError(f"koordinat {nama}={v} di luar [0,1]")


def render_svg_overlay(specs: List[OverlaySpec], width: int = 800,
                       height: int = 600) -> str:
    """Render list ``OverlaySpec`` (koordinat 0..1) menjadi satu SVG
    berpenanda lingkaran/panah/nomor pada kanvas ``width`` x ``height``."""
    bagian: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="none" '
        f'stroke="#888" stroke-dasharray="4 4"/>',
    ]
    for s in specs:
        s.validate()
        cx, cy = s.x * width, s.y * height
        if s.kind == "circle":
            bagian.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" '
                          f'r="{s.radius_px}" fill="none" stroke="#e63946" '
                          f'stroke-width="4"/>')
        elif s.kind == "arrow":
            ex = (s.end_x if s.end_x >= 0 else s.x + 0.1) * width
            ey = (s.end_y if s.end_y >= 0 else s.y + 0.1) * height
            bagian.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" '
                          f'y2="{ey:.1f}" stroke="#1d3557" stroke-width="5"/>')
            bagian.append(f'<polygon points="{ex:.1f},{ey:.1f} '
                          f'{ex - 12:.1f},{ey - 6:.1f} {ex - 12:.1f},{ey + 6:.1f}" '
                          f'fill="#1d3557"/>')
        elif s.kind == "number":
            bagian.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="16" '
                          f'fill="#2a9d8f"/>')
            bagian.append(f'<text x="{cx:.1f}" y="{cy + 5:.1f}" '
                          f'font-size="16" text-anchor="middle" '
                          f'fill="#fff">{s.label or "?"}</text>')
        else:
            raise ValueError(f"jenis overlay tidak dikenal: {s.kind!r}")
        if s.label and s.kind != "number":
            bagian.append(f'<text x="{cx + 8:.1f}" y="{cy - 8:.1f}" '
                          f'font-size="14" fill="#333">{s.label}</text>')
    bagian.append("</svg>")
    return "\n".join(bagian)


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    # --- Teknik 12.8: dual-brain fast/slow + handoff + merge ---
    fast = FastChannel()
    a = fast.try_answer("Halo, apa kabar?")
    b = fast.try_answer("Buatkan analisis riwayat komit git satu tahun terakhir.")
    ok = (a is not None and a.matched_rule == "sapaan"
          and a.elapsed_ms < 500.0 and b is None)
    hasil.append(("dual_brain.fast_channel", ok,
                  f"rule={a.matched_rule}, {a.elapsed_ms:.3f}ms" if a else "gagal"))

    selesai: List[Dict] = []
    otak = DualBrain()
    r1 = otak.ask("Terima kasih banyak!", lambda p: "tidak dipakai")
    berat = lambda p: f"Analisis mendalam untuk: {p[:30]}..."  # noqa: E731
    r2 = otak.ask("Bandingkan arsitektur monolith vs microservice", berat,
                  on_complete=lambda d: selesai.append(d))
    ok = (r1["channel"] == "fast" and r2["channel"] == "slow"
          and r2["task_id"] is not None and r2["text"] == DualBrain.HANDOFF)
    hasil.append(("dual_brain.handoff", ok,
                  f"fast={r1['channel']} slow={r2['channel']}"))

    tugas = otak.slow.process_next()
    merge = otak.merge_result(tugas)
    ok = (tugas.done and selesai and selesai[0]["id"] == tugas.id
          and merge["final"].startswith(DualBrain.HANDOFF)
          and "Analisis" in merge["final"] and not otak.pending_handoffs)
    hasil.append(("dual_brain.merge_result", ok,
                  f"callback={len(selesai)} final={merge['final'][:44]!r}"))

    # --- Teknik 12.9: meeting co-pilot ---
    mc = MeetingCopilot(agenda_hits=2)
    mc.set_agenda(["Pembukaan dan target Q3", "Anggaran infrastruktur"])
    mc.add_utterance("Andi", "Target Q3 naik 30 persen dibanding kuartal lalu.")
    mc.add_utterance("Budi", "Saya keberatan, risiko keterlambatan vendor tinggi bila anggaran dipangkas.")
    mc.add_utterance("Citra", "Kita sepakat anggaran infrastruktur ditambah 20 juta.")
    mc.add_utterance("Citra", "Dewi akan menyusun roadmap demi target Q3.")
    jenis = [i.kind for i in mc.extract()]
    tugas_rapat = [i for i in mc.extract() if i.kind == "task"]
    ok = ("point" in jenis and "objection" in jenis and "decision" in jenis
          and "task" in jenis and tugas_rapat[0].speaker == "Citra")
    hasil.append(("dual_brain.meeting_ekstraksi", ok,
                  f"jenis={sorted(set(jenis))} task_by={tugas_rapat[0].speaker}"))
    ag = mc.agenda_state()
    ok = ag["current"] == "Anggaran infrastruktur"  # butir 1 & 2 selesai (2 hit)
    hasil.append(("dual_brain.meeting_agenda", ok,
                  f"aktif={ag['current']!r} hitungan={ag['counts']}"))

    # --- Teknik 12.10: overlay gaze/pointer SVG ---
    specs = [OverlaySpec("circle", 0.3, 0.2, label="target"),
             OverlaySpec("arrow", 0.1, 0.8, end_x=0.4, end_y=0.5),
             OverlaySpec("number", 0.7, 0.6, label="3")]
    svg = render_svg_overlay(specs, width=800, height=600)
    ok = ("<svg" in svg and svg.count("<circle") == 2 and "<line" in svg
          and "<polygon" in svg and ">3</text>" in svg and ">target</text>" in svg)
    hasil.append(("dual_brain.overlay_svg", ok,
                  f"panjang={len(svg)} penanda={len(specs)}"))
    try:
        render_svg_overlay([OverlaySpec("circle", 1.5, 0.5)])
        ok = False
    except ValueError:
        ok = True
    hasil.append(("dual_brain.overlay_validasi", ok, "koordinat >1 ditolak"))
    return hasil
