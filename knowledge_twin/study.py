"""
Mesin Kartu Hafalan Berjarak + Generator Panduan Belajar & Mind-Map.

Rencana Upgrade — Aspek 13 (Personal Knowledge Twin & Cross-App Ecosystem
Sync),
Teknik 13.7: Automated Spaced-Repetition Flashcard & Quiz Engine
Teknik 13.12: Conversational Study-Guide & Mind-Map Generator

Fasilitas:
- ``generate_cards``: pembuatan kartu dari catatan Markdown — cloze
  ``{{c1::…}}`` dari istilah penting (tebal / pola "X adalah Y") dan kartu
  tanya-jawab dari heading + kalimat definisi.
- ``sm2_review``: penjadwal SM-2 klasik murni Python (ease, interval,
  repetisi, jatuh tempo) dengan ``next_due``.
- ``deck_to_anki_tsv``: ekspor dek ke TSV kompatibel Anki (depan\tbelakang\ttag).
- ``QuizSession``: sesi kuis interaktif dengan penskoran + pencocokan
  jawaban ternormalisasi.
- ``build_outline`` + ``study_guide_markdown`` + ``mindmap_mermaid``
  (Teknik 13.12): kerangka bertingkat dari heading + kata kunci, panduan
  belajar Markdown, dan kode mindmap Mermaid.

Murni stdlib; tanpa jaringan saat import.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .memory_graph import extract_keywords  # reuse ekstraktor TF 13.11

__all__ = [
    "Card", "generate_cards", "cloze_card", "qa_cards_from_note",
    "sm2_review", "next_due", "deck_to_anki_tsv", "QuizSession",
    "build_outline", "study_guide_markdown", "mindmap_mermaid",
]

# ----------------------------------------------------- Teknik 13.7: kartu

@dataclass
class Card:
    """Satu kartu hafalan (cloze atau tanya-jawab) + status SM-2."""

    front: str
    back: str
    kind: str = "qa"            # "qa" | "cloze"
    tags: List[str] = field(default_factory=list)
    ease: float = 2.5
    interval_days: int = 0
    reps: int = 0
    lapses: int = 0
    due: Optional[datetime] = None

    def to_row(self) -> List[str]:
        """Baris TSV kompatibel Anki: depan, belakang, tag."""
        return [self.front.replace("\t", " "), self.back.replace("\t", " "),
                " ".join(self.tags)]


_DEF_RE = re.compile(r"(?:(?P<subj>[A-Z][\w\- ]{2,40}?)\s+(?:adalah|ialah|yaitu|merupakan)\s+"
                     r"(?P<def>[^.]{10,160}))|(?<=\*\*)(?P<bold>[^*]{3,40})(?=\*\*)")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_SENT = re.compile(r"(?<=[.!?])\s+")


def _split_sections(md: str) -> List[Tuple[str, str]]:
    """Pecah Markdown → daftar (judul seksi, isi)."""
    matches = list(_HEADING.finditer(md))
    if not matches:
        return [("Catatan", md)]
    seksi = []
    if matches[0].start() > 0 and md[:matches[0].start()].strip():
        seksi.append(("Preambul", md[:matches[0].start()]))
    for i, m in enumerate(matches):
        akhir = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        seksi.append((m.group(2).strip(), md[m.end():akhir]))
    return seksi


def qa_cards_from_note(md: str) -> List[Card]:
    """Kartu tanya-jawab: heading → 'Apa itu X?', definisi → jawaban."""
    kartu: List[Card] = []
    for judul, isi in _split_sections(md):
        tag = [re.sub(r"[^a-z0-9]+", "-", judul.lower()).strip("-")]
        for kalimat in [s.strip() for s in _SENT.split(isi) if s.strip()]:
            m = _DEF_RE.search(kalimat)
            if m and (m.group("subj") or m.group("bold")):
                subj = (m.group("subj") or m.group("bold")).strip()
                jawab = (m.group("def") or kalimat).strip().rstrip(".")
                if subj.lower() not in ("ini", "tersebut", "itu"):
                    kartu.append(Card(front="Apa itu %s?" % subj,
                                      back=jawab + ".", kind="qa", tags=tag))
    return kartu


def cloze_card(md: str) -> List[Card]:
    """Kartu cloze: istilah **tebal** atau subjek definisi disembunyikan."""
    kartu: List[Card] = []
    for judul, isi in _split_sections(md):
        tag = ["cloze", re.sub(r"[^a-z0-9]+", "-", judul.lower()).strip("-")]
        for kalimat in [s.strip() for s in _SENT.split(isi) if s.strip()]:
            m = _DEF_RE.search(kalimat)
            if not m:
                continue
            subj = (m.group("subj") or m.group("bold") or "").strip()
            if len(subj) < 3 or subj.lower() in ("ini", "tersebut", "itu"):
                continue
            tersembunyi = re.sub(re.escape(subj), "{{c1::%s}}" % subj,
                                 kalimat, count=1)
            kartu.append(Card(front=tersembunyi, back=subj,
                              kind="cloze", tags=tag))
    return kartu


def generate_cards(md: str, mode: str = "both") -> List[Card]:
    """Generate kartu dari catatan: ``qa`` | ``cloze`` | ``both``.

    Deduplikasi berdasarkan (front, back) agar kartu ganda tidak terjadi.
    """
    if mode not in ("qa", "cloze", "both"):
        raise ValueError("mode harus qa/cloze/both")
    kartu: List[Card] = []
    if mode in ("qa", "both"):
        kartu += qa_cards_from_note(md)
    if mode in ("cloze", "both"):
        kartu += cloze_card(md)
    unik: Dict[Tuple[str, str], Card] = {}
    for k in kartu:
        unik.setdefault((k.front, k.back), k)
    return list(unik.values())


# ------------------------------------------------------- penjadwal SM-2

def sm2_review(card: Card, grade: int,
               now: Optional[datetime] = None) -> Card:
    """Satu tinjauan SM-2: perbarui ease/interval/reps, kembalikan salinan.

    :param grade: kualitas ingatan 0-5 (≥3 = berhasil).
    """
    if not 0 <= grade <= 5:
        raise ValueError("grade harus 0..5")
    now = now or datetime.now()
    hasil = Card(front=card.front, back=card.back, kind=card.kind,
                 tags=list(card.tags), ease=card.ease,
                 interval_days=card.interval_days, reps=card.reps,
                 lapses=card.lapses, due=card.due)
    if grade < 3:  # lupa — ulang dari awal
        hasil.reps = 0
        hasil.lapses += 1
        hasil.interval_days = 1
    else:
        hasil.reps += 1
        if hasil.reps == 1:
            hasil.interval_days = 1
        elif hasil.reps == 2:
            hasil.interval_days = 6
        else:
            hasil.interval_days = int(round(
                hasil.interval_days * hasil.ease))
    # kualitas menyesuaikan ease: mudah naik, sulit turun
    hasil.ease = max(1.3, hasil.ease + (0.1 - (5 - grade) * 0.08))
    hasil.due = next_due(hasil, now)
    return hasil


def next_due(card: Card, now: datetime) -> datetime:
    """Tanggal jatuh tempo berikutnya = now + interval."""
    return now + timedelta(days=max(1, card.interval_days))


def deck_to_anki_tsv(cards: List[Card], path: Path | str) -> Path:
    """Ekspor dek ke TSV kompatibel Anki (depan<TAB>belakang<TAB>tag)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in cards:
            f.write("\t".join(c.to_row()) + "\n")
    return out


def _normalisasi_jawaban(teks: str) -> str:
    """Normalisasi jawaban: huruf kecil, buang tanda baca & kata kosong."""
    return re.sub(r"[^a-z0-9 ]+", " ", teks.lower()).strip()


class QuizSession:
    """Sesi kuis dari dek kartu: ajukan, nilai, skor.

    Pencocokan jawaban memakai normalisasi + subset kata kunci sehingga
    jawaban berbeda urutan tetap dianggap benar bila kata intinya lengkap.
    """

    def __init__(self, cards: List[Card], limit: Optional[int] = None
                 ) -> None:
        if not cards:
            raise ValueError("dek kosong — tidak ada yang diujikan")
        self.cards = cards[:limit] if limit else list(cards)
        self.idx = 0
        self.results: List[Dict] = []

    def current(self) -> Optional[Card]:
        """Kartu aktif saat ini (``None`` bila sesi selesai)."""
        return self.cards[self.idx] if self.idx < len(self.cards) else None

    @property
    def finished(self) -> bool:
        """Apakah seluruh kartu sudah dijawab?"""
        return self.idx >= len(self.cards)

    def answer(self, jawaban: str) -> Optional[Dict]:
        """Nilai satu jawaban lalu maju; → hasil kartu tersebut."""
        kartu = self.current()
        if kartu is None:
            return None
        benar = self._cocok(jawaban, kartu.back)
        hasil = {"index": self.idx, "front": kartu.front,
                 "expected": kartu.back, "given": jawaban, "correct": benar}
        self.results.append(hasil)
        self.idx += 1
        return hasil

    def _cocok(self, diberikan: str, diharapkan: str) -> bool:
        """Cocokkan jawaban: identik, atau semua kata inti hadir."""
        a, b = _normalisasi_jawaban(diberikan), _normalisasi_jawaban(diharapkan)
        if a == b:
            return True
        kata_harus = [w for w in b.split() if len(w) > 3]
        return bool(kata_harus) and all(w in a for w in kata_harus)

    def score(self) -> Dict[str, float]:
        """Ringkasan skor: benar, total, akurasi, rata-rata panjang jawaban."""
        benar = sum(1 for r in self.results if r["correct"])
        total = len(self.results)
        rata = (sum(len(r["given"]) for r in self.results) / total
                if total else 0.0)
        return {"correct": benar, "total": total,
                "accuracy": round(benar / total, 3) if total else 0.0,
                "avg_answer_chars": round(rata, 1)}

    def run_all(self, pemberi_jawaban) -> List[Dict]:
        """Jalankan seluruh sesi dengan callable ``pemberi_jawaban(card)``."""
        while not self.finished:
            kartu = self.current()
            self.answer(pemberi_jawaban(kartu))
        return self.results


# ------------------------------------------- Teknik 13.12: panduan belajar

def build_outline(md: str, keywords_per_section: int = 4) -> List[Dict]:
    """Kerangka bertingkat: heading h1→h6 menjadi poin + kata kunci seksi."""
    akar: Dict = {"level": 0, "title": "Panduan Belajar", "children": [],
                  "keywords": []}
    tumpukan = [akar]
    for m in _HEADING.finditer(md):
        level = len(m.group(1))
        node = {"level": level, "title": m.group(2).strip(),
                "children": [], "keywords": []}
        while len(tumpukan) > 1 and tumpukan[-1]["level"] >= level:
            tumpukan.pop()
        tumpukan[-1]["children"].append(node)
        tumpukan.append(node)
    for node in _walk(akar):
        isi = _ambil_isi(md, node["title"])
        node["keywords"] = [k for k, _ in extract_keywords(
            isi, keywords_per_section)]
    return akar["children"]


def _walk(node: Dict):
    """Iterasi seluruh node kerangka secara mendalam."""
    for anak in node["children"]:
        yield anak
        yield from _walk(anak)


def _ambil_isi(md: str, judul: str) -> str:
    """Ambil isi seksi berdasarkan judul heading."""
    m = re.search(r"^#+\s+%s\s*$" % re.escape(judul), md, re.MULTILINE)
    if not m:
        return ""
    sisa = md[m.end():]
    berikut = re.search(r"^#+\s", sisa, re.MULTILINE)
    return sisa[:berikut.start()] if berikut else sisa


def study_guide_markdown(outline: List[Dict], judul: str = "Panduan Belajar"
                         ) -> str:
    """Render kerangka menjadi panduan belajar Markdown bertingkat."""
    baris = ["# %s\n" % judul, "Rencana belajar berurut dari konsep inti.\n"]

    def tulis(nodes: List[Dict], kedalaman: int = 0) -> None:
        for n in nodes:
            tingkat = min(6, n["level"] + 1)
            baris.append("%s %s" % ("#" * tingkat, n["title"]))
            if n["keywords"]:
                baris.append("\nKata kunci: %s" %
                             ", ".join("`%s`" % k for k in n["keywords"]))
            baris.append("")
            tulis(n["children"], kedalaman + 1)

    tulis(outline)
    return "\n".join(baris).rstrip() + "\n"


def mindmap_mermaid(outline: List[Dict], root: str = "Materi") -> str:
    """Kode Mermaid mindmap dari kerangka (kolaborasi Aspek 14 — Teknik 14.5)."""
    baris = ["mindmap", "  root((%s))" % root.replace('"', "")]

    def quote(s: str) -> str:
        s = s.strip()
        return '"%s"' % s if re.search(r"[{}()\[\]|]", s) else s

    def tulis(nodes: List[Dict], kedalaman: int = 1) -> None:
        for n in nodes:
            baris.append("%s%s" % ("  " * kedalaman, quote(n["title"])))
            tulis(n["children"], kedalaman + 1)

    tulis(outline)
    return "\n".join(baris) + "\n"
