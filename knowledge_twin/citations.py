"""
Grounding Sitasi Tingkat Paragraf + Kotak Pembatas.

Rencana Upgrade — Aspek 13 (Personal Knowledge Twin & Cross-App Ecosystem
Sync), Teknik 13.3: Paragraph-Level Bounding-Box Citation Grounding

Fasilitas:
- ``CitationIndex``: indeks sitasi berbasis sqlite dengan skema
  doc → page → para → rentang karakter (char span). Setiap blok paragraf
  diindeks bersama teksnya sehingga bisa dicocokkan kembali.
- ``ground_answer``: menautkan setiap kalimat klaim pada jawaban AI ke
  blok sumber terbaik lewat skor tumpang-tindih token (Jaccard), dengan
  ambang minimum agar klaim tanpa dukungan sumber ditandai ``None``.
- ``render_footnotes``: daftar catatan kaki Markdown ``[n] doc hlm. X ¶Y``.
- ``build_page_index``: memetakan paragraf mentah → blok ber-koordinat.

Murni Python stdlib (sqlite3); tanpa jaringan saat import.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "CitationIndex", "Block", "ground_answer", "ClaimGrounding",
    "render_footnotes", "build_page_index", "split_sentences",
]

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_WORD_RE = re.compile(r"[a-z0-9]+")


def split_sentences(text: str) -> List[str]:
    """Pecah teks menjadi kalimat (heuristik tanda baca akhir)."""
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def _tokens(text: str) -> Set[str]:
    """Tokenisasi kecil: huruf kecil + alfanumerik (untuk skor overlap)."""
    return set(_WORD_RE.findall(text.lower()))


@dataclass
class Block:
    """Satu blok paragraf terindeks dengan koordinat sitasi penuh."""

    doc_id: str
    page: int
    para: int
    char_start: int
    char_end: int
    text: str


@dataclass
class ClaimGrounding:
    """Hasil penautan satu kalimat klaim ke blok sumber."""

    sentence: str
    sentence_idx: int
    block: Optional[Block]
    score: float
    citation: Optional[str]  # "doc_id#hlm.X¶Y" bila tertaut

    @property
    def grounded(self) -> bool:
        """Apakah klaim ini punya dukungan sumber di atas ambang?"""
        return self.block is not None


def build_page_index(pages: Sequence[Sequence[str]]) -> List[Block]:
    """Bangun blok ber-koordinat dari struktur ``[[para, ...], ...]``.

    ``pages[h][i]`` = paragraf ke-``i`` pada halaman ``h+1``; koordinat
    karakter dihitung kumulatif per halaman sehingga span asli teks bisa
    direkonstruksi.
    """
    blocks: List[Block] = []
    for page_no, paras in enumerate(pages, start=1):
        cursor = 0
        for para_idx, teks in enumerate(paras, start=1):
            panjang = len(teks)
            blocks.append(Block("", page_no, para_idx, cursor,
                                cursor + panjang, teks))
            cursor += panjang + 1  # +1 pemisah baris imajiner
    return blocks


class CitationIndex:
    """Indeks sitasi sqlite: doc → halaman → paragraf → char span."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self.con = sqlite3.connect(self.db_path)
        self.con.execute("""CREATE TABLE IF NOT EXISTS docs (
            doc_id TEXT PRIMARY KEY, title TEXT, ingested_at TEXT)""")
        self.con.execute("""CREATE TABLE IF NOT EXISTS blocks (
            doc_id TEXT, page INTEGER, para INTEGER,
            char_start INTEGER, char_end INTEGER, text TEXT,
            PRIMARY KEY (doc_id, page, para))""")
        self.con.execute("CREATE INDEX IF NOT EXISTS idx_blocks_doc "
                         "ON blocks(doc_id)")
        self.con.commit()

    # ------------------------------------------------------------- indeks
    def index_document(self, doc_id: str, title: str,
                       pages: Sequence[Sequence[str]]) -> int:
        """Indekskan dokumen (struktur halaman → paragraf); → jumlah blok."""
        self.con.execute(
            "INSERT OR REPLACE INTO docs VALUES (?, ?, datetime('now'))",
            (doc_id, title))
        blocks = build_page_index(pages)
        for b in blocks:
            self.con.execute(
                "INSERT OR REPLACE INTO blocks VALUES (?,?,?,?,?,?)",
                (doc_id, b.page, b.para, b.char_start, b.char_end, b.text))
        self.con.commit()
        return len(blocks)

    def blocks(self, doc_id: Optional[str] = None) -> List[Block]:
        """Ambil seluruh blok (opsional filter per dokumen)."""
        if doc_id:
            cur = self.con.execute(
                "SELECT doc_id,page,para,char_start,char_end,text "
                "FROM blocks WHERE doc_id=? ORDER BY page,para", (doc_id,))
        else:
            cur = self.con.execute(
                "SELECT doc_id,page,para,char_start,char_end,text "
                "FROM blocks ORDER BY doc_id,page,para")
        return [Block(*row) for row in cur.fetchall()]

    def block_count(self) -> int:
        """Total blok terindeks."""
        return int(self.con.execute("SELECT COUNT(*) FROM blocks").fetchone()[0])

    def doc_titles(self) -> Dict[str, str]:
        """Peta doc_id → judul dokumen."""
        cur = self.con.execute("SELECT doc_id, title FROM docs")
        return {d: t for d, t in cur.fetchall()}

    def locate(self, doc_id: str, page: int, para: int) -> Optional[Block]:
        """Ambil satu blok persis berdasarkan koordinatnya."""
        row = self.con.execute(
            "SELECT doc_id,page,para,char_start,char_end,text FROM blocks "
            "WHERE doc_id=? AND page=? AND para=?", (doc_id, page, para)
        ).fetchone()
        return Block(*row) if row else None

    def close(self) -> None:
        """Tutup koneksi sqlite."""
        self.con.close()


def _score(tokens_klaim: Set[str], blok: Block) -> float:
    """Skor Jaccard antara token klaim dan token blok sumber."""
    tok_blok = _tokens(blok.text)
    if not tokens_klaim or not tok_blok:
        return 0.0
    irisan = len(tokens_klaim & tok_blok)
    return irisan / len(tokens_klaim | tok_blok)


def ground_answer(answer_text: str, index: CitationIndex,
                  threshold: float = 0.28) -> List[ClaimGrounding]:
    """Tautkan tiap kalimat klaim jawaban ke blok sumber terbaik.

    :param answer_text: jawaban AI yang akan di-grounding.
    :param index: indeks sitasi berisi dokumen sumber.
    :param threshold: skor Jaccard minimum agar klaim dianggap tertaut.
    :return: daftar ``ClaimGrounding`` per kalimat, terurut.
    """
    semua_blok = index.blocks()
    judul = index.doc_titles()
    hasil: List[ClaimGrounding] = []
    for idx, kalimat in enumerate(split_sentences(answer_text)):
        tok = _tokens(kalimat)
        terbaik, skor = None, 0.0
        for b in semua_blok:
            s = _score(tok, b)
            if s > skor:
                terbaik, skor = b, s
        if terbaik is not None and skor >= threshold:
            sitasi = "%s#hlm.%d\u00b6%d" % (terbaik.doc_id, terbaik.page,
                                            terbaik.para)
            hasil.append(ClaimGrounding(kalimat, idx, terbaik, skor, sitasi))
        else:
            hasil.append(ClaimGrounding(kalimat, idx, None, skor, None))
    return hasil


def render_footnotes(groundings: List[ClaimGrounding],
                     index: Optional[CitationIndex] = None) -> str:
    """Render daftar catatan kaki Markdown dari hasil grounding.

    Klaim yang tidak tertaut diberi penanda ``[!]`` agar mudah diaudit.
    """
    judul = index.doc_titles() if index else {}
    baris = []
    counter = 0
    for g in groundings:
        counter += 1
        if g.grounded and g.block is not None:
            b = g.block
            nama = judul.get(b.doc_id, b.doc_id)
            baris.append("[%d] %s — hlm. %d ¶%d (kar. %d-%d)"
                         % (counter, nama, b.page, b.para,
                            b.char_start, b.char_end))
        else:
            baris.append("[!] %s — tanpa dukungan sumber (skor %.2f)"
                         % (g.sentence[:60], g.score))
    header = "## Catatan Kaki Sitasi\n\n"
    return header + "\n".join(baris) + "\n"


def grounded_answer_markdown(answer_text: str, index: CitationIndex,
                             threshold: float = 0.28) -> str:
    """Jawaban dengan penanda sitasi inline + catatan kaki lengkap."""
    gs = ground_answer(answer_text, index, threshold)
    teks = []
    for g in gs:
        if g.citation:
            teks.append("%s [%s]" % (g.sentence, g.citation))
        else:
            teks.append(g.sentence)
    return "\n\n".join(teks) + "\n\n" + render_footnotes(gs, index)
