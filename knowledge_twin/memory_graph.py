"""
Graf Memori: Peluruhan Temporal, CRM Kontak, dan Zettelkasten.

Rencana Upgrade — Aspek 13 (Personal Knowledge Twin & Cross-App Ecosystem
Sync),
Teknik 13.6: Temporal Entity & Preference Decay Tracking
Teknik 13.14: Person & Relationship CRM Memory Graph
Teknik 13.11: Automated Zettelkasten Backlink & Tag Generator

Satu basis sqlite menampung tiga kapabilitas:
- ``MemoryGraph`` (13.6): entitas + relasi dengan first_seen/last_seen/
  hit_count; bobot peluruhan eksponensial ``w = e^(-λ·hari) · ln(1+hits)``;
  laporan stale (entitas usang di bawah ambang).
- ``CRMMemory`` (13.14): node kontak, log interaksi, komitmen/tugas per
  kontak, tag topik, dan saran aksi berikutnya (kejar tenggat / sapa ulang
  kontak dingin / kirim pembaruan).
- ``zettelkasten`` (13.11): ekstraksi kata kunci berbasis TF (dengan daftar
  stopword ID+EN), saran tautan antar-catatan lewat cosine atas himpunan
  kata kunci, serta penambahan ``#tag`` + ``[[wikilink]]`` otomatis.

Murni stdlib (sqlite3, math, re); tanpa jaringan saat import.
"""
from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

__all__ = [
    "MemoryGraph", "decay_weight", "CRMMemory", "extract_keywords",
    "suggest_links", "augment_note",
]

# ---------------------------------------------------- Teknik 13.6: decay

def decay_weight(last_seen_day: float, hit_count: int,
                 lam: float = 0.05) -> float:
    """Bobot memori dengan peluruhan eksponensial.

    ``w = e^(-λ·umur_hari) · ln(1 + hit_count)`` — informasi lama yang tak
    pernah disentuh meluruh ke nol; interaksi baru mengangkatnya kembali.
    """
    umur = max(0.0, float(last_seen_day))
    return math.exp(-lam * umur) * math.log1p(max(0, int(hit_count)))


class MemoryGraph:
    """Graf entitas temporal di sqlite: node, edge, hit_count, decay."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.con = sqlite3.connect(str(db_path))
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS entities (
            name TEXT PRIMARY KEY, type TEXT DEFAULT 'entitas',
            first_seen REAL, last_seen REAL, hit_count INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS edges (
            src TEXT, dst TEXT, rel TEXT,
            first_seen REAL, last_seen REAL, hit_count INTEGER DEFAULT 0,
            PRIMARY KEY (src, dst, rel));
        """)
        self.con.commit()

    def observe(self, name: str, jenis: str = "entitas",
                relasi: Optional[List[Tuple[str, str]]] = None,
                ts: float = 0.0) -> None:
        """Catat pengamatan entitas (+relasi) pada waktu ``ts`` (epoch day)."""
        cur = self.con.execute(
            "SELECT first_seen, last_seen, hit_count FROM entities WHERE name=?",
            (name,))
        row = cur.fetchone()
        if row:
            self.con.execute(
                "UPDATE entities SET last_seen=MAX(last_seen,?), "
                "hit_count=hit_count+1, type=? WHERE name=?",
                (ts, jenis, name))
        else:
            self.con.execute(
                "INSERT INTO entities VALUES (?,?,?,?,1)",
                (name, jenis, ts, ts))
        for dst, rel in (relasi or []):
            self.observe(dst)  # pastikan node tujuan ada
            self.con.execute(
                "INSERT INTO edges VALUES (?,?,?,?,?,1) "
                "ON CONFLICT(src,dst,rel) DO UPDATE SET "
                "last_seen=MAX(last_seen,excluded.last_seen), "
                "hit_count=hit_count+1", (name, dst, rel, ts, ts))
        self.con.commit()

    def snapshot(self, now_day: float, lam: float = 0.05
                 ) -> List[Dict]:
        """Seluruh entitas + bobot decay terhitung pada waktu ``now_day``."""
        cur = self.con.execute(
            "SELECT name, type, first_seen, last_seen, hit_count FROM entities")
        out = []
        for name, jenis, fs, ls, hits in cur.fetchall():
            umur = max(0.0, now_day - (ls or 0.0))
            out.append({"name": name, "type": jenis, "first_seen": fs,
                        "last_seen": ls, "hit_count": hits, "age_days": umur,
                        "weight": round(decay_weight(umur, hits, lam), 4)})
        return sorted(out, key=lambda d: -d["weight"])

    def staleness_report(self, now_day: float, threshold: float = 0.15,
                         lam: float = 0.05) -> List[Dict]:
        """Entitas usang: bobot decay di bawah ambang, urut paling parah."""
        rows = self.snapshot(now_day, lam)
        stale = [r for r in rows if r["weight"] < threshold]
        return sorted(stale, key=lambda d: d["weight"])

    def edges(self) -> List[Tuple[str, str, str, int]]:
        """Daftar relasi (src, dst, rel, hit_count)."""
        cur = self.con.execute(
            "SELECT src, dst, rel, hit_count FROM edges ORDER BY hit_count DESC")
        return cur.fetchall()

    def close(self) -> None:
        """Tutup koneksi."""
        self.con.close()


# -------------------------------------------------- Teknik 13.14: CRM

class CRMMemory:
    """Graf memori CRM: kontak, interaksi, komitmen, topik, saran aksi."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.graph = MemoryGraph(db_path)
        self.con = self.graph.con
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, contact TEXT, kind TEXT,
            summary TEXT, topics TEXT, ts REAL);
        CREATE TABLE IF NOT EXISTS commitments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, contact TEXT, text TEXT,
            due_day REAL, done INTEGER DEFAULT 0);
        """)
        self.con.commit()

    def add_contact(self, nama: str, **info: str) -> None:
        """Tambah/perbarui kontak sebagai entitas bertipe 'kontak'."""
        self.graph.observe(nama, jenis="kontak")

    def log_interaction(self, contact: str, kind: str, summary: str,
                        topics: Optional[List[str]] = None,
                        ts: float = 0.0) -> int:
        """Catat interaksi (rapat/chat/email); → id baris."""
        self.graph.observe(contact, jenis="kontak", ts=ts)
        cur = self.con.execute(
            "INSERT INTO interactions (contact,kind,summary,topics,ts) "
            "VALUES (?,?,?,?,?)",
            (contact, kind, summary, ",".join(topics or []), ts))
        self.con.commit()
        return int(cur.lastrowid)

    def add_commitment(self, contact: str, text: str, due_day: float) -> int:
        """Tambah komitmen/tugas per kontak dengan tenggat (epoch day)."""
        cur = self.con.execute(
            "INSERT INTO commitments (contact,text,due_day) VALUES (?,?,?)",
            (contact, text, due_day))
        self.con.commit()
        return int(cur.lastrowid)

    def complete_commitment(self, commit_id: int) -> bool:
        """Tandai komitmen selesai; → True bila id valid."""
        cur = self.con.execute(
            "UPDATE commitments SET done=1 WHERE id=?", (commit_id,))
        self.con.commit()
        return cur.rowcount > 0

    def interactions(self, contact: str) -> List[Dict]:
        """Riwayat interaksi satu kontak terbaru duluan."""
        cur = self.con.execute(
            "SELECT id, kind, summary, topics, ts FROM interactions "
            "WHERE contact=? ORDER BY ts DESC", (contact,))
        return [{"id": i, "kind": k, "summary": s,
                 "topics": [t for t in (top or "").split(",") if t], "ts": ts}
                for i, k, s, top, ts in cur.fetchall()]

    def commitments(self, contact: str, open_only: bool = True) -> List[Dict]:
        """Komitmen satu kontak (default: yang belum selesai)."""
        q = ("SELECT id, text, due_day, done FROM commitments WHERE contact=?"
             + (" AND done=0" if open_only else "") + " ORDER BY due_day")
        cur = self.con.execute(q, (contact,))
        return [{"id": i, "text": t, "due_day": d, "done": bool(done)}
                for i, t, d, done in cur.fetchall()]

    def contacts(self) -> List[str]:
        """Daftar seluruh kontak terdaftar."""
        cur = self.con.execute(
            "SELECT name FROM entities WHERE type='kontak' ORDER BY name")
        return [r[0] for r in cur.fetchall()]

    def topic_tags(self, contact: str) -> List[str]:
        """Tag topik unik dari seluruh interaksi kontak."""
        tag: Set[str] = set()
        for row in self.interactions(contact):
            tag.update(row["topics"])
        return sorted(tag)

    def suggest_next_action(self, contact: str, now_day: float = 0.0
                            ) -> Dict[str, str]:
        """Saran aksi berikutnya: tenggat terlewat > kontak dingin > rutin."""
        terbuka = self.commitments(contact, open_only=True)
        terlewat = [c for c in terbuka if c["due_day"] < now_day]
        if terlewat:
            c = terlewat[0]
            return {"action": "kejar_tenggat",
                    "detail": "Komitmen '%s' lewat tenggat %.1f — hubungi %s"
                              % (c["text"], c["due_day"], contact)}
        if terbuka:
            c = terbuka[0]
            return {"action": "persiapkan_tenggat",
                    "detail": "Komitmen '%s' jatuh tempo hari %.1f"
                              % (c["text"], c["due_day"])}
        cur = self.con.execute(
            "SELECT MAX(ts) FROM interactions WHERE contact=?", (contact,))
        terakhir = (cur.fetchone() or [None])[0]
        if terakhir is None:
            return {"action": "perkenalan",
                    "detail": "Belum ada interaksi — kirim pesan perkenalan"}
        if now_day - float(terakhir) > 14:
            return {"action": "sapa_ulang",
                    "detail": "Terakhir interaksi %.0f hari lalu — sapa ulang"
                              % (now_day - float(terakhir))}
        return {"action": "kirim_pembaruan",
                "detail": "Hubungan hangat — bagikan pembaruan ringkas"}

    def close(self) -> None:
        """Tutup koneksi."""
        self.con.close()


# --------------------------------------------- Teknik 13.11: Zettelkasten

_STOPWORDS = set("""a an dan atau yang di ke dari pada untuk dengan adalah
ialah itu ini tersebut akan dapat bisa dalam oleh sebagai juga tidak bukan
atau jika maka karena sehingga agar serta para bagi atas antara sampai hingga
the of to in on for with is are was were be been this that these those and or
but if then than as by at from it its we you they he she our your their has
have had do does did not no yes dll dsb""".split())
"""Stopword gabungan ID+EN untuk ekstraksi kata kunci TF."""

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]{3,}")


def extract_keywords(text: str, top: int = 8) -> List[Tuple[str, int]]:
    """Ekstraksi kata kunci berbasis frekuensi (TF) dengan stopword.

    :return: daftar ``(kata, tf)`` terurut menurun.
    """
    hitung: Dict[str, int] = {}
    for w in _WORD.findall(text.lower()):
        if w in _STOPWORDS or len(w) < 4:
            continue
        hitung[w] = hitung.get(w, 0) + 1
    urut = sorted(hitung.items(), key=lambda kv: (-kv[1], kv[0]))
    return urut[:top]


def _vektor(kata: List[Tuple[str, int]]) -> Dict[str, float]:
    """Vektor kata kunci ternormalisasi-L2 untuk perhitungan cosine."""
    v = {k: float(t) for k, t in kata}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {k: x / norm for k, x in v.items()}


def suggest_links(note_text: str, existing: Dict[str, str],
                  top_k: int = 3, min_score: float = 0.15
                  ) -> List[Tuple[str, float]]:
    """Saran tautan catatan lain via cosine atas himpunan kata kunci.

    :param note_text: isi catatan baru.
    :param existing: peta ``judul → isi`` catatan yang sudah ada.
    :return: daftar ``(judul, skor)`` tertinggi.
    """
    v_baru = _vektor(extract_keywords(note_text))
    skor: List[Tuple[str, float]] = []
    for judul, isi in existing.items():
        v_lama = _vektor(extract_keywords(isi))
        dot = sum(v_baru.get(k, 0.0) * v for k, v in v_lama.items())
        if dot >= min_score:
            skor.append((judul, round(dot, 4)))
    return sorted(skor, key=lambda kv: -kv[1])[:top_k]


def augment_note(note_text: str, existing: Dict[str, str],
                 extra_tags: Optional[List[str]] = None,
                 top_k: int = 3) -> str:
    """Tambahkan otomatis ``#tag`` kata kunci + ``[[wikilink]]`` saran.

    Bagian tambahan diletakkan di akhir catatan dengan seksi terpisah;
    tag dinormalisasi ke bentuk kebab-case tanpa spasi.
    """
    kata = extract_keywords(note_text)
    tautan = suggest_links(note_text, existing, top_k=top_k)
    tags = ["#%s" % re.sub(r"[^a-z0-9]+", "-", k).strip("-")
            for k, _ in kata[:4]]
    tags += ["#%s" % re.sub(r"[^a-z0-9]+", "-", t).strip("-")
             for t in (extra_tags or [])]
    tags = list(dict.fromkeys(tags))  # unik, pertahankan urutan
    baris = ["", "## Tautan & Tag Otomatis", ""]
    if tags:
        baris.append(" ".join(tags))
    if tautan:
        baris.append("")
        baris += ["- [[%s]] (relevansi %.2f)" % (j, s) for j, s in tautan]
    if not tags and not tautan:
        baris.append("_(tidak ada saran — catatan terlalu pendek)_")
    return note_text.rstrip("\n") + "\n" + "\n".join(baris) + "\n"
