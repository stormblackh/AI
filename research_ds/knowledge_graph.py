"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.8: Structured Knowledge Graph Extraction.

Pembangunan graf pengetahuan dari dokumen teks (murni stdlib):
- Ekstraksi triple (subjek, predikat, objek) via pola regex linguistik
  (X is a Y, X born in Y, X discovered Y, dst.) + heuristik ko-okurensi
  entitas per kalimat.
- Normalisasi alias entitas (kapitalisasi, peta alias seperti USA).
- Penyimpanan triple SQLite (sqlite3 stdlib) dengan deduplikasi.
- API kueri pola (s/p/o, wildcard) + ekspor graf JSON (nodes/edges).
"""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["Triple", "extract_triples", "normalize_entity", "TripleStore",
           "build_graph", "SMOKE"]

# Pola ekstraksi triple: (regex, predikat). Subjek grup 1, objek grup 2.
# Subjek minimal berkapital; objek bisa kapital (tempat/nama) atau common noun.
_SUBJ = r"([A-Z][\w\.\-]+(?:\s+[A-Z][\w\.\-]+){0,3})"
_OBJ_CAP = r"([A-Z][\w\.\-]+(?:\s+[A-Z][\w\.\-]+){0,3})"
_OBJ_ANY = r"([A-Za-z][\w\.\-]+(?:\s+[a-z][\w\.\-]+){0,3})"

PATTERNS: List[Tuple[str, str]] = [
    (rf"\b{_SUBJ}\s+(?:was|were)\s+born\s+in\s+{_OBJ_CAP}\b", "born_in"),
    (rf"\b{_SUBJ}\s+(?:is|are)\s+(?:the\s+)?capital\s+of\s+{_OBJ_CAP}\b", "capital_of"),
    (rf"\b{_SUBJ}\s+(?:is|are)\s+located\s+in\s+{_OBJ_CAP}\b", "located_in"),
    (rf"\b{_SUBJ}\s+(?:is|are)\s+part\s+of\s+{_OBJ_CAP}\b", "part_of"),
    (rf"\b{_SUBJ}\s+(?:is|are)\s+(?:a|an|the)\s+{_OBJ_ANY}\b", "is_a"),
    (rf"\b{_SUBJ}\s+(?:discovered|invented|created|developed)\s+{_OBJ_ANY}\b", "discovered"),
    (rf"\b{_SUBJ}\s+(?:founded|established)\s+{_OBJ_CAP}\b", "founded"),
    (rf"\b{_SUBJ}\s+(?:led|leads|led_by)\s+{_OBJ_CAP}\b", "led_by"),
    (rf"\b{_SUBJ}\s+(?:is|was)\s+(?:the\s+)?(?:CEO|founder|president|director)\s+of\s+{_OBJ_CAP}\b", "executive_of"),
    (rf"\b{_SUBJ}\s+(?:has|have|had)\s+(?:a\s+|an\s+|the\s+)?{_OBJ_ANY}\b", "has"),
]

# Peta alias -> bentuk kanonik (lower-case key).
ALIAS_MAP: Dict[str, str] = {
    "usa": "United States", "u.s.": "United States", "u.s": "United States",
    "united states of america": "United States", "uk": "United Kingdom",
    "u.k.": "United Kingdom", "ai": "Artificial Intelligence",
    "ml": "Machine Learning", "nlp": "Natural Language Processing",
}

# Kata tanya/umum yang bukan entitas.
_STOPWORDS = {"the", "a", "an", "of", "in", "is", "are", "was", "were",
              "and", "or", "to", "for", "with", "by", "on", "at", "it",
              "its", "this", "that", "these", "those", "his", "her", "their"}


@dataclass
class Triple:
    """Satu triple pengetahuan (subjek, predikat, objek)."""
    subject: str
    predicate: str
    object: str
    source: str = "unknown"
    confidence: float = 1.0

    def as_tuple(self) -> Tuple[str, str, str]:
        """Representasi (s, p, o)."""
        return self.subject, self.predicate, self.object


def normalize_entity(name: str) -> str:
    """Normalisasi entitas: trim, buang stopword tepi, kolaps spasi, alias."""
    cleaned = re.sub(r"\s+", " ", name.strip(" .,-\"'")).strip()
    # buang stopword di tepi (mis. "The USA" -> "USA")
    while cleaned and cleaned.split()[0].lower() in _STOPWORDS:
        cleaned = cleaned.split(" ", 1)[1] if " " in cleaned else ""
    while cleaned and cleaned.split()[-1].lower() in _STOPWORDS:
        cleaned = cleaned.rsplit(" ", 1)[0] if " " in cleaned else ""
    if not cleaned:
        return cleaned
    low = cleaned.lower()
    if low in ALIAS_MAP:
        return ALIAS_MAP[low]
    # kapitalisasi judul utk nama biasa, pertahankan kapital asli jika ada
    if cleaned.islower():
        return cleaned.title()
    return cleaned


def _strip_trailing_punct(text: str) -> str:
    """Buang tanda baca akhir kalimat dari hasil capture regex."""
    return re.sub(r"[\.\,\;\:\!\?]+$", "", text.strip())


def extract_triples(text: str, source: str = "doc",
                    co_occurrence: bool = True) -> List[Triple]:
    """Ekstraksi triple dari teks: pola regex + ko-okurensi entitas/kalimat."""
    triples: List[Triple] = []
    seen = set()

    def _add(s: str, p: str, o: str, conf: float) -> None:
        s, o = normalize_entity(s), normalize_entity(o)
        if not s or not o or s.lower() in _STOPWORDS or o.lower() in _STOPWORDS:
            return
        key = (s, p, o)
        if key not in seen:  # dedup dalam satu dokumen
            seen.add(key)
            triples.append(Triple(s, p, o, source=source, confidence=conf))

    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sent in sentences:
        # pola dievaluasi dari paling spesifik; pola pertama yang cocok
        # menang (mencegah is_a generik meng-gandakan kalimat khusus)
        for pattern, predicate in PATTERNS:
            matches = list(re.finditer(pattern, sent))
            if not matches:
                continue
            for m in matches:
                _add(_strip_trailing_punct(m.group(1)), predicate,
                     _strip_trailing_punct(m.group(2)), 0.9)
            break
        if co_occurrence:  # heuristik: entitas satu kalimat saling terkait
            ents = []
            for m in re.finditer(r"\b([A-Z][\w\.\-]+(?:\s+[A-Z][\w\.\-]+){0,3})\b",
                                 sent):
                ent = normalize_entity(_strip_trailing_punct(m.group(1)))
                if ent and ent.lower() not in _STOPWORDS and ent not in ents:
                    ents.append(ent)
            for i in range(len(ents)):
                for j in range(i + 1, len(ents)):
                    if (ents[i], ents[j]) != (ents[j], ents[i]):
                        _add(ents[i], "co_occurs_with", ents[j], 0.5)
    return triples


class TripleStore:
    """Penyimpanan triple SQLite dengan dedup + kueri pola s/p/o."""

    def __init__(self, path: Optional[str] = None):
        """Buka (atau buat) database triple; None -> file sementara."""
        if path is None:
            fd, path = tempfile.mkstemp(suffix=".db")
            import os
            os.close(fd)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS triples ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "subject TEXT NOT NULL, predicate TEXT NOT NULL, "
            "object TEXT NOT NULL, source TEXT, confidence REAL, "
            "UNIQUE(subject, predicate, object))")
        self.conn.commit()

    def add(self, triple: Triple) -> bool:
        """Tambahkan triple; False bila duplikat."""
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO triples "
            "(subject, predicate, object, source, confidence) "
            "VALUES (?, ?, ?, ?, ?)", triple.as_tuple()
            + (triple.source, triple.confidence))
        self.conn.commit()
        return cur.rowcount > 0

    def add_all(self, triples: Sequence[Triple]) -> int:
        """Tambahkan banyak triple; kembalikan jumlah baru."""
        return sum(1 for t in triples if self.add(t))

    def query(self, subject: Optional[str] = None,
              predicate: Optional[str] = None,
              object: Optional[str] = None) -> List[Triple]:
        """Kueri pola s/p/o (None = wildcard); entitas dinormalisasi."""
        conds, params = [], []
        if subject is not None:
            conds.append("subject = ?")
            params.append(normalize_entity(subject))
        if predicate is not None:
            conds.append("predicate = ?")
            params.append(predicate)
        if object is not None:
            conds.append("object = ?")
            params.append(normalize_entity(object))
        sql = "SELECT subject, predicate, object, source, confidence FROM triples"
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        rows = self.conn.execute(sql + " ORDER BY subject, predicate", params)
        return [Triple(r[0], r[1], r[2], r[3] or "unknown", r[4] or 1.0)
                for r in rows.fetchall()]

    def count(self) -> int:
        """Jumlah triple tersimpan."""
        return self.conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0]

    def neighbors(self, entity: str) -> List[Triple]:
        """Semua triple yang menyentuh satu entitas (sebagai s atau o)."""
        ent = normalize_entity(entity)
        rows = self.conn.execute(
            "SELECT subject, predicate, object, source, confidence FROM triples "
            "WHERE subject = ? OR object = ? ORDER BY subject",
            (ent, ent)).fetchall()
        return [Triple(r[0], r[1], r[2], r[3] or "unknown", r[4] or 1.0)
                for r in rows]

    def export_json(self) -> Dict:
        """Ekspor graf sebagai dict JSON: nodes (unik) + edges (triple)."""
        rows = self.conn.execute(
            "SELECT subject, predicate, object, confidence FROM triples "
            "ORDER BY subject, predicate, object").fetchall()
        nodes: List[str] = []
        for s, _, o, _ in rows:
            for ent in (s, o):
                if ent not in nodes:
                    nodes.append(ent)
        return {
            "nodes": [{"id": n} for n in nodes],
            "edges": [{"source": s, "relation": p, "target": o,
                       "confidence": c} for s, p, o, c in rows],
        }

    def close(self) -> None:
        """Tutup koneksi database."""
        self.conn.close()


def build_graph(documents: Dict[str, str],
                db_path: Optional[str] = None) -> TripleStore:
    """Bangun graf pengetahuan dari banyak dokumen {nama: isi}."""
    store = TripleStore(db_path)
    for name, text in documents.items():
        store.add_all(extract_triples(text, source=name))
    return store


# ---------------------- SMOKE ----------------------

def _smoke_extract() -> Tuple[bool, str]:
    """Uji ekstraksi regex + ko-okurensi + normalisasi alias."""
    text = ("Marie Curie was born in Warsaw. Marie Curie discovered radium. "
            "Radium is an element. Warsaw is the capital of Poland. "
            "The USA funded research institutes.")
    triples = extract_triples(text, source="t1")
    spo = {(t.subject, t.predicate, t.object) for t in triples}
    for expected in [("Marie Curie", "born_in", "Warsaw"),
                     ("Marie Curie", "discovered", "Radium"),
                     ("Radium", "is_a", "Element"),
                     ("Warsaw", "capital_of", "Poland")]:
        if expected not in spo:
            return False, f"triple hilang: {expected} (dapat {sorted(spo)[:8]})"
    co = [t for t in triples if t.predicate == "co_occurs_with"]
    if not any({t.subject, t.object} == {"Marie Curie", "Warsaw"} for t in co):
        return False, "ko-okurensi Curie-Warsaw tidak terdeteksi"
    confs = {t.predicate: t.confidence for t in triples}
    if confs.get("born_in", 0) <= confs.get("co_occurs_with", 1):
        return False, "confidence regex seharusnya > ko-okurensi"
    # normalisasi alias + kapitalisasi
    if normalize_entity("usa") != "United States":
        return False, "alias USA gagal"
    if normalize_entity("marie curie") != "Marie Curie":
        return False, "title-case gagal"
    if normalize_entity("  The   USA ") != "United States":
        return False, f"alias USA + strip stopword gagal: {normalize_entity('  The   USA ')!r}"
    # dedup dalam satu dokumen (kalimat sama diulang)
    dup = extract_triples("Marie Curie was born in Warsaw. "
                          "Marie Curie was born in Warsaw.", source="t2")
    born = [t for t in dup if t.predicate == "born_in"]
    if len(born) != 1:
        return False, f"dedup gagal: {len(born)} triple born_in"
    return True, f"{len(triples)} triple (regex+ko-okurensi), alias & dedup ok"


def _smoke_store() -> Tuple[bool, str]:
    """Uji penyimpanan SQLite: dedup, kueri pola, tetangga, ekspor JSON."""
    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "kg.db")
        text = ("Marie Curie was born in Warsaw. Marie Curie discovered "
                "radium. Radium is an element. Warsaw is the capital of "
                "Poland. Poland is located in Europe.")
        store = TripleStore(db)
        added = store.add_all(extract_triples(text, source="doc1"))
        if added == 0 or store.count() != added:
            return False, f"penambahan triple salah: {added}/{store.count()}"
        # dedup lintas-dokumen: isi sama tidak menambah baris
        re_added = store.add_all(extract_triples(text, source="doc2"))
        if re_added != 0 or store.count() != added:
            return False, f"dedup lintas dokumen gagal: +{re_added}"
        res = store.query(subject="Marie Curie")
        if len(res) < 2 or any(t.subject != "Marie Curie" for t in res):
            return False, f"kueri subjek salah: {res}"
        # kueri via alias huruf kecil -> normalisasi di dalam kueri
        res2 = store.query(subject="marie curie")
        if len(res2) != len(res):
            return False, "kueri tidak menormalisasi entitas"
        if not any(t.predicate == "capital_of" and t.object == "Poland"
                   for t in store.query(predicate="capital_of")):
            return False, "kueri predikat gagal"
        if not any(t.object == normalize_entity("radium")
                   for t in store.query(object="radium")):
            return False, "kueri objek gagal"
        if store.query(subject="Nobody") != []:
            return False, "kueri entitas tak ada seharusnya kosong"
        nb = store.neighbors("radium")
        if len(nb) < 2:  # objek 'discovered' + subjek 'is_a'
            return False, f"neighbors radium salah: {nb}"
        g = store.export_json()
        if {n["id"] for n in g["nodes"]} != set(
                [t.subject for t in store.query()] +
                [t.object for t in store.query()]):
            return False, "node ekspor tidak lengkap"
        edge_set = {(e["source"], e["relation"], e["target"])
                    for e in g["edges"]}
        if ("Marie Curie", "born_in", "Warsaw") not in edge_set:
            return False, "edge ekspor hilang"
        if len(edge_set) != store.count():
            return False, "jumlah edge ekspor != triple"
        # build_graph multi dokumen
        store2 = build_graph({"a": "Tesla founded Tesla Motors.",
                              "b": "Tesla Motors is a company."},
                             db_path=str(Path(td) / "kg2.db"))
        if store2.count() < 3:
            return False, f"build_graph terlalu sedikit: {store2.count()}"
        store.close()
        store2.close()
    return True, "sqlite dedup + kueri s/p/o + neighbors + ekspor JSON ok"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("knowledge_graph.extract_triples", _smoke_extract()),
        ("knowledge_graph.triple_store", _smoke_store()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]
