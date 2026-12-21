"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.1: Recursive Query Decomposition & Expansion.

Pemecahan pertanyaan riset luas menjadi puluhan sub-kueri pencarian spesifik
secara bertingkat (murni stdlib, tanpa jaringan):
- Deteksi aspek pertanyaan (what/who/when/how-many/comparison/why/how)
  berbasis penanda regex dwibahasa (EN/ID).
- Dekomposisi rekursif dengan batas kedalaman & jumlah node.
- Tabel ekspansi sinonim + parafrase entitas.
- Daftar kueri siap-pakai untuk mesin pencari, terurut skor
  (spesifisitas x cakupan), tanpa duplikat.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = ["SubQuery", "QueryTree", "detect_aspect", "extract_entities",
           "expand_synonyms", "decompose", "ranked_queries", "SMOKE"]

# Pola penanda aspek (dwibahasa EN/ID) — urutan menentukan prioritas.
_ASPECT_PATTERNS: List[Tuple[str, str]] = [
    ("comparison", r"\bvs\.?\b|\bversus\b|\bcompare[ds]?\b|\bcomparison\b"
                   r"|\bdifference between\b|\bbetter than\b|\bperbandingan\b"
                   r"|\bdibandingkan dengan\b|\bbandingkan\b"),
    ("how_many", r"\bhow (many|much|often|long|far)\b|\bberapa\b|\bjumlah\b"
                 r"|\bseberapa (banyak|besar|cepat)\b|\brate\b|\bpercentage\b"),
    ("why", r"\bwhy\b|\breason\b|\bwhy does\b|\bmengapa\b|\bkenapa\b"
            r"|\balasan\b|\bpenyebab\b"),
    ("when", r"\bwhen\b|\bwhat (year|date|time)\b|\bwhen did\b|\bkapan\b"
             r"|\btahun berapa\b"),
    ("who", r"\bwho\b|\bwhose\b|\bsiapa\b"),
    ("how", r"\bhow (to|do|does|can)\b|\bbagaimana\b|\bcara\b"),
    ("what", r"\bwhat\b|\bwhich\b|\bdefine\b|\bdefinition\b|\bapa itu\b"
             r"|\bapakah\b|\bapa\b"),
]

# Skor dasar per aspek (spesifisitas kueri pencarian yang dihasilkan).
_ASPECT_SCORE: Dict[str, float] = {
    "comparison": 1.0, "how_many": 0.9, "why": 0.85, "who": 0.8,
    "when": 0.8, "how": 0.75, "what": 0.7, "general": 0.5,
}

# Templat sub-kueri per aspek; {q} = pertanyaan, {e} = entitas, {e1}/{e2} =
# dua entitas pertama, {y} = tahun pertama yang terdeteksi.
_TEMPLATES: Dict[str, List[str]] = {
    "comparison": [
        "{e1} specifications {y}", "{e2} specifications {y}",
        "{e1} vs {e2} comparison {y}", "{q} benchmark data",
        "{e1} advantages disadvantages", "{e2} advantages disadvantages",
        "{e1} review {y}", "{e2} review {y}"],
    "how_many": [
        "{q} statistics {y}", "{q} data {y}", "{e} latest figures {y}",
        "{q} methodology report"],
    "why": ["reasons {q}", "analysis {q}", "{e} explanation {y}",
            "causes {q} research"],
    "when": ["timeline {q}", "{e} history {y}", "{q} chronology"],
    "who": ["{e} profile biography", "{q} key people", "{e} organization"],
    "how": ["step by step {q}", "{e} process guide", "{q} tutorial {y}"],
    "what": ["{e} definition overview", "{q} explained", "{e} background {y}",
             "{e} examples"],
    "general": ["{q}", "{e} overview {y}", "{q} report {y}"],
}

# Tabel ekspansi sinonim (kunci lower-case -> varian pencarian).
SYNONYMS: Dict[str, List[str]] = {
    "fuel efficiency": ["fuel economy", "mpg", "gas mileage", "konsumsi bahan bakar"],
    "revenue": ["income", "sales", "turnover", "pendapatan"],
    "cost": ["price", "expense", "harga", "biaya"],
    "market": ["industry", "sector", "pasar", "industri"],
    "growth": ["increase", "expansion", "pertumbuhan"],
    "fast": ["quick", "rapid", "cepat"],
    "big": ["large", "huge", "besar"],
    "car": ["vehicle", "automobile", "mobil"],
    "ai": ["artificial intelligence", "machine learning"],
    "performance": ["benchmark", "speed", "kinerja"],
    "population": ["demographics", "penduduk"],
}

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
# Entitas: frasa berkapital (>=2 kata), akronim ALLCAPS 2-5 huruf, frasa kutip.
_ENTITY_RE = re.compile(
    r"\b([A-Z][\w\.'-]+(?:\s+[A-Z][\w\.'-]+){1,3})\b"
    r"|\b([A-Z]{2,5})\b"
    r"|\"([^\"]{2,60})\"")


def detect_aspect(question: str) -> str:
    """Deteksi aspek pertanyaan dari penanda regex (prioritas urutan)."""
    q = question.lower()
    for aspect, pattern in _ASPECT_PATTERNS:
        if re.search(pattern, q):
            return aspect
    return "general"


def extract_entities(question: str) -> List[str]:
    """Ekstraksi entitas: frasa kapital, akronim, frasa dalam tanda kutip."""
    found: List[str] = []
    for m in _ENTITY_RE.finditer(question):
        text = (m.group(1) or m.group(2) or m.group(3) or "").strip(" .,-")
        if not text or text.lower() in {"the", "a", "an", "what", "who", "when",
                                        "why", "how", "compare", "vs"}:
            continue  # buang kata tanya umum
        if len(text) >= 2 and text not in found:
            found.append(text)
    return found


def extract_year(question: str) -> str:
    """Tahun pertama yang muncul di pertanyaan (untuk mempersempit kueri)."""
    m = _YEAR_RE.search(question)
    return m.group(0) if m else ""


def expand_synonyms(text: str) -> List[str]:
    """Varian teks dengan sinonim dari tabel (maks 1 substitusi per varian)."""
    low = text.lower()
    variants = [text]
    for key, syns in SYNONYMS.items():
        if key in low:
            for syn in syns[:2]:  # batasi 2 sinonim per kunci
                replaced = re.sub(re.escape(key), syn, low, count=1)
                if replaced != low:
                    variants.append(replaced)
    return variants


@dataclass
class SubQuery:
    """Node sub-kueri dalam pohon dekomposisi."""
    text: str
    aspect: str
    depth: int
    score: float
    children: List["SubQuery"] = field(default_factory=list)
    parent: Optional[str] = None


@dataclass
class QueryTree:
    """Pohon hasil dekomposisi pertanyaan riset."""
    question: str
    aspect: str
    root: SubQuery
    total_nodes: int = 0

    def leaves(self) -> List[SubQuery]:
        """Semua node daun (kueri siap pencarian)."""
        out: List[SubQuery] = []

        def _walk(node: SubQuery) -> None:
            if not node.children:
                out.append(node)
            for ch in node.children:
                _walk(ch)

        _walk(self.root)
        return out


def _make_subqueries(question: str, aspect: str, depth: int,
                     entities: List[str], year: str) -> List[SubQuery]:
    """Buat sub-kueri dari templat aspek + parafrase entitas."""
    ents = entities or [""]
    e1 = ents[0] if len(ents) >= 1 else ""
    e2 = ents[1] if len(ents) >= 2 else ents[0]
    base = _ASPECT_SCORE.get(aspect, 0.5)
    out: List[SubQuery] = []
    for tpl in _TEMPLATES.get(aspect, _TEMPLATES["general"]):
        text = (tpl.replace("{q}", question).replace("{e1}", e1)
                .replace("{e2}", e2).replace("{e}", ents[0])
                .replace("{y}", year).strip())
        if not text or len(text) < 8:
            continue
        # skor: dasar aspek + bonus entitas spesifik + penalti generik
        score = base + (0.1 if e1 and e1 in text else 0.0) + \
                (0.05 if year and year in text else 0.0) - \
                (0.15 if text == question else 0.0)
        out.append(SubQuery(text=text, aspect=aspect, depth=depth,
                            score=round(max(0.0, score), 3), parent=question))
    return out


def decompose(question: str, max_depth: int = 2, max_nodes: int = 40) -> QueryTree:
    """Dekomposisi rekursif pertanyaan -> pohon sub-kueri.

    Rekursi: setiap sub-kueri per-entitas dipecah lagi satu tingkat lebih
    dalam dengan aspek 'what' (profil entitas) sampai max_depth.
    """
    aspect = detect_aspect(question)
    entities = extract_entities(question)
    year = extract_year(question)
    root = SubQuery(text=question, aspect=aspect, depth=0,
                    score=_ASPECT_SCORE.get(aspect, 0.5))
    tree = QueryTree(question=question, aspect=aspect, root=root, total_nodes=1)
    frontier = [root]
    while frontier:
        node = frontier.pop(0)
        if node.depth >= max_depth or tree.total_nodes >= max_nodes:
            continue
        ents = extract_entities(node.text) or entities
        if node.depth == 0:
            children = _make_subqueries(question, aspect, 1, ents, year)
        else:
            # tingkat berikutnya: profil/detail per entitas pertama
            sub_entities = ents[:1]
            children = _make_subqueries(node.text, "what", node.depth + 1,
                                        sub_entities, year)
        for ch in children:
            if tree.total_nodes >= max_nodes:
                break
            node.children.append(ch)
            tree.total_nodes += 1
            if ch.depth < max_depth:
                frontier.append(ch)
    return tree


def ranked_queries(tree: QueryTree, limit: int = 30) -> List[Tuple[str, float]]:
    """Daftar kueri unik terurut skor (siap dipakai mesin pencari).

    Ekspansi sinonim diterapkan pada daun; duplikat (case-insensitive,
    spasi kollaps) dibuang.
    """
    seen: Dict[str, float] = {}

    def _norm(t: str) -> str:
        return re.sub(r"\s+", " ", t.lower()).strip(" ?.")

    for leaf in tree.leaves():
        for variant in expand_synonyms(leaf.text)[:3]:  # batasi varian
            key = _norm(variant)
            if key and key not in seen:
                seen[key] = leaf.score
    ranked = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(text, score) for text, score in ranked[:limit]]


# ---------------------- SMOKE ----------------------

def _smoke_aspect() -> Tuple[bool, str]:
    """Uji deteksi aspek dwibahasa + ekstraksi entitas & tahun."""
    cases = [
        ("Compare the fuel efficiency of the Toyota Prius vs the Honda Civic in 2023",
         "comparison"),
        ("Who invented the telephone?", "who"),
        ("Why did the Soviet Union collapse?", "why"),
        ("How many users does TikTok have in 2024?", "how_many"),
        ("When was Indonesia independence proclaimed?", "when"),
        ("What is quantum computing?", "what"),
        ("Berapa pendapatan Tokopedia pada 2023?", "how_many"),
        ("Bagaimana cara membuat tempe?", "how"),
    ]
    for q, expected in cases:
        got = detect_aspect(q)
        if got != expected:
            return False, f"{q[:35]!r} -> {got} (harus {expected})"
    ents = extract_entities("Compare the Toyota Prius vs the Honda Civic in 2023")
    if "Toyota Prius" not in ents or "Honda Civic" not in ents:
        return False, f"entitas salah: {ents}"
    if extract_year("sales in 2023 and 2024") != "2023":
        return False, "ekstraksi tahun salah"
    if extract_entities('the "quantum advantage" claim') == []:
        return False, "frasa kutip tidak terdeteksi"
    return True, "8 aspek EN/ID + entitas + tahun terdeteksi benar"


def _smoke_decompose() -> Tuple[bool, str]:
    """Uji pohon rekursif: batas kedalaman, node, dan peringkat kueri."""
    q = ("Compare the fuel efficiency of the Toyota Prius vs the Honda "
         "Civic in 2023")
    tree = decompose(q, max_depth=2, max_nodes=40)
    if tree.aspect != "comparison" or tree.root.depth != 0:
        return False, f"akar salah: {tree.aspect}/{tree.root.depth}"
    leaves = tree.leaves()
    if len(leaves) < 5:
        return False, f"terlalu sedikit daun: {len(leaves)}"
    if any(leaf.depth > 2 for leaf in leaves):
        return False, "batas kedalaman dilanggar"
    if tree.total_nodes < 6 or tree.total_nodes > 40:
        return False, f"jumlah node tidak wajar: {tree.total_nodes}"
    has_per_entity = any("Toyota Prius" in lf.text for lf in leaves) and \
        any("Honda Civic" in lf.text for lf in leaves)
    if not has_per_entity:
        return False, "sub-kueri per-entitas tidak dihasilkan"
    # rekursi tingkat-2 menghasilkan node depth 2
    if not any(leaf.depth == 2 for leaf in leaves):
        return False, "rekursi tingkat kedua tidak berjalan"
    # batas node dihormati
    small = decompose(q, max_depth=3, max_nodes=7)
    if small.total_nodes > 7:
        return False, f"max_nodes dilanggar: {small.total_nodes}"
    return True, (f"pohon ok ({tree.total_nodes} node, {len(leaves)} daun, "
                  f"kedalaman <= 2, max_nodes dihormati)")


def _smoke_rank() -> Tuple[bool, str]:
    """Uji ekspansi sinonim, dedup, dan pengurutan skor."""
    variants = expand_synonyms("Toyota Prius fuel efficiency review")
    if len(variants) < 2 or not any("fuel economy" in v or "mpg" in v
                                    for v in variants):
        return False, f"ekspansi sinonim gagal: {variants}"
    q = "Compare the fuel efficiency of the Toyota Prius vs the Honda Civic in 2023"
    ranked = ranked_queries(decompose(q), limit=30)
    if len(ranked) < 8:
        return False, f"terlalu sedikit kueri: {len(ranked)}"
    scores = [s for _, s in ranked]
    if scores != sorted(scores, reverse=True):
        return False, "kueri tidak terurut menurun"
    lowered = [t.lower() for t, _ in ranked]
    if len(lowered) != len(set(lowered)):
        return False, "duplikat kueri lolos"
    # kueri bermutu (dgn entitas) harus mendominasi urutan atas
    top5 = " ".join(lowered[:5])
    if "toyota prius" not in top5 and "honda civic" not in top5:
        return False, f"urutan atas terlalu generik: {lowered[:5]}"
    # limit bekerja
    if len(ranked_queries(decompose(q), limit=5)) != 5:
        return False, "limit tidak bekerja"
    return True, f"{len(ranked)} kueri unik terurut, sinonim + dedup ok"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("queries.aspect_detection", _smoke_aspect()),
        ("queries.decompose_tree", _smoke_decompose()),
        ("queries.ranked_queries", _smoke_rank()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]
