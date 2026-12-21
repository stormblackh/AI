"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.13: Hierarchical Document Tree Indexing (RAPTOR).

Pembangunan pohon ringkasan bertingkat ala RAPTOR tanpa embedding model:
chunk dokumen → klaster k-means murni (vektor TF, kemiripan kosinus,
k = aturan akar) → ringkasan ekstraktif TF-IDF per klaster → rekursif
sampai simpul akar tunggal. Kueri dilayani lewat penelusuran pohon
(traversal pilih-anak-terbaik) + peringkat daun global.

Isi modul:
- ``chunk_doc``: pemecah dokumen (paragraf → kalimat) dengan batas karakter.
- ``auto_k``: aturan k = sqrt(n) untuk jumlah klaster.
- ``RaptorTree``: bangun pohon (``build``), kueri (``query``) dengan skor
  kosinus terhadap vektor TF, dan ringkasan struktur (``summary``).

Murni-python (stdlib saja), deterministik (init k-means merata, tanpa RNG).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

__all__ = ["RaptorTree", "auto_k", "chunk_doc", "RaptorNode"]

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Chunking & aturan k
# ---------------------------------------------------------------------------
def chunk_doc(text: str, max_chars: int = 400) -> List[str]:
    """Pecah dokumen menjadi chunk ≤ ~``max_chars`` karakter.

    Strategi: pisah per paragraf; paragraf yang terlalu panjang dipecah
    lagi per kalimat lalu dikemas ulang mendekati batas karakter.

    Args:
        text: dokumen sumber.
        max_chars: target panjang maksimum per chunk (kalimat terakhir
            boleh melewatinya sedikit).

    Returns:
        List chunk (string); teks kosong → list kosong.
    """
    if not text.strip():
        return []
    chunk: List[str] = []

    def _pak(kalimat: List[str]) -> None:
        """Kemas kalimat menjadi chunk hingga batas panjang."""
        cur = ""
        for s in kalimat:
            if cur and len(cur) + 1 + len(s) > max_chars:
                chunk.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            chunk.append(cur)

    for para in re.split(r"\n\s*\n", text.strip()):
        if not para.strip():
            continue
        if len(para) <= max_chars:
            chunk.append(para.strip())
        else:
            _pak([s for s in _SENT_RE.split(para) if s.strip()])
    return chunk


def auto_k(n: int) -> int:
    """Aturan jumlah klaster k = sqrt(n), diklem [1, 8] dan ≤ n."""
    if n <= 1:
        return 1
    return max(1, min(8, n, int(math.sqrt(n))))


# ---------------------------------------------------------------------------
# Vektorisasi & k-means murni
# ---------------------------------------------------------------------------
def _tf(text: str) -> Dict[str, float]:
    """Vektor term-frequency ternormalisasi (L1) dari teks."""
    kata = _WORD_RE.findall(text.lower())
    if not kata:
        return {}
    n = len(kata)
    v: Dict[str, float] = {}
    for k in kata:
        v[k] = v.get(k, 0.0) + 1.0 / n
    return v


def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Kemiripan kosinus dua vektor sparse."""
    if not a or not b:
        return 0.0
    kecil, besar = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(val * besar.get(k, 0.0) for k, val in kecil.items())
    na = math.sqrt(sum(x * x for x in a.values()))
    nb = math.sqrt(sum(x * x for x in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _kmeans(vektors: List[Dict[str, float]], k: int,
            max_iter: int = 25) -> List[List[int]]:
    """K-means murni dengan kemiripan kosinus; init indeks merata.

    Returns:
        List klaster; tiap klaster = list indeks anggota (urut naik).
    """
    n = len(vektors)
    k = max(1, min(k, n))
    centroid_idx = sorted({(i * n) // k for i in range(k)})
    centroids = [dict(vektors[i]) for i in centroid_idx]
    label = [-1] * n
    for _ in range(max_iter):
        baru = [-1] * n
        for i, v in enumerate(vektors):
            skor = [(_cosine(v, c), -j) for j, c in enumerate(centroids)]
            baru[i] = max(skor)[1]
        if baru == label:
            break
        label = baru
        for j in range(len(centroids)):  # hitung ulang centroid klaster j
            anggota = [vektors[i] for i in range(n) if label[i] == j]
            if not anggota:
                continue  # klaster kosong: pertahankan centroid lama
            akum: Dict[str, float] = {}
            for v in anggota:
                for key, val in v.items():
                    akum[key] = akum.get(key, 0.0) + val
            norm = math.sqrt(sum(x * x for x in akum.values())) or 1.0
            centroids[j] = {key: x / norm for key, x in akum.items()}
    klaster: List[List[int]] = [[] for _ in centroids]
    for i, j in enumerate(label):
        klaster[j].append(i)
    return [kls for kls in klaster if kls]


# ---------------------------------------------------------------------------
# Ringkasan ekstraktif TF-IDF
# ---------------------------------------------------------------------------
def _summarize(texts: List[str], max_sentences: int = 2) -> str:
    """Ringkasan ekstraktif: kalimat ber-TF-IDF tertinggi, urut asal."""
    kalimat: List[Tuple[int, str]] = []
    for t in texts:
        for s in _SENT_RE.split(t):
            if s.strip():
                kalimat.append((len(kalimat), s.strip()))
    if len(kalimat) <= max_sentences:
        return " ".join(s for _, s in kalimat)
    df: Dict[str, int] = {}
    docs = [_tf(t) for t in texts]
    for d in docs:
        for key in d:
            df[key] = df.get(key, 0) + 1
    n_doc = len(texts)
    skor_kalimat: List[Tuple[float, int, str]] = []
    for pos, s in kalimat:
        v = _tf(s)
        total = 0.0
        for key, tf_val in v.items():
            idf = math.log((n_doc + 1) / (df.get(key, 0) + 1)) + 1.0
            total += tf_val * idf
        skor_kalimat.append((total, pos, s))
    terpilih = sorted(skor_kalimat, key=lambda x: (-x[0], x[1]))[:max_sentences]
    return " ".join(s for _, _, s in sorted(terpilih, key=lambda x: x[1]))


# ---------------------------------------------------------------------------
# Pohon RAPTOR
# ---------------------------------------------------------------------------
@dataclass
class RaptorNode:
    """Simpul pohon RAPTOR: teks (chunk asli atau ringkasan klaster)."""
    text: str
    level: int
    children: List["RaptorNode"] = field(default_factory=list)
    indices: List[int] = field(default_factory=list)  # chunk asal (daun)


class RaptorTree:
    """Pohon ringkasan bertingkat dengan k-means kosinus + TF-IDF.

    ``build`` menyusun level 0 (chunk) hingga akar; ``query`` menelusuri
    pohon dari akar (selalu pilih anak paling mirip) sekaligus memeringkat
    semua daun secara global berdasarkan kosinus terhadap kueri.
    """

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences
        self.leaves: List[RaptorNode] = []
        self.levels: List[List[RaptorNode]] = []
        self.root: RaptorNode | None = None

    def build(self, chunks: List[str]) -> "RaptorTree":
        """Bangun pohon dari list chunk (self, untuk chaining)."""
        self.leaves = [RaptorNode(t, 0, indices=[i]) for i, t in enumerate(chunks)]
        level = list(self.leaves)
        self.levels = [level]
        while len(level) > 1:
            k = auto_k(len(level))
            klaster = _kmeans([_tf(n.text) for n in level], k)
            ortu: List[RaptorNode] = []
            for anggota in klaster:
                if not anggota:
                    continue
                anak = [level[i] for i in anggota]
                teks = _summarize([a.text for a in anak], self.max_sentences)
                indeks = sorted({ix for a in anak for ix in a.indices})
                ortu.append(RaptorNode(teks, level[0].level + 1,
                                       children=anak, indices=indeks))
            if len(ortu) >= len(level):  # jaring pengaman: paksa jadi satu
                teks = _summarize([n.text for n in level], self.max_sentences)
                ortu = [RaptorNode(teks, level[0].level + 1, children=list(level),
                                   indices=sorted({ix for n in level
                                                   for ix in n.indices}))]
            level = ortu
            self.levels.append(level)
        self.root = level[0] if level else None
        return self

    def query(self, q: str, top_k: int = 3) -> List[Dict[str, object]]:
        """Kueri pohon: traversal akar→daun + peringkat daun global.

        Returns:
            List ``{"text", "score", "index", "via_traversal"}`` untuk
            ``top_k`` daun teratas (skor kosinus, urut menurun).
        """
        if not self.leaves or self.root is None:
            return []
        qv = _tf(q)

        def skor(n: RaptorNode) -> float:
            return _cosine(qv, _tf(n.text))

        node = self.root  # traversal: turun lewat anak paling mirip
        while node.children:
            node = max(node.children, key=skor)
        daun_traversal = node
        peringkat = sorted(
            ((skor(l), i, l) for i, l in enumerate(self.leaves)),
            key=lambda x: (-x[0], x[1]))
        return [{"text": l.text, "score": round(s, 4), "index": i,
                 "via_traversal": l is daun_traversal}
                for s, i, l in peringkat[:top_k]]

    def summary(self) -> Dict[str, object]:
        """Ringkasan struktur pohon (kedalaman, isi per level)."""
        return {"depth": len(self.levels) - 1,
                "levels": [len(lv) for lv in self.levels],
                "leaves": len(self.leaves),
                "root_chars": len(self.root.text) if self.root else 0,
                "total_chars": sum(len(l.text) for l in self.leaves)}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def _korpus() -> List[str]:
    """Korpus 4 topik × 4 chunk dengan kosakata topik yang khas."""
    topik = [
        ("robot", ["lengan robot", "aktuator", "presisi", "otomasi sel produksi"]),
        ("anggaran", ["anggaran triwulan", "arus kas", "laba", "proyeksi keuangan"]),
        ("pelatihan", ["pelatihan karyawan", "kurikulum kursus", "sertifikasi",
                       "evaluasi belajar"]),
        ("server", ["server fisik", "kapasitas disk", "latensi jaringan",
                    "infrastruktur pusat data"]),
    ]
    chunks: List[str] = []
    for nama, frasa in topik:
        for j in range(4):
            f = frasa[j % len(frasa)]
            f2 = frasa[(j + 1) % len(frasa)]
            chunks.append(
                f"Laporan {nama} bagian {j}: {f} mengalami peningkatan 10{j}%. "
                f"Tim menilai {f2} perlu perhatian khusus tahun ini.")
    return chunks


def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    # --- chunk_doc: paragraf & kemasan kalimat ---
    dok = ("\n\n".join(
        f"Paragraf {i}. " + "Kalimat panjang tentang topik. " * 12
        for i in range(3)))
    chunks = chunk_doc(dok, max_chars=200)
    ok = (len(chunks) >= 6 and all(len(c) < 320 for c in chunks)
          and chunks[0].startswith("Paragraf 0"))
    hasil.append(("raptor.chunk_doc", ok,
                  f"{len(chunks)} chunk, terpanjang {max(len(c) for c in chunks)}"))
    ok = chunk_doc("") == [] and chunk_doc("satu kalimat pendek.") == [
        "satu kalimat pendek."]
    hasil.append(("raptor.chunk_tepi", ok, "teks kosong & tunggal aman"))

    # --- auto_k: aturan sqrt ---
    ok = (auto_k(1) == 1 and auto_k(2) == 1 and auto_k(4) == 2
          and auto_k(16) == 4 and auto_k(64) == 8 and auto_k(100) == 8)
    hasil.append(("raptor.auto_k", ok,
                  f"k(4)={auto_k(4)}, k(16)={auto_k(16)}, k(64)={auto_k(64)}"))

    # --- build: pohon bertingkat deterministik ---
    pohon = RaptorTree().build(_korpus())
    ringkas = pohon.summary()
    ok = (ringkas["leaves"] == 16 and ringkas["depth"] >= 2
          and ringkas["levels"][0] == 16 and ringkas["levels"][-1] == 1
          and ringkas["root_chars"] < ringkas["total_chars"])
    hasil.append(("raptor.build", ok,
                  f"level={ringkas['levels']}, akar {ringkas['root_chars']} "
                  f"karakter < total {ringkas['total_chars']}"))
    ok = pohon.root is not None and pohon.root.level == ringkas["depth"] \
        and all(c.level == c.level for c in pohon.root.children)
    hasil.append(("raptor.struktur", ok,
                  f"akar level {pohon.root.level}, "
                  f"{len(pohon.root.children)} anak"))

    # --- query: traversal + peringkat daun ---
    res = pohon.query("lengan robot presisi untuk otomasi sel produksi", top_k=3)
    ok = (len(res) == 3 and res[0]["score"] > 0.2
          and "robot" in str(res[0]["text"]).lower()
          and any(r["via_traversal"] for r in res))
    hasil.append(("raptor.query_robot", ok,
                  f"top skor={res[0]['score']}, via_traversal="
                  f"{[r['via_traversal'] for r in res]}"))
    res2 = pohon.query("anggaran dan arus kas triwulan", top_k=2)
    ok = "anggaran" in str(res2[0]["text"]).lower() and res2[0]["score"] > 0.2
    hasil.append(("raptor.query_anggaran", ok,
                  f"top skor={res2[0]['score']}, indeks={res2[0]['index']}"))

    # determinisme: build ulang menghasilkan struktur identik
    pohon2 = RaptorTree().build(_korpus())
    ok = pohon2.summary()["levels"] == ringkas["levels"] and \
        pohon2.root.text == pohon.root.text
    hasil.append(("raptor.deterministik", ok,
                  f"ringkasan akar identik: {pohon2.root.text[:48]!r}..."))
    return hasil
