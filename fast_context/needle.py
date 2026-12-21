"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.9: Selective Needle-in-a-Haystack Retrieval.

Sebelum konteks raksasa dikirim ke model berjendela besar, ambil hanya
blok yang benar-benar relevan: BM25 murni (k1, b klasik) + boost entitas
berkapital & tanggal, plus paket konteks berprovenansi (offset asal) dan
verifikasi jawaban terhadap konteks (groundedness).

Isi modul:
- ``chunk_text``: pemotong jerami dengan offset karakter + overlap.
- ``BM25Index``: indeks BM25 murni-python; ``search`` → top-k chunk +
  skor; ``retrieve`` → paket konteks dengan provenance offset.
- ``verify_answer``: cakupan istilah jawaban terhadap konteks →
  grounded/missing terms (anti-halusinasi pasca-retrieval).

Murni-python (stdlib saja), deterministik, tanpa jaringan.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple, Union

__all__ = ["BM25Index", "chunk_text", "verify_answer"]

_WORD_RE = re.compile(r"[a-z0-9]+")
_DATE_RE = re.compile(r"\b\d{4}\b|\b\d{1,2}[-/]\d{1,2}([-/]\d{2,4})?\b")
_CAP_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]*\b")
# stopword ringan: istilah ini tak pernah dianggap "bukti" jawaban
_STOP = frozenset("""
yang dan di ke dari untuk dengan adalah itu ini akan atau juga tidak dalam
oleh sebagai telah bisa harus ada lebih dilakukan menggunakan baik siap
the a an of to in for on with is are was and or but that this it as at by
""".split())


def _tokenize(text: str) -> List[str]:
    """Tokenisasi sederhana: kata alfanumerik lowercase."""
    return _WORD_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# Pemotongan jerami
# ---------------------------------------------------------------------------
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> List[Dict[str, object]]:
    """Potong teks panjang menjadi chunk ber-offset dengan overlap.

    Args:
        text: teks jerami sumber.
        size: target panjang maksimum per chunk (karakter).
        overlap: jumlah karakter tumpang-tindih antar chunk.

    Returns:
        List ``{"text", "start", "end"}``; ``start``/``end`` adalah offset
        karakter pada teks asal (provenance).
    """
    chunks: List[Dict[str, object]] = []
    n = len(text)
    mulai = 0
    while mulai < n:
        target = mulai + size
        if target >= n:
            akhir = n
        else:
            kandidat = max(text.rfind(". ", mulai, target),
                           text.rfind("\n", mulai, target),
                           text.rfind("! ", mulai, target))
            if kandidat > mulai + size // 2:  # batas kalimat wajar
                akhir = kandidat + 1
            else:
                akhir = target
        potongan = text[mulai:akhir].strip()
        if potongan:
            chunks.append({"text": potongan, "start": mulai, "end": akhir})
        if akhir >= n:
            break
        mulai = max(akhir - overlap, mulai + 1)  # maju + overlap
    return chunks


# ---------------------------------------------------------------------------
# Indeks BM25
# ---------------------------------------------------------------------------
class BM25Index:
    """Indeks BM25 murni (Okapi) dengan boost entitas & tanggal.

    Skor: ``idf(q) * f(q,D)*(k1+1) / (f + k1*(1-b+b*|D|/avgdl))``; istilah
    kueri berkapital (entitas) dan komponen tanggal dikalikan boost.
    """

    def __init__(self, chunks: List[Union[str, Dict[str, object]]],
                 k1: float = 1.5, b: float = 0.75) -> None:
        """Bangun indeks dari list chunk (string atau dict ber-"text")."""
        self.k1, self.b = k1, b
        self.docs: List[Dict[str, object]] = []
        for i, c in enumerate(chunks):
            if isinstance(c, str):
                self.docs.append({"text": c, "start": None, "end": None})
            else:
                self.docs.append({"text": c.get("text", ""), "start": c.get("start"),
                                  "end": c.get("end")})
        self._tf: List[Dict[str, int]] = []
        self._df: Dict[str, int] = {}
        for d in self.docs:
            kata = _tokenize(str(d["text"]))
            tf: Dict[str, int] = {}
            for k in kata:
                tf[k] = tf.get(k, 0) + 1
            self._tf.append(tf)
            for k in tf:
                self._df[k] = self._df.get(k, 0) + 1
        panjang = [sum(tf.values()) for tf in self._tf]
        self.avgdl = (sum(panjang) / len(panjang)) if panjang else 1.0

    def _idf(self, term: str) -> float:
        """IDF Okapi: ln(1 + (N - df + 0.5)/(df + 0.5))."""
        n = len(self.docs)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _boosts(self, query: str) -> Dict[str, float]:
        """Faktor boost per istilah kueri: entitas kapital & tanggal."""
        boost: Dict[str, float] = {}
        for m in _CAP_RE.finditer(query):  # entitas: PT, Nusantara, KS-2024
            boost[m.group(0).lower()] = 1.5
        for m in _DATE_RE.finditer(query):  # tanggal: 2024, 14/03/2024
            for t in _tokenize(m.group(0)):
                boost[t] = 1.3
        return boost

    def score(self, query: str, use_boost: bool = True) -> List[float]:
        """Skor BM25 tiap chunk untuk satu kueri (tanpa pengurutan)."""
        boost = self._boosts(query) if use_boost else {}
        skor = [0.0] * len(self.docs)
        for term in set(_tokenize(query)):
            f_boost = boost.get(term, 1.0)
            idf = self._idf(term)
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                dl = sum(tf.values())
                penyebut = f + self.k1 * (1.0 - self.b
                                          + self.b * dl / max(1e-9, self.avgdl))
                skor[i] += f_boost * idf * f * (self.k1 + 1.0) / penyebut
        return skor

    def search(self, query: str, top_k: int = 5,
               use_boost: bool = True) -> List[Dict[str, object]]:
        """Cari top-k chunk paling relevan + skor.

        Returns:
            List ``{"chunk_index", "score", "text", "start", "end"}``
            terurut skor menurun (indeks naik sebagai tie-break).
        """
        skor = self.score(query, use_boost=use_boost)
        urut = sorted(range(len(skor)), key=lambda i: (-skor[i], i))
        return [{"chunk_index": i, "score": round(skor[i], 4),
                 "text": self.docs[i]["text"], "start": self.docs[i]["start"],
                 "end": self.docs[i]["end"]}
                for i in urut[:top_k] if skor[i] > 0]

    def retrieve(self, query: str, top_k: int = 4) -> Dict[str, object]:
        """Paket konteks siap-inject: teks gabungan + provenance offset."""
        hasil = self.search(query, top_k=top_k)
        konteks = "\n---\n".join(
            f"[{h['chunk_index']}] {h['text']}" for h in hasil)
        return {"query": query, "context": konteks, "n_chunks": len(hasil),
                "total_chunks": len(self.docs),
                "provenance": [{"index": h["chunk_index"], "start": h["start"],
                                "end": h["end"], "score": h["score"]}
                               for h in hasil]}


# ---------------------------------------------------------------------------
# Verifikasi jawaban (groundedness)
# ---------------------------------------------------------------------------
def verify_answer(answer: str, context: Union[str, Dict[str, object]],
                  min_coverage: float = 0.6) -> Dict[str, object]:
    """Cek apakah istilah penting jawaban berasal dari konteks.

    Args:
        answer: jawaban yang akan divalidasi.
        context: teks konteks, atau paket hasil ``retrieve``.
        min_coverage: ambang cakupan istilah agar dianggap grounded.

    Returns:
        Dict ``{"grounded", "coverage", "missing_terms", "n_terms"}``.
    """
    if isinstance(context, dict):
        context = str(context.get("context", ""))
    istilah = {t for t in _tokenize(answer)
               if len(t) > 3 and t not in _STOP}
    if not istilah:
        return {"grounded": True, "coverage": 1.0, "missing_terms": [],
                "n_terms": 0}
    kata_konteks = set(_tokenize(context))
    hilang = sorted(t for t in istilah if t not in kata_konteks)
    cakupan = 1.0 - len(hilang) / len(istilah)
    return {"grounded": cakupan >= min_coverage,
            "coverage": round(cakupan, 3),
            "missing_terms": hilang, "n_terms": len(istilah)}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
_JERAMI = (
    "Nomor kontrak KS-2024-118 ditandatangani pada 14 Maret 2024 oleh "
    "PT Nusantara Robotik senilai Rp 12,5 miliar untuk pengadaan sel robot "
    "presisi. Garansi unit selama 24 bulan. ",
    "Program pelatihan operator robot dimulai bulan depan di pabrik Bandung. "
    "Karyawan belajar kalibrasi aktuator, pembacaan sensor presisi, dan "
    "prosedur keselamatan sel produksi selama dua pekan. ",
    "Pemeliharaan server pusat data dijadwalkan tiap akhir pekan. Kapasitas "
    "disk diperluas menjadi 40 TB dan latensi jaringan internal diturunkan "
    "menjadi 2 ms. ",
    "Anggaran triwulan ketiga difokuskan pada riset baterai. Proyeksi arus "
    "kas positif sebesar 8 persen dengan laba bersih naik tipis. ",
)


def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    jerami = "".join(_JERAMI)

    # --- chunk_text: offset + overlap ---
    chunks = chunk_text(jerami, size=220, overlap=50)
    ok = (len(chunks) >= 3
          and all(c["start"] < c["end"] for c in chunks)
          and all(chunks[i + 1]["start"] < chunks[i]["end"]
                  for i in range(len(chunks) - 1))  # overlap nyata
          and all(len(str(c["text"])) <= 260 for c in chunks))
    hasil.append(("needle.chunk_overlap", ok,
                  f"{len(chunks)} chunk, overlap antar-offset nyata"))
    ok = all(jerami[int(c["start"]):int(c["end"])].strip() == str(c["text"])
             for c in chunks)  # provenance akurat: offset merekonstruksi teks
    ok = ok and chunk_text("pendek.") == [
        {"text": "pendek.", "start": 0, "end": 7}]
    hasil.append(("needle.chunk_provenance", ok,
                  f"chunk[0] offset {chunks[0]['start']}..{chunks[0]['end']}"))

    # --- BM25: needle ditemukan di antara jerami ---
    idx = BM25Index(chunks)
    res = idx.search("kontrak PT Nusantara Robotik", top_k=2)
    ok = (bool(res) and "kontrak" in str(res[0]["text"]).lower()
          and res[0]["chunk_index"] == 0
          and (len(res) == 1 or res[0]["score"] > res[1]["score"]))
    hasil.append(("needle.bm25_top1", ok,
                  f"chunk {res[0]['chunk_index']} skor {res[0]['score']} "
                  f"(dari {len(res)} kandidat ber-skor)"))

    res2 = idx.search("latensi jaringan dan kapasitas disk", top_k=1)
    ok = "server" in str(res2[0]["text"]).lower() or \
        "latensi" in str(res2[0]["text"]).lower()
    hasil.append(("needle.bm25_topik_lain", ok,
                  f"chunk {res2[0]['chunk_index']} skor {res2[0]['score']}"))

    # boost entitas + tanggal menaikkan skor needle
    dgn = idx.score("kontrak PT Nusantara Robotik 2024", use_boost=True)[0]
    tnp = idx.score("kontrak PT Nusantara Robotik 2024", use_boost=False)[0]
    ok = dgn >= tnp and dgn > 0.0
    hasil.append(("needle.boost_entitas", ok,
                  f"dengan boost {dgn:.3f} ≥ tanpa boost {tnp:.3f}"))

    # --- paket konteks berprovenansi ---
    paket = idx.retrieve("pelatihan operator robot kalibrasi", top_k=2)
    ok = (paket["n_chunks"] == 2 and len(paket["provenance"]) == 2
          and all(f"[{p['index']}]" in str(paket["context"])
                  for p in paket["provenance"])
          and all("score" in p and "start" in p for p in paket["provenance"]))
    hasil.append(("needle.paket_konteks", ok,
                  f"{paket['n_chunks']} chunk (indeks "
                  f"{[p['index'] for p in paket['provenance']]}), provenance lengkap"))

    # --- verifikasi jawaban (groundedness) ---
    v1 = verify_answer("Kontrak ditandatangani oleh PT Nusantara Robotik "
                       "senilai Rp 12,5 miliar.",
                       str(idx.docs[0]["text"]))
    ok = v1["grounded"] and v1["coverage"] >= 0.8 and not v1["missing_terms"]
    hasil.append(("needle.grounded", ok,
                  f"cakupan {v1['coverage']}, hilang={v1['missing_terms']}"))
    v2 = verify_answer("Migrasi dilakukan dengan Kubernetes dan GraphQL "
                       "di cluster managed.",
                       str(idx.docs[0]["text"]))
    ok = (not v2["grounded"] and v2["coverage"] < 0.4
          and {"kubernetes", "graphql", "managed"} <= set(v2["missing_terms"]))
    hasil.append(("needle.halusinasi_terdeteksi", ok,
                  f"cakupan {v2['coverage']}, hilang={v2['missing_terms'][:3]}"))
    v3 = verify_answer("Oke, siap.", str(idx.docs[0]["text"]))
    ok = v3["grounded"] and v3["n_terms"] == 0
    hasil.append(("needle.jawaban_kosong", ok,
                  f"n_terms={v3['n_terms']} (tanpa istilah bukti)"))
    return hasil
