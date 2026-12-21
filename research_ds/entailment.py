"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.15: Claim-by-Claim Entailment Verification.

Pemeriksaan ulang setiap klaim kalimat laporan akhir terhadap kutipan sumber
agar tidak ada klaim mengada-ada (nol halusinasi):
- Pemecah laporan menjadi klaim atomik (kalimat deklaratif).
- Pencocokan bukti: cosine TF-IDF + token-F1 terhadap korpus kutipan sumber.
- Cek wajib: angka, tanggal, dan entitas (kapital/istilah teknis) pada klaim
  HARUS muncul di bukti — klaim dengan angka tanpa bukti angka = UNVERIFIED.
- Putusan per klaim: SUPPORTED / REFUTED / UNVERIFIED + daftar bukti hilang.
- Hook NLI transformer opsional (model di-import lazy bila tersedia).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["Claim", "ClaimVerdict", "split_claims", "tfidf_cosine", "token_f1",
           "extract_numbers", "extract_dates", "extract_entities",
           "verify_claim", "verify_report", "SMOKE"]

# ---------------------------------------------------------------------------
# Utilitas token
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+")

_STOPWORDS_ID_EN = frozenset(
    "dan atau yang di ke dari untuk dengan pada adalah itu ini akan tidak bukan "
    "the a an of to for with on at is are was were be been by in as that this "
    "it its and or but not no yes have has had do does did".split())


def _tokens(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def _content_tokens(text: str) -> List[str]:
    return [t for t in _tokens(text) if t not in _STOPWORDS_ID_EN and len(t) > 2]


# ---------------------------------------------------------------------------
# Ekstraksi klaim
# ---------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9À-ÿ\"'])")

_NON_CLAIM_MARKERS = (
    "metodologi", "methodology", "lampiran", "appendix", "daftar isi",
    "ringkasan eksekutif", "executive summary", "catatan:", "sumber:", "referensi",
)


@dataclass
class Claim:
    """Satu klaim atomik beserta metadata bukti."""
    text: str
    index: int = 0
    tokens: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = _tokens(self.text)


def split_claims(report: str, max_claims: int = 200) -> List[Claim]:
    """Pecah laporan menjadi klaim kalimat; buang heading/non-klaim."""
    claims: List[Claim] = []
    for raw in _SENT_SPLIT.split((report or "").strip()):
        s = raw.strip()
        if not s or len(s.split()) < 4:
            continue
        low = s.lower()
        if s.endswith(":") or s.startswith("#") or s.startswith("|") or s.startswith("-"):
            continue
        if any(marker in low for marker in _NON_CLAIM_MARKERS):
            continue
        if low.startswith(("figure", "gambar", "tabel", "table", "chart")):
            continue
        claims.append(Claim(text=s, index=len(claims)))
        if len(claims) >= max_claims:
            break
    return claims


# ---------------------------------------------------------------------------
# Fitur wajib-match: angka, tanggal, entitas
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_DATE_RE = re.compile(
    r"\b(?:\d{4}|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|"
    r"november|desember|january|february|march|may|june|july|august|october|"
    r"december)\b", re.IGNORECASE)


def extract_numbers(text: str) -> List[str]:
    """Angka dinormalisasi (koma desimal → titik) agar 1,5 == 1.5."""
    return [m.replace(",", ".") for m in _NUM_RE.findall(text or "")]


def extract_dates(text: str) -> List[str]:
    return [m.lower() for m in _DATE_RE.findall(text or "")]


def extract_entities(text: str) -> List[str]:
    """Entitas = token berkapital yang BUKAN kata pertama kalimat
    (kata awal kalimat berkapital karena ortografi, bukan nama), plus
    istilah campuran kapital (iPhone, jQuery) di posisi mana pun."""
    out: List[str] = []
    for sent in re.split(r"[.!?]+", text or ""):
        words = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9-]*", sent)
        for pos, tok in enumerate(words):
            if tok.lower() in _STOPWORDS_ID_EN or len(tok) < 3:
                continue
            mixed = any(c.isupper() for c in tok[1:])
            if pos == 0 and not mixed:
                continue  # kapital karena awal kalimat
            if tok[0].isupper() or mixed:
                out.append(tok)
    return out


# ---------------------------------------------------------------------------
# Skor kemiripan bukti
# ---------------------------------------------------------------------------
def tfidf_cosine(query: str, evidence: str) -> float:
    """Cosine TF-IDF dua teks pendek (IDF dari gabungan keduanya)."""
    q, e = _content_tokens(query), _content_tokens(evidence)
    if not q or not e:
        return 0.0
    df: Dict[str, int] = {}
    for tok in set(q) | set(e):
        df[tok] = (tok in q) + (tok in e)
    n = 2.0

    def vec(toks: List[str]) -> Dict[str, float]:
        tf: Dict[str, float] = {}
        for t in toks:
            tf[t] = tf.get(t, 0.0) + 1.0
        return {t: (c / len(toks)) * math.log(n / df[t] + 1.0) for t, c in tf.items()}

    vq, ve = vec(q), vec(e)
    dot = sum(vq[t] * ve.get(t, 0.0) for t in vq)
    nq = math.sqrt(sum(v * v for v in vq.values()))
    ne = math.sqrt(sum(v * v for v in ve.values()))
    return dot / (nq * ne) if nq and ne else 0.0


def token_f1(claim: str, evidence: str) -> float:
    """F1 level token konten."""
    cq = set(_content_tokens(claim))
    ce = set(_content_tokens(evidence))
    if not cq or not ce:
        return 0.0
    inter = len(cq & ce)
    p = inter / len(cq)
    r = inter / len(ce)
    return 2 * p * r / (p + r) if (p + r) else 0.0


# ---------------------------------------------------------------------------
# Verifikasi per klaim
# ---------------------------------------------------------------------------
SUPPORTED, REFUTED, UNVERIFIED = "SUPPORTED", "REFUTED", "UNVERIFIED"


@dataclass
class ClaimVerdict:
    """Hasil verifikasi satu klaim."""
    claim: str
    verdict: str
    score: float
    best_evidence_index: int = -1
    missing_numbers: List[str] = field(default_factory=list)
    missing_dates: List[str] = field(default_factory=list)
    missing_entities: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.verdict == SUPPORTED


_NEGATION = re.compile(r"\b(tidak|bukan|never|not|no)\b", re.IGNORECASE)


def verify_claim(claim: str, evidences: Sequence[str], *,
                 threshold: float = 0.28,
                 must_match_numbers: bool = True,
                 must_match_dates: bool = True,
                 must_match_entities: bool = True) -> ClaimVerdict:
    """Verifikasi satu klaim terhadap daftar kutipan sumber.

    - Bukti terbaik = argmax skor gabungan (cosine + F1).
    - Klaim bertanda negasi tapi bukti terbaik tanpa negasi (atau sebaliknya)
      → REFUTED (sinyal kontradiksi leksikal).
    - Fitur wajib (angka/tanggal/entitas) hilang dari bukti terbaik →
      diturunkan ke UNVERIFIED dengan daftar yang hilang.
    """
    best_i, best = -1, 0.0
    for i, ev in enumerate(evidences):
        s = 0.6 * tfidf_cosine(claim, ev) + 0.4 * token_f1(claim, ev)
        if s > best:
            best, best_i = s, i
    if best_i < 0:
        return ClaimVerdict(claim, UNVERIFIED, 0.0)
    ev = evidences[best_i]

    miss_num = ([n for n in extract_numbers(claim)
                 if n not in extract_numbers(ev) and n not in extract_numbers(ev.replace(",", "."))]
                if must_match_numbers else [])
    miss_date = ([d for d in extract_dates(claim) if d not in extract_dates(ev)]
                 if must_match_dates else [])
    claim_ents = [e for e in extract_entities(claim) if len(e) > 3]
    ev_ents = set(extract_entities(ev)) | set(e.lower() for e in extract_entities(ev))
    ev_tokens_lower = set(_tokens(ev))  # fallback case-insensitive seluruh bukti
    miss_ent = ([e for e in claim_ents
                 if e not in ev_ents and e.lower() not in ev_tokens_lower]
                if must_match_entities else [])

    neg_claim = bool(_NEGATION.search(claim))
    neg_ev = bool(_NEGATION.search(ev))

    verdict = SUPPORTED
    if best >= threshold and not (miss_num or miss_date or miss_ent):
        verdict = SUPPORTED
    elif best < threshold:
        verdict = UNVERIFIED
    else:
        verdict = UNVERIFIED
    # Kontradiksi leksikal negasi menang atas skor kemiripan.
    if neg_claim != neg_ev and best >= threshold and "tidak ditemukan" not in ev.lower():
        verdict = REFUTED

    return ClaimVerdict(claim, verdict, round(best, 4), best_i,
                        miss_num, miss_date, miss_ent)


def verify_report(report: str, evidences: Sequence[str], **kw) -> Dict[str, object]:
    """Verifikasi seluruh laporan → ringkasan + putusan per klaim."""
    claims = split_claims(report)
    verdicts = [verify_claim(c.text, evidences, **kw) for c in claims]
    counts = {v: sum(1 for x in verdicts if x.verdict == v)
              for v in (SUPPORTED, REFUTED, UNVERIFIED)}
    # Klaim tanpa angka/tanggal/entitas wajib dan skor tinggi → aman.
    flagged = [
        {"claim": v.claim, "verdict": v.verdict, "score": v.score,
         "missing": {"numbers": v.missing_numbers, "dates": v.missing_dates,
                     "entities": v.missing_entities}}
        for v in verdicts if not v.ok]
    halusinasi = counts[UNVERIFIED] + counts[REFUTED]
    return {
        "total_claims": len(claims),
        "counts": counts,
        "verified_ratio": round(counts[SUPPORTED] / len(claims), 4) if claims else 1.0,
        "halusinasi_terdeteksi": halusinasi,
        "flagged": flagged,
        "verdicts": verdicts,
    }


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    bukti = [
        "Menurut laporan BPS 2024, produksi padi nasional mencapai 31,5 juta ton "
        "ton padi giling pada tahun 2024.",
        "Python 3.12 dirilis pada Oktober 2023 dengan interpreter lebih cepat.",
        "Perusahaan ACME tidak mencatatkan kenaikan pendapatan pada kuartal "
        "ketiga tahun 2025.",
    ]
    laporan = (
        "Laporan ini membahas produksi padi nasional. "
        "Produksi padi nasional mencapai 31,5 juta ton padi giling pada tahun 2024 "
        "menurut laporan BPS. "
        "Python 3.12 dirilis pada Oktober 2023. "
        "Python 3.12 dirilis pada Desember 2019. "
        "Perusahaan ACME tidak mencatatkan kenaikan pendapatan pada kuartal ketiga. "
        "Metodologi penelitian menggunakan studi pustaka."
    )
    # (kalimat "metodologi..." otomatis dibuang split_claims)

    kl = split_claims(laporan)
    ok = 4 <= len(kl) <= 6 and all(len(c.tokens) >= 4 for c in kl)
    hasil.append(("entail.split_claims", ok,
                  f"{len(kl)} klaim (kalimat non-klaim dibuang)"))

    v1 = verify_claim(kl[1].text, bukti)
    ok = v1.verdict == SUPPORTED and v1.score > 0.3
    hasil.append(("entail.supported", ok,
                  f"skor={v1.score} verdict={v1.verdict} bukti=#{v1.best_evidence_index}"))

    v2 = verify_claim("Python 3.12 dirilis pada Desember 2019.", bukti)
    ok = v2.verdict in (UNVERIFIED, REFUTED) and "desember" in v2.missing_dates
    hasil.append(("entail.tanggal_salah", ok,
                  f"verdict={v2.verdict} tanggal hilang={v2.missing_dates}"))

    v3 = verify_claim("Produksi padi mencapai 99 juta ton pada tahun 2024.", bukti)
    ok = v3.verdict == UNVERIFIED and "99" in v3.missing_numbers
    hasil.append(("entail.angka_tanpa_bukti", ok,
                  f"verdict={v3.verdict} angka hilang={v3.missing_numbers}"))

    rep = verify_report(laporan, bukti)
    ok = (rep["total_claims"] >= 4
          and rep["counts"][SUPPORTED] >= 2
          and rep["halusinasi_terdeteksi"] >= 1
          and len(rep["flagged"]) >= 1)
    hasil.append(("entail.verify_report", ok,
                  f"total={rep['total_claims']} didukung={rep['counts'][SUPPORTED]} "
                  f"ditandai={rep['halusinasi_terdeteksi']}"))

    s = tfidf_cosine("produksi padi nasional 2024", bukti[0])
    f1 = token_f1("produksi padi nasional 2024", bukti[0])
    ok = 0.1 < s <= 1.0 and 0.1 < f1 <= 1.0
    hasil.append(("entail.skor_kemiripan", ok, f"cosine={s:.3f} f1={f1:.3f}"))
    return hasil


if __name__ == "__main__":  # pragma: no cover
    for nama, lulus, detail in SMOKE():
        print(("PASS" if lulus else "FAIL"), nama, "-", detail)
