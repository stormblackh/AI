"""
Rencana Upgrade — Aspek 2 (Reasoning & Planning),
Teknik 2.15: Uncertainty Calibration & Confidence Scoring

Kalibrasi ketidakpastian jawaban:
- claim splitter: pecah jawaban menjadi klaim-klaim (kalimat/bullet),
- fitur kepercayaan per klaim: spesifisitas, keberadaan angka,
  kata hedge (mungkin/kemungkinan), penanda sumber,
- skor kalibrasi 0..1 via tabel pemetaan fitur,
- laporan confidence: klaim di bawah ambang ditandai "perlu riset tambahan",
- parser probabilitas verbal: "sangat mungkin/90%/diragukan" → numerik.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = ["Claim", "split_claims", "claim_confidence", "confidence_report",
           "parse_verbalized_probability", "ConfidenceReport"]


# kata hedge menurunkan kepercayaan (Indonesia + Inggris)
_HEDGE_WORDS = re.compile(
    r"(?i)\b(mungkin|mungkin saja|kemungkinan|sepertinya|kira-kira|sekitar|"
    r"kurang lebih|agak|mungkin besar|biasanya|sering kali|kadang|"
    r"might|maybe|perhaps|probably|possibly|roughly|approximately|"
    r"i think|seems|appears)\b")
# penanda sumber menaikkan kepercayaan
_SOURCE_MARKERS = re.compile(
    r"(?i)(menurut (data|riset|laporan|dokumen|sumber|studi)|berdasarkan|"
    r"sesuai (dokumen|data|laporan)|\[\d+\]|sumber:|according to|per (the )?docs?)")
# klaim kuantitatif
_NUMBER = re.compile(r"\d+([.,]\d+)?%?")
# kata spesifik yang menaikkan spesifisitas (nama/entitas/versi/tanggal)
_SPECIFIC = re.compile(r"\b(v?\d+\.\d+|[A-Z][a-z]+[A-Z]\w*|\d{4}|#[A-Za-z0-9_-]+)\b")


@dataclass
class Claim:
    """Satu klaim hasil splitting beserta skornya."""
    text: str
    confidence: float = 0.0
    features: Dict[str, object] = field(default_factory=dict)
    needs_research: bool = False


def split_claims(answer: str) -> List[str]:
    """
    Pecah jawaban menjadi klaim: item bullet/daftar bernomor (digit atau
    huruf: "1.", "a)", "-") dulu, lalu pecah per kalimat (pemisah . ! ? ;
    dengan pengaman tanda desimal/versi).
    """
    if not answer.strip():
        return []
    claims: List[str] = []
    # bullet/numbered list item adalah klaim tersendiri
    for line in answer.splitlines():
        line = line.strip().lstrip("-*•").strip()
        m = re.match(r"^(\d+|[a-zA-Z])[.)]\s+(.+)$", line)
        if m:
            line = m.group(2)
        if not line:
            continue
        # lindungi angka desimal & versi agar tak terpotong
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", line)
        for sent in re.split(r"(?<=[.!?;])\s+", protected):
            sent = sent.replace("<DOT>", ".").strip()
            if sent:
                claims.append(sent)
    return claims


def claim_confidence(claim: str) -> Claim:
    """
    Skor kepercayaan 0..1 untuk satu klaim via tabel pemetaan fitur:
    mulai 0.5 (netral), + penanda sumber, + angka, + spesifisitas,
    − hedge, − klaim superlatif tanpa angka.
    """
    c = Claim(text=claim)
    score = 0.5
    feats: Dict[str, object] = {}

    has_source = bool(_SOURCE_MARKERS.search(claim))
    if has_source:
        score += 0.2
    feats["has_source"] = has_source

    n_numbers = len(_NUMBER.findall(claim))
    feats["numbers"] = n_numbers
    if n_numbers:
        score += min(0.15, 0.05 * n_numbers)

    n_specific = len(_SPECIFIC.findall(claim))
    feats["specificity"] = n_specific
    score += min(0.15, 0.05 * n_specific)

    n_hedge = len(_HEDGE_WORDS.findall(claim))
    feats["hedges"] = n_hedge
    if n_hedge:
        score -= min(0.35, 0.15 * n_hedge)

    # klaim universal tanpa bukti ("selalu", "semua", "pasti") menurunkan skor
    if re.search(r"(?i)\b(selalu|semua|pasti|tentu saja|never|always|certainly)\b", claim) \
            and not n_numbers and not has_source:
        score -= 0.1
        feats["absolute_claim"] = True

    c.confidence = round(max(0.0, min(1.0, score)), 3)
    c.features = feats
    return c


@dataclass
class ConfidenceReport:
    """Laporan confidence seluruh jawaban."""
    claims: List[Claim] = field(default_factory=list)
    threshold: float = 0.4

    @property
    def average(self) -> float:
        """Rata-rata confidence klaim."""
        return round(sum(c.confidence for c in self.claims) / len(self.claims), 3) \
            if self.claims else 0.0

    @property
    def flagged(self) -> List[Claim]:
        """Klaim di bawah ambang (perlu riset tambahan)."""
        return [c for c in self.claims if c.confidence < self.threshold]

    def markdown(self) -> str:
        """Render laporan markdown."""
        lines = ["# Confidence Report", "",
                 f"- jumlah klaim: {len(self.claims)}",
                 f"- rata-rata confidence: {self.average}",
                 f"- klaim di bawah ambang ({self.threshold}): {len(self.flagged)}", ""]
        for i, c in enumerate(self.claims, 1):
            flag = " ⚠️ PERLU RISET" if c.needs_research else ""
            lines.append(f"{i}. [{c.confidence:.2f}] {c.text}{flag}")
        return "\n".join(lines)


def confidence_report(answer: str, threshold: float = 0.4) -> ConfidenceReport:
    """Analisis seluruh jawaban → laporan confidence per klaim."""
    report = ConfidenceReport(threshold=threshold)
    for text in split_claims(answer):
        claim = claim_confidence(text)
        claim.needs_research = claim.confidence < threshold
        report.claims.append(claim)
    return report


# ---------------- verbalized probability parser ----------------

_VERBAL_TABLE: List[Tuple[str, float]] = [
    (r"(?i)\b(hampir pasti|hampir dipastikan|almost certainly|highly likely)\b", 0.95),
    (r"(?i)\b(sangat mungkin|very likely|sangat besar kemungkinan)\b", 0.9),
    (r"(?i)\b(kemungkinan besar|most likely|besar kemungkinan)\b", 0.8),
    (r"(?i)\b(mungkin|likely|probable|probabilitas tinggi)\b", 0.6),
    (r"(?i)\b(cukup mungkin|plausible|kemungkinan sedang)\b", 0.5),
    (r"(?i)\b(kurang mungkin|unlikely|kemungkinan kecil|improbable)\b", 0.25),
    (r"(?i)\b(diragukan|meragukan|doubtful|doubt that)\b", 0.2),
    (r"(?i)\b(hampir tidak mungkin|very unlikely|mustahil|impossible)\b", 0.05),
]


def parse_verbalized_probability(text: str) -> Optional[float]:
    """
    Ekstrak probabilitas numerik dari teks:
    persen eksplisit ("90%", "0.9") didahulukan, lalu frasa verbal.
    Return None bila tidak ada sinyal probabilitas.
    """
    # persen eksplisit: "90%" / "90 persen"
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(%|persen|percent)", text, re.I)
    if m:
        val = float(m.group(1).replace(",", "."))
        return round(val / 100.0, 3) if val > 1 else round(val, 3)
    # probabilitas desimal 0..1 eksplisit ("peluang 0.8")
    m = re.search(r"(?i)(peluang|probabilitas|probability|odds)\s*(?:adalah|=|:)?\s*([01](?:\.\d+)?)", text)
    if m:
        return float(m.group(2))
    # frasa verbal
    for pattern, value in _VERBAL_TABLE:
        if re.search(pattern, text):
            return value
    return None
