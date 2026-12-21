"""
Rencana Upgrade — Aspek 2 (Reasoning & Planning),
Teknik 2.1: Complexity-Aware Semantic Router

Router semantik berbasis kompleksitas prompt:
- scorer: panjang, tipe pertanyaan (faktual/analitis/kreatif/multi-langkah),
  keberadaan matematika & kode, densitas istilah domain, jumlah constraint,
- level LOW / MEDIUM / HIGH / EXTREME,
- routing table: level → (tier model, thinking budget, strategi
  direct/CoT/ToT/decompose),
- keputusan routing + rationale; fungsi murni (pure) tanpa state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = ["ComplexityLevel", "RoutingDecision", "score_complexity", "route",
           "ROUTING_TABLE"]


class ComplexityLevel:
    """Level kompleksitas prompt."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


# keputusan routing per level: (tier model, thinking budget, strategi)
ROUTING_TABLE: Dict[str, Dict[str, str]] = {
    ComplexityLevel.LOW: {
        "model_tier": "small",       # model cepat & murah
        "thinking_budget": "none",
        "strategy": "direct",        # jawab langsung tanpa penalaran eksplisit
    },
    ComplexityLevel.MEDIUM: {
        "model_tier": "medium",
        "thinking_budget": "low",
        "strategy": "cot",           # chain-of-thought ringkas
    },
    ComplexityLevel.HIGH: {
        "model_tier": "large",
        "thinking_budget": "medium",
        "strategy": "decompose",     # pecah sub-masalah lalu sintesis
    },
    ComplexityLevel.EXTREME: {
        "model_tier": "large+",
        "thinking_budget": "high",
        "strategy": "tot",           # tree-of-thought + verifikasi
    },
}

# kamus sinyal (bahasa Indonesia + Inggris umum)
_Q_FACTUAL = re.compile(r"(?i)\b(apa|apakah|siapa|kapan|berapa|what|who|when|which)\b")
_Q_ANALYTICAL = re.compile(r"(?i)\b(mengapa|kenapa|bagaimana|analisis|analisa|bandingkan|"
                           r"evaluasi|why|how|analyze|compare|evaluate|prove|buktikan)\b")
_Q_CREATIVE = re.compile(r"(?i)\b(buat|buatlah|tulis|tulislah|desain|gambarkan|rancang|"
                         r"ide|brainstorm|create|write|design|generate)\b")
_Q_MULTISTEP = re.compile(r"(?i)\b(langkah|tahap|step|secara bertahap|satu per satu|"
                          r"pertama.*kedua|first.*then|rencanakan)\b")

_MATH_MARKERS = re.compile(r"(\d+\s*[+\-*/^%]\s*\d+|=|\\frac|integral|turunan|"
                           r"deret|probabilitas|persamaan|hitung|solve|equation)")
_CODE_MARKERS = re.compile(r"(```|def |class |import |function\(|=>|print\(|</?[a-z]+>|"
                           r"SELECT .* FROM|git |npm |pip )")
_DOMAIN_TERMS = [
    "kuantum", "entropi", "inflasi", "moneter", "neural", "gradient", "latensi",
    "throughput", "konsensus", "byzantine", "idempoten", "transaksi", "moratorium",
    "amortisasi", "genom", "enzim", "entropy", "consensus", "idempotent",
]
_CONSTRAINT_MARKERS = re.compile(r"(?i)\b(harus|wajib|jangan|dilarang|pastikan|maksimal|"
                                 r"minimal|hanya|tidak boleh|must|should not|only|"
                                 r"at most|at least|constraint)\b")


def _question_type(text: str) -> List[str]:
    """Deteksi tipe pertanyaan (bisa lebih dari satu)."""
    types: List[str] = []
    if _Q_FACTUAL.search(text):
        types.append("factual")
    if _Q_ANALYTICAL.search(text):
        types.append("analytical")
    if _Q_CREATIVE.search(text):
        types.append("creative")
    if _Q_MULTISTEP.search(text) or len(re.findall(r"\d+\.", text)) >= 2:
        types.append("multi-step")
    return types


@dataclass
class ComplexityScore:
    """Skor kompleksitas + rincian fiturnya."""
    total: float
    length: int
    question_types: List[str]
    has_math: bool
    has_code: bool
    domain_density: float
    constraint_count: int
    level: str


@dataclass
class RoutingDecision:
    """Keputusan routing untuk satu prompt."""
    level: str
    model_tier: str
    thinking_budget: str
    strategy: str
    rationale: List[str] = field(default_factory=list)
    score: ComplexityScore = field(default=None)  # type: ignore[assignment]

    def __str__(self) -> str:  # pragma: no cover
        return (f"[{self.level}] tier={self.model_tier} "
                f"budget={self.thinking_budget} strategi={self.strategy}")


def score_complexity(prompt: str) -> ComplexityScore:
    """
    Skor kompleksitas prompt 0..100 murni dari fitur teks.
    Bobot: panjang 25, tipe pertanyaan 30, matematika 10, kode 10,
    domain 15, constraint 10.
    """
    text = prompt.strip()
    words = text.split()
    n_words = len(words)

    # panjang: 0 poin < 20 kata, naik linear sampai 25 poin pada >= 400 kata
    length_pts = min(25.0, max(0.0, (n_words - 20) / 380 * 25))

    # tipe pertanyaan: tiap tipe 8 poin (maks 30); multi-step & analitis
    # diberi bobot lebih
    qtypes = _question_type(text)
    qt_pts = 0.0
    for t in qtypes:
        qt_pts += {"factual": 5.0, "analytical": 10.0,
                   "creative": 7.0, "multi-step": 10.0}.get(t, 5.0)
    qt_pts = min(30.0, qt_pts)

    has_math = bool(_MATH_MARKERS.search(text))
    math_pts = 10.0 if has_math else 0.0

    has_code = bool(_CODE_MARKERS.search(text))
    code_pts = 10.0 if has_code else 0.0

    # densitas istilah domain: proporsi kata domain terhadap total (cap 15)
    domain_hits = sum(len(re.findall(rf"\b{re.escape(t)}\b", text, re.I))
                      for t in _DOMAIN_TERMS)
    domain_density = domain_hits / n_words if n_words else 0.0
    domain_pts = min(15.0, domain_density * 150)

    constraint_count = len(_CONSTRAINT_MARKERS.findall(text))
    constraint_pts = min(10.0, constraint_count * 3.0)

    total = round(length_pts + qt_pts + math_pts + code_pts + domain_pts
                  + constraint_pts, 2)
    # mapping level
    if total < 15:
        level = ComplexityLevel.LOW
    elif total < 35:
        level = ComplexityLevel.MEDIUM
    elif total < 60:
        level = ComplexityLevel.HIGH
    else:
        level = ComplexityLevel.EXTREME

    return ComplexityScore(total=total, length=n_words, question_types=qtypes,
                           has_math=has_math, has_code=has_code,
                           domain_density=round(domain_density, 4),
                           constraint_count=constraint_count, level=level)


def route(prompt: str, table: Optional[Dict[str, Dict[str, str]]] = None) -> RoutingDecision:
    """
    Routing prompt → keputusan (level, tier, budget, strategi) + rationale.
    Fungsi murni; table bisa dioverride untuk pengujian.
    """
    table = table or ROUTING_TABLE
    sc = score_complexity(prompt)
    cfg = table[sc.level]
    rationale: List[str] = []
    if sc.length > 100:
        rationale.append(f"prompt panjang ({sc.length} kata)")
    if sc.question_types:
        rationale.append(f"tipe: {'+'.join(sc.question_types)}")
    if sc.has_math:
        rationale.append("mengandung matematika")
    if sc.has_code:
        rationale.append("mengandung kode/perintah")
    if sc.domain_density > 0.02:
        rationale.append(f"istilah domain padat ({sc.domain_density:.1%})")
    if sc.constraint_count >= 2:
        rationale.append(f"{sc.constraint_count} constraint eksplisit")
    if not rationale:
        rationale.append("prompt sederhana tanpa penanda kompleksitas")
    return RoutingDecision(level=sc.level, model_tier=cfg["model_tier"],
                           thinking_budget=cfg["thinking_budget"],
                           strategy=cfg["strategy"], rationale=rationale, score=sc)
