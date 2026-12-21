"""
Rencana Upgrade — Aspek 2 (Reasoning & Planning),
Teknik 2.14: Analogical Case-Based Reasoning Retrieval

CBR (Case-Based Reasoning) analogis:
- case store: fitur problem (dict) + solusi template + outcome,
- indexing berdasarkan bucket fitur (kategori + bin numerik),
- retrieval via similaritas berbobot (diff numerik ternormalisasi +
  kecocokan kategorikal),
- adaptation rules: substitusi fitur ke dalam template solusi,
- learning loop: simpan case baru dengan flag sukses, decay case berkualitas
  buruk (skor menurun → dihapus setelah ambang).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["Case", "CaseStore", "retrieve", "adapt_solution", "FeatureWeights"]


FeatureWeights = Dict[str, float]  # nama fitur -> bobot similaritas


@dataclass
class Case:
    """Satu kasus: fitur problem, solusi (template), outcome."""
    case_id: str
    features: Dict[str, Any]           # numerik (int/float) atau kategorikal (str)
    solution: str                      # template, boleh berisi {fitur}
    outcome_success: bool = True
    times_used: int = 0
    score: float = 1.0                 # skor kualitas (decay bila gagal)
    created_ts: float = field(default_factory=time.time)

    def decay(self, penalty: float = 0.25) -> float:
        """Turunkan skor (dipanggil saat reuse gagal)."""
        self.score = max(0.0, self.score - penalty)
        return self.score


class CaseStore:
    """Penyimpanan case + index bucket untuk retrieval cepat."""

    NUMERIC_BINS = 5  # jumlah bin untuk fitur numerik

    def __init__(self, weights: Optional[FeatureWeights] = None,
                 default_weight: float = 1.0,
                 decay_threshold: float = 0.2) -> None:
        self.cases: List[Case] = []
        self.weights: FeatureWeights = weights or {}
        self.default_weight = default_weight
        self.decay_threshold = decay_threshold
        # index: nama_fitur -> nilai_bucket -> set(case_id)
        self._index: Dict[str, Dict[Any, set]] = {}

    # ---------------- index ----------------
    @staticmethod
    def _bucket(value: Any, numeric_bins: int = 5) -> Any:
        """Bucket fitur: numerik dibinning log-ish, kategorikal apa adanya."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            if value == 0:
                return 0
            sign = 1 if value > 0 else -1
            # bin logaritmik agar cakupan luas (…,0.1,1,10,100,…)
            mag = int(math.log10(abs(value))) if abs(value) >= 1 else 0
            return sign * max(0, (mag + numeric_bins) // numeric_bins)
        return str(value)

    def _index_case(self, case: Case) -> None:
        """Masukkan case ke index bucket per fitur."""
        for fname, value in case.features.items():
            bucket = self._bucket(value)
            self._index.setdefault(fname, {}).setdefault(bucket, set()).add(case.case_id)

    # ---------------- CRUD ----------------
    def add(self, case: Case) -> Case:
        """Simpan case baru (index diperbarui)."""
        self.cases.append(case)
        self._index_case(case)
        return case

    def gc_decayed(self) -> List[str]:
        """Hapus case yang skornya di bawah ambang; return id terhapus."""
        dead = [c.case_id for c in self.cases if c.score < self.decay_threshold]
        self.cases = [c for c in self.cases if c.score >= self.decay_threshold]
        return dead

    # ---------------- retrieval ----------------
    def _similarity(self, case: Case, problem: Dict[str, Any]) -> float:
        """Similaritas berbobot 0..1 (fitur tak dikenal mengurangi skor)."""
        total_w = 0.0
        sim_sum = 0.0
        all_keys = set(problem) | set(case.features)
        for key in all_keys:
            w = self.weights.get(key, self.default_weight)
            total_w += w
            if key not in case.features or key not in problem:
                sim_sum += 0.0  # fitur hilang di salah satu sisi
                continue
            a, b = case.features[key], problem[key]
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                    and not isinstance(a, bool) and not isinstance(b, bool):
                # diff numerik ternormalisasi: 1 / (1 + |a-b|)
                sim_sum += w * (1.0 / (1.0 + abs(a - b)))
            else:
                sim_sum += w * (1.0 if str(a) == str(b) else 0.0)
        return sim_sum / total_w if total_w else 0.0

    def candidates(self, problem: Dict[str, Any]) -> List[str]:
        """Case kandidat dari index (union bucket yang cocok)."""
        hits: set = set()
        for fname, value in problem.items():
            bucket = self._bucket(value)
            hits |= self._index.get(fname, {}).get(bucket, set())
        return sorted(hits)

    def retrieve(self, problem: Dict[str, Any], k: int = 3) -> List[Tuple[Case, float]]:
        """Top-k case paling mirip (skor similaritas × skor kualitas case)."""
        pool = [c for c in self.cases if c.case_id in set(self.candidates(problem))]
        if not pool:
            pool = list(self.cases)  # fallback: scan penuh
        scored = [(c, self._similarity(c, problem) * c.score) for c in pool]
        scored.sort(key=lambda cs: -cs[1])
        for c, _ in scored[:k]:
            c.times_used += 1
        return scored[:k]


def retrieve(store: CaseStore, problem: Dict[str, Any],
             k: int = 3) -> List[Tuple[Case, float]]:
    """Fungsi retrieval ringkas."""
    return store.retrieve(problem, k)


def adapt_solution(case: Case, problem: Dict[str, Any],
                   overrides: Optional[Dict[str, Any]] = None) -> str:
    """
    Adaptasi solusi: substitusi {fitur} template dengan nilai problem;
    placeholder tak ada di problem tetap (ditandai <unknown:fitur>).
    """
    values = dict(problem)
    values.update(overrides or {})
    out = case.solution
    for key in set(problem) | set(case.features) | set(overrides or {}):
        token = "{" + key + "}"
        if token in out:
            out = out.replace(token, str(values.get(key, f"<unknown:{key}>")))
    return out


def learn_from_outcome(store: CaseStore, case_id: str, success: bool) -> Optional[float]:
    """
    Learning loop: update skor case setelah dipakai.
    Sukses → skor naik sedikit; gagal → decay; return skor terbaru.
    """
    for c in store.cases:
        if c.case_id == case_id:
            if success:
                c.score = min(1.0, c.score + 0.1)
                c.outcome_success = True
            else:
                c.outcome_success = False
                c.decay()
            return c.score
    return None


def store_new_case(store: CaseStore, problem: Dict[str, Any], solution: str,
                   success: bool, case_id: Optional[str] = None) -> Case:
    """Simpan case baru hasil problem solving (bagian learning loop)."""
    case = Case(case_id=case_id or f"case-{len(store.cases)+1:04d}",
                features=dict(problem), solution=solution,
                outcome_success=success, score=1.0 if success else 0.5)
    return store.add(case)
