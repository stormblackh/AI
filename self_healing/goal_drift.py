"""
Rencana Upgrade — Aspek 3 (Self-Healing & Resilience),
Teknik 3.9: Goal-Drift & Hypothesis Validation Checks

Deteksi goal drift + validasi hipotesis:
- goal register: tujuan awal + kata kunci + kriteria sukses terukur,
- audit periodik: log aktivitas vs kata kunci goal (tf-cosine embedding-lite),
- drift score 0..1 + peringatan melewati ambang,
- hypothesis tracker: asumsi → bukti mendukung/menolak → verdict
  keep / revise / drop,
- generator laporan.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["Goal", "GoalRegister", "audit_drift", "Hypothesis", "HypothesisTracker",
           "drift_report"]


@dataclass
class Goal:
    """Satu goal terdaftar."""
    goal_id: str
    objective: str                          # tujuan awal (teks)
    keywords: List[str]                     # kata kunci relevansi
    success_criteria: List[str] = field(default_factory=list)  # kriteria terukur
    drift_threshold: float = 0.55           # ambang drift (skor relevansi minimum)


def _tokenize(text: str) -> List[str]:
    """Tokenisasi sederhana lowercase (embedding-lite bag-of-words)."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def _tf_vector(tokens: Sequence[str]) -> Counter:
    """Vektor term-frequency."""
    return Counter(tokens)


def cosine_similarity(a: Counter, b: Counter) -> float:
    """Cosine similarity dua vektor TF (0..1)."""
    if not a or not b:
        return 0.0
    dot = sum(a[t] * b[t] for t in a if t in b)
    norm = math.sqrt(sum(v * v for v in a.values())) * \
        math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


class GoalRegister:
    """Register goal + audit drift aktivitas terhadap goal."""

    def __init__(self) -> None:
        self.goals: Dict[str, Goal] = {}
        self.audit_log: List[Dict] = []

    def add(self, goal: Goal) -> Goal:
        """Tambah goal baru."""
        self.goals[goal.goal_id] = goal
        return goal

    def goal_vector(self, goal: Goal) -> Counter:
        """Vektor TF goal: objective + keywords (keywords diberi bobot 3x)."""
        vec = _tf_vector(_tokenize(goal.objective))
        for kw in goal.keywords:
            for tok in _tokenize(kw):
                vec[tok] += 3  # kata kunci eksplisit bobot lebih besar
        return vec

    def relevance(self, activity: str, goal: Goal) -> float:
        """Skor relevansi satu aktivitas terhadap satu goal (tf cosine)."""
        return cosine_similarity(_tf_vector(_tokenize(activity)), self.goal_vector(goal))

    def audit_drift(self, activities: Sequence[str],
                    window: Optional[int] = None) -> Dict[str, object]:
        """
        Audit drift untuk seluruh goal terhadap aktivitas terkini.
        Drift score per goal = 1 - relevansi aktivitas terbaik di window.
        """
        results: Dict[str, object] = {}
        acts = list(activities[-window:]) if window else list(activities)
        for goal_id, goal in self.goals.items():
            scores = [self.relevance(a, goal) for a in acts] or [0.0]
            best = max(scores)
            avg = sum(scores) / len(scores)
            drifted = best < goal.drift_threshold
            results[goal_id] = {
                "objective": goal.objective,
                "best_relevance": round(best, 3),
                "avg_relevance": round(avg, 3),
                "drift_score": round(1.0 - best, 3),
                "drifted": drifted,
                "n_activities": len(acts),
            }
            self.audit_log.append({"goal_id": goal_id, "window": len(acts),
                                   "best": round(best, 3), "drifted": drifted})
        return results


def audit_drift(register: GoalRegister, activities: Sequence[str]) -> Dict[str, object]:
    """Fungsi ringkas audit drift."""
    return register.audit_drift(activities)


@dataclass
class Hypothesis:
    """Satu hipotesis/asumsi yang dilacak."""
    hypothesis_id: str
    statement: str
    evidence_for: List[str] = field(default_factory=list)
    evidence_against: List[str] = field(default_factory=list)
    verdict: str = "keep"          # keep | revise | drop

    def score(self) -> float:
        """Skor neto bukti: (+mendukung −menolak) / total."""
        total = len(self.evidence_for) + len(self.evidence_against)
        if not total:
            return 0.0
        return (len(self.evidence_for) - len(self.evidence_against)) / total


class HypothesisTracker:
    """Kumpulan hipotesis + verdict otomatis berbasis bukti."""

    def __init__(self, revise_threshold: float = 0.0,
                 drop_threshold: float = -0.5) -> None:
        self.revise_threshold = revise_threshold
        self.drop_threshold = drop_threshold
        self.items: Dict[str, Hypothesis] = {}

    def add(self, hypothesis_id: str, statement: str) -> Hypothesis:
        """Tambah hipotesis baru (verdict awal: keep)."""
        h = Hypothesis(hypothesis_id, statement)
        self.items[hypothesis_id] = h
        return h

    def evidence(self, hypothesis_id: str, supports: bool, note: str) -> None:
        """Tambah bukti untuk/menolak lalu update verdict."""
        h = self.items[hypothesis_id]
        (h.evidence_for if supports else h.evidence_against).append(note)
        score = h.score()
        if score <= self.drop_threshold:
            h.verdict = "drop"
        elif score <= self.revise_threshold:
            h.verdict = "revise"
        else:
            h.verdict = "keep"


def drift_report(register: GoalRegister, audit: Dict[str, object],
                 tracker: Optional[HypothesisTracker] = None) -> str:
    """Laporan markdown gabungan drift + hipotesis."""
    lines = ["# Goal Drift & Hypothesis Report", ""]
    for goal_id, res in audit.items():
        assert isinstance(res, dict)
        emoji = "🚨 DRIFT" if res["drifted"] else "✅ on-track"
        lines += [
            f"## {emoji} — {goal_id}",
            f"- tujuan: {res['objective']}",
            f"- relevansi terbaik: {res['best_relevance']} "
            f"(rata-rata {res['avg_relevance']})",
            f"- drift score: {res['drift_score']}",
            "",
        ]
    if tracker:
        lines.append("## Hipotesis")
        for h in tracker.items.values():
            mark = {"keep": "✅", "revise": "⚠️", "drop": "❌"}[h.verdict]
            lines += [
                f"- {mark} **{h.hypothesis_id}** ({h.verdict}): {h.statement}",
                f"  - bukti +{len(h.evidence_for)} / −{len(h.evidence_against)} "
                f"(skor {h.score():+.2f})",
            ]
        lines.append("")
    return "\n".join(lines)
