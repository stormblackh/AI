"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.13: Proof-Tree Pruning & Lemma Caching.

Pembuktian proposisional mainan (toy ND) dengan pemangkasan & cache lemma, murni Python:
- Rumus: Var, Not, And, Or, Implies (dataclass beku/frozen, hashable).
- Pembuktik goal-directed ber-kedalaman-terbatas: hipotesis, ->-introduksi, &-introduksi,
  |-introduksi (coba kedua cabang), not-introduksi (reductio ke kontradiksi), modus ponens.
- LemmaStore: hash kalimat (goal, hipotesis) -> objek bukti; hit saat subgoal berulang
  selama percobaan pembuktian rekursif — memangkas penelusuran ulang subtree bukti.
- Demonstrasi: pengurangan kunjungan node dengan vs tanpa cache, dan batas kedalaman
  (depth-limited search) mencegah ledakan penelusuran.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

__all__ = ["Var", "Not", "And", "Or", "Implies", "ProofNode", "ProverStats", "LemmaStore",
           "prove", "render_proof", "benchmark_caching"]


# ==================== AST rumus proposisional ====================

@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Not:
    a: Any


@dataclass(frozen=True)
class And:
    a: Any
    b: Any


@dataclass(frozen=True)
class Or:
    a: Any
    b: Any


@dataclass(frozen=True)
class Implies:
    a: Any
    b: Any


Formula = Union[Var, Not, And, Or, Implies]


@dataclass(frozen=True)
class _Bot:
    """Kontradiksi (bottom)."""

    __slots__ = ()


BOT = _Bot()


# ==================== Struktur bukti & statistik ====================

@dataclass
class ProofNode:
    """Node pohon bukti: rumus, aturan, anak-anak, dan penanda cache-hit."""
    goal: object
    rule: str
    children: Tuple["ProofNode", ...] = ()
    cached: bool = False

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)


@dataclass
class ProverStats:
    """Statistik penelusuran pembuktian."""
    visits: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    def reset(self) -> None:
        self.visits = self.cache_hits = self.cache_misses = 0


class LemmaStore:
    """Cache lemma: kunci hash kalimat (goal, hipotesis) -> ProofNode/None."""

    def __init__(self, name: str = "lemma") -> None:
        self.name = name
        self._store: Dict[Tuple[object, FrozenSet[object]], Optional[ProofNode]] = {}

    @staticmethod
    def key(goal: object, hyps: FrozenSet[object]) -> Tuple[object, FrozenSet[object]]:
        return (goal, frozenset(hyps))

    def get(self, goal: object, hyps: FrozenSet[object]) -> Tuple[bool, Optional[ProofNode]]:
        k = self.key(goal, hyps)
        if k in self._store:
            return True, self._store[k]
        return False, None

    def put(self, goal: object, hyps: FrozenSet[object], proof: Optional[ProofNode]) -> None:
        self._store[self.key(goal, hyps)] = proof

    def __len__(self) -> int:
        return len(self._store)


# ==================== Pembuktik ====================

def prove(goal: object, hyps: FrozenSet[object], depth: int,
          stats: Optional[ProverStats] = None,
          cache: Optional[LemmaStore] = None) -> Optional[ProofNode]:
    """Buktikan `goal` dari `hyps` (aturan ND mainan) dengan batas kedalaman.
    Return ProofNode atau None. `cache` opsional untuk pemangkasan subgoal berulang."""
    stats = stats or ProverStats()
    if cache is not None:
        hit, cached = cache.get(goal, hyps)
        if hit:
            stats.cache_hits += 1
            return cached
        stats.cache_misses += 1
    stats.visits += 1
    result = _prove(goal, hyps, depth, stats, cache)
    if cache is not None:
        cache.put(goal, hyps, result)
    return result


def _prove(goal: object, hyps: FrozenSet[object], depth: int,
           stats: ProverStats, cache: Optional[LemmaStore]) -> Optional[ProofNode]:
    if depth <= 0:  # pemangkasan kedalaman
        return None
    if goal in hyps:
        return ProofNode(goal, "hipotesis")
    if isinstance(goal, Implies):  # ->-introduksi
        sub = prove(goal.b, hyps | {goal.a}, depth - 1, stats, cache)
        return ProofNode(goal, "->-intro", (sub,)) if sub else None
    if isinstance(goal, And):  # &-introduksi
        left = prove(goal.a, hyps, depth - 1, stats, cache)
        if not left:
            return None
        right = prove(goal.b, hyps, depth - 1, stats, cache)
        return ProofNode(goal, "&-intro", (left, right)) if right else None
    if isinstance(goal, Or):  # |-introduksi: coba kedua cabang
        for side, rule in ((goal.a, "|-intro-kiri"), (goal.b, "|-intro-kanan")):
            sub = prove(side, hyps, depth - 1, stats, cache)
            if sub:
                return ProofNode(goal, rule, (sub,))
        return None
    if isinstance(goal, Not):  # reductio: asumsikan a, cari kontradiksi
        sub = prove(BOT, hyps | {goal.a}, depth - 1, stats, cache)
        return ProofNode(goal, "not-intro (reductio)", (sub,)) if sub else None
    if goal == BOT:  # kontradiksi dari pasangan h dan Not(h)
        for h in hyps:
            if isinstance(h, Not) and h.a in hyps:
                return ProofNode(goal, "kontradiksi")
        return None
    # tujuan atom: modus ponens atas hipotesis bentuk Implies
    for h in hyps:
        if isinstance(h, Implies) and h.b == goal:
            sub = prove(h.a, hyps, depth - 1, stats, cache)
            if sub:
                return ProofNode(goal, "modus ponens", (sub,))
    return None


def render_proof(node: ProofNode, indent: int = 0) -> List[str]:
    """Render pohon bukti sebagai baris ter-indentasi."""
    tag = " [CACHE]" if node.cached else ""
    lines = ["  " * indent + f"- {node.rule}: {node.goal}{tag}"]
    for c in node.children:
        lines += render_proof(c, indent + 1)
    return lines


def benchmark_caching(hyps: FrozenSet[object], goals: Sequence[object],
                      depth: int = 12) -> Dict[str, object]:
    """Bandingkan penelusuran dengan vs tanpa cache lemma pada batch tujuan."""
    stats_no = ProverStats()
    for g in goals:
        prove(g, hyps, depth, stats_no, cache=None)
    store = LemmaStore("benchmark")
    stats_ca = ProverStats()
    for g in goals:
        prove(g, hyps, depth, stats_ca, cache=store)
    return {"visits_no_cache": stats_no.visits, "visits_cache": stats_ca.visits,
            "cache_hits": stats_ca.cache_hits, "lemmas": len(store),
            "reduction": 1.0 - stats_ca.visits / max(1, stats_no.visits)}


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, tanpa dependensi)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    p, q, r = Var("p"), Var("q"), Var("r")
    hyps = frozenset({p, Implies(p, q), Implies(q, r)})
    pf = prove(r, hyps, 8)
    ok1 = pf is not None and pf.rule == "modus ponens" and pf.size() == 3
    chk("prove.mp", ok1, " | ".join(render_proof(pf)) if pf else "gagal")
    # reductio: Not(q) dari {p, Not(p), p->q} (asumsikan q, temukan kontradiksi p & Not(p))
    st = ProverStats()
    pf2 = prove(Not(q), frozenset({p, Not(p), Implies(p, q)}), 6, st)
    ok2 = pf2 is not None and pf2.rule.startswith("not-intro")
    chk("prove.reductio", ok2, " | ".join(render_proof(pf2)) if pf2 else "gagal")
    # Or-intro
    pf3 = prove(Or(Var("a"), Var("b")), frozenset({Var("b")}), 6)
    chk("prove.or_intro", pf3 is not None and pf3.rule == "|-intro-kanan",
        pf3.rule if pf3 else "gagal")
    # --- pemangkasan kedalaman ---
    a1, a2, a3, a4, a5 = (Var(f"a{i}") for i in range(1, 6))
    chain = frozenset({Implies(a1, a2), Implies(a2, a3), Implies(a3, a4), Implies(a4, a5)})
    deep_goal = Implies(a1, a5)
    chk("prove.depth_prune", prove(deep_goal, chain, 5) is None
        and prove(deep_goal, chain, 8) is not None,
        "kedalaman 5 gagal (terpangkas), kedalaman 8 berhasil (rantai a1->a5)")
    # --- caching lemma ---
    g = deep_goal
    goals = [And(g, g), And(And(g, g), g), Or(g, a1), And(Or(g, a2), g)]
    bench = benchmark_caching(chain, goals, depth=10)
    ok5 = bench["visits_cache"] < bench["visits_no_cache"] and bench["cache_hits"] >= 3
    chk("cache.speedup", ok5,
        f"kunjungan {bench['visits_no_cache']} -> {bench['visits_cache']} "
        f"({bench['reduction'] * 100:.0f}% lebih sedikit, {bench['cache_hits']} hit, "
        f"{bench['lemmas']} lemma)")
    store = LemmaStore("ulang")
    s1, s2 = ProverStats(), ProverStats()
    for gl in goals:
        prove(gl, chain, 10, s1, store)
    for gl in goals:
        prove(gl, chain, 10, s2, store)
    ok6 = s2.visits < s1.visits and s2.cache_hits >= len(goals)
    chk("cache.persist", ok6, f"batch ke-2: {s2.cache_hits} hit (batch-1: {s1.cache_hits}), "
                              f"kunjungan {s1.visits} -> {s2.visits} (semua lemma termuat)")
    return res


if __name__ == "__main__":  # python3 formal_math/cache_proofs.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
