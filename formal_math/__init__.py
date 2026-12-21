"""
formal_math — Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika,
Komputasi Simbolik & Logika Formal).

Paket penalaran matematika terjamin-bebas-galat-hitung: pembuktian formal
Lean 4/Coq, aljabar simbolik, solver SMT/optimasi, autoformalisasi
neuro-simbolik, pencarian contohan penyangkal, geometri sintetik,
derivasi berdimensi, Monte Carlo, teori graf, regresi simbolik,
cache lemma, dan potret fase ODE:
- Teknik 17.1  proof_assistants: integrasi Lean 4 / Coq (templat bukti,
  subprocess bila biner ada, validator dry-run murni, antrean taktik).
- Teknik 17.2/17.3/17.7/17.8 solvers: SymPy & Z3 lazy, presisi arbitrer,
  simplex eksak + knapsack (inti murni Fraction).
- Teknik 17.4  autoformalize: kalimat natural → LogicForm → Lean/SMT-LIB.
- Teknik 17.5/17.15 counterexample: falsifikasi konjektur + teori bilangan
  (Miller-Rabin deterministik, CRT, kriteria Euler).
- Teknik 17.6  geometry: konstruksi geometris + diagram SVG presisi.
- Teknik 17.9  derivations: pohon derivasi LaTeX + analisis dimensi SI.
- Teknik 17.10 montecarlo: PRNG xorshift, statistik Welford, VaR/CVaR.
- Teknik 17.11 graphs: BFS/DFS/Dijkstra/Bellman-Ford/A*, Edmonds-Karp,
  betweenness, PageRank, clique (networkx lazy).
- Teknik 17.12 regression: regresi simbolik memetic-GP (PySR lazy).
- Teknik 17.13 cache_proofs: pembuktian ND mainan + cache lemma.
- Teknik 17.14 phase_portrait: RK4, klasifikasi ekuilibrium, SVG fase.

Seluruh modul: stdlib-only saat import, dependensi eksternal lazy,
tanpa jaringan; SMOKE() agregat lulus tanpa pihak ketiga.
"""
from __future__ import annotations

import sys
from typing import List, Tuple

from . import proof_assistants
from . import solvers
from . import autoformalize
from . import counterexample
from . import geometry
from . import derivations
from . import montecarlo
from . import graphs
from . import regression
from . import cache_proofs
from . import phase_portrait
from .autoformalize import Autoformalizer, to_lean, to_smtlib
from .cache_proofs import LemmaStore, prove, render_proof
from .counterexample import find_counterexample, is_probable_prime, \
    test_conjecture
from .derivations import Derivation, check_equation, suggest_units
from .geometry import Construction, construction_to_svg, shoelace
from .graphs import bellman_ford, dijkstra, edmonds_karp, pagerank
from .montecarlo import Experiment, Rng, risk_metrics
from .phase_portrait import classify_fixed_point, integrate, phase_svg
from .proof_assistants import (TEMPLAT_TEOREMA, Teorema, cek_coq, cek_lean,
                               ulangi_taktik)
from .regression import evolve, fitness, random_tree
from .solvers import EngineUnavailable, Poly, gauss_solve

__all__ = [
    "proof_assistants", "solvers", "autoformalize", "counterexample",
    "geometry", "derivations", "montecarlo", "graphs", "regression",
    "cache_proofs", "phase_portrait", "Autoformalizer", "to_lean",
    "to_smtlib", "LemmaStore", "prove", "render_proof",
    "find_counterexample", "is_probable_prime", "test_conjecture",
    "Derivation", "check_equation", "suggest_units", "Construction",
    "construction_to_svg", "shoelace", "bellman_ford", "dijkstra",
    "edmonds_karp", "pagerank", "Experiment", "Rng", "risk_metrics",
    "classify_fixed_point", "integrate", "phase_svg", "TEMPLAT_TEOREMA",
    "Teorema", "cek_coq", "cek_lean", "ulangi_taktik", "evolve", "fitness",
    "random_tree", "EngineUnavailable", "Poly", "gauss_solve", "SMOKE",
    "main",
]

__version__ = "17.0.0"

# modul SMOKE yang diagregasi (urutan = urutan teknik)
_MODUL_SMOKE = (
    proof_assistants,
    solvers,
    autoformalize,
    counterexample,
    geometry,
    derivations,
    montecarlo,
    graphs,
    regression,
    cache_proofs,
    phase_portrait,
)


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Agregasi SMOKE seluruh modul formal_math.

    Return daftar (nama, ok, detail); nama berprefiks nama modul;
    kegagalan satu modul tidak menghentikan modul lain.
    """
    hasil: List[Tuple[str, bool, str]] = []
    for modul in _MODUL_SMOKE:
        nama_modul = modul.__name__.rsplit(".", 1)[-1]
        try:
            for nama, ok, detail in modul.SMOKE():
                # hindari prefiks ganda bila submodul sudah menyertakannya
                pendek = (nama.split(".", 1)[1]
                          if nama.startswith(nama_modul + ".") else nama)
                hasil.append((f"{nama_modul}.{pendek}", ok, detail))
        except Exception as exc:  # kegagalan satu modul terisolasi
            hasil.append((f"{nama_modul}.SMOKE", False,
                          f"{type(exc).__name__}: {exc}"))
    return hasil


def main() -> int:
    """Entry __main__: cetak PASS|FAIL per uji + ringkasan SMOKE: X/Y PASS."""
    hasil = SMOKE()
    for nama, ok, detail in hasil:
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
    lulus = sum(1 for _, ok, _ in hasil if ok)
    print(f"SMOKE: {lulus}/{len(hasil)} PASS")
    return 0 if lulus == len(hasil) else 1


if __name__ == "__main__":  # python -m formal_math memakai __main__.py
    sys.exit(main())
