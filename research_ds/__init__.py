"""
research_ds — Rencana Upgrade Aspek 9 (Deep Research, Fact-Verification &
Data Science) untuk kilo-swarm.

Modul (semua murni stdlib; pustaka berat di-import lazy):
- queries          (9.1)  Recursive Query Decomposition & Expansion
- eda              (9.5)  Automated Exploratory Data Analysis
- stats_testing    (9.6)  Statistical Hypothesis & A/B Testing
- charts           (9.7)  Visualization & Chart Critique Loop
- knowledge_graph  (9.8)  Structured Knowledge Graph Extraction
- outofcore        (9.9)  DuckDB/Polars Out-of-Core Processing
- report           (9.10) Automated Executive Report Synthesis
- snowballing      (9.11) ArXiv/S2 Citation Snowballing (mode offline)
- automl           (9.12) Feature Engineering & AutoML Benchmark
- credibility      (9.13) Source Credibility & Recency Weighting
- table_parser     (9.14) Primary-Source Table & Filing Parser
- entailment       (9.15) Claim-by-Claim Entailment Verification

Teknik 9.2–9.4 (scraping headless, triangulasi lintas sumber, sitasi
provenance) dilayani modul lama: browser/dom_distillation,
evaluation/hallucination_check, rag/contextual_retrieval.
"""
from __future__ import annotations

import importlib
from typing import List, Tuple

_SUBMODULES = [
    "queries", "eda", "stats_testing", "charts", "knowledge_graph",
    "outofcore", "report", "snowballing", "automl", "credibility",
    "table_parser", "entailment",
]

__all__ = ["SMOKE"] + _SUBMODULES


def _load():
    for name in _SUBMODULES:
        importlib.import_module(f"{__name__}.{name}")


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Agregasi SMOKE seluruh submodul research_ds."""
    hasil: List[Tuple[str, bool, str]] = []
    for name in _SUBMODULES:
        try:
            mod = importlib.import_module(f"{__name__}.{name}")
            sm = getattr(mod, "SMOKE", None)
            if not callable(sm):
                hasil.append((f"{name}.SMOKE", False, "fungsi SMOKE tidak ada"))
                continue
            for test in sm():
                nama = str(test[0])
                if not nama.startswith(f"{name}."):
                    nama = f"{name}.{nama}"
                hasil.append((nama, bool(test[1]), str(test[2])))
        except Exception as exc:  # pragma: no cover - jaring pengaman
            hasil.append((f"{name}.import", False, f"{type(exc).__name__}: {exc}"))
    return hasil


def main() -> int:
    hasil = SMOKE()
    for nama, lulus, detail in hasil:
        print(("PASS" if lulus else "FAIL"), nama, "-", detail)
    ok = sum(1 for _, lulus, _ in hasil if lulus)
    print(f"SMOKE: {ok}/{len(hasil)} PASS")
    return 0 if ok == len(hasil) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
