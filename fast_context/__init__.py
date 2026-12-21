"""
fast_context — Rencana Upgrade Aspek 5 (Fast Mode & Extended Context Memory)

Paket teknik konteks cepat & memori panjang untuk kilo-swarm. Semua murni
python (stdlib saja), tanpa jaringan, tanpa model eksternal — model lokal
digantikan heuristik/ekstraktif deterministik sehingga SMOKE lulus tanpa
dependensi.

Teknik yang dicakup (lihat modul terkait):
- Teknik 5.3  speculative_draft.py : Speculative Drafting with Local Small Models
- Teknik 5.6  window.py            : Context-Aware Sliding Window with Anchor Tokens
- Teknik 5.9  needle.py            : Selective Needle-in-a-Haystack Retrieval
- Teknik 5.10 race_first_token.py  : Multi-Provider Race-to-First-Token Routing
- Teknik 5.11 llmlingua.py         : LLMLingua-Style Prompt Compression
- Teknik 5.12 delta_diff.py        : Delta-Diff Context Injection
- Teknik 5.13 raptor.py            : Hierarchical Document Tree Indexing (RAPTOR)
- Teknik 5.15 stream_json.py       : Streaming JSON Partial-Object Hydration

Pola API: tiap modul punya SMOKE() -> List[(nama, lulus, detail)];
paket mengekspor SMOKE() gabungan + _cli() untuk `python3 -m fast_context`.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

# --- impor submodul (tanpa gate; Aspek 5 bukan fitur 3D) ---
from . import speculative_draft as speculative_draft
from . import race_first_token as race_first_token
from . import llmlingua as llmlingua
from . import delta_diff as delta_diff
from . import raptor as raptor
from . import stream_json as stream_json
from . import window as window
from . import needle as needle

from .speculative_draft import (  # noqa: F401
    DraftResult, HeuristicDraftModel, SpeculativeDrafter,
    diff_scorer, keyword_scorer, accept_prefix,
)
from .race_first_token import (  # noqa: F401
    EndpointStats, FirstTokenRace, RaceEndpoint, race_demo,
)
from .llmlingua import compress, compress_iterative, tokenize  # noqa: F401
from .delta_diff import (  # noqa: F401
    DeltaContextBuilder, FileStateCache, hunks,
)
from .raptor import RaptorTree, auto_k, chunk_doc  # noqa: F401
from .stream_json import IncrementalJSON  # noqa: F401
from .window import compact, estimate_tokens  # noqa: F401
from .needle import BM25Index, chunk_text, verify_answer  # noqa: F401

_MODULE_SMOKES: Tuple[Callable[[], List[Tuple[str, bool, str]]], ...] = (
    speculative_draft.SMOKE, race_first_token.SMOKE, llmlingua.SMOKE,
    delta_diff.SMOKE, raptor.SMOKE, stream_json.SMOKE,
    window.SMOKE, needle.SMOKE,
)


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri gabungan: jalankan SMOKE tiap modul, jaring pengaman crash."""
    hasil: List[Tuple[str, bool, str]] = []
    for smoke in _MODULE_SMOKES:
        nama_modul = smoke.__module__
        try:
            hasil.extend(smoke())
        except Exception as exc:  # pragma: no cover
            hasil.append((f"{nama_modul}.CRASH", False, repr(exc)))
    return hasil


def _cli() -> int:
    """Entry `python3 -m fast_context`: cetak PASS/FAIL lalu ringkasan."""
    baris = SMOKE()
    lolos = sum(1 for _, ok, _ in baris if ok)
    for nama, ok, detail in baris:
        status = "PASS" if ok else "FAIL"
        print(f"{status} {nama} {detail}")
    print(f"SMOKE: {lolos}/{len(baris)} PASS")
    return 0 if lolos == len(baris) else 1


__all__ = [
    "SMOKE", "_cli",
    "speculative_draft", "race_first_token", "llmlingua", "delta_diff",
    "raptor", "stream_json", "window", "needle",
    "DraftResult", "HeuristicDraftModel", "SpeculativeDrafter",
    "diff_scorer", "keyword_scorer", "accept_prefix",
    "EndpointStats", "FirstTokenRace", "RaceEndpoint", "race_demo",
    "compress", "compress_iterative", "tokenize",
    "DeltaContextBuilder", "FileStateCache", "hunks",
    "RaptorTree", "auto_k", "chunk_doc",
    "IncrementalJSON",
    "compact", "estimate_tokens",
    "BM25Index", "chunk_text", "verify_answer",
]

__version__ = "1.0.0"
