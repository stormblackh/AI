"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.3: Speculative Drafting with Local Small Models.

Draf spekulatif dengan model lokal kecil, verifikasi ala speculative decoding:
- model lokal default: HeuristicDraftModel (ekstraktif, deterministik, tanpa
  bobot — pengganti "small model" untuk demo/SMOKE)
- verifikasi pluggable (diff-based acceptance): terima prefix kata yang sama
  dengan target (seperti penerimaan token speculative decoding)
- strategi merge fallback: prefix diterima + sisa diambil dari hasil verifikator
- estimator speedup: baseline (semua dari model besar) vs biaya draf lokal +
  sisa verifikasi.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Model draf lokal (pengganti small model)
# ---------------------------------------------------------------------------
class HeuristicDraftModel:
    """Model draf lokal ekstraktif: kalimat kunci pertama → templat ringkas."""

    def __init__(self, awalan: str = "Ringkasan:",
                 kunci_pat: str = r"Spesifikasi:\s*(.+?)(?=\.\s|$|\.\Z)") -> None:
        # (?=\.\s|$) = berhenti pada titik AKHIR KALIMAT (diikuti spasi/EOS),
        # bukan titik desimal seperti "0.02" (diikuti digit).
        self.awalan = awalan
        self.pat = re.compile(kunci_pat)

    def draft(self, prompt: str) -> str:
        m = self.pat.search(prompt)
        if not m:
            # fallback: pakai 6 kata konten pertama
            kata = [w for w in prompt.split() if len(w) > 2][:6]
            return f"{self.awalan} {' '.join(kata)}."
        return f"{self.awalan} {m.group(1).strip()}."


class DraftModelLike:  # pragma: no cover - hanya anotasi protokol
    def draft(self, prompt: str) -> str: ...
    def verify(self, draft: str) -> bool: ...


# ---------------------------------------------------------------------------
# Verifikasi & penerimaan prefix
# ---------------------------------------------------------------------------
def accept_prefix(draft: str, target: str) -> Tuple[List[str], List[str]]:
    """Terima prefix kata yang sama (level kata, ala speculative decoding)."""
    d = draft.split()
    t = target.split()
    i = 0
    while i < min(len(d), len(t)) and d[i] == t[i]:
        i += 1
    return d[:i], t[i:]


def diff_scorer(draft: str, target: str, threshold: float = 0.95) -> Dict[str, object]:
    """Skor diff kasar: rasio kata sama (urutan bebas) terhadap panjang target."""
    ds = set(draft.split())
    ts = set(target.split())
    sama = len(ds & ts)
    sim = sama / max(len(ts), 1)
    return {"accept": sim >= threshold, "sim": round(sim, 4)}


def keyword_scorer(draft: str, target: str, min_kata: int = 6) -> Dict[str, object]:
    """Skor kata-kunci: jumlah kata konten target yang muncul di draf."""
    konten = [w for w in target.split() if len(w) > 3]
    ds = draft.split()
    overlap = sum(1 for w in konten if w in ds)
    return {"accept": overlap >= min_kata, "overlap": overlap}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
@dataclass
class DraftResult:
    prompt: str
    draft: str
    target: str
    accepted: List[str] = field(default_factory=list)
    rest: List[str] = field(default_factory=list)
    merged: str = ""
    acceptance_rate: float = 0.0
    tokens_draft: int = 0
    tokens_rest: int = 0
    speedup: float = 0.0
    verified_full: bool = False


class SpeculativeDrafter:
    """Draft (lokal) → verify (diff) → merge fallback; estimasi speedup."""

    def __init__(self, local, biaya_lokal_per_kata: float = 0.05,
                 biaya_besar_per_kata: float = 1.0) -> None:
        self.local = local
        self.c_l = biaya_lokal_per_kata
        self.c_b = biaya_besar_per_kata

    def run(self, prompt: str, target: str,
            scorer: Optional[Callable[[str, str], Dict[str, object]]] = None) -> DraftResult:
        """Draf + verifikasi. Bila skor menerima draf penuh → pakai draf;
        selain itu terima prefix lalu merge dengan sisa target (fallback)."""
        draft = self.local.draft(prompt)
        terima_penuh = False
        if scorer is not None:
            putusan = scorer(draft, target)
            terima_penuh = bool(putusan.get("accept", False))
        if terima_penuh:
            accepted = draft.split()
            rest: List[str] = []
        else:
            accepted, rest = accept_prefix(draft, target)
        merged = " ".join(accepted + rest)
        n_d = len(draft.split())
        n_r = len(rest)
        n_t = max(len(target.split()), 1)
        dasar = n_t * self.c_b
        spec = n_d * self.c_l + n_r * self.c_b
        return DraftResult(
            prompt=prompt, draft=draft, target=target,
            accepted=accepted, rest=rest, merged=merged,
            acceptance_rate=len(accepted) / n_t,
            tokens_draft=n_d, tokens_rest=n_r,
            speedup=(dasar / spec) if spec > 0 else 0.0,
            verified_full=terima_penuh,
        )


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    # --- skenario deterministik: model "besar" = templat + angka tambahan ---
    kunci = "robot lengan 6-DOF, payload 5 kg, repeat 0.02 mm"
    prompt = f"Spesifikasi: {kunci}. Buat ringkasan singkat."
    target = f"Ringkasan: {kunci}. Angka kunci: 42."

    lokal = HeuristicDraftModel()
    draf = lokal.draft(prompt)
    ok = draf == f"Ringkasan: {kunci}."
    hasil.append(("spec_draft.model_lokal", ok, f"draf={draf!r}"))

    a, r = accept_prefix(draf, target)
    ok = a == draf.split() and r == ["Angka", "kunci:", "42."]
    hasil.append(("spec_draft.accept_prefix", ok,
                  f"terima={len(a)} kata, sisa={len(r)} kata"))

    sd = SpeculativeDrafter(lokal)
    res = sd.run(prompt, target)
    ok = (res.merged == target and res.acceptance_rate > 0.5
          and res.speedup > 3.0 and not res.verified_full)
    hasil.append(("spec_draft.merge_fallback", ok,
                  f"rate={res.acceptance_rate:.3f} speedup={res.speedup:.2f}x "
                  f"(draf={res.tokens_draft} kata, sisa={res.tokens_rest})"))

    # skor diff menolak draf (tak memuat '42'); skor kata-kunci menerima utuh
    sd2 = SpeculativeDrafter(lokal)
    penuh = sd2.run(prompt, target, scorer=diff_scorer)
    ok = (not penuh.verified_full and penuh.merged == target)
    sd3 = SpeculativeDrafter(lokal)
    penuh2 = sd3.run(prompt, target, scorer=lambda d, t: keyword_scorer(d, t, min_kata=6))
    ok = ok and penuh2.verified_full and penuh2.merged == draf and penuh2.speedup > 8.0
    hasil.append(("spec_draft.scorer_pluggable", ok,
                  f"diff menolak ({diff_scorer(draf, target)['sim']}), "
                  f"keyword menerima utuh (speedup {penuh2.speedup:.1f}x)"))
    return hasil
