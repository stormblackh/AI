"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.11: LLMLingua-Style Perplexity Prompt Compression.

Kompresi prompt level-token ala LLMLingua tanpa model bahasa eksternal:
entropi unigram dokumen dipakai sebagai pengganti perplexity — token yang
sangat prediktabel (stopword / frekuensi tinggi / informasi rendah)
dibuang lebih dulu, sementara angka, entitas, dan span kode dipertahankan
verbatim.

Isi modul:
- ``tokenize``: tokenizer regex sederhana (kata, angka, tanda baca).
- ``compress``: satu pass kompresi — skor entropi per token, buang token
  termudah-ditebak hingga fraksi keep ``rate`` tercapai.
- ``compress_iterative``: coarse-to-fine — pass kasar dulu lalu pass halus
  berulang sampai rasio target atau batas pass.

Murni-python (stdlib saja), deterministik, tanpa jaringan.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Tuple

__all__ = ["tokenize", "compress", "compress_iterative", "CompressionResult",
           "STOPWORDS"]

# Stopword Indonesia + Inggris umum (informasi rendah, sangat prediktabel).
STOPWORDS = frozenset("""
yang dan di ke dari untuk pada dengan adalah itu ini akan atau juga tidak
dalam oleh sebagai telah karena agar bisa dapat harus ada para lebih masih
saya kamu kita mereka dia anda the a an of to in for on with is are was were
be been and or but that this it as at by from
""".split())

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|\w+|[^\w\s]")
_CODE_RE = re.compile(r"`[^`]+`")


# ---------------------------------------------------------------------------
# Tokenizer & skoring
# ---------------------------------------------------------------------------
def tokenize(text: str) -> List[str]:
    """Tokenisasi regex: angka utuh (termasuk desimal), kata, tanda baca."""
    return _TOKEN_RE.findall(text)


def _is_protected(tok: str) -> bool:
    """True bila token wajib dipertahankan verbatim.

    Meliputi: angka/ID (mengandung digit), entitas berkapital (≥2 huruf),
    dan tanda baca pengikat.
    """
    if any(c.isdigit() for c in tok):
        return True
    if tok.isalpha() and len(tok) >= 2 and tok[0].isupper():
        return True  # entitas: PT, Nusantara, Q3 ...
    return not any(c.isalnum() for c in tok)  # tanda baca murni


def _entropy_scores(tokens: List[str]) -> List[float]:
    """Skor informasi per token: surprisal -log2(p) dari frekuensi unigram.

    Stopword diberi penalti (dikali 0.35) karena meski mungkin jarang di
    dokumen pendek, secara linguistik mudah ditebak.
    """
    frek: dict = {}
    for t in tokens:
        frek[t] = frek.get(t, 0) + 1
    total = sum(frek.values())
    skor: List[float] = []
    for t in tokens:
        p = (frek[t] + 0.5) / (total + 0.5)
        s = -math.log2(p)
        if t.lower() in STOPWORDS:
            s *= 0.35
        skor.append(s)
    return skor


# ---------------------------------------------------------------------------
# Kompresi satu pass
# ---------------------------------------------------------------------------
@dataclass
class CompressionResult:
    """Hasil kompresi: teks padat + statistik sebelum/sesudah."""
    text: str
    tokens_before: int = 0
    tokens_after: int = 0
    chars_before: int = 0
    chars_after: int = 0
    ratio: float = 1.0          # chars_after / chars_before
    removed: List[str] = field(default_factory=list)
    protected: int = 0


def _segment(text: str) -> List[Tuple[bool, str]]:
    """Pecah teks menjadi segmen (is_code, isi); span `kode` utuh."""
    segmen: List[Tuple[bool, str]] = []
    pos = 0
    for m in _CODE_RE.finditer(text):
        if m.start() > pos:
            segmen.append((False, text[pos:m.start()]))
        segmen.append((True, m.group(0)))
        pos = m.end()
    if pos < len(text):
        segmen.append((False, text[pos:]))
    return segmen


def _rebuild(tokens: List[str], keep: List[bool]) -> str:
    """Gabungkan token terpilih menjadi teks (tanda baca rapat)."""
    keluar: List[str] = []
    for tok, k in zip(tokens, keep):
        if not k:
            continue
        if keluar and not any(c.isalnum() for c in tok):
            keluar[-1] += tok  # tanda baca murni menempel ke token sebelumnya
        else:
            keluar.append(tok)
    return " ".join(keluar)


def compress(text: str, rate: float = 0.5) -> CompressionResult:
    """Kompresi satu pass: pertahankan ~``rate`` fraksi token (0..1].

    Angka, entitas berkapital, dan span kode selalu dipertahankan; kandidat
    buang diurutkan dari skor entropi terendah (paling mudah ditebak).

    Args:
        text: teks sumber.
        rate: fraksi token yang dibuang dihitung dari total token
            (``rate=0.5`` membuang ±50% token non-protected).

    Returns:
        ``CompressionResult`` dengan teks hasil + statistik ukuran.
    """
    segmen = _segment(text)
    skor_all = _entropy_scores(tokenize(re.sub(r"`[^`]+`", " ", text)))
    hasil_bagian: List[str] = []
    dihapus: List[str] = []
    n_protected = 0
    tokens_before = tokens_after = 0
    kursor_skor = 0
    for is_code, isi in segmen:
        if not isi:
            continue
        if is_code:  # span kode: verbatim (tanpa token skor — di-skip)
            hasil_bagian.append(isi)
            n_protected += 1
            tokens_before += 1
            tokens_after += 1
            continue
        toks = tokenize(isi)
        tokens_before += len(toks)
        skor = skor_all[kursor_skor:kursor_skor + len(toks)]
        kursor_skor += len(toks)
        kandidat = []  # (skor, idx, token) yang boleh dibuang
        for i, (tok, s) in enumerate(zip(toks, skor)):
            if _is_protected(tok):
                n_protected += 1
            else:
                kandidat.append((s, i, tok))
        target_buang = int(round(len(toks) * rate))
        kandidat.sort()  # skor terendah (paling prediktabel) dibuang dulu
        buang_idx = {i for _, i, _ in kandidat[:target_buang]}
        keep = [i not in buang_idx for i in range(len(toks))]
        dihapus.extend(t for i, t in enumerate(toks) if i in buang_idx)
        tokens_after += sum(keep)
        hasil_bagian.append(_rebuild(toks, keep))
    teks_hasil = " ".join(b for b in hasil_bagian if b).strip()
    return CompressionResult(
        text=teks_hasil,
        tokens_before=tokens_before, tokens_after=tokens_after,
        chars_before=len(text), chars_after=len(teks_hasil),
        ratio=(len(teks_hasil) / len(text)) if text else 1.0,
        removed=dihapus, protected=n_protected)


def compress_iterative(text: str, target_ratio: float = 0.5,
                       max_passes: int = 3, coarse_rate: float = 0.5,
                       fine_rate: float = 0.35) -> dict:
    """Kompresi coarse-to-fine dua tahap ala LLMLingua.

    Pass kasar membuang ``coarse_rate`` fraksi token; pass halus berulang
    membuang ``fine_rate`` dari sisa hingga ``ratio <= target_ratio`` atau
    ``max_passes`` habis.

    Args:
        text: teks sumber.
        target_ratio: rasio karakter akhir yang dituju (≤ 1).
        max_passes: jumlah pass halus maksimum.
        coarse_rate, fine_rate: fraksi buang per pass.

    Returns:
        Dict ``{"text", "ratio", "passes", "n_passes"}`` dengan riwayat
        statistik tiap pass.
    """
    passes: List[CompressionResult] = []
    teks = text
    kasar = compress(teks, rate=coarse_rate)
    passes.append(kasar)
    teks = kasar.text
    n_fine = 0
    while len(teks) / max(1, len(text)) > target_ratio and n_fine < max_passes:
        halus = compress(teks, rate=fine_rate)
        passes.append(halus)
        teks = halus.text
        n_fine += 1
    return {"text": teks,
            "ratio": len(teks) / max(1, len(text)),
            "passes": passes, "n_passes": len(passes)}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    toks = tokenize("Robot payload 5.5 kg dengan repeat 0.02 mm, oke?")
    ok = ("5.5" in toks and "0.02" in toks and "," in toks and "?" in toks
          and "Robot" in toks and len(toks) == 11)
    hasil.append(("llmlingua.tokenize", ok, f"{len(toks)} token: {toks[:6]}..."))

    teks = ("Robot lengan untuk lini produksi memiliki payload 5.5 kg dan "
            "repeat 0.02 mm yang dikirim oleh PT Nusantara Robotik dengan "
            "konfigurasi `axis_count = 6` untuk sel pemasangan baterai.")
    r = compress(teks, rate=0.5)
    ok = ("5.5" in r.text and "0.02" in r.text and "PT" in r.text
          and "`axis_count = 6`" in r.text and r.chars_after < r.chars_before
          and r.ratio < 0.85)
    hasil.append(("llmlingua.compress_keep_verbatim", ok,
                  f"ratio={r.ratio:.2f}, protected={r.protected}, "
                  f"token {r.tokens_before}→{r.tokens_after}"))

    buang_stopword = sum(1 for t in r.removed if t.lower() in STOPWORDS)
    ok = buang_stopword >= 2 and all(
        not (any(c.isdigit() for c in t)) for t in r.removed)
    hasil.append(("llmlingua.dibuang_rendah_info", ok,
                  f"dibuang={r.removed[:6]} (stopword: {buang_stopword})"))

    it = compress_iterative(teks, target_ratio=0.45, max_passes=3)
    ok = (it["ratio"] <= 0.45 or it["n_passes"] >= 4) and it["n_passes"] >= 2 \
        and "5.5" in it["text"] and "`axis_count = 6`" in it["text"]
    hasil.append(("llmlingua.iterative_coarse_fine", ok,
                  f"{it['n_passes']} pass → ratio={it['ratio']:.2f}, "
                  f"ukuran {len(teks)}→{len(it['text'])} karakter"))

    # kompresi tak boleh menyalahartikan: rate=0 tidak membuang apa pun
    r0 = compress(teks, rate=0.0)
    ok = r0.tokens_after == r0.tokens_before and r0.ratio < 1.05
    hasil.append(("llmlingua.rate_nol", ok,
                  f"token utuh {r0.tokens_after}/{r0.tokens_before}"))
    return hasil
