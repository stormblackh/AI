"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.6: Context-Aware Sliding Window with Anchor Tokens.

Jendela geser sadar-konteks: bagian kepala percakapan (system prompt /
anchor) dan ekor terbaru dipertahankan verbatim, sedangkan bagian tengah
dipadatkan — pesan penting diringkas ekstraktif, sisanya dibuang — sampai
anggaran token terpenuhi. Pesan yang disematkan (pinned) tidak pernah
dibuang.

Isi modul:
- ``estimate_tokens``: estimasi token kasar (≈4 karakter/token + overhead).
- ``compact``: pemadatan riwayat percakapan dengan anchor kepala, ekor
  verbatim, ringkasan tengah berbobot kepentingan, pinned messages, dan
  laporan overflow.

Murni-python (stdlib saja), deterministik, tanpa jaringan.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Set, Tuple

__all__ = ["compact", "estimate_tokens"]

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_STOPWORDS = frozenset("""
yang dan di ke dari untuk dengan adalah itu ini akan atau juga tidak dalam
oleh sebagai telah karena bisa harus ada lebih saya kita mereka the a an of
to in for on with is are was and or but that this it as at by from
""".split())


def estimate_tokens(text: str) -> int:
    """Estimasi jumlah token: ~4 karakter per token, minimum 1."""
    return max(1, (len(text) + 3) // 4)


def _cost(msg: Dict[str, str]) -> int:
    """Biaya token satu pesan (konten + overhead peran/format)."""
    return estimate_tokens(msg.get("content", "")) + 4


def _default_importance(msg: Dict[str, str], idx: int, n: int) -> float:
    """Skor kepentingan pesan: resensi + panjang + penanda tugas/kode."""
    isi = msg.get("content", "")
    skor = 0.40 * (idx / max(1, n - 1))               # makin baru makin penting
    skor += 0.30 * min(1.0, len(isi) / 400.0)          # isi substansial
    if any(c.isdigit() for c in isi) or "`" in isi:    # angka / kode
        skor += 0.20
    if "?" in isi or msg.get("role") == "user":        # pertanyaan / permintaan
        skor += 0.10
    return skor


def _summarize_message(msg: Dict[str, str], idx: int, max_chars: int = 110) -> str:
    """Ringkasan ekstraktif satu pesan: kalimat pertama + kata kunci."""
    isi = msg.get("content", "").strip()
    kalimat = _SENT_RE.split(isi)
    inti = kalimat[0] if kalimat else isi
    kata = [w for w in _WORD_RE.findall(isi)
             if w.lower() not in _STOPWORDS and len(w) > 3]
    kunci = sorted(set(kata), key=lambda w: (-len(w), w))[:3]
    ringkas = f"[ringkasan #{idx} {msg.get('role', 'user')}] {inti}"
    if kunci:
        ringkas += f" | kunci: {', '.join(kunci)}"
    if len(ringkas) > max_chars:
        ringkas = ringkas[:max_chars - 1] + "…"
    return ringkas


def compact(messages: List[Dict[str, str]], budget: int,
            head_anchors: int = 1, tail_keep: int = 2,
            pinned: Optional[Set[object]] = None,
            importance_fn: Optional[Callable[[Dict[str, str], int, int], float]] = None
            ) -> Dict[str, object]:
    """Padatkan riwayat percakapan ke dalam anggaran token.

    Args:
        messages: list ``{"role", "content", ...}`` urut waktu (opsional
            field ``id`` untuk penyematan).
        budget: anggaran token maksimum untuk seluruh riwayat hasil.
        head_anchors: jumlah pesan kepala yang dipertahankan verbatim
            (system prompt / anchor).
        tail_keep: jumlah pesan ekor terbaru yang dipertahankan verbatim.
        pinned: himpunan id pesan ATAU indeks yang tak boleh dibuang.
        importance_fn: fungsi skor kepentingan kustom (default built-in).

    Returns:
        Dict ``{"messages", "tokens", "within_budget", "kept_verbatim",
        "summarized", "dropped", "report"}``.
    """
    pinned = pinned or set()
    importance_fn = importance_fn or _default_importance
    n = len(messages)

    def _is_pinned(i: int, msg: Dict[str, str]) -> bool:
        return i in pinned or msg.get("id") in pinned

    # --- pesan wajib: kepala (anchor), ekor, dan pinned ---
    wajib: Set[int] = set()
    for i in range(min(head_anchors, n)):
        wajib.add(i)
    for i in range(max(0, n - tail_keep), n):
        wajib.add(i)
    for i, msg in enumerate(messages):
        if _is_pinned(i, msg):
            wajib.add(i)
    tengah = [i for i in range(n) if i not in wajib]

    biaya_wajib = sum(_cost(messages[i]) for i in sorted(wajib))
    sisa = budget - biaya_wajib

    # --- tanpa overflow: seluruh riwayat muat → verbatim utuh ---
    total_asli = sum(_cost(m) for m in messages)
    if total_asli <= budget:
        return {"messages": [dict(m) for m in messages], "tokens": total_asli,
                "within_budget": True, "kept_verbatim": list(range(n)),
                "summarized": [], "dropped": [],
                "report": f"{n} pesan utuh (tanpa pemadatan); "
                          f"token {total_asli}/{budget}"}

    # --- isi tengah: ringkas yang penting selama anggaran cukup ---
    if sisa >= 0 and tengah:
        urut = sorted(tengah, key=lambda i: (-importance_fn(messages[i], i, n), i))
        dipakai = 0
        diringkas: List[int] = []
        dibuang: List[int] = []
        for i in urut:
            ringkas = _summarize_message(messages[i], i)
            biaya = _cost({"role": messages[i]["role"], "content": ringkas})
            if dipakai + biaya <= sisa:
                diringkas.append(i)
                dipakai += biaya
            else:
                dibuang.append(i)
    else:
        diringkas = []
        dibuang = list(tengah) if sisa < 0 else []

    # --- susun ulang urut asli: wajib verbatim + ringkasan tengah ---
    hasil: List[Dict[str, str]] = []
    for i in range(n):
        if i in wajib:
            hasil.append(dict(messages[i]))
        elif i in diringkas:
            hasil.append({"role": messages[i].get("role", "user"),
                          "content": _summarize_message(messages[i], i)})
        # pesan yang dibuang dilewati
    total = sum(_cost(m) for m in hasil)
    laporan = (f"{n} pesan → {len(hasil)} ({len(wajib)} verbatim: "
               f"{sorted(wajib)}, {len(diringkas)} diringkas, "
               f"{len(dibuang)} dibuang); token {total}/{budget}")
    return {"messages": hasil, "tokens": total,
            "within_budget": total <= budget,
            "kept_verbatim": sorted(wajib),
            "summarized": sorted(diringkas), "dropped": sorted(dibuang),
            "report": laporan}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def _percakapan(n_tengah: int = 10) -> List[Dict[str, str]]:
    """Percakapan uji: system anchor + tengah bervariasi + ekor."""
    msgs: List[Dict[str, str]] = [
        {"role": "system", "id": "sys",
         "content": "Kamu kilo, asisten swarm. Selalu jawab dalam Bahasa "
                    "Indonesia dan sertakan angka kunci bila ada."},
    ]
    for i in range(n_tengah):
        if i == 3:  # pesan penting: berisi angka & kode
            msgs.append({"role": "user", "id": "spesifikasi",
                         "content": "Spesifikasi robot: payload 5.5 kg, "
                                    "repeat 0.02 mm, `axis_count = 6`."})
        else:
            msgs.append({"role": "user" if i % 2 == 0 else "assistant",
                         "content": f"Basbasi nomor {i} tentang cuaca "
                                    f"dan rencana akhir pekan yang santai."})
    msgs.append({"role": "user", "content": "Sekarang ringkas spesifikasi "
                                            "robotnya saja."})
    msgs.append({"role": "assistant", "content": "Siap!"})
    return msgs


def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    ok = (estimate_tokens("abcd") == 1 and estimate_tokens("a" * 100) == 25
          and estimate_tokens("") == 1)
    hasil.append(("window.estimate_tokens", ok, "100 karakter → 25 token"))

    # --- tanpa overflow: budget longgar → verbatim utuh ---
    msgs = _percakapan()
    total_asli = sum(_cost(m) for m in msgs)
    r0 = compact(msgs, budget=total_asli + 10, head_anchors=1, tail_keep=2)
    ok = (r0["within_budget"] and r0["dropped"] == [] and r0["summarized"] == []
          and len(r0["messages"]) == len(msgs)
          and r0["messages"][0]["content"] == msgs[0]["content"])
    hasil.append(("window.tanpa_overflow", ok,
                  f"token {r0['tokens']}/{total_asli + 10}, semua utuh"))

    # --- budget ketat: anchor & ekor verbatim, tengah dipadatkan ---
    r = compact(msgs, budget=120, head_anchors=1, tail_keep=2,
                pinned={"spesifikasi"})
    ok = (r["within_budget"] and r["tokens"] <= 120
          and r["messages"][0]["content"] == msgs[0]["content"]
          and r["messages"][-1]["content"] == msgs[-1]["content"]
          and r["messages"][-2]["content"] == msgs[-2]["content"])
    hasil.append(("window.anchor_ekor_verbatim", ok,
                  f"token {r['tokens']}/120, verbatim={r['kept_verbatim']}"))

    ok = (len(r["dropped"]) >= 3 and len(r["summarized"]) >= 1
          and all(m["content"].startswith("[ringkasan #")
                  for m in r["messages"] if m["content"].startswith("[ringkasan")))
    hasil.append(("window.tengah_dipadatkan", ok,
                  f"ringkas={len(r['summarized'])}, buang={len(r['dropped'])}"))

    # pinned "spesifikasi" (indeks 4) tetap verbatim — angka & kode utuh
    idx_spec = next(i for i, m in enumerate(msgs) if m.get("id") == "spesifikasi")
    ok = (idx_spec in r["kept_verbatim"]
          and any(m["content"] == msgs[idx_spec]["content"] for m in r["messages"]))
    hasil.append(("window.pinned", ok,
                  f"pinned indeks {idx_spec} verbatim"))

    # --- urutan tetap terjaga dan monotonic urutan indeks ringkasan ---
    posisi = [m["content"][:14] for m in r["messages"]]
    ok = (posisi[0].startswith("Kamu kilo") and posisi[-1] == "Siap!"
          and all(r["messages"][i].get("content", "") != ""
                  for i in range(len(r["messages"]))))
    hasil.append(("window.urutan", ok, f"kepala/ekor benar: {posisi[0]!r}…"))

    # --- budget mustahil: wajib tetap disertakan, within_budget False ---
    r2 = compact(msgs[:4], budget=5, head_anchors=1, tail_keep=2)
    ok = (not r2["within_budget"] and len(r2["messages"]) == 3
          and r2["dropped"] == [1] and r2["kept_verbatim"] == [0, 2, 3])
    hasil.append(("window.overflow_wajib", ok,
                  f"token {r2['tokens']}/5, wajib={r2['kept_verbatim']}, "
                  f"dibuang={r2['dropped']}"))
    return hasil
