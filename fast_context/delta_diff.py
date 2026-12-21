"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.12: Delta-Diff Context Injection.

Alih-alih mengirim ulang seluruh isi file di setiap giliran percakapan,
kirim hanya hunk yang berubah (difflib unified diff dengan baris konteks)
selama rasio perubahan masih kecil; lewat ambang ``full_resend_ratio``
seluruh file dikirim ulang agar prompt tidak didominasi diff yang lebih
besar dari isinya.

Isi modul:
- ``FileStateCache``: cache state file — path → (hash sha256, isi).
- ``hunks``: ekstraksi hunk unified-diff (header ---/+++ dibuang) dengan
  jumlah baris konteks yang bisa diatur.
- ``DeltaContextBuilder``: orkestrator — ``register`` state awal, ``update``
  memutuskan mode delta/full + estimasi penghematan token, ``assemble``
  merakit ulang prompt percakapan dari system + state file + pesan.

Murni-python (stdlib saja: hashlib, difflib), tanpa jaringan.
"""
from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

__all__ = ["FileStateCache", "hunks", "DeltaContextBuilder"]


# ---------------------------------------------------------------------------
# Cache state file
# ---------------------------------------------------------------------------
class FileStateCache:
    """Cache state file: path → (hash sha256 isi, isi lengkap)."""

    def __init__(self) -> None:
        self._state: Dict[str, Tuple[str, str]] = {}

    @staticmethod
    def hash_of(content: str) -> str:
        """Hash sha256 heksadesimal dari isi file (16 karakter pertama)."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    def remember(self, path: str, content: str) -> str:
        """Simpan state file; kembalikan hash-nya."""
        h = self.hash_of(content)
        self._state[path] = (h, content)
        return h

    def get(self, path: str) -> Optional[Tuple[str, str]]:
        """Ambil (hash, isi) ter-cache, atau None bila belum ada."""
        return self._state.get(path)

    def hash(self, path: str) -> Optional[str]:
        """Hash ter-cache untuk path (None bila belum ada)."""
        entri = self._state.get(path)
        return entri[0] if entri else None

    def __contains__(self, path: str) -> bool:
        return path in self._state

    def __len__(self) -> int:
        return len(self._state)


# ---------------------------------------------------------------------------
# Ekstraksi hunk diff
# ---------------------------------------------------------------------------
def hunks(old: str, new: str, context_lines: int = 3) -> List[str]:
    """Hunk unified-diff antara dua teks (header ---/+++ dibuang).

    Args:
        old, new: isi lama dan baru (string multi-baris).
        context_lines: jumlah baris konteks di sekeliling perubahan.

    Returns:
        List blok hunk; tiap blok diawali baris ``@@ ... @@`` dan berisi
        baris konteks/``-``/``+``. Isi identik → list kosong.
    """
    baris_lama = old.splitlines()
    baris_baru = new.splitlines()
    diff = list(difflib.unified_diff(
        baris_lama, baris_baru, lineterm="", n=context_lines))
    if not diff:
        return []
    blok: List[str] = []
    berjalan: List[str] = []  # kumpulan baris hunk yang sedang disusun
    for line in diff[2:]:  # lewati dua baris header --- / +++
        if line.startswith("@@") and berjalan:
            blok.append("\n".join(berjalan))
            berjalan = [line]
        else:
            berjalan.append(line)
    if berjalan:
        blok.append("\n".join(berjalan))
    return blok


# ---------------------------------------------------------------------------
# Builder delta-diff
# ---------------------------------------------------------------------------
class DeltaContextBuilder:
    """Perakit konteks delta-diff untuk percakapan panjang.

    ``register`` mencatat baseline file; ``update`` membandingkan isi baru
    dengan baseline — bila rasio baris berubah <= ``full_resend_ratio``
    kirim hanya hunk (hemat token), selain itu kirim ulang file penuh.
    ``assemble`` merakit prompt: system + state file (penuh/delta) + pesan.
    """

    def __init__(self, context_lines: int = 3,
                 full_resend_ratio: float = 0.5) -> None:
        """Konfigurasi builder.

        Args:
            context_lines: baris konteks per hunk.
            full_resend_ratio: ambang rasio perubahan untuk kirim ulang
                file penuh (0..1).
        """
        self.context_lines = context_lines
        self.full_resend_ratio = full_resend_ratio
        self.cache = FileStateCache()

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimasi token kasar: 1 token per ~4 karakter."""
        return max(1, len(text) // 4)

    def register(self, path: str, content: str) -> Dict[str, object]:
        """Catat baseline state file; rencana awal selalu full."""
        self.cache.remember(path, content)
        return {"path": path, "mode": "full", "hunks": [],
                "changed_lines": 0,
                "tokens_full": self.estimate_tokens(content),
                "tokens_delta": self.estimate_tokens(content),
                "savings_pct": 0.0}

    def update(self, path: str, new_content: str) -> Dict[str, object]:
        """Perbarui state file; putuskan mode delta vs full resend.

        Returns:
            Dict ``{"path", "mode", "hunks", "changed_lines", "ratio",
            "tokens_full", "tokens_delta", "savings_pct"}``.
        """
        lama = self.cache.get(path)
        if lama is None:
            return self.register(path, new_content)
        isi_lama = lama[1]
        blok = hunks(isi_lama, new_content, self.context_lines)
        berubah = sum(1 for b in blok for line in b.splitlines()
                      if line.startswith(("+", "-")) and not
                      line.startswith(("+++", "---")))
        total_lama = max(1, len(isi_lama.splitlines()))
        rasio = berubah / total_lama
        tok_full = self.estimate_tokens(new_content)
        if rasio > self.full_resend_ratio:
            mode, body = "full", new_content
            tok_delta = tok_full
        else:
            mode = "delta" if blok else "unchanged"
            body = "\n".join(blok)
            tok_delta = self.estimate_tokens(body) if blok else 0
        self.cache.remember(path, new_content)
        hemat = 100.0 * (1 - tok_delta / max(1, tok_full))
        return {"path": path, "mode": mode, "hunks": blok,
                "changed_lines": berubah, "ratio": round(rasio, 3),
                "tokens_full": tok_full, "tokens_delta": tok_delta,
                "savings_pct": round(hemat, 1)}

    def file_block(self, path: str, current_content: str) -> str:
        """Blok konteks satu file untuk prompt (full/hunk/unchanged)."""
        entri = self.cache.get(path)
        if entri is None:
            return f"[FILE {path} — lengkap]\n{current_content}"
        if entri[1] == current_content:
            return f"[FILE {path} — tidak berubah (hash {entri[0]})]"
        blok = hunks(entri[1], current_content, self.context_lines)
        if not blok:
            return f"[FILE {path} — tidak berubah (hash {entri[0]})]"
        return f"[FILE {path} — delta]\n" + "\n".join(blok)

    def assemble(self, system: str,
                 messages: List[Dict[str, str]],
                 files: Optional[Dict[str, str]] = None) -> Dict[str, object]:
        """Rakit prompt percakapan dari system + state file + pesan.

        Args:
            system: teks system prompt (selalu di kepala).
            messages: list ``{"role", "content"}`` (urut percakapan).
            files: dict path → isi saat ini; dibandingkan cache tanpa
                memperbaruinya (untuk pratinjau prompt giliran ini).

        Returns:
            Dict ``{"prompt", "tokens", "blocks"}``.
        """
        bagian: List[str] = [f"[SYSTEM]\n{system}"]
        for path in sorted((files or {}).keys()):
            bagian.append(self.file_block(path, files[path]))
        for m in messages:
            bagian.append(f"[{m.get('role', 'user').upper()}]\n{m['content']}")
        prompt = "\n\n".join(bagian)
        return {"prompt": prompt, "tokens": self.estimate_tokens(prompt),
                "blocks": len(bagian)}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    import tempfile
    from pathlib import Path

    hasil: List[Tuple[str, bool, str]] = []

    # --- hunks: satu perubahan kecil → satu hunk dengan konteks ---
    lama = "\n".join(f"baris {i}" for i in range(1, 21))
    baru = lama.replace("baris 10", "baris 10 DIUBAH")
    blok = hunks(lama, baru, context_lines=2)
    ok = (len(blok) == 1 and blok[0].startswith("@@")
          and "-baris 10\n" in blok[0] + "\n"
          and "+baris 10 DIUBAH" in blok[0]
          and "baris 8" in blok[0] and "baris 12" in blok[0])
    hasil.append(("delta.hunks", ok,
                  f"{len(blok)} hunk, {blok[0].count(chr(10)) + 1} baris"))
    ok = hunks(lama, lama) == []
    hasil.append(("delta.hunks_identik", ok, "isi identik → tanpa hunk"))

    # --- FileStateCache: hash stabil & sensitif perubahan ---
    cache = FileStateCache()
    h1 = cache.remember("a.py", "x = 1\n")
    h2 = cache.hash_of("x = 1\n")
    h3 = cache.hash_of("x = 2\n")
    ok = (h1 == h2 and h1 != h3 and "a.py" in cache and len(cache) == 1
          and cache.get("a.py") == (h1, "x = 1\n"))
    hasil.append(("delta.cache_hash", ok, f"hash={h1}, beda={h3}"))

    # --- builder: delta kecil hemat, perubahan besar full-resend ---
    b = DeltaContextBuilder(context_lines=2, full_resend_ratio=0.5)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "modul.py"
        isi_v1 = "\n".join(f"def f{i}():\n    return {i}" for i in range(30))
        p.write_text(isi_v1, encoding="utf-8")
        reg = b.register(str(p), p.read_text(encoding="utf-8"))
        ok = reg["mode"] == "full" and reg["tokens_full"] > 100
        hasil.append(("delta.register_full", ok,
                      f"mode={reg['mode']}, ~{reg['tokens_full']} token"))

        isi_v2 = isi_v1.replace("return 7", "return 77")  # 1 baris berubah
        p.write_text(isi_v2, encoding="utf-8")
        upd = b.update(str(p), p.read_text(encoding="utf-8"))
        ok = (upd["mode"] == "delta" and len(upd["hunks"]) == 1
              and upd["changed_lines"] == 2  # 1 baris -, 1 baris +
              and upd["savings_pct"] > 80.0)
        hasil.append(("delta.update_delta", ok,
                      f"mode={upd['mode']}, hemat {upd['savings_pct']}% "
                      f"({upd['tokens_delta']}/{upd['tokens_full']} token)"))

        isi_v3 = "\n".join(f"class C{i}:\n    pass" for i in range(30))
        upd2 = b.update(str(p), isi_v3)  # semua baris berubah
        ok = upd2["mode"] == "full" and upd2["ratio"] > 0.5
        hasil.append(("delta.update_full_resend", ok,
                      f"mode={upd2['mode']}, rasio={upd2['ratio']}"))

        upd3 = b.update(str(p), isi_v3)  # identik → unchanged
        ok = upd3["mode"] == "unchanged" and upd3["hunks"] == []
        hasil.append(("delta.update_unchanged", ok, f"mode={upd3['mode']}"))

    # --- assembler percakapan ---
    asm = b.assemble(
        system="Kamu asisten kode.",
        messages=[{"role": "user", "content": "Ubah f7."},
                  {"role": "assistant", "content": "Sudah diubah."}],
        files={str(p): isi_v3})
    ok = ("[SYSTEM]" in asm["prompt"] and f"[FILE {p}" in asm["prompt"]
          and "[USER]" in asm["prompt"] and "[ASSISTANT]" in asm["prompt"]
          and asm["blocks"] == 4 and asm["tokens"] > 0)
    hasil.append(("delta.assemble", ok,
                  f"{asm['blocks']} blok, ~{asm['tokens']} token"))
    ok = b.file_block(str(p), isi_v3).startswith(
        f"[FILE {p} — tidak berubah")
    hasil.append(("delta.file_block", ok, "file sama dengan cache → ringkas"))
    return hasil
