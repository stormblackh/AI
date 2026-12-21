"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.2: Quantized Local Inference Engine,
dan Teknik 20.5: Speculative Decoding Draft-Target.

- OllamaClient: klien HTTP (list/pull/chat/embeddings) via urllib + degradasi
  anggun saat server tidak ada.
- LlamaCppClient: klien server llama.cpp (/health, /completion, /embedding).
- GGUFModelRegistry: estimasi RAM (bobot kuantisasi + KV-cache) vs RAM tersedia
  dari /proc/meminfo; rekomendasi model per jenis tugas.
- SpeculativeDecoder: draf model kecil (0.5-1.5B) + loop verifikasi target,
  estimator laju penerimaan token.
Murni Python; klien HTTP hanya menyambung saat metode dipanggil.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["OllamaClient", "LlamaCppClient", "GGUFModelRegistry",
           "SpeculativeDecoder", "ram_tersedia_gb", "SMOKE"]


def _http_json(metode: str, url: str, body: Optional[Dict[str, Any]] = None,
               timeout: float = 30.0) -> Dict[str, Any]:
    """Permintaan JSON via urllib; return dict atau {'error','hint'}."""
    data = json.dumps(body).encode() if body is not None else None
    try:
        req = urllib.request.Request(url, data=data, method=metode,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.reason}", "hint": "periksa payload"}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"error": f"server tidak terjangkau: {exc}",
                "hint": "pastikan server inferensi lokal berjalan"}


class OllamaClient:
    """Klien Ollama minimal: list, pull, chat, embeddings."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434") -> None:
        self.base_url = base_url.rstrip("/")

    def list_models(self) -> Dict[str, Any]:
        return _http_json("GET", f"{self.base_url}/api/tags")

    def pull(self, model: str) -> Dict[str, Any]:
        return _http_json("POST", f"{self.base_url}/api/pull", {"name": model},
                          timeout=600.0)

    def chat(self, model: str, pesan: List[Dict[str, str]],
             timeout: float = 120.0) -> Dict[str, Any]:
        return _http_json("POST", f"{self.base_url}/api/chat",
                          {"model": model, "messages": pesan, "stream": False},
                          timeout=timeout)

    def embeddings(self, model: str, prompt: str) -> Dict[str, Any]:
        return _http_json("POST", f"{self.base_url}/api/embeddings",
                          {"model": model, "prompt": prompt})


class LlamaCppClient:
    """Klien server llama.cpp: /health, /completion, /embedding."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080") -> None:
        self.base_url = base_url.rstrip("/")

    def health(self) -> Dict[str, Any]:
        return _http_json("GET", f"{self.base_url}/health", timeout=5.0)

    def completion(self, prompt: str, n_predict: int = 128,
                   timeout: float = 120.0) -> Dict[str, Any]:
        return _http_json("POST", f"{self.base_url}/completion",
                          {"prompt": prompt, "n_predict": n_predict,
                           "stream": False}, timeout=timeout)

    def embedding(self, content: str) -> Dict[str, Any]:
        return _http_json("POST", f"{self.base_url}/embedding",
                          {"content": content})


def ram_tersedia_gb(teks_meminfo: Optional[str] = None) -> Optional[float]:
    """RAM tersedia (GB) dari /proc/meminfo; None bila tidak ada (non-Linux).

    teks_meminfo dapat diinjeksi untuk pengujian.
    """
    if teks_meminfo is None:
        try:
            with open("/proc/meminfo", encoding="ascii") as f:
                teks_meminfo = f.read()
        except OSError:
            return None
    for baris in teks_meminfo.splitlines():
        if baris.startswith("MemAvailable:"):
            kb = int(baris.split()[1])
            return round(kb / (1024 * 1024), 2)
    return None


@dataclass
class GGUFModel:
    """Entri model kuantisasi GGUF."""
    nama: str
    params_b: float          # miliar parameter
    qbits: int               # bit per bobot (4/5/8)
    layers: int = 32
    hidden: int = 2048
    ctx: int = 8192
    kv_bits: int = 16
    tags: List[str] = field(default_factory=list)

    def ram_gb(self, ctx: Optional[int] = None) -> float:
        """Estimasi RAM: bobot kuantisasi + KV-cache + overhead 10%."""
        ctx = ctx or self.ctx
        bobot = self.params_b * 1e9 * (self.qbits / 8.0) / 1e9  # -> GB
        kv = 2 * self.layers * ctx * self.hidden * (self.kv_bits / 8.0) / 1e9
        return round((bobot + kv) * 1.1, 2)

    def muat(self, ram_gb: float, ctx: Optional[int] = None) -> bool:
        return self.ram_gb(ctx) <= ram_gb


# daftar model default (khas ekosistem Ollama lokal)
MODEL_BAWAAN = [
    GGUFModel("qwen2.5:0.5b", 0.5, 4, layers=24, hidden=896, ctx=4096,
              tags=["cepat", "draft", "chat"]),
    GGUFModel("qwen2.5:1.5b", 1.5, 4, layers=28, hidden=1536, ctx=8192,
              tags=["ringan", "chat"]),
    GGUFModel("llama3.2:3b", 3.2, 4, layers=28, hidden=3072, ctx=8192,
              tags=["chat"]),
    GGUFModel("qwen2.5:7b", 7.0, 4, layers=32, hidden=3584, ctx=8192,
              tags=["chat", "tool-calling"]),
    GGUFModel("nomic-embed-text", 0.1, 8, layers=12, hidden=768, ctx=2048,
              tags=["embed"]),
]

# rekomendasi jenis tugas -> tag yang diinginkan
REKOMENDASI_TAG = {
    "chat": ["chat"], "reasoning": ["chat", "tool-calling"],
    "embed": ["embed"], "draft": ["draft", "cepat"],
}


class GGUFModelRegistry:
    """Registri model + rekomendasi berdasarkan RAM tersedia & jenis tugas."""

    def __init__(self, model: Optional[List[GGUFModel]] = None,
                 ram_override_gb: Optional[float] = None) -> None:
        self.models = list(model) if model else list(MODEL_BAWAAN)
        self.ram_override_gb = ram_override_gb

    def ram_tersedia(self) -> Optional[float]:
        return self.ram_override_gb if self.ram_override_gb is not None \
            else ram_tersedia_gb()

    def muat_daftar(self) -> List[Dict[str, Any]]:
        """Daftar model dengan estimasi RAM dan status muat."""
        ram = self.ram_tersedia()
        return [{"nama": m.nama, "params_b": m.params_b, "qbits": m.qbits,
                 "ram_gb": m.ram_gb(), "muat": m.muat(ram) if ram else None}
                for m in self.models]

    def rekomendasi(self, kind: str = "chat",
                    ctx: Optional[int] = None) -> Dict[str, Any]:
        """Model terbesar yang muat dan cocok tag untuk jenis tugas."""
        ram = self.ram_tersedia()
        if ram is None:
            return {"error": "RAM tersedia tidak terdeteksi",
                    "hint": "jalankan di Linux atau set ram_override_gb"}
        tag_harap = set(REKOMENDASI_TAG.get(kind, ["chat"]))
        kandidat = [m for m in self.models
                    if not tag_harap or tag_harap & set(m.tags)]
        if not kandidat:  # tak ada tag cocok -> pakai semua
            kandidat = self.models
        muat = [m for m in kandidat if m.muat(ram, ctx)]
        if not muat:
            return {"error": f"tidak ada model {kind} yang muat di {ram} GB",
                    "hint": "turunkan qbits/ctx atau tambah RAM"}
        terbaik = max(muat, key=lambda m: m.params_b)
        return {"ok": True, "model": terbaik.nama, "ram_gb": terbaik.ram_gb(ctx),
                "ram_tersedia_gb": ram}


class SpeculativeDecoder:
    """Dekode spekulatif: draf model kecil + verifikasi target token-per-token.

    draft_fn(konteks) -> token draf berikutnya (0.5-1.5B, cepat).
    target_fn(konteks) -> token greedy model besar (verifikator).
    """

    def __init__(self, draft_fn: Callable[[List[str]], str],
                 target_fn: Callable[[List[str]], str], max_draf: int = 4):
        self.draft_fn = draft_fn
        self.target_fn = target_fn
        self.max_draf = max_draf
        self.statistik = {"draf": 0, "diterima": 0, "langkah": 0}

    def _verifikasi(self, konteks: List[str], draf: List[str]
                    ) -> Tuple[List[str], str]:
        """Terima prefiks draf yang sama dengan greedy target + token koreksi."""
        diterima: List[str] = []
        for tok in draf:
            tok_target = self.target_fn(konteks + diterima)
            if tok == tok_target:
                diterima.append(tok)
            else:
                return diterima, tok_target  # mismatch -> koreksi target
        # seluruh draf diterima: lanjutkan dengan token target berikutnya
        return diterima, self.target_fn(konteks + diterima)

    def generate(self, prompt_tokens: List[str], max_tokens: int = 32
                 ) -> Dict[str, Any]:
        """Loop draf->verifikasi hingga max_tokens atau token akhir."""
        keluaran: List[str] = []
        mulai = time.time()
        while len(keluaran) < max_tokens:
            self.statistik["langkah"] += 1
            konteks = prompt_tokens + keluaran
            draf: List[str] = []
            for _ in range(self.max_draf):
                if len(keluaran) + len(draf) >= max_tokens:
                    break
                draf.append(self.draft_fn(konteks + draf))
            self.statistik["draf"] += len(draf)
            diterima, koreksi = self._verifikasi(konteks, draf)
            self.statistik["diterima"] += len(diterima)
            keluaran.extend(diterima)
            if diterima == draf and len(draf) == self.max_draf:
                keluaran.append(koreksi)  # bonus token verifikator
                continue
            keluaran.append(koreksi)
            if koreksi == "</s>":  # token akhir dari target
                break
        keluaran = keluaran[:max_tokens]  # hormati batas token
        laju = (self.statistik["diterima"] / self.statistik["draf"]
                if self.statistik["draf"] else 0.0)
        return {"tokens": keluaran, "jumlah": len(keluaran),
                "laju_penerimaan": round(laju, 3),
                "statistik": dict(self.statistik),
                "waktu_ms": round((time.time() - mulai) * 1000, 2)}

    def laju_penerimaan(self) -> float:
        """Estimator laju penerimaan draf (0..1)."""
        if not self.statistik["draf"]:
            return 0.0
        return round(self.statistik["diterima"] / self.statistik["draf"], 3)


# ---------------------------------------------------------------------------
# SMOKE — tanpa server nyata; model draf/target disimulasikan deterministik
# ---------------------------------------------------------------------------

def _t_estimasi_ram() -> str:
    m = GGUFModel("tes:7b", 7.0, 4, layers=32, hidden=3584, ctx=8192)
    bobot = 7.0 * 4 / 8  # 3.5 GB
    kv = 2 * 32 * 8192 * 3584 * 2 / 1e9  # kv_bits 16 -> 2 byte
    harapan = round((bobot + kv) * 1.1, 2)
    assert abs(m.ram_gb() - harapan) < 0.01, (m.ram_gb(), harapan)
    kecil = GGUFModel("tes:0.5b", 0.5, 4, layers=24, hidden=896, ctx=4096)
    assert kecil.ram_gb() < m.ram_gb()
    assert kecil.muat(2.0) and not m.muat(2.0)
    # parsing /proc/meminfo dengan teks injeksi
    teks = "MemTotal:       16000000 kB\nMemAvailable:    8000000 kB\n"
    assert ram_tersedia_gb(teks) == round(8000000 / 1048576, 2)
    return (f"7B-q4 = {m.ram_gb()} GB (bobot {bobot} + kv {kv:.2f}); "
            "meminfo injeksi terurai")


def _t_rekomendasi() -> str:
    reg = GGUFModelRegistry(ram_override_gb=6.0)
    r_chat = reg.rekomendasi("chat")
    assert r_chat["ok"] and r_chat["model"] == "llama3.2:3b", r_chat
    assert r_chat["ram_gb"] <= 6.0
    r_embed = reg.rekomendasi("embed")
    assert r_embed["model"] == "nomic-embed-text", r_embed
    reg_kecil = GGUFModelRegistry(ram_override_gb=0.8)
    r_miskin = reg_kecil.rekomendasi("chat")
    assert r_miskin["ok"] and r_miskin["model"] == "qwen2.5:0.5b", r_miskin
    reg_boros = GGUFModelRegistry(ram_override_gb=0.2)
    r_gagal = reg_boros.rekomendasi("chat")
    assert "error" in r_gagal and "hint" in r_gagal, "RAM 0.2 GB harus menolak"
    # tanpa RAM override di non-Linux -> error anggun (di sini Linux: ok)
    cek = GGUFModelRegistry(ram_override_gb=None).rekomendasi("chat")
    assert "ok" in cek or "error" in cek
    return (f"chat@6GB={r_chat['model']}, embed={r_embed['model']}, "
            f"chat@0.8GB={r_miskin['model']}, chat@0.2GB=ditolak")


def _t_klien_degrade() -> str:
    oc = OllamaClient("http://127.0.0.1:1")  # port tertutup -> anggun
    for hasil in (oc.list_models(), oc.chat("x", [{"role": "user", "content": "halo"}]),
                  oc.embeddings("x", "tes")):
        assert "error" in hasil and "hint" in hasil, hasil
    lc = LlamaCppClient("http://127.0.0.1:1")
    assert "error" in lc.health() and "error" in lc.completion("x", n_predict=4)
    return "Ollama + llama.cpp klien gagal anggun tanpa server"


def _t_spekulatif() -> str:
    # simulasi: target greedy mengulang pola A B C; draf hafal pola
    # namun sesekali keliru (tiap posisi konteks kelipatan 5)
    urutan = ["A", "B", "C"]

    def target(konteks: List[str]) -> str:
        return urutan[len(konteks) % 3]

    def draf(konteks: List[str]) -> str:
        return "X" if len(konteks) % 5 == 4 else target(konteks)

    dec = SpeculativeDecoder(draft_fn=draf, target_fn=target, max_draf=4)
    hasil = dec.generate(["A"], max_tokens=12)
    assert hasil["jumlah"] == 12, hasil
    # verifikasi konsistensi: keluaran harus sama dengan greedy target murni
    murni: List[str] = []
    while len(murni) < 12:
        murni.append(target(["A"] + murni))
    assert hasil["tokens"] == murni, (hasil["tokens"], murni)
    assert 0.0 < dec.laju_penerimaan() < 1.0, dec.laju_penerimaan()
    assert dec.statistik["draf"] > 0 and dec.statistik["diterima"] > 0
    return (f"12 token identik greedy murni; laju penerimaan draf "
            f"{dec.laju_penerimaan()}")


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa server nyata)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("estimasi_ram", _t_estimasi_ram)
    _cek("rekomendasi", _t_rekomendasi)
    _cek("klien_degrade", _t_klien_degrade)
    _cek("spekulatif", _t_spekulatif)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
