"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.3: NPU/iGPU Execution Provider Routing,
dan Teknik 20.4: FlashAttention & PagedAttention KV-Cache Management.

- Tabel provider eksekusi: openvino / directml / cuda / cpu — probe via
  importlib.util.find_spec, shutil.which (nvidia-smi), dan variabel lingkungan.
- Matriks jenis tugas -> provider yang direkomendasikan (embed/VAD/OCR/LLM)
  dengan rantai fallback sampai cpu.
- Penasihat konfigurasi KV-cache: kalkulator memori murni (bobot kuantisasi +
  KV-cache per konteks) -> rekomendasi flag flash-attn, kv bits, gpu layers,
  dan ctx swap.
Murni Python, tanpa jaringan.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["ProviderTable", "KVConfigAdvisor", "hitung_memori_llm", "SMOKE"]


@dataclass
class ProviderInfo:
    """Info satu provider eksekusi ONNX/llama.cpp gaya."""
    nama: str
    perangkat: str          # cpu / igpu / npu / dgpu
    sumber_deteksi: str = ""
    tersedia: bool = False


def _spec_tersedia(nama: str) -> bool:
    """Deteksi modul Python tanpa import (find_spec)."""
    try:
        return importlib.util.find_spec(nama) is not None
    except (ImportError, ValueError):
        return False


class ProviderTable:
    """Tabel provider + probe + matriks rekomendasi jenis tugas."""

    # jenis tugas -> urutan provider pilihan (fallback ke belakang)
    MATRIKS = {
        "embed": ["openvino", "cuda", "cpu"],
        "vad": ["openvino", "directml", "cpu"],   # VAD butuh latensi rendah
        "ocr": ["cuda", "openvino", "cpu"],
        "llm": ["cuda", "openvino", "cpu"],
        "rerank": ["cuda", "cpu"],
        "default": ["cpu"],
    }

    def __init__(self) -> None:
        self.providers: Dict[str, ProviderInfo] = {}

    def probe(self) -> Dict[str, ProviderInfo]:
        """Deteksi provider yang tersedia di mesin ini."""
        # CPU selalu ada
        self.providers["cpu"] = ProviderInfo("cpu", "cpu", "selalu", True)
        # CUDA: binary nvidia-smi + env CUDA_VISIBLE_DEVICES
        cuda = shutil.which("nvidia-smi") is not None or \
            bool(os.environ.get("CUDA_VISIBLE_DEVICES"))
        self.providers["cuda"] = ProviderInfo(
            "cuda", "dgpu", "nvidia-smi/CUDA_VISIBLE_DEVICES", cuda)
        # OpenVINO: modul python + env runtime
        ov = _spec_tersedia("openvino") or bool(os.environ.get("OPENVINO_INSTALL_DIR"))
        self.providers["openvino"] = ProviderInfo(
            "openvino", "igpu/npu", "find_spec(openvino)", ov)
        # DirectML: modul torch-directml / onnxruntime-directml
        dml = _spec_tersedia("torch_directml") or \
            _spec_tersedia("onnxruntime_directml")
        self.providers["directml"] = ProviderInfo(
            "directml", "igpu", "find_spec(torch_directml/onnxruntime)", dml)
        return dict(self.providers)

    def pilih(self, jenis: str = "default") -> Dict[str, Any]:
        """Pilih provider pertama yang tersedia untuk jenis tugas."""
        if not self.providers:
            self.probe()
        urutan = self.MATRIKS.get(jenis, self.MATRIKS["default"])
        for p in urutan:
            info = self.providers.get(p)
            if info and info.tersedia:
                return {"ok": True, "provider": p, "perangkat": info.perangkat,
                        "urutan_dicoba": urutan}
        return {"ok": True, "provider": "cpu", "perangkat": "cpu",
                "urutan_dicoba": urutan}  # cpu fallback terakhir

    def laporan(self) -> List[Dict[str, Any]]:
        """Snapshot status semua provider."""
        if not self.providers:
            self.probe()
        return [{"provider": i.nama, "perangkat": i.perangkat,
                 "tersedia": i.tersedia, "deteksi": i.sumber_deteksi}
                for i in self.providers.values()]


# =================== Teknik 20.4: KV-cache & FlashAttention ==================

def hitung_memori_llm(params_b: float, qbits: int, layers: int, hidden: int,
                      ctx: int, kv_bits: int = 16,
                      kv_heads: Optional[int] = None) -> Dict[str, float]:
    """Kalkulator memori model (GB): bobot + KV-cache + overhead.

    kv_heads: jumlah head KV (GQA); None -> pakai hidden penuh (MHA).
    """
    bobot_gb = params_b * (qbits / 8.0)
    dim_kv = kv_heads if kv_heads is not None else hidden
    # 2 tensor (K dan V) * layers * ctx * dim_kv * byte_per_elem
    kv_gb = 2 * layers * ctx * dim_kv * (kv_bits / 8.0) / 1e9
    overhead_gb = 0.4 + params_b * 0.05  # runtime + aktivasi kasar
    return {"bobot_gb": round(bobot_gb, 3),
            "kv_gb": round(kv_gb, 3),
            "overhead_gb": round(overhead_gb, 3),
            "total_gb": round(bobot_gb + kv_gb + overhead_gb, 3)}


class KVConfigAdvisor:
    """Penasihat flag inferensi: flash-attn, kv-bits, gpu-layers, ctx swap."""

    def __init__(self, ram_gb: float = 16.0, vram_gb: float = 8.0) -> None:
        self.ram_gb = ram_gb
        self.vram_gb = vram_gb

    def sarankan(self, params_b: float, qbits: int, layers: int, hidden: int,
                 ctx: int, kv_heads: Optional[int] = None) -> Dict[str, Any]:
        """Hasilkan konfigurasi yang disarankan untuk model + konteks."""
        mem16 = hitung_memori_llm(params_b, qbits, layers, hidden, ctx,
                                  kv_bits=16, kv_heads=kv_heads)
        mem8 = hitung_memori_llm(params_b, qbits, layers, hidden, ctx,
                                 kv_bits=8, kv_heads=kv_heads)
        saran: Dict[str, Any] = {"memori": {"kv16": mem16, "kv8": mem8},
                                 "flag": {}, "catatan": []}
        # FlashAttention: wajib untuk konteks panjang (attn O(n^2) klasik mahal)
        flash = ctx >= 8192
        saran["flag"]["flash_attn"] = flash
        if flash:
            saran["catatan"].append("flash-attn ON: konteks panjang hemat memori attn")
        # gpu layers: muat bobot ke VRAM sebisanya, sisanya CPU offload
        bobot = mem16["bobot_gb"]
        if bobot <= self.vram_gb * 0.9:
            gpu_layers = layers  # semua layer ke GPU
        elif bobot <= (self.vram_gb + self.ram_gb) * 0.85:
            gpu_layers = max(1, int(layers * (self.vram_gb * 0.9 / bobot)))
            saran["catatan"].append(
                f"offload parsial: {gpu_layers}/{layers} layer ke GPU")
        else:
            gpu_layers = 0
            saran["catatan"].append("model terlalu besar: jalur CPU penuh")
        saran["flag"]["gpu_layers"] = gpu_layers
        # kv bits: turunkan ke 8-bit bila konfigurasi 16-bit tidak muat VRAM
        if mem16["total_gb"] > self.vram_gb * 0.9:
            saran["flag"]["kv_bits"] = 8
            saran["catatan"].append("kv-cache 8-bit agar hemat memori")
        else:
            saran["flag"]["kv_bits"] = 16
        # ctx swap (PagedAttention style): aktif bila konteks membludak
        saran["flag"]["ctx_swap"] = mem8["total_gb"] > self.vram_gb * 1.2
        if saran["flag"]["ctx_swap"]:
            saran["catatan"].append("paged/ctx-swap ON: halaman KV dipindah ke RAM")
        return saran


# ---------------------------------------------------------------------------
# SMOKE — murni, tanpa perangkat keras nyata
# ---------------------------------------------------------------------------

def _t_probe_provider() -> str:
    pt = ProviderTable()
    pt.providers = {  # injeksi status agar deterministik
        "cpu": ProviderInfo("cpu", "cpu", "selalu", True),
        "cuda": ProviderInfo("cuda", "dgpu", "uji", True),
        "openvino": ProviderInfo("openvino", "igpu", "uji", False),
        "directml": ProviderInfo("directml", "igpu", "uji", False),
    }
    assert pt.pilih("llm")["provider"] == "cuda"
    assert pt.pilih("vad")["provider"] == "cpu", "openvino/directml absen -> cpu"
    assert pt.pilih("embed")["provider"] == "cuda"
    # probe nyata: cpu pasti tersedia, tidak boleh raise
    nyata = ProviderTable().probe()
    assert nyata["cpu"].tersedia and set(nyata) >= {"cpu", "cuda", "openvino"}
    return (f"matriks fallback ok; probe nyata: cpu=ya, "
            f"cuda={'ya' if nyata['cuda'].tersedia else 'tidak'}, "
            f"openvino={'ya' if nyata['openvino'].tersedia else 'tidak'}")


def _t_memori() -> str:
    m = hitung_memori_llm(7.0, 4, 32, 3584, 8192)
    assert abs(m["bobot_gb"] - 3.5) < 1e-9
    kv_harapan = 2 * 32 * 8192 * 3584 * 2 / 1e9  # 16 bit = 2 byte
    assert abs(m["kv_gb"] - round(kv_harapan, 3)) < 0.01, m
    assert m["total_gb"] > m["bobot_gb"] + m["kv_gb"] - 1e-6
    # GQA: kv_heads 8 dari 28 head -> KV jauh lebih kecil
    m_gqa = hitung_memori_llm(7.0, 4, 32, 3584, 8192, kv_heads=1024)
    assert m_gqa["kv_gb"] < m["kv_gb"] / 3.0, (m_gqa["kv_gb"], m["kv_gb"])
    assert m_gqa["kv_gb"] > 0
    return (f"7B-q4 ctx8k: bobot {m['bobot_gb']} GB + kv {m['kv_gb']} GB; "
            f"GQA memangkas kv -> {m_gqa['kv_gb']} GB")


def _t_penasihat() -> str:
    adv = KVConfigAdvisor(ram_gb=16.0, vram_gb=8.0)
    # model kecil, konteks pendek: full GPU, tanpa flash-attn
    s1 = adv.sarankan(3.0, 4, 28, 3072, 4096)
    assert s1["flag"]["gpu_layers"] == 28 and not s1["flag"]["flash_attn"]
    assert s1["flag"]["kv_bits"] == 16 and not s1["flag"]["ctx_swap"]
    # model besar: offload parsial
    s2 = adv.sarankan(16.0, 4, 40, 5120, 8192)
    assert 0 < s2["flag"]["gpu_layers"] < 40, s2["flag"]
    assert s2["flag"]["flash_attn"], "ctx 8k wajib flash-attn"
    # model raksasa: ctx swap + cpu
    s3 = adv.sarankan(70.0, 4, 80, 8192, 32768)
    assert s3["flag"]["gpu_layers"] == 0 and s3["flag"]["ctx_swap"]
    assert s3["flag"]["kv_bits"] == 8
    return (f"kecil=full-GPU, sedang=offload {s2['flag']['gpu_layers']}/40, "
            f"raksasa=cpu+swap")


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("probe_provider", _t_probe_provider)
    _cek("memori", _t_memori)
    _cek("penasihat", _t_penasihat)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
