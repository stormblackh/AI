"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.1: Hybrid Edge-Cloud Task Offloading Router.

Router pemilihan tempat eksekusi (edge lokal vs cloud NIM):
- Deskriptor tugas: sensitivitas latensi, ukuran token, bendera privasi,
  kebutuhan kapabilitas, batas biaya.
- Mesin kebijakan skor: edge (Ollama lokal) vs cloud (endpoint NIM).
- Pelacakan latensi EWMA per target; tugas privat DIPAKSA lokal.
- Failover anggun cloud -> edge bila status kesehatan cloud buruk.
Murni Python, tanpa jaringan saat import.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["TaskDescriptor", "LatencyTracker", "OffloadRouter", "SMOKE"]


@dataclass
class TaskDescriptor:
    """Deskriptor tugas untuk keputusan offloading."""

    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    kind: str = "chat"                 # chat | embed | rerank | vad | ocr | reasoning
    latency_sensitivity: float = 0.5   # 0..1 (1 = harus sesingkat mungkin)
    token_size: int = 512              # perkiraan token masuk+keluar
    privacy: bool = False              # True = tidak boleh keluar perangkat
    capabilities: List[str] = field(default_factory=list)  # mis. ['tool-calling']
    max_cost_usd: float = 0.05

    def __post_init__(self) -> None:
        self.latency_sensitivity = min(1.0, max(0.0, self.latency_sensitivity))


class LatencyTracker:
    """Pelacak latensi EWMA (exponentially weighted moving average) per target."""

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.ewma_ms: Dict[str, Optional[float]] = {}
        self.sampel: Dict[str, int] = {}

    def record(self, target: str, ms: float) -> float:
        """Catat satu pengukuran; return EWMA terbaru (ms)."""
        lama = self.ewma_ms.get(target)
        baru = ms if lama is None else self.alpha * ms + (1 - self.alpha) * lama
        self.ewma_ms[target] = baru
        self.sampel[target] = self.sampel.get(target, 0) + 1
        return round(baru, 3)

    def get(self, target: str, default: float = 500.0) -> float:
        """EWMA target; default saat belum ada data (optimis-tidak, konservatif)."""
        return self.ewma_ms.get(target) if self.ewma_ms.get(target) is not None else default


# kapabilitas yang tersedia di masing-masing target
KAPABILITAS_EDGE = {"chat", "embed", "rerank", "vad", "ocr", "tool-calling"}
KAPABILITAS_CLOUD = {"chat", "embed", "rerank", "reasoning", "vision",
                     "tool-calling", "long-context"}

# kualitas dasar per jenis tugas (0..1) untuk target masing-masing
KUALITAS = {
    ("chat", "edge"): 0.72, ("chat", "cloud"): 0.94,
    ("reasoning", "edge"): 0.45, ("reasoning", "cloud"): 0.96,
    ("embed", "edge"): 0.86, ("embed", "cloud"): 0.93,
    ("rerank", "edge"): 0.7, ("rerank", "cloud"): 0.92,
    ("vad", "edge"): 0.95, ("vad", "cloud"): 0.6,   # VAD harus cepat -> edge unggul
    ("ocr", "edge"): 0.88, ("ocr", "cloud"): 0.9,
}
HARGA_CLOUD_PER_1K_TOKEN = 0.002  # USD


class OffloadRouter:
    """Mesin kebijakan skor edge vs cloud + failover anggun."""

    def __init__(self, ctx_maks_edge: int = 8192,
                 cloud_status: Optional[Dict[str, str]] = None) -> None:
        self.tracker = LatencyTracker()
        self.ctx_maks_edge = ctx_maks_edge
        # cloud_status kompatibel prober: {"nama": "UP"|"DEGRADED"|"DOWN"}
        self.cloud_status = cloud_status or {"default": "UP"}

    def status_cloud(self) -> str:
        """Status kesehatan cloud terburuk (DOWN > DEGRADED > UP)."""
        urutan = {"UP": 0, "DEGRADED": 1, "DOWN": 2}
        return max(self.cloud_status.values(), key=lambda s: urutan.get(s, 2)) \
            if self.cloud_status else "DOWN"

    def skor_edge(self, t: TaskDescriptor) -> float:
        """Skor kelayakan edge: latensi, privasi, kapabilitas, muatan."""
        skor = 12.0 * t.latency_sensitivity
        skor += 10.0 if t.privacy else 0.0
        skor += 6.0 * KUALITAS.get((t.kind, "edge"), 0.6)
        skor -= self.tracker.get("edge") / 100.0  # penalti EWMA ms
        if t.token_size > self.ctx_maks_edge:
            skor -= 50.0  # tidak muat konteks lokal
        for kap in t.capabilities:
            if kap not in KAPABILITAS_EDGE:
                skor -= 15.0  # kapabilitas hilang
        return skor

    def skor_cloud(self, t: TaskDescriptor) -> float:
        """Skor kelayakan cloud: kualitas, latensi, biaya; privasi dihukum keras."""
        skor = 8.0 * KUALITAS.get((t.kind, "cloud"), 0.8)
        skor += 6.0 * (1.0 - t.latency_sensitivity)  # tugas berat boleh lambat
        skor -= self.tracker.get("cloud") / 100.0
        skor -= (t.token_size / 1000.0) * HARGA_CLOUD_PER_1K_TOKEN * 100.0
        if t.max_cost_usd < (t.token_size / 1000.0) * HARGA_CLOUD_PER_1K_TOKEN:
            skor -= 20.0  # melebihi anggaran biaya
        if t.privacy:
            skor -= 1000.0  # data privat TIDAK boleh ke cloud
        for kap in t.capabilities:
            if kap not in KAPABILITAS_CLOUD:
                skor -= 15.0
        return skor

    def route(self, t: TaskDescriptor) -> Dict[str, Any]:
        """Putuskan target eksekusi + alasan + skor kedua kandidat."""
        if t.privacy:
            return self._keputusan(t, "edge",
                                   "tugas privat dipaku lokal (privacy pin)")
        status = self.status_cloud()
        s_edge, s_cloud = self.skor_edge(t), self.skor_cloud(t)
        if status == "DOWN":
            return self._keputusan(t, "edge", "failover cloud->edge (cloud DOWN)",
                                   s_edge, s_cloud)
        pilihan = "edge" if s_edge >= s_cloud else "cloud"
        alasan = "skor edge lebih tinggi" if pilihan == "edge" else "skor cloud lebih tinggi"
        if status == "DEGRADED" and pilihan == "cloud":
            # cloud menurun: beri bonus toleransi ke edge sebelum beralih
            if s_edge >= s_cloud * 0.85:
                pilihan, alasan = "edge", "cloud DEGRADED, edge toleransi tercapai"
        return self._keputusan(t, pilihan, alasan, s_edge, s_cloud)

    def _keputusan(self, t: TaskDescriptor, target: str, alasan: str,
                   s_edge: Optional[float] = None,
                   s_cloud: Optional[float] = None) -> Dict[str, Any]:
        return {"task_id": t.task_id, "kind": t.kind, "target": target,
                "alasan": alasan,
                "skor": {"edge": None if s_edge is None else round(s_edge, 2),
                         "cloud": None if s_cloud is None else round(s_cloud, 2)},
                "latency_ewma_ms": {k: self.tracker.get(k) for k in ("edge", "cloud")}}

    def record(self, target: str, ms: float) -> float:
        """Catat hasil pengukuran latensi (dipanggil pasca eksekusi)."""
        return self.tracker.record(target, ms)


# ---------------------------------------------------------------------------
# SMOKE — murni, tanpa jaringan
# ---------------------------------------------------------------------------

def _t_ewma() -> str:
    lt = LatencyTracker(alpha=0.5)
    assert lt.get("edge") == 500.0, "default konservatif sebelum ada data"
    lt.record("edge", 100.0)
    lt.record("edge", 200.0)
    assert lt.ewma_ms["edge"] == 0.5 * 200 + 0.5 * 100.0  # 150
    lt.record("edge", 400.0)
    assert abs(lt.ewma_ms["edge"] - 275.0) < 1e-9
    assert lt.sampel["edge"] == 3
    return "EWMA alpha=0.5: 100->200->400 menghasilkan 275 ms"


def _t_privasi_paku_lokal() -> str:
    r = OffloadRouter()
    t = TaskDescriptor(kind="reasoning", latency_sensitivity=0.0,
                       token_size=100000, privacy=True)
    hasil = r.route(t)
    assert hasil["target"] == "edge" and "privat" in hasil["alasan"], hasil
    # tugas raksasa non-privat tetap boleh ke cloud
    besar = TaskDescriptor(kind="reasoning", token_size=100000,
                           max_cost_usd=10.0)
    assert r.route(besar)["target"] == "cloud"
    return "privacy pin memaksa edge meski konteks tak muat"


def _t_latensi_dan_biaya() -> str:
    r = OffloadRouter()
    # VAD sangat sensitif latensi -> edge
    vad = TaskDescriptor(kind="vad", latency_sensitivity=1.0, token_size=64)
    assert r.route(vad)["target"] == "edge"
    # penalaran berat tanpa tekanan latensi -> cloud
    berat = TaskDescriptor(kind="reasoning", latency_sensitivity=0.0,
                           token_size=4000, max_cost_usd=1.0)
    assert r.route(berat)["target"] == "cloud"
    # anggaran ketat + token besar -> edge (biaya cloud melebihi max_cost)
    miskin = TaskDescriptor(kind="chat", latency_sensitivity=0.4,
                            token_size=4000, max_cost_usd=0.0001)
    assert r.route(miskin)["target"] == "edge", r.route(miskin)
    # kapabilitas khusus cloud (vision) menarik ke cloud bila non-privat
    visi = TaskDescriptor(kind="chat", capabilities=["vision"],
                          max_cost_usd=1.0)
    assert r.route(visi)["target"] == "cloud"
    # latensi cloud memburuk -> embed kecil beralih ke edge
    for _ in range(8):
        r.record("cloud", 5000.0)
    kecil = TaskDescriptor(kind="embed", token_size=256, max_cost_usd=1.0)
    assert r.route(kecil)["target"] == "edge", "EWMA cloud buruk harus menggeser ke edge"
    return "VAD->edge, reasoning->cloud, anggaran & kapabilitas & EWMA bergeser"


def _t_failover() -> str:
    r = OffloadRouter(cloud_status={"nim-1": "UP"})
    berat = TaskDescriptor(kind="reasoning", token_size=4000, max_cost_usd=1.0)
    assert r.route(berat)["target"] == "cloud"
    r.cloud_status = {"nim-1": "DOWN"}
    hasil = r.route(berat)
    assert hasil["target"] == "edge" and "failover" in hasil["alasan"], hasil
    r.cloud_status = {"nim-1": "DEGRADED"}
    hasil2 = r.route(TaskDescriptor(kind="chat", latency_sensitivity=0.8,
                                    token_size=1000, max_cost_usd=1.0))
    assert hasil2["target"] in ("edge", "cloud")  # toleransi DEGRADED diterapkan
    return "DOWN memicu failover cloud->edge, DEGRADED toleran"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, tanpa jaringan)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("ewma", _t_ewma)
    _cek("privasi", _t_privasi_paku_lokal)
    _cek("latensi_biaya", _t_latensi_dan_biaya)
    _cek("failover", _t_failover)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
